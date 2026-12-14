use super::{
    app,
    classification::{fixtures, inside},
    pairs::Shape,
};
use mopmesh::workgroup::{
    Batch, BooleanForm as Form, BooleanOp as Op, BooleanReport, BooleanStatus as S, CheckResult,
    Checks, MeshCheckReport, PairJob, SplitPolicy, gpu::Preparation,
};

#[path = "boolean_one.rs"]
pub(crate) mod one;

// The hash should address exactly the ordered pairs in the union
// of each vertex's incident triangles, including coincident twins.
pub(crate) fn directed_pairs(faces: &[u32], layout: mopmesh::workgroup::SplitLayout) -> u32 {
    use std::collections::{BTreeMap, BTreeSet};
    let mut stars = BTreeMap::<[u32; 2], Vec<(usize, usize)>>::new();
    let mut pairs = BTreeSet::new();
    let stride = layout.face_bytes() as usize / 4;
    let offset = layout.corners() as usize * 8;
    for (i, row) in faces.chunks_exact(stride).enumerate() {
        for j in 0..row[stride - 3] as usize {
            for &corner in &row[offset + j * 4..][..3] {
                let v = &row[8 * corner as usize..];
                let star = stars.entry([v[3], v[7]]).or_default();
                for &prior in star.iter() {
                    pairs.insert((prior, (i, j)));
                }
                star.push((i, j));
            }
        }
    }
    2 * pairs.len() as u32
}

fn report(w: &[u32]) -> BooleanReport {
    BooleanReport::from_bytes(bytemuck::cast_slice(&w[..16]))
        .unwrap_or_else(|| panic!("{:?}", &w[..16]))
}

#[test]
#[ignore = "requires a GPU adapter"]
fn direct_operations_on_the_same_classification() {
    let (d, q) = app::device();
    let (shapes, jobs) = fixtures();
    let source = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let gpu = source.upload(&d).unwrap();
    let xyz = shapes
        .iter()
        .flat_map(|s| s.xyz.iter().copied())
        .collect::<Vec<_>>();
    let points = app::storage(&d, "operands", &xyz);
    let positions = gpu.positions(&points).unwrap();
    let solid = gpu
        .prepare_geometry(&positions, Preparation::new(32))
        .unwrap()
        .validate_solid()
        .unwrap();
    let data = app::storage(
        &d,
        "pairs",
        &jobs
            .iter()
            .map(|&(a, b)| PairJob::new(a, b, 1, 1).words())
            .collect::<Vec<_>>(),
    );
    let cuts = solid.intersections(&data, jobs.len() as u32, 400).unwrap();
    let split = cuts.corefine(48).unwrap();
    let pair = split.classify().unwrap();
    let mut e = d.create_command_encoder(&Default::default());
    positions.mark_written(&mut e);
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    cuts.encode(&mut e);
    split.encode(&mut e);
    pair.encode(&mut e);
    let pieces = app::finish(&d, &q, e, &[pair.faces()]);
    assert!(pair.construct(Op::Union, u32::MAX).is_err());
    let cap = 192usize;
    for op in [
        Op::Union,
        Op::Intersection,
        Op::Difference,
        Op::ReverseDifference,
        Op::Xor,
    ] {
        let mut e = d.create_command_encoder(&Default::default());
        let result = pair
            .construct(op, cap as u32)
            .unwrap()
            .encode(&mut e)
            .prepare_geometry()
            .unwrap()
            .validate_solid()
            .unwrap()
            .encode(&mut e);
        let raw = app::finish(
            &d,
            &q,
            e,
            &[
                result.reports(),
                result.positions().values(),
                result.triangles(),
                result.origins(),
                result.batch().mesh(),
            ],
        );
        let slots = op.slots() as usize;
        let count = jobs.len() * slots;
        let (reports, rest) = raw.split_at(count * 16);
        let (vertices, rest) = rest.split_at(count * cap * 12);
        let (indices, rest) = rest.split_at(count * cap * 3);
        let (origins, topology) = rest.split_at(count * cap);
        // An indexed mesh has no solid certificate. Validate after a separate
        // submission and compare every report and every live row.
        let mut e = d.create_command_encoder(&Default::default());
        let candidate = pair.construct(op, cap as u32).unwrap().encode(&mut e);
        let indexed = app::finish(
            &d,
            &q,
            e,
            &[
                candidate.reports(),
                candidate.positions(),
                candidate.triangles(),
                candidate.origins(),
            ],
        );
        let (pending, data) = indexed.split_at(count * 16);
        for job in pending.chunks_exact(slots * 16) {
            let decoded = job
                .as_chunks::<16>()
                .0
                .iter()
                .map(|row| report(row))
                .collect::<Vec<_>>();
            assert!(BooleanReport::mesh_ready(&decoded));
            if slots == 2 {
                assert!(!BooleanReport::mesh_ready(&decoded[..1]));
            }
        }
        for (i, w) in pending.as_chunks::<16>().0.iter().enumerate() {
            let row = report(w);
            assert_eq!((row.status, row.epoch), (S::Indexed, 0));
            let checked = report(&reports[i * 16..]);
            assert_eq!((row.vertices, row.faces), (checked.vertices, checked.faces));
            let (pos, rest) = data.split_at(count * cap * 12);
            let (tri, src) = rest.split_at(count * cap * 3);
            for (a, b, stride, n) in [
                (pos, vertices, 12, row.vertices * 4),
                (tri, indices, 3, row.faces * 3),
                (src, origins, 1, row.faces),
            ] {
                let start = i * cap * stride;
                assert_eq!(&a[start..][..n as usize], &b[start..][..n as usize]);
            }
        }
        let mut e = d.create_command_encoder(&Default::default());
        if op == Op::Xor {
            use mopmesh::workgroup::{PreparedReport, QueryStatus, SolidReport, SolidStatus};
            // A disjoint XOR publishes a joined nonempty first slot and
            // an empty second one. Only the latter lacks an orientation.
            let i = 2 * jobs.iter().position(|p| *p == (0, 6)).unwrap();
            let gate = candidate
                .prepare_geometry_with_checks(Checks::ORIENTATION)
                .unwrap();
            let checks = gate.checks().unwrap().reports().clone();
            let g = gate.encode(&mut e);
            assert!(candidate.prepare_geometry().is_err());
            let raw = app::finish(&d, &q, e, &[g.surface().descriptors(), &checks]);
            let (descs, proof) = raw.split_at(count * 16);
            for k in i..i + 2 {
                let r = PreparedReport::from_bytes(bytemuck::cast_slice(&descs[16 * k..][..16]))
                    .unwrap();
                assert_eq!(r.status, QueryStatus::Resource);
                let check =
                    MeshCheckReport::from_bytes(bytemuck::cast_slice(&proof[26 * k..][..26]))
                        .unwrap();
                assert_eq!(
                    check.result(Checks::ORIENTATION),
                    if k == i {
                        CheckResult::Passed
                    } else {
                        CheckResult::Unresolved
                    }
                );
            }
            drop(g);
            e = d.create_command_encoder(&Default::default());
            // Conversely a zero validation budget prevents certification
            // of the first slot, retiring the otherwise valid empty peer.
            let plain = candidate.prepare_geometry().unwrap().encode(&mut e);
            let check = plain.validate_solid_with_budget(0, 0).unwrap();
            check.encode_validation(&mut e);
            let words = app::finish(&d, &q, e, &[check.reports()]);
            let status = |k| {
                SolidReport::from_bytes(bytemuck::cast_slice(&words[8 * k..][..8]))
                    .unwrap()
                    .status
            };
            assert_eq!(status(i), SolidStatus::Budget);
            assert_eq!(status(i + 1), SolidStatus::Unavailable);

            // A complete empty peer is usable in Boolean queries. The
            // guards must work on both the initial and repeated capture.
            let ok = plain.validate_solid().unwrap();
            for epoch in [1, 2] {
                let mut cmd = d.create_command_encoder(&Default::default());
                if epoch == 2 {
                    plain.encode_capture(&mut cmd);
                }
                ok.encode_validation(&mut cmd);
                let both = ok.pack_with(&ok, &mut cmd).unwrap();
                let job = PairJob::new(i as u32, (count + i + 1) as u32, epoch, epoch);
                let id = app::storage(&d, "healthy XOR", &job.words());
                let cuts = both.intersections(&id, 1, 10).unwrap();
                cuts.encode(&mut cmd);
                let raw = app::finish(
                    &d,
                    &q,
                    cmd,
                    &[plain.surface().descriptors(), ok.reports(), cuts.reports()],
                );
                let (desc, rest) = raw.split_at(count * 16);
                let (proof, pair) = rest.split_at(count * 8);
                for (k, surface, solid) in [
                    (i, QueryStatus::Hit, SolidStatus::Solid),
                    (i + 1, QueryStatus::Empty, SolidStatus::Empty),
                ] {
                    let r = PreparedReport::from_bytes(bytemuck::cast_slice(&desc[16 * k..][..16]))
                        .unwrap();
                    let s = SolidReport::from_bytes(bytemuck::cast_slice(&proof[8 * k..][..8]))
                        .unwrap();
                    assert_eq!((r.status, r.epoch), (surface, epoch));
                    assert_eq!((s.status, s.epoch), (solid, epoch));
                }
                let r =
                    mopmesh::workgroup::PairReport::from_bytes(bytemuck::cast_slice(pair)).unwrap();
                assert_eq!(
                    (r.job, r.status, r.count),
                    (job, mopmesh::workgroup::PairStatus::Intersections, 0)
                );
            }
            e = d.create_command_encoder(&Default::default());
        }
        let validated = candidate
            .prepare_geometry()
            .unwrap()
            .validate_solid()
            .unwrap()
            .encode(&mut e);
        let delayed = app::finish(&d, &q, e, &[validated.reports()]);
        assert_eq!(delayed, reports);
        let batch = Batch::from_words(topology.to_vec()).unwrap();
        for (i, &(a, b)) in jobs.iter().enumerate() {
            let left = &shapes[a as usize];
            let right = &shapes[b as usize];
            let mut combined = Vec::new();
            for part in 0..slots {
                let m = i * slots + part;
                let r = report(&reports[m * 16..]);
                let layout = batch.layout().meshes()[m];
                assert_eq!(r.operation, op);
                assert_eq!(r.job, PairJob::new(a, b, 1, 1));
                let refused = op == Op::Union && matches!(i, 13 | 14);
                assert_eq!(
                    r.status,
                    if refused { S::NonManifold } else { S::Valid },
                    "job {i}, {op:?}, {r:?}"
                );
                if refused {
                    assert_eq!((layout.face_count, layout.vertex_count), (0, 0));
                    continue;
                }
                let expect_split = op == Op::Xor && matches!(i, 0 | 1 | 3 | 12 | 13 | 14);
                assert_eq!(
                    r.form,
                    Some(if expect_split {
                        Form::Split
                    } else {
                        Form::Joined
                    }),
                    "job {i}, {op:?}"
                );
                if !expect_split && part == 1 {
                    assert_eq!(r.faces, 0);
                }
                assert_eq!(r.faces, layout.face_count);
                assert_eq!(r.vertices, layout.vertex_count);
                let view = batch.mesh(m).unwrap();
                assert_eq!(view.boundary_loops().unwrap().len(), 0);
                let mut triangles = vec![];
                for f in 0..r.faces {
                    let face = (layout.face_base + f) as usize;
                    let t = view.face_vertices(f).unwrap();
                    assert_eq!(t, &indices[face * 3..][..3]);
                    let origin = origins[face];
                    let id = (origin & 0x7fffffff) >> 6;
                    let k = (origin & 63) as usize;
                    assert!(id < r.source_faces.iter().sum::<u32>());
                    let row = &pieces[368 * (r.source_base + id) as usize..][..368];
                    assert!(k < row[365] as usize);
                    let flip = origin >> 31 != 0;
                    let tri = [0, 1, 2].map(|j| {
                        let v = (layout.vertex_base + t[j]) as usize;
                        let p = &vertices[4 * v..][..3];
                        let c = if flip && j != 0 { 3 - j } else { j };
                        let source = row[192 + 4 * k + c] as usize;
                        assert_eq!(p, &row[8 * source..][..3]);
                        [0, 1, 2].map(|dim| f64::from(f32::from_bits(p[dim])))
                    });
                    triangles.push(tri);
                }
                if expect_split {
                    check_solid(
                        left,
                        right,
                        if part == 0 {
                            Op::Difference
                        } else {
                            Op::ReverseDifference
                        },
                        &triangles,
                    );
                }
                combined.extend(triangles);
            }
            if op != Op::Union || !matches!(i, 13 | 14) {
                check_solid(left, right, op, &combined);
            }
        }
    }
}

type Point = [f64; 3];
type Tri = [Point; 3];

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: Point, b: Point) -> Point {
    [0, 1, 2].map(|i| a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3])
}
pub(super) fn winding(triangles: &[Tri], p: Point) -> f64 {
    triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|x| [0, 1, 2].map(|i| x[i] - p[i]));
            let [x, y, z] = [a, b, c].map(|v| dot(v, v).sqrt());
            dot(a, cross(b, c)).atan2(x * y * z + x * dot(b, c) + y * dot(a, c) + z * dot(a, b))
        })
        .sum::<f64>()
        / std::f64::consts::TAU
}

fn check_solid(a: &Shape, b: &Shape, op: Op, triangles: &[Tri]) {
    let axes = [0, 1, 2].map(|i| {
        let mut xs = vec![-9., 19.];
        xs.extend(a.xyz.iter().chain(&b.xyz).map(|v| f64::from(v[i])));
        xs.sort_by(f64::total_cmp);
        xs.dedup();
        xs
    });
    let mut volume = 0.;
    for x in axes[0].windows(2) {
        for y in axes[1].windows(2) {
            for z in axes[2].windows(2) {
                let p = [x, y, z].map(|s| 0.5 * (s[0] + s[1]));
                let (in_a, in_b) = (inside(a, p), inside(b, p));
                let want = match op {
                    Op::Union => in_a || in_b,
                    Op::Intersection => in_a && in_b,
                    Op::Difference => in_a && !in_b,
                    Op::ReverseDifference => in_b && !in_a,
                    Op::Xor => in_a != in_b,
                };
                let w = winding(triangles, p);
                assert!(
                    (w - f64::from(want)).abs() < 1e-5,
                    "{op:?} at {p:?}, winding {w}, want {want}"
                );
                if want {
                    volume += (x[1] - x[0]) * (y[1] - y[0]) * (z[1] - z[0]);
                }
            }
        }
    }
    let actual = triangles
        .iter()
        .map(|&[a, b, c]| dot(a, cross(b, c)))
        .sum::<f64>()
        / 6.;
    assert!((actual - volume).abs() < 1e-4, "{actual} vs {volume}");
    assert_eq!(triangles.is_empty(), volume == 0.);
}

pub fn subdivide(mut s: Shape) -> Shape {
    let mut mid = std::collections::BTreeMap::new();
    for [a, b, c] in std::mem::take(&mut s.faces) {
        let [x, y, z] = [(a, b), (b, c), (c, a)].map(|(u, v)| {
            *mid.entry((u.min(v), u.max(v))).or_insert_with(|| {
                let index = s.xyz.len() as u32;
                s.xyz.push(std::array::from_fn(|i| {
                    0.5 * (s.xyz[u as usize][i] + s.xyz[v as usize][i])
                }));
                index
            })
        });
        s.faces.extend([[a, x, z], [x, b, y], [z, y, c], [x, y, z]]);
    }
    s
}

fn tex(face: u32, p: [f32; 3]) -> [f32; 2] {
    [face as f32 + p[0] * 2. + p[2], p[1] * 3. + p[2]]
}

#[test]
#[ignore = "requires a GPU adapter"]
fn detailed_hole_provenance_growth_and_isolation() {
    provenance(SplitPolicy::Compact);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn wide_provenance_growth_and_isolation() {
    provenance(SplitPolicy::Adaptive);
    provenance(SplitPolicy::Wide);
}

fn provenance(policy: SplitPolicy) {
    let (d, q) = app::device();
    let block = Shape::default().block([-4.; 3], [4.; 3], false);
    let a = subdivide(block.clone());
    let b = Shape::default().block([-1., -1., -6.], [1., 1., 6.], false);
    let mut broken = b.clone();
    broken.faces.pop();
    let shapes = [a, b.clone(), Shape::default(), broken];
    let source = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let gpu = source.upload(&d).unwrap();
    let xyz = shapes
        .iter()
        .flat_map(|s| s.xyz.iter().copied())
        .collect::<Vec<_>>();
    let points = app::storage(&d, "source", &xyz);
    let positions = gpu.positions(&points).unwrap();
    let solid = gpu
        .prepare_geometry(&positions, Preparation::new(48))
        .unwrap()
        .validate_solid()
        .unwrap();
    let jobs = [(0, 1), (1, 2), (0, 3), (0, 0)];
    let data = app::storage(
        &d,
        "pairs",
        &jobs.map(|(a, b)| PairJob::new(a, b, 1, 1).words()),
    );
    let cuts = solid.intersections(&data, 4, 1024).unwrap();
    let split = cuts.corefine_with_policy(96, policy).unwrap();
    let pair = split.classify().unwrap();
    let mut e = d.create_command_encoder(&Default::default());
    positions.mark_written(&mut e);
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    cuts.encode(&mut e);
    split.encode(&mut e);
    pair.encode(&mut e);
    let trial = pair
        .construct(Op::Difference, 12)
        .unwrap()
        .encode(&mut e)
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    let initial = app::finish(&d, &q, e, &[trial.reports(), trial.batch().mesh()]);
    let mut reports = initial[..64]
        .as_chunks::<16>()
        .0
        .iter()
        .map(|w| report(w))
        .collect::<Vec<_>>();
    assert_eq!(
        reports.iter().map(|r| r.status).collect::<Vec<_>>(),
        [S::Capacity, S::Valid, S::NoPair, S::Valid],
        "{reports:?}"
    );
    let layout = Batch::from_words(initial[64..].to_vec()).unwrap();
    assert_eq!(
        layout
            .layout()
            .meshes()
            .iter()
            .map(|d| d.face_count)
            .collect::<Vec<_>>(),
        [0, 12, 0, 0]
    );
    let capacity = reports[0].faces;
    let mut styles = vec![];
    for (m, s) in shapes.iter().enumerate() {
        for (f, t) in s.faces.iter().enumerate() {
            let mut words = [0u32; 8];
            for j in 0..3 {
                let p = s.xyz[t[j] as usize];
                let uv = tex(f as u32, [p[0], p[1], p[2]]);
                words[2 * j..][..2].copy_from_slice(&uv.map(f32::to_bits));
            }
            words[6] = 1000 * m as u32 + f as u32;
            styles.push(words);
        }
    }
    let input = app::storage(&d, "source style", &styles);
    let output = app::storage(
        &d,
        "output style",
        &vec![[u32::MAX; 8]; capacity as usize * 4],
    );
    let module = d.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("attribute transfer"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(
            app::shader_features(
                concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shaders"),
                "workgroup_boolean",
                if policy == SplitPolicy::Compact {
                    &[]
                } else {
                    &["wide_split"]
                },
            )
            .into(),
        ),
    });
    let mut e = d.create_command_encoder(&Default::default());
    let result = pair
        .construct(Op::Difference, capacity)
        .unwrap()
        .encode(&mut e)
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    app::Kernel::new(&d, &module, "transfer", None)
        .bind(&[
            (0, solid.surface().descriptors()),
            (1, result.reports()),
            (2, result.origins()),
            (3, pair.faces()),
            (4, &input),
            (5, &output),
        ])
        .encode(&mut e, 4);
    let raw = app::finish(
        &d,
        &q,
        e,
        &[
            result.reports(),
            result.positions().values(),
            result.origins(),
            &output,
            result.batch().mesh(),
        ],
    );
    let (info, rest) = raw.split_at(64);
    let slots = capacity as usize * 4;
    let (values, rest) = rest.split_at(slots * 12);
    let (origins, rest) = rest.split_at(slots);
    let (transferred, mesh) = rest.split_at(slots * 8);
    let batch = Batch::from_words(mesh.to_vec()).unwrap();
    let r = report(info);
    assert_eq!(r.status, S::Valid, "{r:?}");
    assert_eq!(r.faces, capacity);
    let view = batch.mesh(0).unwrap();
    let topology = view.surface_topology().unwrap();
    assert_eq!(
        (
            topology.components(),
            topology.boundary_loops(),
            topology.total_genus()
        ),
        (1, 0, 1)
    );
    let mut triangles = Vec::new();
    let mut unchanged = 0;
    let mut cavity = 0;
    let mut split_block = 0;
    for f in 0..r.faces {
        let piece = origins[f as usize];
        let id = (piece & 0x7fffffff) >> 6;
        let (s, local) = if id < 48 { (0, id) } else { (1, id - 48) };
        let parent = &shapes[s];
        let original = parent.faces[local as usize];
        let style = &transferred[f as usize * 8..][..8];
        assert_eq!(style[6], s as u32 * 1000 + local);
        assert_eq!(piece >> 31, s as u32);
        let positions = view
            .face_vertices(f)
            .unwrap()
            .map(|v| [0, 1, 2].map(|i| f32::from_bits(values[4 * v as usize + i])));
        let uncut = positions == original.map(|v| [0, 1, 2].map(|k| parent.xyz[v as usize][k]));
        if s == 1 {
            cavity += 1;
        } else if uncut {
            unchanged += 1;
            assert_eq!(style, styles[id as usize]);
        } else {
            split_block += 1;
        }
        for (j, &p) in positions.iter().enumerate() {
            for (k, expected) in tex(local, p).into_iter().enumerate() {
                assert!((f32::from_bits(style[2 * j + k]) - expected).abs() < 2e-5);
            }
            if s == 1 {
                assert!(p[0].abs() == 1. || p[1].abs() == 1.);
            }
        }
        triangles.push(positions.map(|p| p.map(f64::from)));
    }
    assert!(
        unchanged >= 32 && cavity > 0 && split_block > 0,
        "{unchanged} {cavity} {split_block}"
    );
    check_solid(&block, &b, Op::Difference, &triangles);
    let mut e = d.create_command_encoder(&Default::default());
    let xor = pair
        .construct(Op::Xor, capacity)
        .unwrap()
        .encode(&mut e)
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    let both = app::finish(&d, &q, e, &[xor.reports(), xor.batch().mesh()]);
    reports = [report(&both), report(&both[16..])].to_vec();
    assert_eq!(reports[0].status, S::Valid);
    assert_eq!(reports[1].status, S::Valid);
    // A custom caller accidentally provides just one report for an XOR.
    // Simulate successful intermediate builds on copies of both live slots.
    let transient = app::storage(&d, "trial mesh", &both[128..]);
    let mut before = both[..32].to_vec();
    let mut builds = vec![];
    let mut certified = vec![];
    for w in before.as_chunks_mut::<16>().0 {
        w[5] = 2;
        w[12..15].fill(0);
        builds.extend([1, 0, 1, w[8], 3 * w[7] / 2, w[7]]);
        certified.extend([1, 1, w[7], 1, 0, 0, u32::MAX, u32::MAX]);
    }
    let indexed = app::storage(&d, "indexed", &before);
    let built = app::storage(&d, "build", &builds);
    let checked = app::storage(&d, "solid", &certified);
    let options = app::storage(&d, "options", &[Op::Xor as u32, capacity]);
    let one = app::storage(&d, "one stale success", &both[..16]);
    let mut e = d.create_command_encoder(&Default::default());
    super::pairs::kernel_with(&d, "prepared_certify", 64, 0)
        .bind(&[
            (0, &transient),
            (1, &indexed),
            (2, &built),
            (3, &checked),
            (4, &options),
            (5, &one),
        ])
        .encode(&mut e, 1);
    let invalid = app::finish(&d, &q, e, &[&one, &transient]);
    assert_eq!(report(&invalid).status, S::Resource);
    let retired = Batch::from_words(invalid[16..].to_vec()).unwrap();
    assert!(
        retired.layout().meshes()[..2]
            .iter()
            .all(|d| d.face_count == 0)
    );
    let smaller = reports[0].faces.min(reports[1].faces);
    assert!(smaller < capacity);
    // Construction was never submitted. An explicit solid request must refuse.
    let mut unsubmitted = d.create_command_encoder(&Default::default());
    let candidate = pair
        .construct(Op::Difference, capacity)
        .unwrap()
        .encode(&mut unsubmitted);
    drop(unsubmitted);
    let mut e = d.create_command_encoder(&Default::default());
    let invalid = candidate
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    let raw = app::finish(&d, &q, e, &[invalid.reports()]);
    assert_eq!(report(&raw).status, S::Resource);
    // Only the second XOR slot fits. Validation must retire both.
    let mut e = d.create_command_encoder(&Default::default());
    let candidate = pair.construct(Op::Xor, smaller).unwrap().encode(&mut e);
    let draw = app::storage(&d, "one-sided indexed", &[[u32::MAX; 2]; 8]);
    mesh_counter(&d)
        .bind(&[(0, candidate.reports()), (1, &draw)])
        .encode(&mut e, 8);
    let checks = candidate.validate(Checks::ALL).unwrap();
    checks.encode(&mut e);
    let readback = app::finish(&d, &q, e, &[candidate.reports(), &draw, checks.reports()]);
    let (pending, display) = readback.split_at(8 * 16);
    assert_eq!(&display[..4], &[0; 4]);
    for row in &display[16..].as_chunks::<26>().0[..2] {
        let check = MeshCheckReport::from_bytes(bytemuck::cast_slice(row)).unwrap();
        assert_eq!(check.unresolved, Checks::ALL);
        assert_eq!(check.issues, MeshCheckReport::UNAVAILABLE);
    }
    assert!(!BooleanReport::mesh_ready(&[
        report(pending),
        report(&pending[16..])
    ]));
    assert_eq!(report(pending).status, S::Capacity);
    assert_eq!(report(&pending[16..]).status, S::Indexed);
    let mut e = d.create_command_encoder(&Default::default());
    let short = candidate
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    solid.surface().encode(&mut e);
    let stale = pair
        .construct(Op::Union, capacity)
        .unwrap()
        .encode(&mut e)
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    let raw = app::finish(
        &d,
        &q,
        e,
        &[
            short.reports(),
            stale.reports(),
            short.batch().mesh(),
            result.batch().mesh(),
            result.positions().values(),
            gpu.mesh(),
            &points,
        ],
    );
    assert_eq!(report(&raw).status, S::Capacity);
    assert_eq!(report(&raw[16..]).status, S::PeerFailed);
    assert_eq!(report(&raw[128..]).status, S::Stale);
    let (rejected, rest) = raw[192..].split_at(short.batch().mesh().size() as usize / 4);
    let rejected = Batch::from_words(rejected.to_vec()).unwrap();
    assert!(
        rejected.layout().meshes()[..2]
            .iter()
            .all(|d| d.face_count == 0 && d.vertex_count == 0)
    );
    let (old, rest) = rest.split_at(mesh.len());
    assert_eq!(old, mesh);
    let (old, rest) = rest.split_at(values.len());
    assert_eq!(old, values);
    let (old, positions) = rest.split_at(source.words().len());
    assert_eq!(old, source.words());
    assert_eq!(positions, bytemuck::cast_slice::<_, u32>(&xyz));
}

#[test]
fn reject_unwritten_and_impossible_results() {
    let valid = [0u32, 1, 1, 2, 1, 3, 16, 12, 8, 0, 12, 12, 1, 1, 1, 1];
    let decode = |w: &[u32]| BooleanReport::from_bytes(bytemuck::cast_slice(w));
    assert_eq!(decode(&valid).unwrap().status, S::Valid);
    for (field, value) in [
        (2, 0),
        (5, 0),
        (6, 11),
        (7, 11),
        (8, 1),
        (10, u32::MAX),
        (12, 9),
        (13, 5),
        (14, 0),
        (15, 2),
    ] {
        let mut w = valid;
        w[field] = value;
        assert!(decode(&w).is_none(), "{w:?}");
    }
    assert!(decode(&[0; 16]).is_none());
    assert!(decode(&valid[..15]).is_none());
}

#[test]
#[ignore = "requires a GPU adapter"]
fn indexing_propagates_a_fan_visit_refusal() {
    let (d, q) = app::device();
    let prior = [0u32, 1, 1, 1, 5, 8, 1, 0, 0, 0, 12, 12, 0, 0, 0, 0];
    let initial = app::storage(&d, "selection", &prior);
    let faces = app::storage(&d, "split faces", &[0u32; 368]);
    let origins = app::storage(&d, "origins", &[0u32]);
    let temp = app::storage(&d, "buckets", &[0u32; 4]);
    let values = app::storage(&d, "positions", &[0u32; 12]);
    let ids = app::storage(&d, "indices", &[0u32; 3]);
    let counts = app::storage(&d, "counts", &[42u32; 2]);
    let output = app::storage(&d, "index report", &[0u32; 16]);
    let mut e = d.create_command_encoder(&Default::default());
    super::pairs::kernel(&d, "prepared_index")
        .bind(&[
            (0, &initial),
            (1, &faces),
            (2, &origins),
            (3, &temp),
            (4, &values),
            (5, &ids),
            (6, &counts),
            (7, &output),
        ])
        .encode(&mut e, 1);
    let raw = app::finish(&d, &q, e, &[&output, &counts]);
    assert_eq!(report(&raw).status, S::WorkLimit);
    assert_eq!(&raw[16..], &[0, 0]);
    // Deliberately inconsistent construction key on a synthetic face.
    let mut w = [0u32; 368];
    w[8] = 1f32.to_bits();
    w[17] = 1f32.to_bits();
    w[193] = 1;
    w[194] = 2;
    w[364] = 3;
    w[365] = 1;
    w[366] = 1;
    q.write_buffer(&faces, 0, bytemuck::cast_slice(&w));
    let selected = [0u32, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1];
    q.write_buffer(&initial, 0, bytemuck::cast_slice(&selected));
    let mut e = d.create_command_encoder(&Default::default());
    super::pairs::kernel(&d, "prepared_index")
        .bind(&[
            (0, &initial),
            (1, &faces),
            (2, &origins),
            (3, &temp),
            (4, &values),
            (5, &ids),
            (6, &counts),
            (7, &output),
        ])
        .encode(&mut e, 1);
    let raw = app::finish(&d, &q, e, &[&output, &counts]);
    assert_eq!(report(&raw).status, S::StitchMismatch);
    assert_eq!(&raw[16..], &[0, 0]);
    let mut two = prior.repeat(2);
    two[16] = 3;
    let prior = app::storage(&d, "two selections", &two);
    let output = app::storage(&d, "two reports", &[0u32; 32]);
    let mut e = d.create_command_encoder(&Default::default());
    super::pairs::kernel(&d, "prepared_index")
        .bind(&[
            (0, &prior),
            (1, &faces),
            (2, &origins),
            (3, &temp),
            (4, &values),
            (5, &ids),
            (6, &counts),
            (7, &output),
        ])
        .encode(&mut e, 2);
    let raw = app::finish(&d, &q, e, &[&output]);
    let fail = report(&raw[16..]);
    assert_eq!(fail.status, S::Resource);
    assert_eq!(fail.job.a, 3);
    assert_eq!(fail.capacity, 1);
}

fn mesh_counter(d: &mopmesh::wgpu::Device) -> app::Kernel {
    let module = d.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("indexed counts"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(
            app::shader_features(
                concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shaders"),
                "workgroup_indexed",
                &[],
            )
            .into(),
        ),
    });
    app::Kernel::new(d, &module, "indexed_counts", None)
}

// Match Fast to a fully verified split with the same diagonals. Check
// both orders, source reuse, invalid jobs, touching shells, cavities and XOR.
#[test]
#[ignore = "strict Metal"]
fn contact_and_quality_controls() {
    use mopmesh::workgroup::gpu::Runtime;
    let (d, q) = app::device();
    let (shapes, jobs) = fixtures();
    let batch = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let xyz = shapes
        .iter()
        .flat_map(|s| s.xyz.iter().copied())
        .collect::<Vec<_>>();
    let points = app::storage(&d, "operands", &xyz);
    let mut requests = jobs
        .iter()
        .map(|&(a, b)| PairJob::new(a, b, 1, 1).words())
        .collect::<Vec<_>>();
    requests.push(PairJob::new(0, 1, 2, 1).words());
    let ids = app::storage(&d, "pairs", &requests);
    let counts = mesh_counter(&d);
    use mopmesh::workgroup::gpu::BooleanTriangulation::{Lexicographic, Ranked};
    // Policy, deferred, diagonal order, Fast, matched full verifier.
    let cases = [
        (SplitPolicy::Compact, false, Lexicographic, false, None),
        (SplitPolicy::Wide, false, Lexicographic, false, None),
        (SplitPolicy::Adaptive, false, Lexicographic, false, None),
        (SplitPolicy::Compact, true, Lexicographic, false, Some(0)),
        (SplitPolicy::Wide, true, Lexicographic, false, Some(1)),
        (SplitPolicy::Compact, true, Lexicographic, true, Some(0)),
        (SplitPolicy::Wide, true, Lexicographic, true, Some(1)),
        (SplitPolicy::Compact, true, Ranked, false, None),
        (SplitPolicy::Wide, true, Ranked, false, None),
        (SplitPolicy::Compact, true, Ranked, true, Some(7)),
        (SplitPolicy::Wide, true, Ranked, true, Some(8)),
    ];
    let mut controls: Vec<Vec<u32>> = Vec::new();
    // Caller assumptions must force full self-contact checks in the
    // reuse verifier. Compare both policies with the ordinary verifier.
    for (index, rt) in [
        Runtime::new(&d),
        Runtime::with_contact_reuse(&d),
        Runtime::with_contact_reuse(&d),
    ]
    .into_iter()
    .enumerate()
    {
        let gpu = rt.upload(&batch).unwrap();
        let positions = gpu.positions(&points).unwrap();
        let geometry = gpu
            .prepare_geometry(&positions, Preparation::new(32))
            .unwrap();
        let mut e = d.create_command_encoder(&Default::default());
        positions.mark_written(&mut e);
        geometry.encode_capture(&mut e);
        let checked = (index != 2).then(|| geometry.validate_solid().unwrap());
        if let Some(pass) = &checked {
            pass.encode_validation(&mut e);
        }
        let cuts = checked
            .as_deref()
            .unwrap_or(&geometry)
            .intersections(&ids, requests.len() as u32, 400)
            .unwrap();
        cuts.encode(&mut e);
        q.submit([e.finish()]);
        for (case, (policy, late, triangulation, fast, reference)) in cases.into_iter().enumerate()
        {
            let split = if fast || triangulation == Ranked {
                cuts.corefine_with_options(
                    48,
                    mopmesh::workgroup::gpu::BooleanOptions {
                        effort: if fast { 0. } else { 0.5 },
                        triangulation,
                        layout: Some(policy.layout()),
                        ..Default::default()
                    },
                )
            } else if late {
                cuts.corefine_for_selection(48, policy.layout())
            } else {
                cuts.corefine_with_policy(48, policy)
            }
            .unwrap();
            let pair = split.classify().unwrap();
            let mut e = d.create_command_encoder(&Default::default());
            split.encode(&mut e);
            pair.encode(&mut e);
            let mut compare = app::finish(&d, &q, e, &[split.reports(), pair.reports()]);
            if case == 0 && index == 0 {
                use mopmesh::workgroup::gpu::{BooleanCleanup, BooleanOptions};
                let split = cuts
                    .corefine_with_options(
                        48,
                        BooleanOptions {
                            tolerance: 0.05,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let pair = split.classify().unwrap();
                let mut e = d.create_command_encoder(&Default::default());
                split.encode(&mut e);
                pair.encode(&mut e);
                let limit = |short_edge| BooleanCleanup {
                    short_edge,
                    ..Default::default()
                };
                assert!(
                    pair.construct_with_cleanup(Op::Difference, 192, limit(0.06), None)
                        .is_err()
                );
                let automatic = pair.construct(Op::Difference, 192).unwrap().encode(&mut e);
                let smaller = pair
                    .construct_with_cleanup(Op::Difference, 192, limit(0.01), None)
                    .unwrap()
                    .encode(&mut e);
                let explicit = smaller
                    .prepare_geometry()
                    .unwrap()
                    .validate_solid()
                    .unwrap()
                    .encode(&mut e);
                assert_eq!(pair.policy().tolerance, 0.05);
                assert_eq!(automatic.policy().cleanup, Some(limit(0.05)));
                assert_eq!(smaller.policy().tolerance, 0.01);
                assert_eq!(smaller.policy(), explicit.policy());
                q.submit([e.finish()]);
            }
            assert_eq!(pair.policy().verify_contacts, !fast);
            assert_eq!(pair.policy().triangulation, triangulation);
            if fast {
                let mut any = false;
                let e = d.create_command_encoder(&Default::default());
                let faces = app::finish(&d, &q, e, &[split.faces()]);
                let stride = policy.layout().face_bytes() as usize / 4;
                for (i, words) in compare[..requests.len() * 16]
                    .as_chunks_mut::<16>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    if words[4] == 9 {
                        let r = mopmesh::workgroup::RefinementReport::from_bytes_with_layout(
                            bytemuck::cast_slice(words),
                            policy.layout(),
                        )
                        .unwrap();
                        assert_eq!(r.status, mopmesh::workgroup::RefinementStatus::Linked);
                        let start = r.base as usize * stride;
                        let len = r.faces.iter().sum::<u32>() as usize * stride;
                        let incident = directed_pairs(&faces[start..][..len], policy.layout());
                        let scan = controls[reference.unwrap()][16 * i + 14];
                        assert!(incident <= scan);
                        assert_eq!(r.checks, incident);
                        // Compare every other field against full verification.
                        words[4] = 8;
                        words[14] = scan;
                        any = true;
                    }
                }
                assert!(any);
            }
            for op in [Op::Difference, Op::Xor, Op::Union] {
                let mut e = d.create_command_encoder(&Default::default());
                let p = pair.construct(op, 192).unwrap().encode(&mut e);
                let rows = p.reports().clone();
                let out = p
                    .prepare_geometry()
                    .unwrap()
                    .validate_solid()
                    .unwrap()
                    .encode(&mut e);
                let n = op.slots() as usize;
                let slots = requests.len() * n;
                let draw = app::storage(&d, "counts", &vec![[u32::MAX; 2]; slots]);
                counts
                    .bind(&[(0, &rows), (1, &draw)])
                    .encode(&mut e, slots as u32);
                let all = app::finish(&d, &q, e, &[&rows, out.reports(), &draw]);
                let (raw, display) = all.split_at(32 * slots);
                let statuses = raw
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(|row| {
                        BooleanReport::from_bytes_with_layout(
                            bytemuck::cast_slice(row),
                            policy.layout(),
                        )
                        .unwrap()
                    })
                    .collect::<Vec<_>>();
                let (indexed, checked) = statuses.split_at(n * requests.len());
                for (slot, row) in indexed.iter().enumerate() {
                    let job = slot / n * n;
                    let ready = BooleanReport::mesh_ready(&indexed[job..job + n]);
                    assert_eq!(
                        &display[2 * slot..][..2],
                        &[ready as u32, if ready { 3 * row.faces } else { 0 }]
                    );
                }
                assert!(!BooleanReport::mesh_ready(&indexed[n * jobs.len()..]));
                assert!(
                    checked[n * jobs.len()..]
                        .iter()
                        .all(|x| x.status != S::Valid && x.epoch == 0)
                );
                assert!(checked.iter().any(|x| x.status == S::Valid));
                compare.extend_from_slice(raw);
            }
            if index == 0 {
                if let Some(full) = reference {
                    assert_eq!(compare, controls[full]);
                } else if triangulation == Ranked {
                    // New diagonals change the number of overlapping boxes
                    // checked for contacts and the triangles a ray visits.
                    // Match every other report field across orders as well.
                    let mut ordered = controls[usize::from(policy == SplitPolicy::Wide)].clone();
                    assert_ne!(compare, ordered, "the fixtures should exercise both orders");
                    for i in 0..requests.len() {
                        let split = 16 * i;
                        let pair = 16 * (requests.len() + i);
                        if compare[pair + 4] == 1
                            && compare[pair + 8] > compare[pair + 6] + compare[pair + 7]
                        {
                            ordered[split + 14] = compare[split + 14];
                            ordered[pair + 12] = compare[pair + 12];
                        }
                    }
                    assert_eq!(compare, ordered);
                }
                controls.push(compare);
            } else {
                assert_eq!(compare, controls[case]);
            }
        }
    }
}

// A tiny box straddles the interior of a single face on the larger
// cube. The skinny fan outside its square footprint belongs only to
// the large outputs. Neither small half needs a low-quality triangle.
#[test]
#[ignore = "strict Metal, no external fixtures"]
fn discard_only_unselected_slivers() {
    use mopmesh::workgroup::{RefinementFault, RefinementReport, RefinementStatus, SplitLayout};
    let lab = super::trials::Lab::new();
    let h = 1. / 4096.;
    let a = Shape::default().block([8.; 3], [16.; 3], false);
    let b = Shape::default().block(
        [16. - h, 10. - h, 13. - h],
        [16. + h, 10. + h, 13. + h],
        false,
    );
    let src = lab.operands(&[a, b], &[(0, 1)], 144);
    let jobs = app::storage(&lab.d, "sliver", &PairJob::new(0, 1, 1, 1).words());
    let cut = src.solid.intersections(&jobs, 1, 144).unwrap();
    let strict = cut.corefine(24).unwrap();
    let late = cut
        .corefine_for_selection(24, SplitLayout::Compact)
        .unwrap();
    let pair = late.classify().unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    src.positions.mark_written(&mut e);
    src.solid.encode_capture(&mut e);
    src.solid.encode_validation(&mut e);
    cut.encode(&mut e);
    strict.encode(&mut e);
    late.encode(&mut e);
    pair.encode(&mut e);
    let split = app::finish(&lab.d, &lab.q, e, &[strict.reports(), late.reports()]);
    let diagnostics = |r: &[u32]| RefinementReport::from_bytes(bytemuck::cast_slice(r)).unwrap();
    let before = diagnostics(&split[..16]);
    let after = diagnostics(&split[16..]);
    assert_eq!(
        before.failure.map(|x| x.1),
        Some(RefinementFault::Precision),
        "{before:?}"
    );
    assert_eq!(after.status, RefinementStatus::Verified, "{after:?}");
    for op in [
        Op::Intersection,
        Op::ReverseDifference,
        Op::Union,
        Op::Difference,
    ] {
        let mut e = lab.d.create_command_encoder(&Default::default());
        let indexed = pair.construct(op, 96).unwrap().encode(&mut e);
        let pending = indexed.reports().clone();
        let checks = indexed.validate(Checks::ALL).unwrap();
        checks.encode(&mut e);
        let out = indexed
            .prepare_geometry()
            .unwrap()
            .validate_solid()
            .unwrap()
            .encode(&mut e);
        let rows = app::finish(
            &lab.d,
            &lab.q,
            e,
            &[
                &pending,
                out.reports(),
                checks.reports(),
                out.positions().values(),
                out.triangles(),
            ],
        );
        let p = report(&rows);
        let r = report(&rows[16..]);
        assert!(BooleanReport::mesh_ready(&[p]), "{p:?}");
        let check = MeshCheckReport::from_bytes(bytemuck::cast_slice(&rows[32..58])).unwrap();
        assert_eq!(
            check.result(Checks::MANIFOLD | Checks::CLOSED | Checks::SELF_INTERSECTION),
            CheckResult::Passed,
            "{check:?}"
        );
        assert_eq!(
            check.result(Checks::QUALITY),
            if matches!(op, Op::Intersection | Op::ReverseDifference) {
                CheckResult::Passed
            } else {
                CheckResult::Failed
            },
            "{check:?}"
        );
        let (xyz, tri) = rows[58..].split_at(12 * 96);
        let shape = Shape {
            xyz: xyz.as_chunks::<4>().0[..p.vertices as usize]
                .iter()
                .map(|v| v.map(f32::from_bits))
                .collect(),
            faces: tri.as_chunks::<3>().0[..p.faces as usize].to_vec(),
        };
        super::sat::check(&shape);
        if matches!(op, Op::Intersection | Op::ReverseDifference) {
            assert_eq!(r.status, S::Valid, "{r:?}");
            assert_eq!(super::trials::volume(&shape), 4. * f64::from(h).powi(3));
        } else {
            assert_eq!((r.status, r.solid, r.epoch), (S::Resource, 4, 0), "{r:?}");
        }
    }
}

#[test]
#[ignore = "strict Metal, reuse an encoded pair across submissions after dropping its plans"]
fn encode_pair_matches_explicit_passes() {
    use mopmesh::workgroup::SplitLayout;
    use mopmesh::workgroup::gpu::{BooleanOptions, BooleanTriangulation as Order, PreparedPair};
    let (d, q) = app::device();
    let shapes = [
        Shape::default().block([8.; 3], [10.; 3], false),
        Shape::default().block([8.3125, 8.8125, 9.3125], [11.25, 11.625, 10.875], false),
    ];
    let source = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let gpu = source.upload(&d).unwrap();
    let xyz = shapes
        .iter()
        .flat_map(|s| s.xyz.iter().copied())
        .collect::<Vec<_>>();
    let points = app::storage(&d, "positions", &xyz);
    let positions = gpu.positions(&points).unwrap();
    let geometry = gpu
        .prepare_geometry(&positions, Preparation::new(32))
        .unwrap();
    let checked = geometry.validate_solid().unwrap();
    let mut e = d.create_command_encoder(&Default::default());
    positions.mark_written(&mut e);
    geometry.encode_capture(&mut e);
    checked.encode_validation(&mut e);
    q.submit([e.finish()]);
    let jobs = app::storage(
        &d,
        "two live jobs and an expired one",
        &[
            PairJob::new(0, 1, 1, 1).words(),
            PairJob::new(1, 0, 1, 1).words(),
            PairJob::new(0, 1, 2, 1).words(),
        ],
    );
    for (src, options) in [
        (&*checked, BooleanOptions::default()),
        (&*checked, BooleanOptions::fast()),
        (
            &geometry,
            BooleanOptions {
                effort: 0.,
                layout: Some(SplitLayout::Wide),
                triangulation: Order::Lexicographic,
                ..Default::default()
            },
        ),
    ] {
        let prepare = |shortcut: bool| {
            let mut e = d.create_command_encoder(&Default::default());
            let cuts = src.intersections(&jobs, 3, 256).unwrap();
            let pair = if shortcut {
                // A setup error must leave the same encoder usable.
                let bad = BooleanOptions {
                    effort: f32::NAN,
                    ..options
                };
                assert!(
                    src.intersections(&jobs, 3, 256)
                        .unwrap()
                        .encode_pair(&mut e, 24, bad)
                        .is_err()
                );
                assert!(
                    src.intersections(&jobs, 3, 256)
                        .unwrap()
                        .encode_pair(&mut e, u32::MAX, options)
                        .is_err()
                );
                cuts.encode_pair(&mut e, 24, options).unwrap()
            } else {
                let split = cuts.corefine_with_options(24, options).unwrap();
                let pair = split.classify().unwrap();
                cuts.encode(&mut e);
                split.encode(&mut e);
                pair.encode(&mut e);
                pair
            };
            assert_eq!(pair.policy(), options.policy().unwrap());
            let reports = app::finish(&d, &q, e, &[pair.reports()]);
            (pair, reports)
        };
        let (original, expected) = prepare(false);
        let (prepared, actual) = prepare(true);
        assert_eq!(actual, expected);
        assert_eq!(prepared.policy(), original.policy());
        for op in [
            Op::Difference,
            Op::ReverseDifference,
            Op::Intersection,
            Op::Union,
            Op::Xor,
        ] {
            let select = |pair: &PreparedPair, single: bool| {
                let mut e = d.create_command_encoder(&Default::default());
                let result = if single {
                    let one = src
                        .intersections(&jobs, 3, 256)
                        .unwrap()
                        .encode_one(&mut e, 24, options, op, 96)
                        .unwrap();
                    // The default WebGPU binding limit selects staged execution.
                    assert!(!one.is_single_dispatch());
                    assert_eq!(one.faces().size(), pair.faces().size());
                    one.into_mesh()
                } else {
                    pair.construct(op, 96).unwrap().encode(&mut e)
                };
                let data = app::finish(
                    &d,
                    &q,
                    e,
                    &[
                        result.reports(),
                        result.positions(),
                        result.triangles(),
                        result.origins(),
                    ],
                );
                let n = 3 * op.slots() as usize;
                let (reports, data) = data.split_at(n * 16);
                let (pos, data) = data.split_at(n * 96 * 12);
                let (tri, origins) = data.split_at(n * 96 * 3);
                let mut live = reports.to_vec();
                for (i, r) in reports.as_chunks::<16>().0.iter().enumerate() {
                    let row = BooleanReport::from_bytes_with_layout(
                        bytemuck::cast_slice(r),
                        pair.layout(),
                    )
                    .unwrap();
                    if i < 2 * op.slots() as usize {
                        assert_eq!(row.status, S::Indexed);
                    } else {
                        assert_ne!(row.status, S::Indexed);
                        assert_eq!((row.vertices, row.faces), (0, 0));
                    }
                    live.extend_from_slice(&pos[i * 96 * 12..][..row.vertices as usize * 4]);
                    live.extend_from_slice(&tri[i * 96 * 3..][..row.faces as usize * 3]);
                    live.extend_from_slice(&origins[i * 96..][..row.faces as usize]);
                }
                live
            };
            let expected = select(&original, false);
            assert_eq!(select(&prepared, false), expected);
            assert_eq!(select(&prepared, true), expected);
        }
    }
}
