//! Cartesian reference for the BVH candidate lists and exact pair records.
use super::{
    app, decode_point,
    oracle::{Tri, reference},
};
use mopmesh::workgroup::{
    Batch, MeshInput, PairJob, PairReport, PairStatus as S, PreparedReport,
    gpu::{Intersections, Preparation},
};

#[derive(Clone, Default)]
pub struct Shape {
    pub faces: Vec<[u32; 3]>,
    pub xyz: Vec<[f32; 4]>,
}
impl Shape {
    pub fn block(mut self, lo: [f32; 3], hi: [f32; 3], other_diagonal: bool) -> Self {
        let base = self.xyz.len() as u32;
        for i in 0..8 {
            let [x, y, z] = [0, 1, 2].map(|j| if i & (1 << j) == 0 { lo[j] } else { hi[j] });
            self.xyz.push([x, y, z, 1.]);
        }
        for [x, y, z] in [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [5, 3, 7],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
        ] {
            let f = if other_diagonal {
                [x ^ 1, z ^ 1, y ^ 1]
            } else {
                [x, y, z]
            };
            self.faces.push(f.map(|i| base + i));
        }
        self
    }
    pub fn input(&self) -> MeshInput<'_> {
        MeshInput::new(self.xyz.len() as u32, &self.faces)
    }
    fn triangle(&self, face: usize, units: [u32; 3]) -> Tri {
        self.faces[face].map(|id| {
            std::array::from_fn(|k| {
                let v = self.xyz[id as usize][k] * 2f32.powi(150 - units[k] as i32);
                assert_eq!(v.fract(), 0.);
                v as i128
            })
        })
    }
}

fn overlap(a: Tri, b: Tri) -> bool {
    (0..3).all(|k| {
        let low = |t: Tri| t.map(|p| p[k]).into_iter().min().unwrap();
        let high = |t: Tri| t.map(|p| p[k]).into_iter().max().unwrap();
        low(a) <= high(b) && low(b) <= high(a)
    })
}

pub fn reports(words: &[u32]) -> Vec<PairReport> {
    words
        .as_chunks::<16>()
        .0
        .iter()
        .map(|w| {
            PairReport::from_bytes(bytemuck::cast_slice(w))
                .unwrap_or_else(|| panic!("bad pair {w:?}"))
        })
        .collect()
}

fn key(batch: &Batch, shapes: &[Shape], slot: u32, face: usize, mask: u32) -> u32 {
    let t = shapes[slot as usize].faces[face];
    match mask.count_ones() {
        1 => t[mask.trailing_zeros() as usize],
        2 => {
            let k = (7 ^ mask).trailing_zeros() as usize;
            (1 << 30)
                | batch
                    .mesh(slot as usize)
                    .unwrap()
                    .edge_between(t[(k + 1) % 3], t[(k + 2) % 3])
                    .unwrap()
        }
        3 => (2 << 30) | face as u32,
        _ => panic!("invalid feature"),
    }
}

fn verify(batch: &Batch, r: PairReport, shapes: &[Shape], faces: &[u32], cuts: &[u32]) {
    let a = &shapes[r.job.a as usize];
    let b = &shapes[r.job.b as usize];
    let mut rows = std::collections::BTreeMap::new();
    for k in r.base..r.base + r.count {
        let m = k as usize;
        assert!(
            rows.insert((faces[2 * m] as usize, faces[2 * m + 1] as usize), m)
                .is_none()
        );
    }
    let mut counts = [0; 4];
    for i in 0..a.faces.len() {
        let u = a.triangle(i, r.units);
        for j in 0..b.faces.len() {
            let v = b.triangle(j, r.units);
            let entry = rows.remove(&(i, j));
            assert_eq!(entry.is_some(), overlap(u, v), "{i} {j} {r:?}");
            let (flat, hits) = reference(u, v);
            let Some(k) = entry else {
                assert!(hits.is_empty());
                continue;
            };
            let cut = &cuts[k * 124..][..124];
            let kind = hits.len().min(3);
            counts[kind] += 1;
            assert_eq!(
                cut[120..123],
                [hits.len() as u32, 1 + kind as u32, u32::from(flat)],
                "{i} {j} {r:?}"
            );
            for (row, (point, masks)) in cut[..120].as_chunks::<20>().0.iter().zip(hits) {
                assert_eq!(decode_point(row).reduced(), point);
                assert_eq!(row[16..18], masks);
                assert_eq!(
                    row[18..20],
                    [
                        key(batch, shapes, r.job.a, i, masks[0]),
                        key(batch, shapes, r.job.b, j, masks[1])
                    ]
                );
            }
        }
    }
    assert!(rows.is_empty());
    assert_eq!(counts[1..], [r.points, r.segments, r.areas]);
}

#[test]
fn reject_partial_reports() {
    let mut row = [1, 2, 1, 1, 2, 3, 0, 4, 150, 150, 150, 9, 1, 1, 1, u32::MAX];
    let read = |w: &[u32; 16]| PairReport::from_bytes(bytemuck::cast_slice(w));
    assert_eq!(read(&row).unwrap().status, S::Intersections);
    for (i, v) in [
        (2, 0),
        (5, 5),
        (6, u32::MAX),
        (8, 181),
        (11, 2),
        (12, 2),
        (13, u32::MAX),
        (15, 0),
    ] {
        let mut bad = row;
        bad[i] = v;
        assert!(read(&bad).is_none());
    }
    row[4] = 6;
    assert!(read(&row).is_none());
    row[4] = 7;
    row[12..15].fill(0);
    row[15] = 2;
    assert_eq!(read(&row).unwrap().first_unresolved, Some(2));
}

#[test]
#[ignore = "requires a GPU adapter"]
fn collect_all_overlaps_and_retry_short_pairs() {
    let (d, q) = app::device();
    let block = |a, b| Shape::default().block([a; 3], [b; 3], false);
    let mut many = Shape::default();
    for i in 0..6 {
        let x = 10. * i as f32;
        many = many.block([x, 0., 0.], [x + 3., 3., 3.], i % 2 == 0);
    }
    let mut open = block(0., 1.);
    open.faces.pop();
    let shapes = [
        block(-3., 3.),
        block(0., 6.),
        Shape::default().block([-3.; 3], [3.; 3], true),
        block(6., 10.),
        block(-1., 1.),
        open,
        Shape::default(),
        many,
        block(0., 1. / 1024.),
        block(0., 33554432.),
        Shape::default().block([3., -3., -3.], [6., 3., 3.], true),
        Shape::default().block([-1., 1., -1.], [16., 2., 5.], false),
    ];
    let batch = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let gpu = batch.upload(&d).unwrap();
    let xyz = app::storage(
        &d,
        "boxes",
        &shapes
            .iter()
            .flat_map(|s| &s.xyz)
            .copied()
            .collect::<Vec<_>>(),
    );
    let p = gpu.positions(&xyz).unwrap();
    let solid = gpu
        .prepare_geometry(&p, Preparation::new(100))
        .unwrap()
        .validate_solid()
        .unwrap();
    let good = [
        (0, 1),
        (1, 0),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 0),
        (1, 3),
        (7, 1),
        (6, 1),
        (1, 6),
        (0, 10),
        (7, 11),
    ];
    let mut jobs = good.map(|(a, b)| PairJob::new(a, b, 1, 1)).to_vec();
    jobs.extend([
        PairJob::new(0, 5, 1, 1),
        PairJob::new(1, 0, 2, 1),
        PairJob::new(1, 99, 1, 1),
        PairJob::new(8, 9, 1, 1),
    ]);
    let buf = app::storage(
        &d,
        "jobs",
        &jobs.iter().copied().map(PairJob::words).collect::<Vec<_>>(),
    );
    let n = jobs.len() as u32;
    assert!(solid.intersections(&buf, n, u32::MAX).is_err());
    assert!(solid.intersections(&buf, n + 1, 16).is_err());
    let count = solid.intersections(&buf, n, 0).unwrap();
    let short = solid.intersections(&buf, n, 1).unwrap();
    let limited = solid.intersections_with_budget(&buf, n, 8, 0).unwrap();
    let mut e = d.create_command_encoder(&Default::default());
    p.mark_written(&mut e);
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    count.encode(&mut e);
    short.encode(&mut e);
    limited.encode(&mut e);
    let raw = app::finish(
        &d,
        &q,
        e,
        &[count.reports(), short.reports(), limited.reports()],
    );
    let size = 16 * jobs.len();
    let initial = reports(&raw[..size]);
    let few = reports(&raw[size..2 * size]);
    let zero = reports(&raw[2 * size..]);
    assert_eq!(zero[0].status, S::VisitLimit);
    assert_eq!(zero[8].status, S::Intersections);
    assert_eq!(initial[0].status, S::Capacity);
    assert_eq!(few[0].status, S::Capacity);
    assert_eq!(few[3].status, S::Intersections);
    assert_eq!(initial[3].status, S::Intersections);
    assert_eq!(initial[4].status, S::Intersections);
    assert_eq!(
        initial[good.len()..]
            .iter()
            .map(|r| r.status)
            .collect::<Vec<_>>(),
        [S::NotSolid, S::Stale, S::Resource, S::Range]
    );
    let mid = solid.intersections_with_budget(&buf, n, 0, 3).unwrap();
    let tight = solid.intersections(&buf, n, initial[0].count).unwrap();
    let mut e = d.create_command_encoder(&Default::default());
    mid.encode(&mut e);
    tight.encode(&mut e);
    let more = app::finish(
        &d,
        &q,
        e,
        &[
            mid.reports(),
            tight.reports(),
            solid.surface().descriptors(),
        ],
    );
    assert_eq!(reports(&more[..size])[0].status, S::VisitLimit);
    let exact_size = reports(&more[size..2 * size]);
    assert_eq!(exact_size[0].status, S::Intersections);
    assert_eq!(exact_size[0].count, exact_size[0].capacity);
    assert_eq!(exact_size[1].status, S::Intersections);
    let current = more[2 * size..]
        .as_chunks::<16>()
        .0
        .iter()
        .map(|v| PreparedReport::from_bytes(bytemuck::cast_slice(v)).unwrap())
        .collect::<Vec<_>>();
    assert!(exact_size[0].matches(&current));
    assert!(!exact_size[0].matches(&current[..1]));
    let cap = initial.iter().map(|r| r.count).max().unwrap();
    let retry = solid.intersections(&buf, n, cap).unwrap();
    let mut e = d.create_command_encoder(&Default::default());
    let curves = app::storage(
        &d,
        "shared links",
        &vec![[0u32; 24]; jobs.len() * cap as usize],
    );
    let module = d.create_shader_module(mopmesh::wgpu::ShaderModuleDescriptor {
        label: Some("shared links"),
        source: mopmesh::wgpu::ShaderSource::Wgsl(app::shader("workgroup_curves").into()),
    });
    let consumer = app::Kernel::new(&d, &module, "curves", None).bind(&[
        (0, solid.surface().descriptors()),
        (1, retry.reports()),
        (2, retry.cuts()),
        (3, &curves),
    ]);
    retry.encode(&mut e);
    consumer.encode(&mut e, n);
    let raw = app::finish(
        &d,
        &q,
        e,
        &[retry.reports(), retry.faces(), retry.cuts(), &curves],
    );
    let (rows, storage) = raw.split_at(size);
    let ready = reports(rows);
    let (faces, storage) = storage.split_at(2 * jobs.len() * cap as usize);
    let (cuts, links) = storage.split_at(124 * jobs.len() * cap as usize);
    assert_eq!(
        cuts.len() as u64,
        n as u64 * cap as u64 * Intersections::CUT_BYTES / 4
    );
    for (i, &r) in ready[..good.len()].iter().enumerate() {
        assert_eq!(r.job, jobs[i]);
        assert_eq!(r.status, S::Intersections, "{i} {r:?}");
        assert_eq!(r.count, initial[i].count);
        assert_eq!(r.count, few[i].count);
        assert_eq!(r.base, i as u32 * cap);
        verify(&batch, r, &shapes, faces, cuts);
    }
    assert_eq!(loops(ready[0], links), 1);
    assert_eq!(loops(ready[1], links), 1);
    assert_eq!(loops(ready[11], links), 4);
    for r in &ready[..good.len()] {
        for k in r.base..r.base + r.count {
            let row = &cuts[124 * k as usize..];
            let arcs = &links[24 * k as usize..][..24];
            if row[121] == 4 {
                let one = PairReport {
                    base: k,
                    count: 1,
                    areas: 0,
                    ..*r
                };
                assert_eq!(loops(one, links), 1);
            }
            let count = arcs
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|e| e[0] != u32::MAX)
                .count();
            assert_eq!(
                count,
                match row[121] {
                    1 | 2 => 0,
                    3 => 1,
                    4 => row[120] as usize,
                    _ => unreachable!(),
                }
            );
        }
    }
    check_bindings(&d, &q, &solid, &buf, &retry, cap);
    assert_eq!(ready[5].areas, 12);
    assert!(ready[2].areas > 12);
    assert_eq!(ready[3].count, 0);
    assert!(ready[6].points > 0);
    assert!(ready[10].areas > 0);
    let mut e = d.create_command_encoder(&Default::default());
    solid.surface().encode(&mut e);
    consumer.encode(&mut e, n);
    let stale = app::finish(&d, &q, e, &[&curves]);
    assert!(stale.iter().all(|&x| x == u32::MAX));
    let mut e = d.create_command_encoder(&Default::default());
    retry.encode(&mut e);
    let raw = app::finish(&d, &q, e, &[retry.reports(), solid.surface().descriptors()]);
    assert_eq!(reports(&raw[..size])[0].status, S::Stale);
    let current = PreparedReport::from_bytes(bytemuck::cast_slice(&raw[size..size + 16])).unwrap();
    assert!(!ready[5].matches(&[current]));
}

fn loops(r: PairReport, links: &[u32]) -> u32 {
    use std::collections::{BTreeMap, BTreeSet};
    assert_eq!(r.areas, 0);
    let mut graph = BTreeMap::<[u32; 2], BTreeSet<[u32; 2]>>::new();
    for i in r.base..r.base + r.count {
        for &[a, b, c, d] in links[i as usize * 24..][..24].as_chunks::<4>().0 {
            if a == u32::MAX {
                continue;
            }
            assert_ne!([a, b], [c, d]);
            graph.entry([a, b]).or_default().insert([c, d]);
            graph.entry([c, d]).or_default().insert([a, b]);
        }
    }
    assert!(graph.values().all(|g| g.len() == 2));
    let mut count = 0;
    while let Some((&key, _)) = graph.first_key_value() {
        count += 1;
        let mut stack = vec![key];
        while let Some(p) = stack.pop() {
            if let Some(adj) = graph.remove(&p) {
                stack.extend(adj);
            }
        }
    }
    count
}

// Invoke the public kernels outside the Rust wrapper so incorrect
// stage wiring and short resources are actually exercised.
pub fn kernel(d: &mopmesh::wgpu::Device, name: &str) -> app::Kernel {
    kernel_with(d, name, 64, 64)
}
pub fn kernel_with(d: &mopmesh::wgpu::Device, name: &str, lanes: u32, words: u32) -> app::Kernel {
    use mopmesh::wgpu;
    use workgroup::config::WorkgroupConfig;
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/shaders"
    ));
    for p in mopmesh::shader_packages() {
        resolver.add_package(p);
    }
    let code = wesl::Compiler::default()
        .with_resolver(resolver)
        .compile_module(&format!("mopmesh::kernels::{name}").parse().unwrap())
        .unwrap()
        .to_string();
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    app::Kernel::new(
        d,
        &module,
        name,
        Some(if words == 0 {
            WorkgroupConfig::linear(lanes)
        } else {
            WorkgroupConfig::linear(lanes).with_scratch_words(words)
        }),
    )
}

fn check_bindings(
    d: &mopmesh::wgpu::Device,
    q: &mopmesh::wgpu::Queue,
    solid: &mopmesh::workgroup::gpu::PreparedSolid,
    jobs: &mopmesh::wgpu::Buffer,
    finished: &Intersections,
    cap: u32,
) {
    let broad = kernel(d, "prepared_candidates");
    let exact = kernel(d, "prepared_cuts");
    let s = solid.surface();
    let params = app::storage(d, "limits", &[cap, 262144]);
    let tiny = app::storage(d, "only one row", &[0u32; 16]);
    let pairs = app::storage(d, "new pairs", &vec![[0u32; 2]; cap as usize]);
    let cuts = app::storage(d, "new cuts", &vec![0xdeadbeefu32; 124 * cap as usize]);
    let output = app::storage(d, "guard report", &[0u32; 16]);
    for (vertices, nodes) in [(&tiny, s.nodes()), (s.triangles(), &tiny)] {
        let mut e = d.create_command_encoder(&Default::default());
        broad
            .bind(&[
                (0, s.descriptors()),
                (1, vertices),
                (2, nodes),
                (3, solid.reports()),
                (4, jobs),
                (5, &params),
                (6, &pairs),
                (7, &output),
            ])
            .encode(&mut e, 1);
        let w = app::finish(d, q, e, &[&output]);
        assert_eq!(reports(&w)[0].status, S::Resource);
    }
    let bogus = app::storage(d, "unknown report", &[0u32; 16]);
    for prior in [finished.reports(), &bogus] {
        let mut e = d.create_command_encoder(&Default::default());
        exact
            .bind(&[
                (0, s.descriptors()),
                (1, s.triangles()),
                (2, prior),
                (3, finished.faces()),
                (4, &params),
                (5, s.features().unwrap()),
                (6, &cuts),
                (7, &output),
            ])
            .encode(&mut e, 1);
        let w = app::finish(d, q, e, &[&output, &cuts]);
        assert_eq!(reports(&w[..16])[0].status, S::Resource);
        assert!(w[16..].iter().all(|&v| v == 0xdeadbeef));
    }
}
