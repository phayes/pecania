use super::{app, pairs::Shape};
use mopmesh::workgroup::{
    Batch, PairJob, RefinementReport, RefinementStatus as S,
    gpu::{Preparation, Refinement},
};
use std::collections::{BTreeMap, BTreeSet};

type Key = [u32; 2];
type Edge = (Key, Key);
fn ordered(a: Key, b: Key) -> Edge {
    (a.min(b), a.max(b))
}

#[derive(Default)]
struct Stats {
    vertices: BTreeMap<Key, [f32; 3]>,
    edges: BTreeMap<Edge, u32>,
    triangles: BTreeSet<[Key; 3]>,
    barriers: BTreeSet<Edge>,
}
fn f3(row: &[u32]) -> [f32; 3] {
    std::array::from_fn(|i| f32::from_bits(row[i]))
}

fn stats(shape: &Shape, rows: &[u32], pieces: u32) -> Stats {
    let mut s = Stats::default();
    for (face, t) in shape.faces.iter().enumerate() {
        let split = &rows[368 * face..][..368];
        let n = split[364] as usize;
        let count = split[365] as usize;
        assert_eq!(split[366], 1);
        assert!((3..=24).contains(&n));
        assert!((1..=43).contains(&count));
        let mut keys = Vec::new();
        let mut weights = Vec::new();
        for (j, c) in split[..8 * n].as_chunks::<8>().0.iter().enumerate() {
            let key = [c[3], c[7]];
            let pos = f3(c);
            let w = f3(&c[4..]);
            assert!(w.iter().all(|&v| (0.0..=1.0).contains(&v)));
            assert!((w.iter().sum::<f32>() - 1.).abs() < 1e-5);
            for (k, &value) in pos.iter().enumerate() {
                let computed = (0..3)
                    .map(|i| shape.xyz[t[i] as usize][k] * w[i])
                    .sum::<f32>();
                assert!(
                    (computed - value).abs() < 0.00002,
                    "{computed} {value} {w:?}"
                );
            }
            if j < 3 {
                assert_eq!(w[j], 1.);
                assert_eq!(pos, shape.xyz[t[j] as usize][..3]);
            }
            if let Some(prev) = s.vertices.insert(key, pos) {
                assert_eq!(prev, pos);
            }
            keys.push(key);
            weights.push(w);
        }
        let mut sum = 0.;
        for row in split[192..192 + 4 * count].as_chunks::<4>().0 {
            let ids = [row[0] as usize, row[1] as usize, row[2] as usize];
            let [a, b, c] = ids.map(|i| weights[i]);
            let turn = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]);
            assert!(turn > 0.);
            sum += turn;
            let mut tri = ids.map(|i| keys[i]);
            for k in 0..3 {
                let (x, y) = (tri[k], tri[(k + 1) % 3]);
                assert_ne!(x, y);
                *s.edges.entry((x, y)).or_default() += 1;
                if row[3] & (1 << k) != 0 {
                    s.barriers.insert(ordered(x, y));
                }
            }
            tri.sort_unstable();
            assert!(s.triangles.insert(tri));
        }
        assert!((sum - 1.).abs() < 0.0001, "coverage of {face} {sum}");
    }
    for (&(a, b), &n) in &s.edges {
        assert_eq!(n, 1);
        assert_eq!(s.edges.get(&(b, a)), Some(&1), "unpaired {a:?} {b:?}");
    }
    assert_eq!(s.triangles.len(), pieces as usize);
    s
}

fn decode(w: &[u32]) -> RefinementReport {
    RefinementReport::from_bytes(bytemuck::cast_slice(&w[..16]))
        .unwrap_or_else(|| panic!("{:?}", &w[..16]))
}

#[test]
#[ignore = "requires a GPU adapter"]
fn split_triangles_cover_their_source_and_share_cut_links() {
    let (d, q) = app::device();
    let a = Shape::default().block([-3.; 3], [3.; 3], false);
    let b = Shape::default().block([0.; 3], [6.; 3], false);
    let c = Shape::default().block([-3.; 3], [3.; 3], true);
    let cutter = Shape::default().block([-1., -1., -5.], [1., 1., 5.], false);
    let small = Shape::default().block([5.; 3], [7.; 3], false);
    let adjacent = Shape::default().block([3., -2., -2.], [5., 2., 2.], false);
    let d1 = Shape::default()
        .block([0., 0., 0.], [3., 3., 3.], false)
        .block([10., 0., 0.], [13., 3., 3.], true);
    let d2 = Shape::default().block([-1., 1., -1.], [16., 2., 5.], false);
    let shapes = [a, b, c, cutter, small, adjacent, d1, d2, Shape::default()];
    let batch = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let gpu = batch.upload(&d).unwrap();
    let source = app::storage(
        &d,
        "positions",
        &shapes
            .iter()
            .flat_map(|s| s.xyz.iter().copied())
            .collect::<Vec<_>>(),
    );
    let positions = gpu.positions(&source).unwrap();
    let solid = gpu
        .prepare_geometry(&positions, Preparation::new(32))
        .unwrap()
        .validate_solid()
        .unwrap();
    let jobs = [
        (0, 1),
        (1, 0),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (0, 0),
        (6, 7),
        (8, 1),
    ];
    let n = jobs.len() as u32;
    let data = app::storage(
        &d,
        "jobs",
        &jobs.map(|(a, b)| PairJob::new(a, b, 1, 1).words()),
    );
    let intersections = solid.intersections(&data, n, 256).unwrap();
    let short = intersections.corefine(12).unwrap();
    let ready = intersections.corefine(36).unwrap();
    assert!(intersections.corefine(u32::MAX).is_err());
    let mut e = d.create_command_encoder(&Default::default());
    positions.mark_written(&mut e);
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    intersections.encode(&mut e);
    short.encode(&mut e);
    ready.encode(&mut e);
    let buffer = app::finish(
        &d,
        &q,
        e,
        &[
            short.reports(),
            ready.reports(),
            ready.faces(),
            ready.links(),
            solid.surface().descriptors(),
        ],
    );
    let (small, tail) = buffer.split_at(jobs.len() * 16);
    let (results, rest) = tail.split_at(jobs.len() * 16);
    let (splits, rest) = rest.split_at(36 * jobs.len() * 368);
    let (links, desc) = rest.split_at(36 * jobs.len() * 172);
    let live = desc
        .as_chunks::<16>()
        .0
        .iter()
        .map(|row| {
            mopmesh::workgroup::PreparedReport::from_bytes(bytemuck::cast_slice(row)).unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(decode(small).status, S::Capacity);
    assert_eq!(decode(&small[8 * 16..]).status, S::Verified);
    assert_eq!(
        splits.len() * 4,
        36 * jobs.len() * Refinement::FACE_BYTES as usize
    );
    let mut previous = None;
    for (i, (a, b)) in jobs.into_iter().enumerate() {
        let r = decode(&results[16 * i..]);
        assert!(r.matches(&live), "job {i} {r:?}");
        assert!(!r.matches(&[]));
        let m = r.base as usize * 368;
        let paired = check_links(r, &splits[m..], &links[172 * r.base as usize..]);
        let left = stats(&shapes[a as usize], &splits[m..], r.pieces[0]);
        let right = stats(
            &shapes[b as usize],
            &splits[m + 368 * r.faces[0] as usize..],
            r.pieces[1],
        );
        assert_eq!(left.barriers, right.barriers, "job {i}");
        for (key, pos) in &left.vertices {
            if !key.contains(&u32::MAX) {
                assert_eq!(right.vertices.get(key), Some(pos));
            }
        }
        let shared = left.triangles.intersection(&right.triangles).count();
        assert_eq!(paired, 2 * shared);
        assert_eq!(left.barriers.len(), [6, 6, 30, 16, 0, 5, 18, 36, 0][i]);
        match i {
            0 => previous = Some(left.triangles),
            1 => {
                let swapped = right
                    .triangles
                    .iter()
                    .map(|t| {
                        let mut x = t.map(|[a, b]| [b, a]);
                        x.sort_unstable();
                        x
                    })
                    .collect::<BTreeSet<_>>();
                assert_eq!(previous.take(), Some(swapped));
            }
            2 | 6 => assert_eq!(left.triangles, right.triangles),
            3 | 7 => assert!(!left.barriers.is_empty()),
            4 => assert_eq!(r.pieces, [12, 12]),
            5 => assert!(shared >= 2),
            _ => {}
        }
    }
    // Exercise the second pass in isolation on copies of the disjoint and crossing pairs.
    let verify = super::pairs::kernel(&d, "prepared_verify");
    let output = app::storage(&d, "verification report", &[0u32; 16]);
    let scratch = app::storage(&d, "links", &vec![0u32; 36 * 172]);
    for case in 0..7 {
        let pair = if case == 6 { 0 } else { 4 };
        let mut report = results[pair * 16..][..16].to_vec();
        report[4] = 1;
        report[5] = 0;
        report[14] = 0;
        let mut faces = splits[pair * 36 * 368..][..36 * 368].to_vec();
        match case {
            0 => (),
            1 => faces.swap(192, 193),         // inverted triangle
            2 => faces[0] = (-2f32).to_bits(), // crack
            3 => faces[195] = 1,               // one-sided constraint
            4 => report[9] += 1,               // wrong piece total
            6 => {
                // erase the whole cut loop on both operands
                for row in faces.as_chunks_mut::<368>().0 {
                    for t in row[192..364].as_chunks_mut::<4>().0 {
                        t[3] = 0;
                    }
                }
            }
            _ => {
                report[7] = 0;
                report[9] = 0;
            } // missing operand
        }
        let prior = app::storage(&d, "split", &report);
        let copy = app::storage(&d, "modified subdivision", &faces);
        let mut e = d.create_command_encoder(&Default::default());
        verify
            .bind(&[
                (0, solid.surface().descriptors()),
                (1, &prior),
                (2, &copy),
                (3, &scratch),
                (4, &output),
            ])
            .encode(&mut e, 1);
        let r = decode(&app::finish(&d, &q, e, &[&output]));
        assert_eq!(
            r.status,
            match case {
                0 => S::Verified,
                1..=3 | 6 => S::Failed,
                _ => S::Resource,
            },
            "case {case} {r:?}"
        );
        if case != 0 {
            assert_eq!(r.pieces, [0; 2]);
        }
    }
    let mut e = d.create_command_encoder(&Default::default());
    solid.surface().encode(&mut e);
    ready.encode(&mut e);
    assert_eq!(
        decode(&app::finish(&d, &q, e, &[ready.reports()])).status,
        S::Stale
    );
}

fn check_links(r: RefinementReport, faces: &[u32], links: &[u32]) -> usize {
    let mut shared = 0;
    let a = r.faces[0] as usize;
    let n = a + r.faces[1] as usize;
    for i in 0..n {
        for j in 0..faces[368 * i + 365] as usize {
            let id = ((i << 6) | j) as u32;
            let neighbors = &links[172 * i + 4 * j..][..4];
            for (k, &v) in neighbors.iter().enumerate() {
                if k == 3 && v == u32::MAX {
                    continue;
                }
                let slot = ((v & 0x7fffffff) >> 6) as usize;
                let local = (v & 63) as usize;
                assert!(slot < n && local < faces[368 * slot + 365] as usize);
                let reverse = &links[172 * slot + 4 * local..][..4];
                if k < 3 {
                    assert_eq!(i < a, slot < a);
                    assert!(reverse[..3].contains(&id));
                } else {
                    assert_ne!(i < a, slot < a);
                    assert_eq!(reverse[3], id | (v & 0x80000000));
                    shared += 1;
                }
            }
        }
    }
    shared
}

#[test]
#[ignore = "requires a GPU adapter"]
fn reject_overcrowded_and_thin_cuts_without_affecting_neighbors() {
    use mopmesh::workgroup::RefinementFault as F;
    let (d, q) = app::device();
    let slab = Shape::default().block([0., 0., 0.], [64., 64., 1.], false);
    let mut stack = Shape::default();
    for i in 0..4 {
        let x = 2. + 5. * i as f32;
        stack = stack.block([x, 1., -2.], [x + 2., 3., 3.], false);
    }
    let a = Shape::default().block([-1.; 3], [1.; 3], false);
    let b = Shape::default().block(
        [f32::from_bits(1f32.to_bits() - 1), -0.5, -0.5],
        [2., 0.5, 0.5],
        false,
    );
    // Near x=0, the tilted side cuts the lower face at x=1/33.
    // Its rounded coordinate and its neighbors need too many grid bits.
    let mut tilted = Shape::default().block([-8., 4., -1.], [0., 8., 32.], false);
    for point in &mut tilted.xyz {
        if point[2] > 0. {
            point[0] += 1.;
        }
    }
    let mut translated = tilted.clone();
    for point in &mut translated.xyz {
        point[0] += 16.;
    }
    let h = 8_388_640.;
    let shapes = [
        slab,
        stack,
        a,
        b,
        rings(h, true),
        rings(h, false),
        rings(0., true),
        rings(0., false),
        Shape::default().block([-32., -32., 0.], [32., 32., 16.], false),
        tilted,
        translated,
    ];
    let batch = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
    let gpu = batch.upload(&d).unwrap();
    let source = app::storage(
        &d,
        "positions",
        &shapes
            .iter()
            .flat_map(|s| s.xyz.iter().copied())
            .collect::<Vec<_>>(),
    );
    let positions = gpu.positions(&source).unwrap();
    let solid = gpu
        .prepare_geometry(&positions, Preparation::new(50))
        .unwrap()
        .validate_solid()
        .unwrap();
    let jobs = [(0, 1), (2, 3), (2, 2), (4, 5), (6, 7), (8, 9), (8, 10)];
    let data = app::storage(
        &d,
        "jobs",
        &jobs.map(|(a, b)| PairJob::new(a, b, 1, 1).words()),
    );
    let cuts = solid.intersections(&data, jobs.len() as u32, 576).unwrap();
    let check = cuts.corefine(60).unwrap();
    let mut e = d.create_command_encoder(&Default::default());
    positions.mark_written(&mut e);
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    cuts.encode(&mut e);
    check.encode(&mut e);
    let raw = app::finish(&d, &q, e, &[check.reports(), gpu.mesh(), &source]);
    let rows = [0, 16, 32, 48, 64, 80, 96].map(|i| decode(&raw[i..]));
    for (r, f) in rows.iter().zip([F::TooManyVertices, F::Precision]) {
        assert_eq!(r.status, S::Failed, "{r:?}");
        assert_eq!(r.failure.unwrap().1, f, "{r:?}");
        assert_eq!(r.pieces, [0, 0]);
    }
    assert_eq!(rows[2].status, S::Verified);
    assert_eq!(rows[3].failure.unwrap().1, F::CrossingOrder);
    assert_eq!(rows[4].status, S::Verified);
    assert_eq!(rows[3].status, S::Failed);
    assert_eq!(rows[5].failure.map(|v| v.1), Some(F::Precision), "{rows:?}");
    assert_eq!(rows[6].status, S::Verified, "{:?}", rows[6]);
    assert_eq!(&raw[112..112 + batch.words().len()], batch.words());
    assert_eq!(
        &raw[112 + batch.words().len()..],
        bytemuck::cast_slice::<_, u32>(
            &shapes
                .iter()
                .flat_map(|s| s.xyz.iter().copied())
                .collect::<Vec<_>>()
        )
    );
}

// A and B enclose a thin annulus between the transverse loops at
// radius 60 and 64. At H, rounding lowers the second loop from 0.4
// to 0.0 and changes crossing order despite agreement at every seam.
pub(super) fn rings(h: f32, above: bool) -> Shape {
    let mut s = Shape::default();
    let levels: &[(f32, f32)] = if above {
        &[(63., 0.), (68., 2.), (68., 30.)]
    } else {
        &[(80., 6.), (80., -50.)]
    };
    s.xyz.push([0., 0., h - if above { 21. } else { 22. }, 1.]);
    for &(r, z) in levels {
        for [x, y] in [[-r, -r], [r, -r], [r, r], [-r, r]] {
            s.xyz.push([x, y, h + z, 1.]);
        }
    }
    for i in 0..4 {
        let a = 1 + i;
        let b = 1 + (i + 1) % 4;
        s.faces.push([0, b, a]);
        for j in 0..levels.len() as u32 - 1 {
            let (x, y) = (a + 4 * j, b + 4 * j);
            s.faces.extend([[x, y, y + 4], [x, y + 4, x + 4]]);
        }
    }
    let last = s.xyz.len() as u32 - 4;
    s.faces
        .extend([[last, last + 1, last + 2], [last, last + 2, last + 3]]);
    if !above {
        for f in &mut s.faces {
            f.swap(1, 2);
        }
    }
    s
}

// Replay the verifier on a detached copy of a split. A control with no
// edits must pass before we can interpret failures of the perturbed input.
fn replay(
    shapes: &[Shape],
    lanes: u32,
    check: impl FnOnce(&[u32], &dyn Fn(&[u32]) -> RefinementReport),
) {
    use mopmesh::wgpu;
    use workgroup::config::WorkgroupConfig;
    let lab = super::trials::Lab::new();
    let src = lab.operands(shapes, &[(0, 1)], 256);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let set = lab.classify(&src, true, &mut e);
    let raw = app::finish(&lab.d, &lab.q, e, &[set.split.reports(), set.split.faces()]);
    let (prior, faces) = raw.split_at(16);
    assert_eq!(
        RefinementReport::from_bytes(bytemuck::cast_slice(prior))
            .unwrap()
            .status,
        S::Verified
    );
    let mut prior = prior.to_vec();
    prior[4] = 1; // SPLIT, just before verification
    prior[14] = 0;
    let input = app::storage(&lab.d, "unverified", &prior);
    let code = app::shader_from(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
        "kernels::prepared_verify",
    );
    let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("standalone verifier"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let verify = app::Kernel::new(
        &lab.d,
        &module,
        "prepared_verify",
        Some(WorkgroupConfig::linear(lanes).with_scratch_words(lanes)),
    );
    let verify_rows = |modified: &[u32]| {
        let rows = app::storage(&lab.d, "verification input", modified);
        let pass = verify.bind(&[
            (0, src.solid.surface().descriptors()),
            (1, &input),
            (2, &rows),
            (3, set.split.links()),
            (4, set.split.reports()),
        ]);
        let mut e = lab.d.create_command_encoder(&Default::default());
        pass.encode(&mut e, 1u32);
        let words = app::finish(&lab.d, &lab.q, e, &[set.split.reports()]);
        RefinementReport::from_bytes(bytemuck::cast_slice(&words)).unwrap()
    };
    check(faces, &verify_rows);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn reject_a_rounded_corner_outside_its_parent_before_culling() {
    use mopmesh::workgroup::RefinementFault;
    let slab = Shape::default().block([8.; 3], [24.; 3], false);
    let cutter = Shape::default().block([12., 12., 4.], [16., 16., 28.], false);
    let shapes = [slab, cutter];
    for lanes in [7, 256] {
        replay(&shapes, lanes, |faces, run| {
            assert_eq!(run(faces).status, S::Verified);
            let row = faces
                .as_chunks::<368>()
                .0
                .iter()
                .position(|r| r[364] > 3)
                .unwrap();
            for value in [48.0f32, f32::NAN] {
                let mut modified = faces.to_vec();
                modified[368 * row + 3 * 8] = value.to_bits();
                let r = run(&modified);
                assert_eq!(r.failure, Some((row as u32, RefinementFault::Crack)));
                assert_eq!((r.status, r.pieces, r.checks), (S::Failed, [0, 0], 0));
            }
        });
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn refuse_duplicate_construction_keys_before_sharing_contact() {
    let shapes = [
        Shape::default().block([8.; 3], [10.; 3], false),
        Shape::default().block([11., 8., 8.], [13., 10., 10.], false),
    ];
    for width in [7, 64, 128, 256] {
        replay(&shapes, width, |faces, run| {
            assert_eq!(run(faces).status, S::Verified);
            for [a, b] in [[0, 1], [0, 2], [1, 2]] {
                let mut changed = faces.to_vec();
                for field in [3, 7] {
                    changed[8 * b + field] = faces[8 * a + field];
                }
                let r = run(&changed);
                assert_eq!((r.status, r.pieces, r.checks), (S::Resource, [0, 0], 0));
                assert!(r.failure.is_none() && r.second.is_none());
            }
        });
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn fault_takes_precedence_over_exhausted_comparison_lane() {
    // Faces alternate between the poles of a bipyramid. All 192
    // triangles at a pole have overlapping boxes. With two lanes this
    // exceeds the post-box cap but fits the visit budget.
    let mut s = Shape::default();
    s.xyz.extend([[8., 8., 12., 1.], [8., 8., 4., 1.]]);
    for i in 0..192 {
        let a = std::f64::consts::TAU * i as f64 / 192.;
        let coord = |x: f64| 8. + (x * 4096.).round() as f32 / 1024.;
        s.xyz.push([coord(a.cos()), coord(a.sin()), 8., 1.]);
        let (u, v) = (2 + i, 2 + (i + 1) % 192);
        s.faces.extend([[0, u, v], [1, v, u]]);
    }
    replay(&[s, Shape::default()], 2, |faces, run| {
        let full = run(faces);
        assert_eq!((full.status, full.checks), (S::WorkLimit, 65536));
        // Only the odd lane sees this inconsistent mark on the
        // shared edge of the first two bottom triangles.
        let mut modified = faces.to_vec();
        modified[368 + 192 + 3] ^= 1;
        let r = run(&modified);
        assert_eq!(r.status, S::Failed);
        assert_eq!(
            r.failure,
            Some((1, mopmesh::workgroup::RefinementFault::Unmatched))
        );
        assert_eq!(r.second, Some(3));
        assert!(r.checks > 32768 && r.checks < 65536);
        assert_eq!(r.pieces, [0, 0]);
    });
}
