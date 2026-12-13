//! Compare every post-filter candidate in encounter order. A checksum
//! cannot distinguish all omissions, duplicate visits or witness changes.
use super::super::super::{Traversal, verifier_shader};
use super::{
    Case, LANES, Lab, R, RefinementReport, Replay, Runtime, Shape, WorkgroupConfig, app, capture,
    device, rounds, wgpu,
};
use mopmesh::workgroup::RefinementFault;

fn read(lab: &Lab, buffer: &wgpu::Buffer) -> Vec<u32> {
    let e = lab.d.create_command_encoder(&Default::default());
    app::finish(&lab.d, &lab.q, e, &[buffer])
}

fn candidates(rows: &[u32], count: u32) -> Vec<Vec<[u32; 2]>> {
    let mut boxes = Vec::new();
    for (i, row) in rows
        .as_chunks::<368>()
        .0
        .iter()
        .take(count as usize)
        .enumerate()
    {
        for k in 0..row[365] as usize {
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            let mut keys = [[0; 2]; 3];
            for (key, &p) in keys.iter_mut().zip(&row[192 + 4 * k..][..3]) {
                *key = [row[p as usize * 8 + 3], row[p as usize * 8 + 7]];
                for axis in 0..3 {
                    let x = f32::from_bits(row[p as usize * 8 + axis]);
                    lo[axis] = lo[axis].min(x);
                    hi[axis] = hi[axis].max(x);
                }
            }
            keys.sort_unstable();
            boxes.push((((i << 6) | k) as u32, lo, hi, keys));
        }
    }
    let mut lanes = vec![Vec::new(); LANES];
    for (ordinal, &(a, x, y, ak)) in boxes.iter().enumerate() {
        for &(b, u, v, bk) in &boxes {
            if a != b && (0..3).all(|j| x[j] <= v[j] && u[j] <= y[j]) {
                // Coincident twins finish during link construction.
                lanes[ordinal % LANES].push([a, b | (u32::from(ak != bk) << 31)]);
            }
        }
    }
    lanes
}

struct Schedule {
    kernel: app::Kernel,
    path: Traversal,
    once: bool,
    limit: u32,
}

fn compile(d: &wgpu::Device, path: Traversal, once: bool, limit: u32) -> Schedule {
    let code = verifier_shader(path, once, true);
    let indexed = path != Traversal::Scan;
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("candidate audit"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let options = [("1008", f64::from(limit))];
    let kernel = app::Kernel::specialized(
        d,
        &module,
        "prepared_verify",
        Some(WorkgroupConfig::linear(256).with_scratch_words(256)),
        if indexed { &options } else { &[] },
    );
    Schedule {
        kernel,
        path,
        once,
        limit,
    }
}

fn schedules(d: &wgpu::Device) -> [Schedule; 5] {
    use Traversal::*;
    [
        (Scan, false),
        (Tree, false),
        (Scan, true),
        (Tree, true),
        (Adaptive, true),
    ]
    .map(|(path, once)| compile(d, path, once, 262144))
}

struct Audit {
    report: RefinementReport,
    radius: f32,
    steps: u32,
    trace: Vec<[u32; 2]>,
    links: Vec<u32>,
}

fn run(lab: &Lab, mode: &Schedule, data: &Replay, rows: &[u32]) -> Audit {
    run_with_limit(lab, mode, data, rows, 1024)
}

fn run_with_limit(
    lab: &Lab,
    mode: &Schedule,
    data: &Replay,
    rows: &[u32],
    per_lane: usize,
) -> Audit {
    run_bound(
        lab,
        mode,
        data,
        rows,
        per_lane,
        data.solid.surface().nodes(),
    )
}

fn run_bound(
    lab: &Lab,
    mode: &Schedule,
    data: &Replay,
    rows: &[u32],
    per_lane: usize,
    nodes: &wgpu::Buffer,
) -> Audit {
    let indexed = mode.path != Traversal::Scan;
    let d = &lab.d;
    let s = data.solid.surface();
    let rows = app::storage(d, "detached split", rows);
    let scratch = app::storage(d, "private links", &vec![0u32; data.links.len()]);
    let report = app::storage(d, "report", &[0u32; 16]);
    // Two header rows then one column per lane. Overflow fails closed.
    let n = LANES * (per_lane + 2);
    let trace = app::storage(d, "candidate stream", &vec![[0u32; 2]; n]);
    let mut bindings = vec![
        (0, s.descriptors()),
        (1, &data.prior),
        (2, &rows),
        (3, &scratch),
    ];
    if indexed {
        bindings.extend([(4, nodes), (5, s.triangles()), (6, &report)]);
    } else {
        bindings.push((4, &report));
    }
    let mut e = d.create_command_encoder(&Default::default());
    bindings.push((7, &trace));
    mode.kernel.bind(&bindings).encode(&mut e, 1);
    let raw = app::finish(d, &lab.q, e, &[&report, &trace, &scratch]);
    let report = RefinementReport::from_bytes(bytemuck::cast_slice(&raw[..16])).unwrap();
    let (trace, links) = raw[16..].split_at(2 * n);
    let trace = trace.as_chunks::<2>().0.to_vec();
    let mut radius = 0.;
    let mut steps = 0;
    if indexed {
        radius = f32::from_bits(trace[LANES][0]);
        for &[bits, visits] in &trace[LANES..2 * LANES] {
            assert_eq!(bits, radius.to_bits());
            steps += visits;
        }
    }
    Audit {
        report,
        radius,
        steps,
        trace,
        links: links.to_vec(),
    }
}

fn check(lab: &Lab, modes: &[Schedule], data: &Replay, name: &str) {
    let rows = read(lab, data.split.faces());
    let expected = candidates(&rows, data.report.faces.iter().sum());
    for mode in modes {
        let audit = run(lab, mode, data, &rows);
        assert_eq!(audit.report, data.report);
        assert!(audit.links == data.links, "link mismatch on {name}");
        let n = data.report.faces.iter().sum::<u32>();
        let by_scan = mode.path == Traversal::Adaptive
            && (n < 1024
                || data.report.pieces.iter().sum::<u32>() > 2 * n
                || matches!(name, "tile4_3" | "shuffled"));
        let uses_tree = mode.path != Traversal::Scan && !by_scan;
        if mode.path == Traversal::Adaptive {
            match name {
                "Pocket" | "MixedLoop" | "tile8_11" => assert!(audit.steps > 0),
                "ManyBores" | "bore64_32" | "Padded" | "tile4_1" => assert_eq!(audit.steps, 0),
                _ => {}
            }
            if name == "tile8_11" {
                // Too few nodes for either tree. The same kernel must
                // now run the scan, retaining the identical link table.
                let missing = app::storage(&lab.d, "short index", &[0u32; 16]);
                let fallback = run_bound(lab, mode, data, &rows, 1024, &missing);
                assert_eq!(fallback.steps, 0);
                assert_eq!(fallback.report, audit.report);
                assert!(fallback.links == audit.links);
                assert!(fallback.trace[2 * LANES..] == audit.trace[2 * LANES..]);
            }
        }
        assert_eq!(audit.steps > 0, uses_tree && mode.limit != 0);
        if by_scan {
            assert_eq!(audit.radius.to_bits(), u32::MAX);
        } else {
            assert!(audit.radius.is_finite());
            assert_eq!(audit.radius > 0., uses_tree && name == "MixedLoop");
        }
        let mut calls = 0;
        for (lane, pairs) in expected.iter().enumerate() {
            let [n, c] = audit.trace[lane];
            calls += c;
            assert_eq!(n as usize, pairs.len(), "{name} lane {lane}");
            let mut expected_calls = 0;
            for (k, mut pair) in pairs.iter().copied().enumerate() {
                if mode.once && pair[0] > (pair[1] & 0x7fff_ffff) {
                    pair[1] &= 0x7fff_ffff;
                }
                expected_calls += pair[1] >> 31;
                assert_eq!(
                    audit.trace[(2 + k) * LANES + lane],
                    pair,
                    "{name} lane {lane} #{k}"
                );
            }
            assert_eq!(c, expected_calls);
        }
        eprintln!(
            "STREAM,{name},{:?},{},{},{calls},{},{}",
            mode.path, mode.once, data.report.checks, audit.steps, audit.radius
        );
    }
}

#[test]
#[ignore = "strict Metal"]
fn index_binding_uses_both_capacity_bounds() {
    let (d, q) = device();
    let lab = Lab {
        runtime: Runtime::with_adaptive_verification(&d),
        d,
        q,
    };
    for (case, capacity, expected) in [
        (Case::Blocks(1), 2048, false),
        (Case::Padded, 1023, false),
        (Case::Padded, 1024, true),
        (Case::Tiled(4, 1), 1024, false),
        (Case::Tiled(4, 3), 1024, true),
    ] {
        let f = case.fixture();
        let src = lab.operands(&f.shapes, &f.jobs, f.candidates);
        let jobs = app::storage(
            &lab.d,
            "jobs",
            &mopmesh::workgroup::PairJob::new(0, 1, 1, 1).words(),
        );
        let cut = src.solid.intersections(&jobs, 1, f.candidates).unwrap();
        let plan = cut.corefine(capacity).unwrap();
        assert_eq!(
            plan.benchmark_index_bound(),
            expected,
            "{case:?} {capacity}"
        );
    }
}

#[test]
#[ignore = "strict Metal"]
fn indexed_verification_rejects_recapture() {
    let (d, q) = device();
    let lab = Lab {
        runtime: Runtime::with_adaptive_verification(&d),
        d,
        q,
    };
    let f = Case::Tiled(8, 11).fixture();
    let data = capture(&lab, &f.shapes, f.candidates, false);
    assert!(data.split.benchmark_index_bound());
    let mut e = lab.d.create_command_encoder(&Default::default());
    data.solid.surface().encode(&mut e);
    data.split.benchmark_verify(&mut e);
    let words = app::finish(&lab.d, &lab.q, e, &[data.split.reports()]);
    let stale = RefinementReport::from_bytes(bytemuck::cast_slice(&words)).unwrap();
    assert_eq!(stale.status, R::Stale);
    assert_eq!(stale.pieces, [0; 2]);
}

#[test]
#[ignore = "strict Metal"]
fn ordered_candidates() {
    let (d, q) = device();
    let modes = schedules(&d);
    let guarded = Lab {
        runtime: Runtime::with_adaptive_verification(&d),
        d: d.clone(),
        q: q.clone(),
    };
    let compare_shipped = |shapes: &[Shape], candidates, scan: &Replay| {
        let actual = capture(&guarded, shapes, candidates, false);
        assert_eq!(actual.report, scan.report);
        assert_eq!(actual.links, scan.links);
    };
    let mut lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    for case in [
        Case::Blocks(1),
        Case::Bore(8, false),
        Case::Bore(64, false),
        Case::Local,
        Case::Padded,
        Case::Tiled(4, 1),
        Case::Tiled(4, 3),
        Case::Tiled(8, 11),
        Case::ManyBores,
        Case::Disjoint,
        Case::Pocket,
    ] {
        let f = case.fixture();
        let data = capture(&lab, &f.shapes, f.candidates, false);
        check(&lab, &modes, &data, &case.name());
        if matches!(case, Case::Tiled(8, 11) | Case::Padded) {
            compare_shipped(&f.shapes, f.candidates, &data);
        }
        if matches!(case, Case::Tiled(8, 11)) {
            // Same geometry and fragment counts, different BVH locality.
            let mut shuffled = f.shapes;
            for shape in &mut shuffled {
                let n = shape.faces.len();
                let faces = shape.faces.clone();
                assert_ne!(n % 101, 0); // prime stride makes a permutation
                for (i, face) in shape.faces.iter_mut().enumerate() {
                    *face = faces[i * 101 % n];
                }
            }
            let reordered = capture(&lab, &shuffled, f.candidates, false);
            assert_eq!(reordered.report.pieces, data.report.pieces);
            check(&lab, &modes, &reordered, "shuffled");
            compare_shipped(&shuffled, f.candidates, &reordered);
        }
    }
    let block = Shape::default().block([8.; 3], [10.; 3], false);
    let twins = capture(&lab, &[block.clone(), block], 144, false);
    check(&lab, &modes, &twins, "coincident");
    // Interrupt traversal partway through an operand and resume scanning.
    for limit in [9, 0] {
        let interrupted = [false, true].map(|once| compile(&lab.d, Traversal::Tree, once, limit));
        check(&lab, &interrupted, &twins, "resume");
    }
    lab.runtime = rounds::runtime(&lab.d, None);
    let data = capture(&lab, &rounds::two_loops(16), 4096, true);
    check(&lab, &modes, &data, "MixedLoop");
}

#[test]
#[ignore = "strict Metal"]
fn moved_outside_original_leaf() {
    let (d, q) = device();
    let modes = schedules(&d);
    let lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    let shapes = [
        Shape::default().block([8.; 3], [10.; 3], false),
        Shape::default().block([11., 8., 8.], [13., 10., 10.], false),
    ];
    let data = capture(&lab, &shapes, 144, false);
    let original = read(&lab, data.split.faces());
    // The shared ID map needs three distinct keys per fragment.
    let mut bad = original.clone();
    bad[11] = bad[3];
    bad[15] = bad[7];
    for mode in modes.iter().filter(|m| m.once) {
        assert_eq!(run(&lab, mode, &data, &bad).report.status, R::Resource);
    }
    // Stretch A without changing its incidence. The tiny positive x
    // and 10 need a common grid wider than the signed predicate allows.
    let mut wide = original.clone();
    for row in &mut wide.as_chunks_mut::<368>().0[..12] {
        for k in 0..3 {
            if row[8 * k] == 8f32.to_bits() {
                row[8 * k] = 2f32.powi(-29).to_bits();
            }
        }
    }
    let expected = run(&lab, &modes[0], &data, &wide).report;
    assert_eq!(expected.failure.unwrap().1, RefinementFault::Unresolved);
    for mode in &modes[1..] {
        let report = run(&lab, mode, &data, &wide).report;
        assert_eq!(report.status, R::Failed);
        assert_eq!(
            (report.failure, report.second),
            (expected.failure, expected.second)
        );
    }
    for (operand, sign) in [(0usize, 1f32), (1, -1.)] {
        for x in [10f32.next_up(), 10., 10f32.next_down()] {
            // Move A right or B left across the original one-unit gap.
            let mut rows = original.clone();
            let delta = sign * (11. - x);
            for row in rows
                .as_chunks_mut::<368>()
                .0
                .iter_mut()
                .skip(operand * 12)
                .take(12)
            {
                for k in 0..3 {
                    let at = 8 * k;
                    row[at] = (f32::from_bits(row[at]) + delta).to_bits();
                }
            }
            let expected = run(&lab, &modes[0], &data, &rows);
            if x == 10. {
                // Force the same TOO_MUCH path as a lane running out of
                // checks. A hits its own neighbors before B. B can see
                // the collision early, but does not own it in once mode.
                for mode in &modes {
                    let limited = run_with_limit(&lab, mode, &data, &rows, 8);
                    assert_eq!(
                        limited.report.status,
                        if mode.once { R::WorkLimit } else { R::Failed }
                    );
                    assert_eq!(limited.report.pieces, [0, 0]);
                }
            }
            for mode in &modes[1..] {
                let actual = run(&lab, mode, &data, &rows);
                if mode.path == Traversal::Tree {
                    assert!(actual.radius >= 11. - x && actual.steps > 0);
                }
                let mut report = actual.report;
                if mode.once && report.status == R::Failed {
                    // A non-owner may walk farther before the group rejects.
                    report.checks = expected.report.checks;
                }
                assert_eq!(report, expected.report);
                if x > 10. {
                    assert_eq!(actual.report.status, R::Verified);
                    assert!(actual.links == expected.links);
                } else {
                    assert_eq!(actual.report.status, R::Failed);
                    assert_eq!(
                        actual.report.failure.unwrap().1,
                        RefinementFault::Intersection
                    );
                }
            }
        }
    }
}
