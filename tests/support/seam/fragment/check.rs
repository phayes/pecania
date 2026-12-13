//! Compare every post-filter candidate in encounter order. A checksum
//! cannot distinguish all omissions, duplicate visits or witness changes.
use super::super::super::variants;
use super::{
    Case, LANES, Lab, R, ROOT, RefinementReport, Replay, Runtime, Shape, WorkgroupConfig, app,
    capture, device, rounds, wgpu,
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
            for &p in &row[192 + 4 * k..][..3] {
                for axis in 0..3 {
                    let x = f32::from_bits(row[p as usize * 8 + axis]);
                    lo[axis] = lo[axis].min(x);
                    hi[axis] = hi[axis].max(x);
                }
            }
            boxes.push((((i << 6) | k) as u32, lo, hi));
        }
    }
    let mut lanes = vec![Vec::new(); LANES];
    for (ordinal, &(a, x, y)) in boxes.iter().enumerate() {
        for &(b, u, v) in &boxes {
            if a != b && (0..3).all(|j| x[j] <= v[j] && u[j] <= y[j]) {
                lanes[ordinal % LANES].push([a, b]);
            }
        }
    }
    lanes
}

fn compile(d: &wgpu::Device, indexed: bool, limit: u32) -> app::Kernel {
    let code = if indexed {
        variants(
            ROOT,
            "seam_verify",
            &["bench_indexed_verify", "bench_fragment_trace"],
        )
    } else {
        app::shader_from(
            concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
            "kernels::prepared_verify",
        )
    };
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("candidate audit"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let options = [("1008", f64::from(limit))];
    app::Kernel::specialized(
        d,
        &module,
        "prepared_verify",
        Some(WorkgroupConfig::linear(256).with_scratch_words(256)),
        if indexed { &options } else { &[] },
    )
}

struct Audit {
    report: RefinementReport,
    radius: f32,
    steps: u32,
    trace: Vec<[u32; 2]>,
    links: Vec<u32>,
}

fn run(lab: &Lab, kernel: &app::Kernel, data: &Replay, rows: &[u32], indexed: bool) -> Audit {
    let d = &lab.d;
    let s = data.solid.surface();
    let rows = app::storage(d, "detached split", rows);
    let scratch = app::storage(d, "private links", &vec![0u32; data.links.len()]);
    let report = app::storage(d, "report", &[0u32; 16]);
    // Two header rows then one column per lane. Overflow fails closed.
    let n = if indexed { LANES * (1024 + 2) } else { 1 };
    let trace = app::storage(d, "candidate stream", &vec![[0u32; 2]; n]);
    let mut bindings = vec![
        (0, s.descriptors()),
        (1, &data.prior),
        (2, &rows),
        (3, &scratch),
    ];
    if indexed {
        bindings.extend([
            (4, s.nodes()),
            (5, s.triangles()),
            (6, &report),
            (7, &trace),
        ]);
    } else {
        bindings.push((4, &report));
    }
    let mut e = d.create_command_encoder(&Default::default());
    kernel.bind(&bindings).encode(&mut e, 1);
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

fn check(lab: &Lab, kernel: &app::Kernel, data: &Replay, name: &str) {
    let rows = read(lab, data.split.faces());
    let expected = candidates(&rows, data.report.faces.iter().sum());
    let audit = run(lab, kernel, data, &rows, true);
    assert_eq!(audit.report, data.report);
    assert!(audit.links == data.links, "link mismatch on {name}");
    assert!(audit.radius.is_finite());
    assert_eq!(audit.steps == 0, name == "scan");
    assert_eq!(audit.radius > 0., name == "MixedLoop");
    let mut calls = 0;
    for (lane, pairs) in expected.iter().enumerate() {
        let [n, c] = audit.trace[lane];
        calls += c;
        assert_eq!(n as usize, pairs.len(), "{name} lane {lane}");
        for (k, &pair) in pairs.iter().enumerate() {
            assert_eq!(
                audit.trace[(2 + k) * LANES + lane],
                pair,
                "{name} lane {lane} #{k}"
            );
        }
    }
    eprintln!(
        "STREAM,{name},{},{calls},{},{}",
        data.report.checks, audit.steps, audit.radius
    );
}

#[test]
#[ignore = "strict Metal"]
fn ordered_candidates() {
    let (d, q) = device();
    let indexed = compile(&d, true, 262144);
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
        Case::Disjoint,
        Case::Pocket,
    ] {
        let f = case.fixture();
        let data = capture(&lab, &f.shapes, f.candidates, false);
        check(&lab, &indexed, &data, &case.name());
    }
    let block = Shape::default().block([8.; 3], [10.; 3], false);
    let twins = capture(&lab, &[block.clone(), block], 144, false);
    check(&lab, &indexed, &twins, "coincident");
    // Interrupt traversal partway through an operand and resume scanning.
    check(&lab, &compile(&lab.d, true, 9), &twins, "resume");
    check(&lab, &compile(&lab.d, true, 0), &twins, "scan");
    lab.runtime = rounds::runtime(&lab.d, None);
    let data = capture(&lab, &rounds::two_loops(16), 4096, true);
    check(&lab, &indexed, &data, "MixedLoop");
}

#[test]
#[ignore = "strict Metal"]
fn moved_outside_original_leaf() {
    let (d, q) = device();
    let indexed = compile(&d, true, 262144);
    let scan = compile(&d, false, 0);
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
            let expected = run(&lab, &scan, &data, &rows, false);
            let actual = run(&lab, &indexed, &data, &rows, true);
            assert!(actual.radius >= 11. - x && actual.steps > 0);
            assert_eq!(actual.report, expected.report);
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
