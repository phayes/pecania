//! Phase 3.8. Controls are compiled independently of the timed production path.
use super::*;
use mopmesh::workgroup::{
    ClassificationReport, PairReport,
    gpu::{Intersections, Refinement, Runtime, benchmark},
};

pub(super) fn inspect(
    lab: &Lab,
    cuts: &Intersections,
    plan: &Refinement,
    split: &RefinementReport,
    pair: &PreparedPair,
    record: &[u32],
) {
    let layout = pair.layout();
    let p = PairReport::from_bytes(bytemuck::cast_slice(&read(lab, &[cuts.reports()]))).unwrap();
    let prior = read(lab, &[pair.reports()]);
    let c =
        ClassificationReport::from_bytes_with_layout(bytemuck::cast_slice(&prior), layout).unwrap();
    let mut faces = read(lab, &[pair.faces()]);
    let mut links = read(lab, &[pair.links()]);
    let stride = layout.face_bytes() as usize / 4;
    let offset = layout.corners() as usize * 8;
    let mut changed = 0;
    let mut corners = 0;
    let mut max = 0;
    let mut signs = [0; 3];
    let mut work = [0u32; 64];
    let mut pieces = 0;
    // Replay on the same allocation. Poison inactive corners and children
    // plus the entire link, label and side tables, including live entries.
    const POISON: u32 = 0xffff_fffe;
    for (i, row) in faces.chunks_exact_mut(stride).enumerate() {
        let n = row[stride - 4];
        let count = row[stride - 3];
        changed += u32::from(n > 3);
        corners += n;
        if n > 3 {
            signs[0] += n * (n - 1) * (n - 2) / 6;
            signs[1] += row[stride - 1] & 65535;
            signs[2] += row[stride - 1] >> 16;
        }
        max = max.max(n);
        work[i % 64] += count;
        pieces += count;
        row[n as usize * 8..offset].fill(POISON);
        row[offset + count as usize * 4..stride - 4].fill(POISON);
    }
    links.fill(POISON);
    if signs[1] + signs[2] != 0 {
        println!("TURNS,{},{},{}", signs[0], signs[1], signs[2]);
    }
    assert_eq!(pieces, c.pieces);
    let upload =
        |buf: &wgpu::Buffer, data: &[u32]| lab.q.write_buffer(buf, 0, bytemuck::cast_slice(data));
    upload(pair.faces(), &faces);
    upload(pair.links(), &links);
    for b in [pair.labels(), pair.sides()] {
        upload(b, &vec![POISON; b.size() as usize / 4]);
    }
    let mut e = lab.d.create_command_encoder(&Default::default());
    plan.benchmark_verify(&mut e);
    pair.encode(&mut e);
    assert_eq!(app::finish(&lab.d, &lab.q, e, &[pair.reports()]), prior);
    let report = read(lab, &[plan.reports()]);
    assert_eq!(
        RefinementReport::from_bytes_with_layout(bytemuck::cast_slice(&report), layout).as_ref(),
        Some(split)
    );
    assert!(record == evidence(lab, pair), "reuse changed live rows");
    // Payload in face, neighbor, label, temporary and side buffers only.
    let rows = split.faces.iter().sum::<u32>();
    let live = rows * 16 + corners * 32 + pieces * (16 + 16 + 12);
    let reserved = pair.faces().size() + pair.links().size() + 3 * pair.labels().size();
    let tests = if split.status == R::Verified {
        (split.checks - c.coincident) / 2
    } else {
        0
    };
    println!(
        "COUNTS,{layout:?},{:?},{rows},{changed},{max},{pieces},{},{},{},{},{},{tests},{},{},{live},{reserved}",
        split.status,
        work.iter().max().unwrap(),
        p.visits,
        p.count,
        p.segments,
        split.checks,
        c.queries,
        c.tests
    );
}

fn control(device: &wgpu::Device, layout: SplitLayout, mode: Mode, flags: &[&str]) -> Runtime {
    if flags.is_empty() {
        return Runtime::new(device);
    }
    let mut flags = flags.to_vec();
    flags.push("deferred_quality");
    if layout == SplitLayout::Wide {
        flags.push("wide_split");
    }
    if mode == Mode::Fast {
        flags.push("linked_only");
    }
    let sources = ["corefine", "verify", "classify"].map(|stage| {
        app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
            &format!("kernels::prepared_{stage}"),
            &flags,
        )
    });
    benchmark::boolean_experiment(
        device,
        layout,
        mode == Mode::Verified,
        sources.each_ref().map(String::as_str),
    )
    .unwrap()
}

// Keep the same keys but make a high-numbered partner fail its span
// check. A lower-numbered owner may observe this failure first.
fn corrupted_partner(case: &Fixture<'_>) -> RefinementReport {
    let lab = case.lab;
    let src = &case.source;
    let jobs = app::storage(&lab.d, "pair", &PairJob::new(0, 1, 1, 1).words());
    let cuts = src.solid.intersections(&jobs, 1, src.candidates).unwrap();
    let options = BooleanOptions {
        effort: 0.,
        layout: Some(case.layout),
        ..Default::default()
    };
    let split = cuts.corefine_with_options(src.slots, options).unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    cuts.encode(&mut e);
    split.benchmark_split(&mut e);
    let mut faces = app::finish(&lab.d, &lab.q, e, &[split.faces()]);
    let stride = case.layout.face_bytes() as usize / 4;
    let row = faces
        .chunks_exact_mut(stride)
        .rfind(|r| r[stride - 4] == 3)
        .unwrap();
    row.copy_within(0..3, 8);
    row.copy_within(0..3, 16);
    lab.q
        .write_buffer(split.faces(), 0, bytemuck::cast_slice(&faces));
    let mut e = lab.d.create_command_encoder(&Default::default());
    split.benchmark_verify(&mut e);
    let raw = app::finish(&lab.d, &lab.q, e, &[split.reports()]);
    let r =
        RefinementReport::from_bytes_with_layout(bytemuck::cast_slice(&raw), case.layout).unwrap();
    assert!(r.failure.is_some() && r.pieces == [0, 0], "{r:?}");
    r
}

#[test]
#[ignore = "strict Metal, opt-in stage timings and bitwise controls"]
fn stages() {
    measure(
        [
            (
                "stock",
                Mode::Fast,
                &["bench_dense_labels", "bench_full_partner", "bench_full_ray"][..],
            ),
            ("live", Mode::Fast, &["bench_full_partner"][..]),
            ("current", Mode::Fast, &[][..]),
            (
                "stock",
                Mode::Verified,
                &["bench_dense_labels", "bench_full_ray"][..],
            ),
            ("current", Mode::Verified, &[][..]),
            (
                "labels",
                Mode::Fast,
                &["bench_full_partner", "bench_full_ray"][..],
            ),
        ],
        &["bench_exact_turns", "bench_old_graph"],
        false,
    );
}

#[test]
#[ignore = "strict Metal, exact comparison of all cut decisions"]
fn turns() {
    measure(
        [
            (
                "old",
                Mode::Fast,
                &["bench_exact_turns", "bench_old_graph"][..],
            ),
            ("exact", Mode::Fast, &["bench_exact_turns"][..]),
            ("current", Mode::Fast, &[][..]),
            (
                "old",
                Mode::Verified,
                &["bench_exact_turns", "bench_old_graph"][..],
            ),
            ("current", Mode::Verified, &[][..]),
        ],
        &[],
        true,
    );
}

fn measure<const N: usize>(
    variants: [(&str, Mode, &[&str]); N],
    common: &[&str],
    audit_turns: bool,
) {
    let (d, q) = super::super::super::super::super::device();
    let timer = Timer::new(&d);
    let cube = |l, h| Shape::default().block([l; 3], [h; 3], false);
    let mut fixtures = vec![(
        "boxes",
        [cube(8., 10.), cube(9., 11.)],
        SplitLayout::Compact,
        96,
    )];
    fixtures.push((
        "wide_boxes",
        [cube(8., 10.), cube(9., 11.)],
        SplitLayout::Wide,
        96,
    ));
    if let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    {
        let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
        let mut separated = shapes.clone();
        for point in &mut separated[1].xyz {
            point[0] += 4.;
        }
        fixtures.push(("teapot", shapes, SplitLayout::Wide, 4096));
        fixtures.push(("separated", separated, SplitLayout::Wide, 4096));
    }
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        if !fixtures.iter().any(|x| x.2 == layout) {
            continue;
        }
        let labs = variants.map(|(_, mode, flags)| Lab {
            runtime: control(&d, layout, mode, &[common, flags].concat()),
            d: d.clone(),
            q: q.clone(),
        });
        let diagnostic = audit_turns.then(|| Lab {
            runtime: control(&d, layout, Mode::Fast, &["bench_turn_audit"]),
            d: d.clone(),
            q: q.clone(),
        });
        for (name, shapes, _, cap) in fixtures.iter().filter(|x| x.2 == layout) {
            let cases = labs.each_ref().map(|lab| Fixture {
                lab,
                timer: &timer,
                name,
                profile: Some(shapes),
                source: prepare(lab, shapes, &[PairJob::new(0, 1, 1, 1)]),
                cap: *cap,
                layout,
            });
            let mut reference = None;
            if *cap == 96 {
                assert_eq!(corrupted_partner(&cases[0]), corrupted_partner(&cases[2]));
            }
            for ((variant, mode, _), case) in variants.iter().zip(&cases) {
                println!("CONTROL,{name},{variant},{mode:?}");
                let trial = case.attempt(*mode, 4, true);
                if let Some(words) = &reference {
                    assert!(*words == trial.record, "{name} {variant} {mode:?}");
                } else {
                    reference = Some(trial.record);
                }
            }
            if let Some(lab) = &diagnostic {
                let case = Fixture {
                    lab,
                    timer: &timer,
                    name,
                    profile: Some(shapes),
                    source: prepare(lab, shapes, &[PairJob::new(0, 1, 1, 1)]),
                    cap: *cap,
                    layout,
                };
                assert!(reference.unwrap() == case.attempt(Mode::Fast, 4, true).record);
            }
            // Same allocations, dispatches and readback, with an invalid
            // capture epoch masking geometric work on device.
            for round in 0..11 {
                let trial = cases[2].attempt(Mode::Stale, 1, false);
                println!(
                    "MASKED,{name},{round},{:.6},{:.6}",
                    trial.stages[0], trial.stages[8]
                );
            }
            for round in 0..2 * cases.len() {
                for j in 0..cases.len() {
                    let mut i = (j + round) % cases.len();
                    if round >= cases.len() {
                        i = cases.len() - 1 - i;
                    }
                    let (variant, mode, _) = variants[i];
                    let trial = cases[i].attempt(mode, 1, false);
                    let values = trial.stages.map(|x| format!("{x:.6}")).join(",");
                    println!("PHASE,{name},{variant},{mode:?},{round},{values}");
                }
            }
        }
    }
}
