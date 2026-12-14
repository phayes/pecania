//! Phase 3.8. Controls are compiled independently of the timed production path.
use super::*;
use mopmesh::workgroup::{
    ClassificationReport, PairReport,
    gpu::{Intersections, Refinement, Runtime, benchmark},
};

#[path = "chords.rs"]
mod chords;

#[path = "parallel.rs"]
mod parallel;

#[path = "fusion.rs"]
mod fusion;

#[path = "fine.rs"]
mod fine;
#[path = "preview.rs"]
mod preview;

#[path = "repair.rs"]
mod repair;

#[path = "survivors.rs"]
mod survivors;

#[path = "preparation.rs"]
mod preparation;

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
    faces.fill(POISON);
    upload(pair.faces(), &faces);
    let mut e = lab.d.create_command_encoder(&Default::default());
    plan.encode(&mut e);
    pair.encode(&mut e);
    assert_eq!(app::finish(&lab.d, &lab.q, e, &[pair.reports()]), prior);
    assert!(
        record == evidence(lab, pair),
        "dirty split changed live rows"
    );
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
    // Candidate-only controls are independent of verification and split layout.
    if let Some(width) = flags[0].strip_prefix("search") {
        let source = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
            "kernels::prepared_candidates",
            &flags[1..],
        );
        return benchmark::candidate_experiment(device, width.parse().unwrap(), &source).unwrap();
    }
    let mut flags = flags.to_vec();
    flags.push("deferred_quality");
    if layout == SplitLayout::Wide {
        flags.push("wide_split");
    }
    if let Some(width) = flags[0].strip_prefix("collective") {
        let sources = [
            "candidates",
            "cuts",
            "corefine",
            "verify",
            "classify",
            "select",
            "index",
        ]
        .map(|stage| {
            let mut features = flags[1..].to_vec();
            if flags.contains(&"bench_ranked_core") {
                features.retain(|f| *f != "bench_ranked_core");
                if stage == "corefine" {
                    features.extend(["fine_cut_ranges", "ranked_ears", "boundary_order"]);
                }
            }
            if stage == "corefine" {
                features.extend(["packed_split", "path_split"]);
            } else {
                // Verification also imports the split report. The
                // schedule is only valid in the packed splitter.
                features.retain(|f| {
                    !matches!(
                        *f,
                        "bench_face_bands" | "bench_band_ballot" | "bench_band_count"
                    )
                });
            }
            if stage == "verify" {
                features.push("local_links");
            }
            if mode == Mode::Fast {
                features.push("linked_only");
            }
            let source = app::shader_features(
                concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
                &format!("kernels::prepared_{stage}"),
                &features,
            );
            assert_eq!(source.contains("subgroupAdd"), flags.contains(&"subgroups"));
            source
        });
        return benchmark::collective_experiment(
            device,
            layout,
            mode == Mode::Verified,
            width.parse().unwrap(),
            sources.each_ref().map(String::as_str),
        )
        .unwrap();
    }
    if let Some(width) = flags[0].strip_prefix("width") {
        let source = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
            "kernels::prepared_corefine",
            &flags[1..],
        );
        let source = repair::specialize(source, &flags);
        return benchmark::deferred_split_experiment(
            device,
            layout,
            mode == Mode::Verified,
            width.parse().unwrap(),
            &source,
        )
        .unwrap();
    }
    if mode == Mode::Fast {
        flags.push("linked_only");
    }
    if let Some(case) = flags[0].strip_prefix("verify") {
        let source = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
            "kernels::prepared_verify",
            &flags[1..],
        );
        let limit = (!case.is_empty()).then(|| case.parse().unwrap());
        return benchmark::link_experiment(device, layout, &source, mode == Mode::Verified, limit)
            .unwrap();
    }
    if let Some(width) = flags[0].strip_prefix("lanes") {
        let source = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
            "kernels::prepared_classify",
            &flags[1..],
        );
        return benchmark::lane_experiment(
            device,
            layout,
            mode == Mode::Verified,
            width.parse().unwrap(),
            &source,
        )
        .unwrap();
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

// Compare clean and deliberately damaged rows, including faults
// detected by the reverse owner first. Reuse the same allocations.
fn link_reports(case: &Fixture<'_>, incident: bool) -> Vec<RefinementReport> {
    let lab = case.lab;
    let src = &case.source;
    let jobs = app::storage(&lab.d, "pair", &PairJob::new(0, 1, 1, 1).words());
    let cuts = src.solid.intersections(&jobs, 1, src.candidates).unwrap();
    let options = BooleanOptions {
        triangulation: BooleanTriangulation::Lexicographic,
        effort: 0.,
        layout: Some(case.layout),
        ..Default::default()
    };
    let split = cuts.corefine_with_options(src.slots, options).unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    cuts.encode(&mut e);
    split.benchmark_split(&mut e);
    let original = app::finish(&lab.d, &lab.q, e, &[split.faces()]);
    let stride = case.layout.face_bytes() as usize / 4;
    let mut reports = vec![];
    for fault in 0..=6 {
        let mut faces = original.clone();
        let offset = case.layout.corners() as usize * 8;
        let row = faces
            .chunks_exact_mut(stride)
            .rfind(|r| r[stride - 4] == 3)
            .unwrap();
        match fault {
            0 | 6 => (),
            1 => {
                row.copy_within(0..3, 8);
                row.copy_within(0..3, 16);
            }
            2 => row[0] ^= 1,                  // crack, one representable step
            3 => row[7] ^= 1 << 21,            // missing endpoint
            4 => row[offset + 3] ^= 1,         // barrier
            5 => row.swap(offset, offset + 1), // winding
            _ => unreachable!(),
        }
        lab.q
            .write_buffer(split.faces(), 0, bytemuck::cast_slice(&faces));
        let mut e = lab.d.create_command_encoder(&Default::default());
        split.benchmark_verify(&mut e);
        let raw = app::finish(&lab.d, &lab.q, e, &[split.reports()]);
        let r = RefinementReport::from_bytes_with_layout(bytemuck::cast_slice(&raw), case.layout)
            .unwrap();
        if fault == 0 || fault == 6 {
            assert_eq!(r.status, R::Linked);
            if incident {
                assert_eq!(
                    r.checks,
                    crate::booleans::directed_pairs(&original, case.layout)
                );
            }
        } else {
            assert!(r.failure.is_some() && r.pieces == [0, 0], "{fault} {r:?}");
            reports.push(r);
        }
    }
    reports
}

#[test]
#[ignore = "strict Metal, force collisions and whole-job retries"]
fn incident_limits() {
    check_incident_limits(false);
}

#[test]
#[ignore = "strict Metal, force adjacent hot buckets and exhaust all packed CAS attempts"]
fn packed_limits() {
    check_incident_limits(true);
}

fn check_incident_limits(packed: bool) {
    use workgroup::config::WorkgroupConfig;
    let (d, q) = super::super::super::super::super::device();
    let layout = SplitLayout::Compact;
    let lab = Lab {
        runtime: control(&d, layout, Mode::Fast, &["bench_scan_links"]),
        d,
        q,
    };
    let cube = |l, h| Shape::default().block([l; 3], [h; 3], false);
    let job = PairJob::new(0, 1, 1, 1);
    let src = prepare(&lab, &[cube(8., 10.), cube(9., 11.)], &[job]);
    let jobs = app::storage(&lab.d, "pair", &job.words());
    let cuts = src.solid.intersections(&jobs, 1, src.candidates).unwrap();
    // Never report a ranked policy for a fixed, lexicographic source.
    assert!(matches!(
        cuts.corefine_with_options(
            src.slots,
            BooleanOptions {
                effort: 0.,
                layout: Some(layout),
                ..Default::default()
            }
        ),
        Err(mopmesh::workgroup::gpu::SetupError::IncompatibleBenchmarkLayout)
    ));
    let split = cuts
        .corefine_with_options(
            src.slots,
            BooleanOptions {
                triangulation: BooleanTriangulation::Lexicographic,
                effort: 0.,
                layout: Some(layout),
                ..Default::default()
            },
        )
        .unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    cuts.encode(&mut e);
    let prior = split.benchmark_split(&mut e);
    split.benchmark_verify(&mut e);
    let scan = app::finish(&lab.d, &lab.q, e, &[split.reports(), split.links()]);
    let faces = read(&lab, &[split.faces()]);
    let incident = crate::booleans::directed_pairs(&faces, layout);
    assert!(incident < scan[14]);
    let mut features = vec![
        "linked_only",
        "deferred_quality",
        "local_links",
        "bench_link_limits",
    ];
    if packed {
        features.extend(["compact_link_heads", "bench_packed_heads"]);
    }
    let code = app::shader_features(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
        "kernels::prepared_verify",
        &features,
    );
    let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("incident stress"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    for case in 0..if packed { 8 } else { 6 } {
        let kernel = app::Kernel::specialized(
            &lab.d,
            &module,
            "prepared_verify",
            Some(WorkgroupConfig::linear(64).with_scratch_words(64)),
            &[("1004", f64::from(case))],
        );
        let pass = kernel.bind(&[
            (0, src.solid.surface().descriptors()),
            (1, prior),
            (2, split.faces()),
            (3, split.links()),
            (4, split.reports()),
        ]);
        let mut e = lab.d.create_command_encoder(&Default::default());
        e.clear_buffer(split.links(), 0, None);
        pass.encode(&mut e, 1u32);
        let raw = app::finish(&lab.d, &lab.q, e, &[split.reports(), split.links()]);
        let mut expected = scan[..16].to_vec();
        // Weak exchange can fail even without a competing write.
        // The hot word may legitimately trigger exhaustive replay.
        if matches!(case, 0 | 4 | 5) && !(packed && raw[14] == scan[14]) {
            expected[14] = incident;
        }
        assert_eq!(raw[..16], expected, "case {case}");
        for (i, row) in faces
            .chunks_exact(layout.face_bytes() as usize / 4)
            .enumerate()
        {
            let offset = 16 + i * layout.pieces() as usize * 4;
            let live = offset..offset + row[row.len() - 3] as usize * 4;
            assert_eq!(raw[live.clone()], scan[live], "case {case} row {i}");
        }
    }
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
        &["bench_scan_links"],
        true,
    );
}

#[test]
#[ignore = "strict Metal, compare incident keys with the all-pairs scan"]
fn links() {
    measure(
        [
            ("scan", Mode::Fast, &["bench_scan_links"][..]),
            ("verified", Mode::Verified, &["width64"][..]),
            ("incident", Mode::Fast, &["width64"][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, crossing-order rejection during queued verification"]
fn edge_witness() {
    let (d, q) = super::super::super::super::super::device();
    check_edge_witness(
        &d,
        &q,
        &[
            &["verify"][..],
            &[][..],
            &["verify4", "local_links", "bench_link_limits"][..],
            &["verify5", "local_links", "bench_link_limits"][..],
        ],
    );
}

#[test]
#[ignore = "strict Metal, coalesced crossing rejection during overflow and inline recovery"]
fn reservation_witness() {
    let lab = fusion::subgroup_device();
    check_edge_witness(
        &lab.d,
        &lab.q,
        &[
            &["verify"][..],
            &[
                "verify",
                "local_links",
                "subgroups",
                "bench_group_requests",
                "bench_group_probe",
            ][..],
            &[
                "verify",
                "local_links",
                "subgroups",
                "bench_group_requests",
                "bench_group_probe",
                "compact_link_heads",
                "bench_packed_heads",
            ][..],
            &[
                "verify",
                "local_links",
                "subgroups",
                "bench_group_requests",
                "bench_group_probe",
                "bench_group_empty",
            ][..],
            &[
                "verify",
                "local_links",
                "subgroups",
                "bench_group_requests",
                "bench_group_probe",
                "bench_group_single",
            ][..],
            &[
                "verify",
                "local_links",
                "subgroups",
                "bench_group_requests",
                "bench_group_probe",
                "bench_group_lost",
            ][..],
            &[
                "verify",
                "local_links",
                "subgroups",
                "bench_group_requests",
                "bench_group_probe",
                "bench_group_mixed",
            ][..],
        ],
    );
}

fn check_edge_witness(d: &wgpu::Device, q: &wgpu::Queue, variants: &[&[&str]]) {
    use crate::corefine::rings;
    use mopmesh::workgroup::RefinementFault;
    let job = PairJob::new(0, 1, 1, 1);
    let h = 8_388_640.;
    let shapes = [rings(h, true), rings(h, false)];
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let mut reference = None;
        for &flags in variants {
            let lab = Lab {
                runtime: control(d, layout, Mode::Fast, flags),
                d: d.clone(),
                q: q.clone(),
            };
            let src = prepare(&lab, &shapes, &[job]);
            let jobs = app::storage(&lab.d, "pair", &job.words());
            let cuts = src.solid.intersections(&jobs, 1, src.candidates).unwrap();
            let split = cuts
                .corefine_with_options(
                    src.slots,
                    BooleanOptions {
                        triangulation: BooleanTriangulation::Lexicographic,
                        layout: Some(layout),
                        effort: 0.,
                        ..Default::default()
                    },
                )
                .unwrap();
            let mut e = lab.d.create_command_encoder(&Default::default());
            cuts.encode(&mut e);
            split.encode(&mut e);
            let mut raw = app::finish(&lab.d, &lab.q, e, &[split.reports()]);
            if flags.contains(&"bench_group_probe") {
                assert_ne!(raw[15], 0, "expected a grouped crossing before recovery");
                println!("GROUP_WITNESS,{layout:?},{}", raw[15]);
                raw[15] = 0;
            }
            let r = RefinementReport::from_bytes_with_layout(bytemuck::cast_slice(&raw), layout)
                .unwrap();
            assert_eq!(r.status, R::Failed);
            assert_eq!(r.failure.unwrap().1, RefinementFault::CrossingOrder);
            assert_eq!(r.pieces, [0, 0]);
            assert_eq!(*reference.get_or_insert(r), r);
        }
    }
}

#[test]
#[ignore = "strict Metal, compare queued seam checks with corner links and full scan"]
fn edges() {
    measure(
        [
            ("scan", Mode::Fast, &["verify"][..]),
            (
                "corners",
                Mode::Fast,
                &["verify", "local_links", "bench_corner_scan"][..],
            ),
            ("incident", Mode::Fast, &[][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, compare active-face queues and workgroup widths"]
fn schedule() {
    measure(
        [
            ("rows", Mode::Fast, &["width64"][..]),
            ("queued64", Mode::Fast, &["width64", "packed_split"][..]),
            ("current", Mode::Fast, &[][..]),
            ("queued256", Mode::Fast, &["width256", "packed_split"][..]),
            ("rows", Mode::Verified, &["width64"][..]),
            ("current", Mode::Verified, &[][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, diagnose the split in a single compiled kernel"]
fn split_cost() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let (d, q) = super::super::super::super::super::device();
    let timer = Timer::new(&d);
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let ids = app::storage(&d, "jobs", &jobs[0].words());
    let layout = SplitLayout::Wide;
    let base = ["width128", "packed_split", "bench_split_cost"];
    for variant in ["table", "walk"] {
        let mut flags = base.to_vec();
        if variant == "walk" {
            flags.extend(["path_split", "bench_paths_trace"]);
        }
        let lab = Lab {
            runtime: control(&d, layout, Mode::Fast, &flags),
            d: d.clone(),
            q: q.clone(),
        };
        let src = prepare(&lab, &shapes, &jobs);
        let cuts = src.solid.intersections(&ids, 1, src.candidates).unwrap();
        let split = cuts
            .corefine_with_options(
                src.slots,
                BooleanOptions {
                    triangulation: BooleanTriangulation::Lexicographic,
                    effort: 0.,
                    layout: Some(layout),
                    ..Default::default()
                },
            )
            .unwrap();
        let mut e = d.create_command_encoder(&Default::default());
        cuts.encode(&mut e);
        assert_eq!(app::finish(&d, &q, e, &[cuts.reports()])[4], 2);
        for round in 0..10 {
            for step in 0..7u32 {
                // Only this disposable test plan overrides the visit count.
                let stop = (round + step) % 7;
                q.write_buffer(cuts.reports(), 44, bytemuck::bytes_of(&stop));
                let start = timer.start();
                let mut e = d.create_command_encoder(&Default::default());
                let result = split.benchmark_split(&mut e);
                let report = app::finish(&d, &q, e, &[result]);
                let timing = timer.stop(&lab, start, true);
                assert_eq!(report[4], 5);
                if round != 0 {
                    println!("COST,{variant},{stop},{:.6}", timing.split);
                }
                if round == 0 && stop == 0 {
                    let raw = read(&lab, &[split.faces()]);
                    let stride = layout.face_bytes() as usize / 4;
                    let mut solved = 0;
                    let mut max = 0;
                    for r in raw.chunks_exact(stride) {
                        assert_eq!(r[stride - 2], 1);
                        if r[stride - 1] != 0 {
                            solved += 1;
                            max = max.max(r[stride - 4]);
                        }
                    }
                    println!("SOLVED,{variant},{solved},{max}");
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, exact rounding with and without a significand estimate"]
fn rounding() {
    let divide = &[
        "width256",
        "packed_split",
        "path_split",
        "bench_long_division",
    ][..];
    let narrow = [&["width128"][..], &divide[1..]].concat();
    measure(
        [
            ("divide", Mode::Fast, divide),
            ("divide128", Mode::Fast, &narrow),
            ("certified", Mode::Fast, &divide[..3]),
            ("runtime", Mode::Fast, &[][..]),
            ("certified128", Mode::Fast, &narrow[..3]),
            ("divide", Mode::Verified, divide),
            ("certified", Mode::Verified, &divide[..3]),
            ("runtime", Mode::Verified, &[][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, inspect and time the dense bunny face independently"]
fn dense_face() {
    dense_variants(&[("width128", "width128", &[]), ("width256", "width256", &[])]);
}

fn dense_variants(variants: &[(&str, &str, &[&str])]) -> Vec<u32> {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return Vec::new();
    };
    let (d, q) = test_device(&variants.iter().map(|v| v.2).collect::<Vec<_>>());
    let timer = Timer::new(&d);
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let ids = app::storage(&d, "job", &jobs[0].words());
    let layout = SplitLayout::Wide;
    let stride = layout.face_bytes() as usize / 4;
    let mut reference = None;
    let mut whole = None;
    for &(label, width, extra) in variants {
        let flags = [
            &[width, "packed_split", "path_split", "bench_split_subset"][..],
            extra,
        ]
        .concat();
        let lab = Lab {
            runtime: control(&d, layout, Mode::Fast, &flags),
            d: d.clone(),
            q: q.clone(),
        };
        let src = prepare(&lab, &shapes, &jobs);
        let cuts = src.solid.intersections(&ids, 1, src.candidates).unwrap();
        let split = cuts
            .corefine_with_options(
                src.slots,
                BooleanOptions {
                    triangulation: BooleanTriangulation::Lexicographic,
                    effort: 0.,
                    layout: Some(layout),
                    ..Default::default()
                },
            )
            .unwrap();
        let mut e = d.create_command_encoder(&Default::default());
        cuts.encode(&mut e);
        assert_eq!(app::finish(&d, &q, e, &[cuts.reports()])[4], 2);
        // One unpadded job on the locked x placement. The low 31
        // bits of the filter store the one-based source row.
        assert_eq!(
            src.slots as usize,
            shapes[0].faces.len() + shapes[1].faces.len()
        );
        let solo = 571u32 + 1;
        let modes = [
            ("all", 0),
            ("only", solo),
            ("others", 0x8000_0000 | solo),
            ("empty", 0x7fff_ffff),
        ];
        let force = flags.contains(&"bench_force_index");
        let gap = flags.contains(&"bench_gap_audit");
        let turns = flags.contains(&"bench_path_counts");
        let audit = force || gap || turns || flags.contains(&"bench_index_audit");
        for round in 0..if audit { 1 } else { 20 } {
            for j in 0..modes.len() {
                let i = if round < 10 { j } else { modes.len() - 1 - j };
                let (name, filter) = modes[(i + round) % modes.len()];
                q.write_buffer(cuts.reports(), 44, bytemuck::bytes_of(&filter));
                if round == 0 {
                    let mut e = d.create_command_encoder(&Default::default());
                    e.clear_buffer(split.faces(), 0, None);
                    q.submit([e.finish()]);
                }
                let start = timer.start();
                let mut e = d.create_command_encoder(&Default::default());
                let result = split.benchmark_split(&mut e);
                let report = app::finish(&d, &q, e, &[result]);
                let timing = timer.stop(&lab, start, true);
                assert_eq!(report[4], 5);
                if round % 10 >= 2 {
                    println!("DENSE,{label},{name},{round},{:.6}", timing.split);
                }
                if round == 0 {
                    let mut raw = read(&lab, &[split.faces()]);
                    if gap {
                        let mut totals = [0; 2];
                        for (i, r) in raw.chunks_exact_mut(stride).enumerate() {
                            if r[stride - 2] != 1 {
                                continue;
                            }
                            let w = r[stride - 1];
                            let stats = [w & 65535, w >> 16];
                            assert!(stats[1] <= stats[0]);
                            totals[0] += stats[0];
                            totals[1] += stats[1];
                            if i == 571 {
                                println!("GAP,{label},571,{stats:?}");
                            }
                            r[stride - 1] = 0;
                        }
                        println!("GAP,{label},{name},{totals:?}");
                    }

                    if turns {
                        let mut totals = [0; 3];
                        for (i, r) in raw.chunks_exact_mut(stride).enumerate() {
                            let w = r[stride - 1];
                            let stats = [w & 16383, (w >> 14) & 511, w >> 23];
                            for (t, v) in totals.iter_mut().zip(stats) {
                                *t += v;
                            }
                            if i == 571 {
                                println!("REQUESTS,{label},571,{stats:?}");
                            }
                            r[stride - 1] = 0;
                        }
                        println!("REQUESTS,{label},{name},{totals:?}");
                    }
                    if force || flags.contains(&"bench_index_audit") {
                        let mut counts = [0u32; 3];
                        for r in raw.chunks_exact_mut(stride) {
                            let w = std::mem::take(&mut r[stride - 1]);
                            counts[0] += u32::from(w != 0);
                            counts[1] += (w & 0x7fff_ffff).saturating_sub(1);
                            counts[2] += w >> 31;
                        }
                        println!("FLIPS,{label},{name},{counts:?}");
                        if matches!(name, "all" | "only") {
                            assert!(counts[1] > 0, "{label} {name}");
                            assert_eq!(counts[2] > 0, force, "{label} {name}");
                        }
                    }
                    if name == "all" {
                        if label == "masks" && extra.contains(&"fine_cut_ranges") {
                            let reports = read(&lab, &[cuts.reports()]);
                            let ids = read(&lab, &[cuts.faces()]);
                            let live = read(&lab, &[cuts.cuts()]);
                            row_traffic(
                                shapes[0].faces.len(),
                                src.slots as usize,
                                &ids[..2 * reports[5] as usize],
                                &live,
                            );
                        }
                        if label == "proxy32" {
                            let reports = read(&lab, &[cuts.reports()]);
                            let ids = read(&lab, &[cuts.faces()]);
                            let live = read(&lab, &[cuts.cuts()]);
                            band_traffic(
                                shapes[0].faces.len(),
                                src.slots as usize,
                                &raw,
                                &ids[..2 * reports[5] as usize],
                                &live,
                            );
                        }
                        assert!(
                            whole.get_or_insert_with(|| raw.clone()) == &raw,
                            "{label} full split"
                        );
                    }
                    let rows = raw.chunks_exact(stride);
                    let mut distribution = [0; 33];
                    for (i, row) in rows.enumerate() {
                        let active = row[stride - 2] == 1;
                        let expected = match name {
                            "all" => true,
                            "only" => i == 571,
                            "others" => i != 571,
                            _ => false,
                        };
                        assert_eq!(active, expected, "{name} {i}");
                        if !active {
                            continue;
                        }
                        let n = row[stride - 4] as usize;
                        distribution[n] += 1;
                        if i == 571 {
                            assert_eq!(&row[stride - 4..stride - 2], &[31, 53]);
                            assert!(
                                row == reference.get_or_insert_with(|| row.to_vec()).as_slice()
                            );
                        }
                    }
                    println!("DENSITY,{label},{name},{distribution:?}");
                }
            }
        }
    }
    reference.unwrap()
}

#[test]
#[ignore = "strict Metal, compare cut cycles with full subdivision"]
fn paths() {
    measure(
        [
            ("table", Mode::Fast, &["width128", "packed_split"][..]),
            (
                "rebuild",
                Mode::Fast,
                &[
                    "width128",
                    "packed_split",
                    "path_split",
                    "bench_full_repair",
                ][..],
            ),
            (
                "direct64",
                Mode::Fast,
                &["width64", "packed_split", "path_split"][..],
            ),
            ("direct", Mode::Fast, &[][..]),
            (
                "direct256",
                Mode::Fast,
                &["width256", "packed_split", "path_split"][..],
            ),
            ("table", Mode::Verified, &["width128", "packed_split"][..]),
            ("direct", Mode::Verified, &[][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, partition ordered work and cooperate on representative rays"]
fn lanes() {
    measure(
        [
            (
                "serial64",
                Mode::Fast,
                &["lanes64", "bench_serial_rays"][..],
            ),
            (
                "serial256",
                Mode::Fast,
                &["lanes256", "bench_serial_rays"][..],
            ),
            ("current", Mode::Fast, &[][..]),
            ("team64", Mode::Fast, &["lanes64"][..]),
            ("team128", Mode::Fast, &["lanes128"][..]),
            (
                "serial64",
                Mode::Verified,
                &["lanes64", "bench_serial_rays"][..],
            ),
            ("current", Mode::Verified, &[][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, visibility tests and local edge updates"]
fn diagonal_cost() {
    let full = &[
        "width128",
        "packed_split",
        "path_split",
        "bench_insertion_order",
        "bench_all_diagonals",
        "bench_full_visibility",
    ][..];
    let local = &full[..4];
    let repair = [local, &["bench_full_visibility"]].concat();
    measure(
        [
            ("full", Mode::Fast, full),
            ("box", Mode::Fast, &full[..5]),
            ("dirty", Mode::Fast, &repair),
            ("local", Mode::Fast, local),
            ("buckets", Mode::Fast, &[][..]),
            (
                "buckets256",
                Mode::Fast,
                &["width256", "packed_split", "path_split"][..],
            ),
            ("full", Mode::Verified, full),
            ("buckets", Mode::Verified, &[][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, reduce repeated cut event and child work"]
fn events() {
    let all = &[
        "width128",
        "packed_split",
        "path_split",
        "bench_general_events",
    ][..];
    let direct = [&all[..3], &["bench_linear_keys"]].concat();
    let wide = [&["width256"][..], &all[1..]].concat();
    measure(
        [
            ("base", Mode::Fast, all),
            ("direct", Mode::Fast, &direct),
            ("production", Mode::Fast, &[][..]),
            ("index", Mode::Fast, &all[..3]),
            ("old256", Mode::Fast, &wide),
            ("index256", Mode::Fast, &wide[..3]),
            ("base", Mode::Verified, all),
            ("production", Mode::Verified, &[][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, unrelated point, edge, face and penetrating contacts"]
fn contact_witness() {
    use mopmesh::workgroup::RefinementFault;
    let (d, q) = super::super::super::super::super::device();
    let job = PairJob::new(0, 1, 1, 1);
    // No common keys. Moving the second closed component in the split
    // alone exercises independent contacts, including between faces
    // whose original boxes were far apart.
    let shapes = [
        Shape::default().block([8.; 3], [10.; 3], false),
        Shape::default().block([16.; 3], [18.; 3], false),
    ];
    let gap = f32::from_bits(10f32.to_bits() + 1);
    let overlap = f32::from_bits(10f32.to_bits() - 1);
    let cases = [
        ([gap, 8., 8.], false),
        ([10.; 3], true),
        ([10., 10., 8.], true),
        ([10., 8., 8.], true),
        ([overlap, 8., 8.], true),
        ([9.; 3], true),
        ([8.; 3], true),
        ([16.; 3], false),
    ];
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let mut reference = None;
        for flags in [
            &["verify"][..],
            &[][..],
            &["verify1", "local_links", "bench_contact_limits"][..],
            &["verify2", "local_links", "bench_contact_limits"][..],
            &["verify3", "local_links", "bench_contact_limits"][..],
            &["verify4", "local_links", "bench_contact_limits"][..],
        ] {
            let lab = Lab {
                runtime: control(&d, layout, Mode::Verified, flags),
                d: d.clone(),
                q: q.clone(),
            };
            let src = prepare(&lab, &shapes, &[job]);
            let jobs = app::storage(&lab.d, "pair", &job.words());
            let cuts = src.solid.intersections(&jobs, 1, src.candidates).unwrap();
            let split = cuts
                .corefine_with_options(
                    src.slots,
                    BooleanOptions {
                        triangulation: BooleanTriangulation::Lexicographic,
                        layout: Some(layout),
                        effort: 0.5,
                        ..Default::default()
                    },
                )
                .unwrap();
            let mut e = lab.d.create_command_encoder(&Default::default());
            cuts.encode(&mut e);
            split.benchmark_split(&mut e);
            let original = app::finish(&lab.d, &lab.q, e, &[split.faces()]);
            let stride = layout.face_bytes() as usize / 4;
            let mut reports = vec![];
            for (offset, fault) in cases {
                let mut faces = original.clone();
                for row in faces.chunks_exact_mut(stride).skip(12).take(12) {
                    assert_eq!(row[stride - 4], 3);
                    for v in row[..24].as_chunks_mut::<8>().0 {
                        for axis in 0..3 {
                            v[axis] = (f32::from_bits(v[axis]) - 16. + offset[axis]).to_bits();
                        }
                    }
                }
                lab.q
                    .write_buffer(split.faces(), 0, bytemuck::cast_slice(&faces));
                let mut e = lab.d.create_command_encoder(&Default::default());
                split.benchmark_verify(&mut e);
                let raw = app::finish(&lab.d, &lab.q, e, &[split.reports()]);
                let r =
                    RefinementReport::from_bytes_with_layout(bytemuck::cast_slice(&raw), layout)
                        .unwrap();
                if fault {
                    assert_eq!(r.status, R::Failed, "{offset:?} {r:?}");
                    assert_eq!(r.failure.unwrap().1, RefinementFault::Intersection);
                    assert_eq!(r.pieces, [0, 0]);
                } else {
                    assert_eq!(r.status, R::Verified, "{offset:?} {r:?}");
                }
                reports.push(r);
            }
            assert_eq!(reference.get_or_insert_with(|| reports.clone()), &reports);
        }
    }
}

#[test]
#[ignore = "strict Metal, compare exact interval and segment tests"]
fn intervals() {
    measure(
        [
            (
                "segments",
                Mode::Verified,
                &["verify", "local_links", "bench_segment_contacts"][..],
            ),
            ("intervals", Mode::Verified, &["verify", "local_links"][..]),
            ("production", Mode::Verified, &[][..]),
            ("fast", Mode::Fast, &[][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, grouped independent contact checks"]
fn contacts() {
    measure(
        [
            ("scan", Mode::Verified, &["verify"][..]),
            ("sweep", Mode::Verified, &[][..]),
            ("fast", Mode::Fast, &[][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, Nibe collectives with portable and subgroup execution"]
fn collectives() {
    measure(
        [
            ("portable128", Mode::Fast, &["collective128"][..]),
            ("nibe128", Mode::Fast, &["collective128", "subgroups"][..]),
            ("portable256", Mode::Fast, &["collective256"][..]),
            ("nibe256", Mode::Fast, &["collective256", "subgroups"][..]),
            ("portable128", Mode::Verified, &["collective128"][..]),
            (
                "nibe128",
                Mode::Verified,
                &["collective128", "subgroups"][..],
            ),
            ("portable256", Mode::Verified, &["collective256"][..]),
            (
                "nibe256",
                Mode::Verified,
                &["collective256", "subgroups"][..],
            ),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, compare indexed vertex identity tables"]
fn vertex_tables() {
    measure(
        [
            (
                "chain",
                Mode::Fast,
                &["collective256", "bench_chain_index"][..],
            ),
            (
                "direct",
                Mode::Fast,
                &["collective256", "bench_direct_index"][..],
            ),
            ("probe", Mode::Fast, &["collective256"][..]),
            (
                "chain",
                Mode::Verified,
                &["collective256", "bench_chain_index"][..],
            ),
            (
                "direct",
                Mode::Verified,
                &["collective256", "bench_direct_index"][..],
            ),
            ("probe", Mode::Verified, &["collective256"][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, compare vertex tables on the whole corpus"]
fn vertex_batches() {
    parallel::measure_batches(
        &[
            &["collective128", "bench_chain_index"],
            &["collective128", "bench_direct_index"],
            &["collective128"],
        ],
        Mode::Fast,
    );
}

#[test]
#[ignore = "strict Metal, cache ordered candidates for one-pass lookup"]
fn candidate_storage() {
    measure(
        [
            (
                "replay",
                Mode::Fast,
                &["collective256", "bench_walk_replay"][..],
            ),
            (
                "empty",
                Mode::Fast,
                &["collective256", "bench_walk_empty"][..],
            ),
            ("hits8", Mode::Fast, &["collective256", "bench_walk_8"][..]),
            (
                "hits16",
                Mode::Fast,
                &["collective256", "bench_walk_16"][..],
            ),
            (
                "hits32",
                Mode::Fast,
                &["collective256", "bench_walk_32"][..],
            ),
            ("hits64", Mode::Fast, &["collective256"][..]),
            (
                "replay",
                Mode::Verified,
                &["collective256", "bench_walk_replay"][..],
            ),
            (
                "hits32",
                Mode::Verified,
                &["collective256", "bench_walk_32"][..],
            ),
            ("hits64", Mode::Verified, &["collective256"][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, batched candidate replay and storage"]
fn candidate_batches() {
    parallel::measure_batches(
        &[
            &["collective128", "bench_walk_replay"],
            &["collective128", "bench_walk_empty"],
            &["collective128", "bench_walk_16"],
            &["collective128", "bench_walk_32"],
            &["collective128"],
        ],
        Mode::Fast,
    );
}

#[test]
#[ignore = "strict Metal, physical-lane occupancy on the locked placement"]
fn candidate_balance() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let (d, q) = test_device(&[]);
    let lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let ids = app::storage(&lab.d, "job", &jobs[0].words());
    let operands = prepare(&lab, &shapes, &jobs);
    let cuts = operands.solid.intersections(&ids, 1, 4096).unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    cuts.encode(&mut e);
    let raw = app::finish(&lab.d, &lab.q, e, &[cuts.reports(), cuts.faces()]);
    assert_eq!(raw[4], 2);
    let mut counts = vec![0; shapes[0].faces.len()];
    let n = raw[5] as usize;
    for row in raw[16..][..2 * n].as_chunks::<2>().0 {
        counts[row[0] as usize] += 1usize;
    }
    for width in [64, 128, 256] {
        let lanes = lane_counts(&counts, width)
            .into_iter()
            .map(|v| v.0)
            .collect::<Vec<_>>();
        assert_eq!(lanes.iter().sum::<usize>(), n);
        for budget in [0, 8, 16, 32, 64] {
            let overflow = lanes.iter().filter(|&&hits| hits > budget).count();
            let missed = lanes.iter().filter(|&&hits| hits > budget).sum::<usize>();
            println!(
                "CANDIDATE_LOAD,{width},{budget},{overflow},{missed},{n},{}",
                lanes.iter().max().unwrap()
            );
        }
    }
}

fn lane_counts(counts: &[usize], width: usize) -> Vec<(usize, usize)> {
    let mut lanes = vec![];
    for i in 0..64 {
        let cyclic: Vec<_> = counts.iter().skip(i).step_by(64).copied().collect();
        let parts = width / 64;
        let mut rows = cyclic.iter();
        for part in 0..parts {
            let chunk = cyclic.len() / parts + usize::from(part < cyclic.len() % parts);
            let hits = rows
                .by_ref()
                .take(chunk)
                .copied()
                .filter(|&n| n > 0)
                .collect::<Vec<_>>();
            lanes.push((hits.iter().sum(), hits.len()));
        }
    }

    lanes
}

#[test]
#[ignore = "strict Metal, mixed overflow, capacity and per-lane visit limits"]
fn candidate_limits() {
    let (d, q) = test_device(&[]);
    // Long side boxes overlap both ends of the first 18 crossbars.
    // The short end faces at x=39.5 see only the final crossbar.
    // Additional disjoint slabs force counts of exactly 8 and 64
    // and a stripe with hits from more than one A triangle.
    let mut a = Shape::default();
    for i in 0..32 {
        let end = match i {
            0 => 39.5,
            1 => 34.5,
            2 | 8 => 6.5,
            3 => 18.5,
            _ => 2.5,
        };
        let z = 0.125 + 0.109375 * i as f32;
        a = a.block([1., 1., z], [end, 3., z + 0.0625], false);
    }
    let mut b = Shape::default();
    for i in 0..19 {
        let x = 3. + 2. * i as f32;
        let top = if i == 18 { 2. } else { 4. };
        b = b.block([x, 0., 0.], [x + 1., top, 4.], false);
    }
    let shapes = [a, b];
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let ids = app::storage(&d, "jobs", &jobs[0].words());
    for width in ["search64", "search128", "search256"] {
        let mut controls = None;
        let lanes = width
            .strip_prefix("search")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let mut enough = 0u32;
        for variant in [
            &[width, "bench_walk_replay"][..],
            &[width, "bench_walk_empty"][..],
            &[width, "bench_walk_8"][..],
            &[width, "bench_walk_stack", "bench_walk_overflow"][..],
            &[width, "bench_walk_stack", "bench_walk_small"][..],
            // Make a successful cursor replay observable as a failure.
            &[width, "bench_walk_stack", "bench_walk_required"][..],
            &[width, "bench_walk_stack"][..],
            &[width][..],
        ] {
            let lab = Lab {
                runtime: control(&d, SplitLayout::Wide, Mode::Fast, variant),
                d: d.clone(),
                q: q.clone(),
            };
            let operands = prepare(&lab, &shapes, &jobs);
            let run = |cap, visits, status| {
                let cuts = operands
                    .solid
                    .intersections_with_budget(&ids, 1, cap, visits)
                    .unwrap();
                let mut e = d.create_command_encoder(&Default::default());
                cuts.encode(&mut e);
                let raw = app::finish(&d, &q, e, &[cuts.reports(), cuts.faces()]);
                if status == 0 {
                    assert!(matches!(raw[4], 2 | 5));
                } else {
                    assert_eq!(raw[4], status, "{variant:?}");
                }
                raw
            };
            let counts = run(0, 262144, 6);
            let n = counts[5];
            let full = run(n, 262144, 2);
            let mut hits = vec![0usize; shapes[0].faces.len()];
            for pair in full[16..].as_chunks::<2>().0 {
                hits[pair[0] as usize] += 1;
            }
            let loads = lane_counts(&hits, lanes);
            for boundary in [8, 64] {
                assert!(
                    loads.iter().any(|&(n, _)| n == boundary),
                    "{width} {loads:?}"
                );
            }
            assert!(loads.iter().any(|&(n, _)| n > 64));
            assert!(loads.iter().any(|&(n, f)| (9..=63).contains(&n) && f >= 2));
            if enough == 0 {
                let mut low = 1;
                enough = full[11];
                while enough > low + 1 {
                    let mid = low + (enough - low) / 2;
                    if run(n, mid, 0)[4] == 2 {
                        enough = mid;
                    } else {
                        low = mid;
                    }
                }
            }
            assert!(full == run(n, enough, 2));
            let partial = run(n, enough - 1, 5);
            assert!(partial[16..].iter().all(|&w| w == 0));
            let short = run(n - 1, 262144, 6);
            let limit = run(n, 1, 5);
            assert_eq!(short[5], n);
            assert!(short[16..].iter().chain(&limit[16..]).all(|&w| w == 0));
            let data = [full, counts, short, limit, partial];
            if let Some(ref old) = controls {
                assert!(*old == data, "{variant:?}");
            } else {
                controls = Some(data);
            }
        }
    }
}

// Reconstruct the schedules from the live ordered IDs outside the
// timer. In the portable case these are consecutive blocks of 32
// local invocations, not a claim about hardware subgroup placement.
fn band_traffic(faces_a: usize, slots: usize, rows: &[u32], ids: &[u32], live: &[u32]) {
    let n = rows.len() / slots;
    let mut buckets = [0u32; 512];
    let mut degree = vec![0u32; slots];
    let mut active = vec![false; slots];
    let width = ids.len() / 2;
    let stride = width.div_ceil(32);
    for (k, pair) in ids.as_chunks::<2>().0.iter().enumerate() {
        let cut = &live[124 * k..][..124];
        if cut[120] == 0 && cut[121] == 1 {
            continue;
        }
        for i in [pair[0] as usize, faces_a + pair[1] as usize] {
            active[i] = true;
            degree[i] += u32::from(cut[120] != 0);
            buckets[i % 512] |= 1 << (k / stride);
        }
    }
    let mut order: Vec<_> = (0..slots).filter(|&i| active[i]).collect();
    assert_eq!(order.len(), 187);
    for policy in ["order", "proxy", "count"] {
        let mut totals = [0; 4];
        let band = |i: usize| {
            let count = match policy {
                "proxy" => buckets[i % 512].count_ones(),
                "count" => degree[i],
                _ => 13,
            };
            usize::from(count < 3) + usize::from(count < 7) + usize::from(count < 13)
        };
        order.sort_unstable_by_key(|&i| (band(i), i));
        for &i in &order {
            totals[band(i)] += 1;
        }
        let mut dense = Vec::new();
        for group in order.chunks(32) {
            dense.push(
                group
                    .iter()
                    .filter(|&&i| rows[(i + 1) * n - 4] >= 17)
                    .count(),
            );
        }
        let i = order.iter().position(|&i| i == 571).unwrap();
        println!("BAND_TRAFFIC,{policy},{totals:?},{dense:?},{i}");
    }
}

const BAND_FLAGS: [(&str, &[&str]); 6] = [
    ("order", &[]),
    ("proxy", &["bench_face_bands"]),
    ("count", &["bench_face_bands", "bench_band_count"]),
    ("nibe", &["subgroups"]),
    (
        "proxy32",
        &["subgroups", "bench_face_bands", "bench_band_ballot"],
    ),
    (
        "count32",
        &[
            "subgroups",
            "bench_face_bands",
            "bench_band_ballot",
            "bench_band_count",
        ],
    ),
];

#[test]
#[ignore = "strict Metal, compare the dense face and complete split under each schedule"]
fn bands_dense() {
    dense_variants(&BAND_FLAGS.map(|(tag, flags)| (tag, "width256", flags)));
}

#[test]
#[ignore = "strict Metal, schedules at fixed 256 lanes on the full pipeline"]
fn bands_profile() {
    let variants = BAND_FLAGS.map(|(_, f)| [&["collective256"][..], f].concat());
    measure(
        std::array::from_fn::<_, 6, _>(|i| (BAND_FLAGS[i].0, Mode::Fast, variants[i].as_slice())),
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, audit schedules and witnesses through all 134 placements"]
fn bands_batches() {
    let variants = BAND_FLAGS.map(|(_, f)| [&["collective128"][..], f].concat());
    parallel::measure_batches(&variants.each_ref().map(Vec::as_slice), Mode::Fast);
}

fn test_device(variants: &[&[&str]]) -> (wgpu::Device, wgpu::Queue) {
    let mut features = wgpu::Features::empty();
    for flags in variants {
        if flags.contains(&"bench_native_links") {
            features |= wgpu::Features::SHADER_I16;
        }
        if flags.contains(&"bench_half_links") || flags.contains(&"bench_half_visibility") {
            features |= wgpu::Features::SHADER_F16;
        }
    }
    if !features.is_empty() {
        let lab = fusion::device_with(features);
        (lab.d, lab.q)
    } else if variants.iter().any(|flags| flags.contains(&"subgroups")) {
        let lab = fusion::subgroup_device();
        (lab.d, lab.q)
    } else {
        super::super::super::super::super::device()
    }
}

fn measure<const N: usize>(
    variants: [(&str, Mode, &[&str]); N],
    common: &[&str],
    audit_turns: bool,
) {
    let (d, q) = test_device(&variants.map(|(_, _, flags)| flags));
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
            let third_fast = variants.get(2).is_some_and(|v| v.1 == Mode::Fast);
            if *cap == 96 && variants[0].1 == Mode::Fast && third_fast {
                let reports = link_reports(&cases[0], false);
                assert_eq!(
                    reports,
                    link_reports(&cases[2], variants[2].0 == "incident")
                );
                for ((_, mode, flags), case) in variants.iter().zip(&cases) {
                    if *mode == Mode::Fast && flags.contains(&"subgroups") {
                        assert_eq!(reports, link_reports(case, false));
                    }
                }
            }
            for ((variant, mode, _), case) in variants.iter().zip(&cases) {
                println!("CONTROL,{name},{variant},{mode:?}");
                let trial = case.ordered(*mode, 4, true);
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
                assert!(reference.unwrap() == case.ordered(Mode::Fast, 4, true).record);
            }
            // Same allocations, dispatches and readback, with an invalid
            // capture epoch masking geometric work on device.
            // Stale uses Fast. A fixed Verified kernel must reject
            // that request, even when the job has an outdated epoch.
            let masked = if third_fast {
                2
            } else {
                variants
                    .iter()
                    .position(|v| v.1 == Mode::Fast)
                    .expect("masked control requires a Fast variant")
            };
            for round in 0..11 {
                let trial = cases[masked].ordered(Mode::Stale, 1, false);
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
                    let trial = cases[i].ordered(mode, 1, false);
                    let values = trial.stages.map(|x| format!("{x:.6}")).join(",");
                    println!("PHASE,{name},{variant},{mode:?},{round},{values}");
                }
            }
        }
    }
}

// Match the CPU study's warmup and sampling counts. Resolve timestamps
// after each blocking readback. The four separate operations pay for
// four plans, submissions and readbacks, excluding timestamp resolution.
#[test]
#[ignore = "strict Metal, matched one and four prepared measurements"]
fn prepared_totals() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let (d, q) = super::super::super::super::super::device();
    let lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    let timer = Timer::new(&lab.d);
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let fixture = Fixture {
        lab: &lab,
        timer: &timer,
        name: "teapot",
        profile: Some(&shapes),
        source: prepare(&lab, &shapes, &[PairJob::new(0, 1, 1, 1)]),
        cap: 4096,
        layout: SplitLayout::Wide,
    };
    let fast = fixture.attempt(Mode::Fast, 4, true);
    let full = fixture.attempt(Mode::Verified, 4, true);
    assert!(fast.record == full.record);
    let cases = [
        (Mode::Fast, 1),
        (Mode::Verified, 4),
        (Mode::Fast, 4),
        (Mode::Verified, 1),
        (Mode::Fast, 0),
        (Mode::Verified, 0),
    ];
    for block in 0..2 {
        for round in 0..26 {
            for j in 0..cases.len() {
                let k = (j + round) % cases.len();
                let (mode, n) = cases[if block == 0 { k } else { cases.len() - 1 - k }];
                let reference = if mode == Mode::Fast { &fast } else { &full };
                let mut elapsed = 0.;
                if n == 0 {
                    for (o, op) in OPS.iter().enumerate() {
                        let one = fixture.attempt_ops(mode, std::slice::from_ref(op), false);
                        assert_eq!(one.terminal, reference.terminal[16 * o..][..16]);
                        elapsed += one.stages[0];
                    }
                } else {
                    let trial = fixture.attempt(mode, n, false);
                    assert_eq!(trial.terminal, reference.terminal[..16 * n]);
                    elapsed = trial.stages[0];
                }
                if round >= 5 {
                    println!("PREPARED,{block},{},{mode:?},{n},{elapsed:.6}", round - 5);
                }
            }
        }
    }
}

// Predict the number of pair IDs inspected using the actual rows
// on this placement. The timed pass carries no counters.
fn row_traffic(faces_a: usize, slots: usize, ids: &[u32], live: &[u32]) {
    let n = ids.len() / 2;
    assert!((1..=1024).contains(&n) && slots <= 4096);
    let stride = n.div_ceil(32);
    let mut coarse = [0u32; 512];
    let mut fine = [[0u32; 32]; 12];
    let mut exact = vec![Vec::new(); slots];
    for (k, p) in ids.as_chunks::<2>().0.iter().enumerate() {
        let c = &live[124 * k..][..124];
        if c[120] == 0 && c[121] == 1 {
            continue;
        }
        for i in [p[0] as usize, faces_a + p[1] as usize] {
            coarse[i % 512] |= 1 << (k / stride);
            fine[i % 12][k / stride] |= 1 << (k % stride);
            exact[i].push(k);
        }
    }
    let mut totals = [0; 3];
    for (i, events) in exact.iter().enumerate() {
        if events.is_empty() {
            continue;
        }
        let mut count = [0usize; 3];
        let mut hits = vec![];
        for k in 0..n {
            if (coarse[i % 512] >> (k / stride)) & 1 == 0 {
                continue;
            }
            count[0] += 1;
            if (fine[i % 12][k / stride] >> (k % stride)) & 1 == 0 {
                continue;
            }
            count[1] += 1;
            let side = usize::from(i >= faces_a);
            let c = &live[124 * k..];
            if ids[2 * k + side] as usize + side * faces_a == i && (c[121] != 1 || c[120] != 0) {
                hits.push(k);
                count[2] += 1;
            }
        }
        assert_eq!(events, &hits);
        if i == 571 {
            println!("ROW_VISITS,571,{count:?}");
        }
        for (a, b) in totals.iter_mut().zip(count) {
            *a += b;
        }
    }
    println!("ROW_VISITS,all,{totals:?}");
}

#[test]
#[ignore = "strict Metal, candidate visits and measured split cost"]
fn row_mask_dense() {
    dense_variants(&[
        ("ranges", "width256", &[]),
        ("masks", "width256", &["fine_cut_ranges"]),
    ]);
}

const PAIR_RANGES: &[&str] = &["width256", "packed_split", "path_split"];
const PAIR_ROW_MASKS: &[&str] = &["width256", "packed_split", "path_split", "fine_cut_ranges"];

#[test]
#[ignore = "strict Metal, isolate the second candidate index on original launch widths"]
fn row_mask_staged() {
    measure(
        [
            ("ranges", Mode::Fast, PAIR_RANGES),
            ("ranges", Mode::Verified, PAIR_RANGES),
            ("masks", Mode::Fast, PAIR_ROW_MASKS),
            ("masks", Mode::Verified, PAIR_ROW_MASKS),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, staged candidate masks across both 128-lane batch layouts"]
fn row_mask_staged_batches() {
    let control = &["width128", "packed_split", "path_split"][..];
    let test = &["width128", "packed_split", "path_split", "fine_cut_ranges"][..];
    for mode in [Mode::Fast, Mode::Verified] {
        println!("ROW_BATCH_MODE,{mode:?}");
        parallel::measure_batches(&[control, test], mode);
    }
}

// Compile both ranked splitters into the same fixed benchmark slot.
// The feature supplied here determines the actual order. All other
// stages and the width are identical within each comparison.
#[test]
#[ignore = "strict Metal, time the same reusable pair with complete and boundary orders"]
fn boundary_cost() {
    let old = &[
        "width256",
        "path_split",
        "packed_split",
        "fine_cut_ranges",
        "ranked_ears",
    ][..];
    let new = &[old, &["boundary_order"]].concat()[..];
    measure(
        [
            ("all", Mode::Fast, old),
            ("all", Mode::Verified, old),
            ("boundary", Mode::Fast, new),
            ("boundary", Mode::Verified, new),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, compare boundary order to complete ranks for every batch"]
fn boundary_batches() {
    let old = &[
        "width128",
        "path_split",
        "packed_split",
        "fine_cut_ranges",
        "ranked_ears",
    ][..];
    let new = &[old, &["boundary_order"]].concat()[..];
    for mode in [Mode::Fast, Mode::Verified] {
        println!("RANK_ORDER,{mode:?}");
        parallel::measure_batches(&[old, new], mode);
    }
}

#[test]
#[ignore = "strict Metal, remove repeated homogeneous plane evaluations"]
fn plane_cost() {
    let base = &["collective256"][..];
    let cache = &["collective256", "bench_keep_planes"][..];
    let table = &["collective256", "bench_keep_planes", "bench_cross_table"][..];
    measure(
        [
            ("all", Mode::Fast, base),
            ("planes", Mode::Fast, cache),
            ("table", Mode::Fast, table),
            ("all", Mode::Verified, base),
            ("planes", Mode::Verified, cache),
            ("table", Mode::Verified, table),
        ],
        &[],
        false,
    );
}
#[test]
#[ignore = "strict Metal, compare exact cut tables and successful outputs in mixed batches"]
fn plane_batches() {
    parallel::measure_batches(
        &[
            &["collective128"],
            &["collective128", "bench_keep_planes"],
            &["collective128", "bench_keep_planes", "bench_cross_table"],
        ],
        Mode::Fast,
    );
}

#[test]
#[ignore = "strict Metal, compare a bounded pending-child stack to the prepared cursor"]
fn stacked_cost() {
    measure(
        [
            (
                "cursor",
                Mode::Fast,
                &["collective256", "bench_ranked_core"][..],
            ),
            (
                "stack4",
                Mode::Fast,
                &[
                    "collective256",
                    "bench_ranked_core",
                    "bench_walk_stack",
                    "bench_walk_small",
                ][..],
            ),
            (
                "stack16",
                Mode::Fast,
                &["collective256", "bench_ranked_core", "bench_walk_stack"][..],
            ),
            (
                "cursor",
                Mode::Verified,
                &["collective256", "bench_ranked_core"][..],
            ),
            (
                "stack16",
                Mode::Verified,
                &["collective256", "bench_ranked_core", "bench_walk_stack"][..],
            ),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, compare pending-child stack orders, budgets and candidate counts"]
fn stacked_batches() {
    parallel::measure_batches(
        &[
            &["collective128", "bench_ranked_core"],
            &[
                "collective128",
                "bench_ranked_core",
                "bench_walk_stack",
                "bench_walk_small",
            ],
            &["collective128", "bench_ranked_core", "bench_walk_stack"],
            &[
                "collective128",
                "bench_ranked_core",
                "bench_walk_stack",
                "bench_walk_overflow",
            ],
        ],
        Mode::Fast,
    );
}

#[test]
#[ignore = "strict Metal, count stack replays independently of timings"]
fn stacked_load() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let (d, q) = test_device(&[]);
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let ids = app::storage(&d, "jobs", &jobs[0].words());
    let mut reference = None;
    for w in ["search64", "search128", "search256"] {
        let search = |flags: &[&str]| {
            let lab = Lab {
                runtime: control(&d, SplitLayout::Wide, Mode::Fast, flags),
                d: d.clone(),
                q: q.clone(),
            };
            let operands = prepare(&lab, &shapes, &jobs);
            let cuts = operands.solid.intersections(&ids, 1, 4096).unwrap();
            let mut e = d.create_command_encoder(&Default::default());
            cuts.encode(&mut e);
            let raw = app::finish(&d, &q, e, &[cuts.reports(), cuts.faces()]);
            assert_eq!(raw[4], 2);
            assert_eq!(raw[5], 989);
            raw
        };
        // Keep the visit count in both reports. Requiring the stack
        // prevents a replay from masking an error in the comparison.
        let mut cursor = search(&[w]);
        assert!(cursor == search(&[w, "bench_walk_stack", "bench_walk_required"]));
        cursor[11] = 0;
        if let Some(ref old) = reference {
            assert!(cursor == *old);
        } else {
            reference = Some(cursor.clone());
        }
        for (depth, flags) in [
            (
                0,
                &[
                    w,
                    "bench_walk_stack",
                    "bench_walk_audit",
                    "bench_walk_overflow",
                ][..],
            ),
            (
                4,
                &[
                    w,
                    "bench_walk_stack",
                    "bench_walk_audit",
                    "bench_walk_small",
                ][..],
            ),
            (16, &[w, "bench_walk_stack", "bench_walk_audit"][..]),
        ] {
            let mut raw = search(flags);
            let audit = std::mem::take(&mut raw[11]);
            let lanes = w.strip_prefix("search").unwrap().parse::<u32>().unwrap();
            assert_eq!(audit >> 16, lanes);
            let replays = audit & 65535;
            assert!(replays <= lanes);
            println!("STACK_LOAD,{w},{depth},{replays}");
            if depth == 0 {
                assert_ne!(replays, 0);
            } else if depth == 16 {
                assert_eq!(replays, 0);
            }
            assert!(raw == cursor);
        }
    }
}

#[test]
#[ignore = "strict Metal, per-sign versus shared plane guard at two exact thresholds"]
fn span_cost() {
    let base = &["collective256", "bench_ranked_core"][..];
    let a = &[base, &["bench_narrow", "bench_narrow19"]].concat()[..];
    let b = &[base, &["bench_narrow"]].concat()[..];
    let c = &[b, &["bench_narrow_pair"]].concat()[..];
    let d = &[a, &["bench_narrow_pair"]].concat()[..];
    let g = &[b, &["bench_narrow_guard"]].concat()[..];
    let h = &[c, &["bench_narrow_guard"]].concat()[..];
    measure(
        [
            ("wide", Mode::Fast, base),
            ("local19", Mode::Fast, a),
            ("local20", Mode::Fast, b),
            ("pair19", Mode::Fast, d),
            ("pair20", Mode::Fast, c),
            ("guard", Mode::Fast, g),
            ("guardpair", Mode::Fast, h),
            ("wide", Mode::Verified, base),
            ("local19", Mode::Verified, a),
            ("local20", Mode::Verified, b),
            ("pair19", Mode::Verified, d),
            ("pair20", Mode::Verified, c),
            ("guard", Mode::Verified, g),
            ("guardpair", Mode::Verified, h),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, verify exact width dispatch on every active row and refusal"]
fn span_batches() {
    let base = &["collective128", "bench_ranked_core"][..];
    let a = &[base, &["bench_narrow", "bench_narrow19"]].concat()[..];
    let b = &[base, &["bench_narrow"]].concat()[..];
    let c = &[b, &["bench_narrow_pair"]].concat()[..];
    let d = &[a, &["bench_narrow_pair"]].concat()[..];
    for mode in [Mode::Fast, Mode::Verified] {
        println!("RANK_ORDER,{mode:?}");
        parallel::measure_batches(&[base, a, b, c, d], mode);
    }
}

// Stop at successive points in one compiled ranked split. The
// returned report is deliberately unusable, even on a complete run.
#[test]
#[ignore = "strict Metal, time 571 and the full split with boundary order"]
fn ranked_stops() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let (d, q) = test_device(&[]);
    let timer = Timer::new(&d);
    let layout = SplitLayout::Wide;
    let flags = &[
        "width256",
        "packed_split",
        "fine_cut_ranges",
        "path_split",
        "ranked_ears",
        "boundary_order",
        "bench_split_subset",
        "bench_ranked_cost",
        "bench_shared_trace",
    ];
    let lab = Lab {
        runtime: control(&d, layout, Mode::Fast, flags),
        d,
        q,
    };
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let job = PairJob::new(0, 1, 1, 1);
    let ids = app::storage(&lab.d, "job", &job.words());
    let src = prepare(&lab, &shapes, &[job]);
    let cuts = src.solid.intersections(&ids, 1, src.candidates).unwrap();
    // The fixed benchmark slot is keyed by Lexicographic. Its replacement
    // above compiles only the ranked first walk and production retry.
    let split = cuts
        .corefine_with_options(
            src.slots,
            BooleanOptions {
                triangulation: BooleanTriangulation::Lexicographic,
                effort: 0.,
                layout: Some(layout),
                ..Default::default()
            },
        )
        .unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    cuts.encode(&mut e);
    assert_eq!(app::finish(&lab.d, &lab.q, e, &[cuts.reports()])[4], 2);
    let cases = [
        ("all", 0u32),
        ("only", 572),
        ("others", 0x8000_0000 | 572),
        ("empty", 0x07ff_ffff),
    ];
    let stride = layout.face_bytes() as usize / 4;
    for round in 0..18 {
        for step in 0..36 {
            let id = (step + round) % 36;
            let id = if round < 9 { id } else { 35 - id };
            let (name, subset) = cases[id % 4];
            let stop = (id / 4) as u32;
            let request = subset | (stop << 27);
            if round == 0 {
                lab.q
                    .write_buffer(split.faces(), 0, &vec![0xff; split.faces().size() as usize]);
            }
            lab.q
                .write_buffer(cuts.reports(), 44, bytemuck::bytes_of(&request));
            let start = timer.start();
            let mut e = lab.d.create_command_encoder(&Default::default());
            let report = split.benchmark_split(&mut e);
            let words = app::finish(&lab.d, &lab.q, e, &[report]);
            let timing = timer.stop(&lab, start, true);
            assert_eq!(words[4], 5);
            assert_eq!(&words[9..11], &[0, 0]);
            if round % 9 != 0 {
                println!("RANK_STOP,{name},{stop},{round},{:.6}", timing.split);
            }
            if round == 0 {
                let raw = read(&lab, &[split.faces()]);
                for (i, row) in raw.chunks_exact(stride).enumerate() {
                    let live = match name {
                        "all" => true,
                        "others" => i != 571,
                        "only" => i == 571,
                        _ => false,
                    };
                    if !live {
                        assert!(row.iter().all(|&w| w == u32::MAX));
                        continue;
                    }
                    assert_eq!(row[stride - 2], 1, "{name}, stop {stop}, row {i}");
                    if i == 571 {
                        assert_eq!(row[stride - 4], 31);
                        if (5..=7).contains(&stop) {
                            assert_eq!(row[stride - 1], 53);
                        }
                        if stop == 0 || stop == 8 {
                            assert_eq!(row[stride - 3], 53);
                            assert_eq!(row[stride - 1], 1);
                        }
                    }
                }
            }
        }
    }
}

// The accelerated contact verifier can be tested independently of
// candidate construction, ray classification and the public schedule.
#[test]
#[ignore = "strict Metal, only change the accumulator width in contact verification"]
fn contact_width_cost() {
    let base = &["collective256", "bench_ranked_core"][..];
    let guarded = &[base, &["local_contact_signs"]].concat()[..];
    measure(
        [
            ("reference", Mode::Verified, base),
            ("guarded", Mode::Verified, guarded),
            // The masked stale-epoch control needs a Fast pipeline.
            ("current", Mode::Fast, base),
            ("guarded", Mode::Verified, guarded),
            ("reference", Mode::Verified, base),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, contact guard parity across every prepared job"]
fn contact_width_batches() {
    let base = &["collective128", "bench_ranked_core"][..];
    let guarded = &[base, &["local_contact_signs"]].concat()[..];
    println!("RANK_ORDER,Verified");
    parallel::measure_batches(&[base, guarded], Mode::Verified);
}

#[test]
#[ignore = "strict Metal, measure staged split at 256 lanes, changing only clipping for dense rows"]
fn team_split() {
    let base = &[
        "width256",
        "path_split",
        "packed_split",
        "fine_cut_ranges",
        "ranked_ears",
        "boundary_order",
    ][..];
    let subgroup = &[base, &["subgroups"]].concat()[..];
    let dense = &[subgroup, &["bench_team_ears"]].concat()[..];
    let medium = &[dense, &["bench_team_medium"]].concat()[..];
    let many = &[dense, &["bench_team_small"]].concat()[..];
    let rounds = &[many, &["bench_team_rounds"]].concat()[..];
    let claim = &[many, &["bench_team_claim"]].concat()[..];
    measure(
        [
            ("portable", Mode::Fast, base),
            ("subgroups", Mode::Fast, subgroup),
            ("dense", Mode::Fast, dense),
            ("medium", Mode::Fast, medium),
            ("fixed", Mode::Fast, many),
            ("rounds", Mode::Fast, rounds),
            ("claim", Mode::Fast, claim),
            ("portable", Mode::Verified, base),
            ("dense", Mode::Verified, dense),
            ("medium", Mode::Verified, medium),
        ],
        &[],
        false,
    );
}
