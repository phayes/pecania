//! One diagnostic row per source face. Trace the split stage alone, before
//! verification. Never consume an unverified fragment as geometry.
use super::{PairJob, PairReport, PairStatus, R, RefinementReport, app, placements, prepare, sat};
use mopmesh::{
    wgpu,
    workgroup::gpu::{Intersections, Refinement},
};
use std::collections::BTreeSet;
use workgroup::config::WorkgroupConfig;

pub(super) fn sizes(pair: PairReport, n: usize, a: usize, ids: &[u32], cuts: &[u32]) -> Vec<usize> {
    let mut sets = vec![BTreeSet::new(); n];
    for k in pair.base as usize..(pair.base + pair.count) as usize {
        let faces = [ids[2 * k] as usize, a + ids[2 * k + 1] as usize];
        let row = &cuts[k * 124..][..124];
        for v in row[..120]
            .as_chunks::<20>()
            .0
            .iter()
            .take(row[120] as usize)
        {
            for side in 0..2 {
                if v[16 + side].count_ones() > 1 {
                    sets[faces[side]].insert([v[18], v[19]]);
                }
            }
        }
    }
    sets.iter().map(|s| 3 + s.len()).collect()
}

fn split_kernel(lab: &super::Lab, flags: &[&str]) -> app::Kernel {
    let code = super::super::super::super::variants(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
        "kernels::prepared_corefine",
        flags,
    );
    let ir = naga::front::wgsl::parse_str(&code)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&ir)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
    let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("diagnose splits"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    app::Kernel::new(
        &lab.d,
        &module,
        "prepared_corefine",
        Some(WorkgroupConfig::linear(64).with_scratch_words(64)),
    )
}

fn bind(
    kernel: &app::Kernel,
    src: &crate::trials::Operands,
    cuts: &Intersections,
    split: &Refinement,
) -> app::Pass {
    let s = src.solid.surface();
    kernel.bind(&[
        (0, s.descriptors()),
        (1, s.triangles()),
        (2, s.features().unwrap()),
        (3, cuts.reports()),
        (4, cuts.faces()),
        (5, cuts.cuts()),
        (6, split.faces()),
        (7, split.reports()),
    ])
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn split_faults() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let lab = super::super::super::Experiment::new().lab;
    assert!(mopmesh::geometry_pipeline_options(&[]).metal_strict_math);
    let mut flags = vec!["bench_split_trace"];
    let search = std::env::var_os("MOPMESH_RETILE").is_some();
    if search {
        flags.push("bench_retile");
    }
    if std::env::var_os("MOPMESH_LEX").is_some() {
        flags.push("bench_lex_split");
    }
    let kernel = split_kernel(&lab, &flags);
    assert_eq!(Refinement::FACE_BYTES, 368 * 4);
    assert_eq!(Intersections::CUT_BYTES, 124 * 4);
    println!(
        "TRACE,a,b,extent,axis,pair,split,first,max_vertices,dense,round,duplicate,parent,thin,flat,flipped,orientation,other,forced,elective"
    );
    placements(|shapes, tags| {
        if !tags[0].contains(",3,") {
            return;
        }
        let jobs: Vec<_> = (1..shapes.len() as u32)
            .map(|b| PairJob::new(0, b, 1, 1))
            .collect();
        let src = prepare(&lab, shapes, &jobs);
        let cap = shapes[1..]
            .iter()
            .map(|b| sat::contacts(&shapes[0], b).0)
            .max()
            .unwrap()
            .max(1);
        let rows = app::storage(
            &lab.d,
            "pair jobs",
            &jobs.iter().map(|j| j.words()).collect::<Vec<_>>(),
        );
        let count = jobs.len() as u32;
        let cuts = src.solid.intersections(&rows, count, cap).unwrap();
        let split = cuts.corefine(src.slots).unwrap();
        let mut e = lab.d.create_command_encoder(&Default::default());
        cuts.encode(&mut e);
        bind(&kernel, &src, &cuts, &split).encode(&mut e, count);
        let raw = app::finish(
            &lab.d,
            &lab.q,
            e,
            &[
                cuts.reports(),
                split.reports(),
                cuts.faces(),
                cuts.cuts(),
                split.faces(),
            ],
        );
        let (pairs, rest) = raw.split_at(16 * jobs.len());
        let (reports, rest) = rest.split_at(16 * jobs.len());
        let (ids, rest) = rest.split_at(2 * cap as usize * jobs.len());
        let (cuts, faces) = rest.split_at(124 * cap as usize * jobs.len());
        for (i, tag) in tags.iter().enumerate() {
            let pair =
                PairReport::from_bytes(bytemuck::cast_slice(&pairs[16 * i..][..16])).unwrap();
            let r = RefinementReport::from_bytes(bytemuck::cast_slice(&reports[16 * i..][..16]))
                .unwrap();
            assert_eq!((pair.job, r.job), (jobs[i], jobs[i]));
            let mut counts = [0u32; 11];
            let mut reasons = [0u32; 5];
            let mut first = String::new();
            let mut largest = 0;
            if pair.status == PairStatus::Intersections {
                let a = shapes[0].faces.len();
                let n = a + shapes[i + 1].faces.len();
                let sizes = sizes(pair, n, a, ids, cuts);
                largest = *sizes.iter().max().unwrap();
                if matches!(r.status, R::Split | R::Failed) {
                    for (f, size) in sizes.into_iter().enumerate() {
                        let row = &faces[368 * (r.base as usize + f)..][..368];
                        // An invalid constraint may abort collection before
                        // the first occurrence of the 25th key.
                        if row[366] != 3 {
                            assert_eq!(row[366] == 2, size > 24);
                        }
                        let index = match row[366] {
                            1 => {
                                assert_eq!(row[364] as usize, size);
                                if search && row[367] == 1 {
                                    reasons[0] += 1;
                                }
                                continue;
                            }
                            2 => 0,
                            4 if (1..=7).contains(&(row[367] & 255)) => {
                                // Materialization and parent orientation fail before search.
                                if search && (row[367] & 255) >= 4 {
                                    assert!(
                                        (2..=5).contains(&row[364]),
                                        "unexpected search or recheck failure at {tag} face {f}: {}",
                                        row[364]
                                    );
                                    reasons[row[364] as usize - 1] += 1;
                                }
                                counts[9] += (row[367] >> 8) & 255;
                                counts[10] += row[367] >> 16;
                                (row[367] & 255) as usize
                            }
                            3 | 5 => 8,
                            _ => panic!("unrecognized trace {}", row[366]),
                        };
                        if first.is_empty() {
                            assert_eq!(r.failure.unwrap().0 as usize, f);
                            first = [
                                "dense",
                                "round",
                                "duplicate",
                                "parent",
                                "thin",
                                "flat",
                                "flipped",
                                "orientation",
                                "other",
                            ][index]
                                .into();
                        }
                        counts[index] += 1;
                    }
                    assert_eq!(first.is_empty(), r.status == R::Split);
                }
            }
            let counts = counts.map(|n| n.to_string()).join(",");
            if search {
                let summary = reasons.map(|n| n.to_string()).join(",");
                println!("SEARCH,{tag},{summary}");
            }
            println!(
                "TRACE,{tag},{:?},{:?},{first},{largest},{counts}",
                pair.status, r.status
            );
        }
    });
}

// Isolate candidate lookup from the later passes. Read both complete
// buffers once per job before timing. Neither path publishes geometry.
#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn candidate_blocks() {
    use super::super::super::super::Timer;
    use mopmesh::workgroup::gpu::benchmark;
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let lab = super::super::super::Experiment::new().lab;
    let timer = Timer::new(&lab.d);
    let kernels = [
        split_kernel(&lab, &["bench_linear_scan"]),
        split_kernel(&lab, &[]),
    ];
    let repeats = std::env::var("MOPMESH_BLOCKS").map_or(0, |x| x.parse::<usize>().unwrap());
    println!("BLOCKS,a,b,extent,axis,candidates,faces,split,round,mode,ms");
    placements(|shapes, tags| {
        if !tags[0].contains(",3,") || tags.len() != 3 {
            return;
        }
        for (tag, b) in tags.iter().zip(&shapes[1..]) {
            let a = &shapes[0];
            let (n, contacts, _) = sat::contacts(a, b);
            if contacts == 0 {
                continue;
            }
            let job = PairJob::new(0, 1, 1, 1);
            let src = prepare(&lab, &[a.clone(), b.clone()], &[job]);
            let jobs = app::storage(&lab.d, "job", &job.words());
            let cuts = src.solid.intersections(&jobs, 1, n).unwrap();
            let mut e = lab.d.create_command_encoder(&Default::default());
            cuts.encode(&mut e);
            let pair = app::finish(&lab.d, &lab.q, e, &[cuts.reports()]);
            let pair = PairReport::from_bytes(bytemuck::cast_slice(&pair)).unwrap();
            if pair.status != PairStatus::Intersections {
                continue;
            }
            assert_eq!(pair.count, n);
            let passes = kernels.each_ref().map(|kernel| {
                let split = cuts.corefine(src.slots).unwrap();
                let pass = bind(kernel, &src, &cuts, &split);
                (pass, split)
            });
            let data = passes.each_ref().map(|(pass, split)| {
                let mut e = lab.d.create_command_encoder(&Default::default());
                pass.encode(&mut e, 1u32);
                app::finish(&lab.d, &lab.q, e, &[split.reports(), split.faces()])
            });
            assert!(data[0] == data[1], "different split bytes at {tag}");
            let report =
                RefinementReport::from_bytes(bytemuck::cast_slice(&data[0][..16])).unwrap();
            assert!(matches!(report.status, R::Split | R::Failed));
            println!("IDENTICAL,{tag},{n},{},{:?}", src.slots, report.status);
            for round in 0..repeats {
                for j in 0..2 {
                    let mode = (round % 2) ^ j;
                    let (pass, split) = &passes[mode];
                    let start = timer.start();
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    pass.dispatch(&mut benchmark::pass(&mut e, "prepared_corefine"), 1u32);
                    let raw = app::finish(&lab.d, &lab.q, e, &[split.reports()]);
                    let sample = timer.stop(&lab, start, true);
                    assert_eq!(raw, &data[0][..16]);
                    println!(
                        "BLOCKS,{tag},{n},{},{:?},{round},{mode},{:.6}",
                        src.slots, report.status, sample.split
                    );
                }
            }
        }
    });
}

#[test]
#[ignore = "opt-in corpus, exact transverse ring sizes before f32 export"]
fn ring_widths() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = super::differences::corpus_cases();
    assert_eq!(cases.len(), 134);
    let data = cases
        .iter()
        .map(|(name, meshes, _)| {
            let faces = sat::cut_rings::inspect(meshes);
            for f in &faces {
                println!(
                    "RING_SIZE,{name},{},{},{},{},{},{},{},{:?}",
                    f.side, f.row, f.width, f.boundary, f.rings, f.peak[0], f.peak[1], f.islands
                );
            }
            faces
        })
        .collect::<Vec<_>>();
    for (original, total, placements, closed) in [(24, 105, 41, 9), (32, 40, 19, 7)] {
        let oversized = data
            .iter()
            .map(|batch| {
                batch
                    .iter()
                    .filter(|f| f.width > original)
                    .collect::<Vec<_>>()
            })
            .filter(|batch| !batch.is_empty())
            .collect::<Vec<_>>();
        assert_eq!(oversized.len(), placements);
        assert_eq!(oversized.iter().map(Vec::len).sum::<usize>(), total);
        assert_eq!(
            oversized
                .iter()
                .flatten()
                .filter(|f| !f.islands.is_empty())
                .count(),
            closed
        );
        for bound in [24, 32, 48, 64, 80, 112] {
            let mut complete = 0;
            let mut single = [0; 4];
            for rows in &oversized {
                if rows.iter().any(|f| !f.islands.is_empty()) {
                    continue;
                }
                complete += usize::from(rows.iter().all(|f| f.peak.iter().all(|&n| n <= bound)));
                for (count, inside) in single.iter_mut().zip([
                    [false, true],
                    [true, false],
                    [true, true],
                    [false, false],
                ]) {
                    *count += usize::from(
                        rows.iter()
                            .all(|f| f.peak[usize::from(inside[f.side])] <= bound),
                    );
                }
            }
            println!("RING_FIT,{original},{bound},{placements},{complete},{single:?}");
        }
    }
}
