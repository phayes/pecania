//! Untimed real-mesh routing study. Source preparation is opt-in and
//! offline with respect to cargo. See docs/boolean_corpus.md.
use super::{
    Attempt, Lab, Op, PairJob, PairReport, PairStatus, R, RefinementReport, Row, S, Schedule,
    SeamStatus, Shape, app, collision, prepare, rounds, sat, shared, whole,
};
use mopmesh::workgroup::{SolidReport, SolidStatus};
use std::path::Path;

#[path = "corpus/boundary.rs"]
mod boundary;
#[path = "corpus/design.rs"]
mod design;
#[path = "corpus/diagonals.rs"]
mod diagonals;
#[path = "corpus/differences.rs"]
mod differences;
#[path = "corpus/drift.rs"]
mod drift;
#[path = "corpus/effort.rs"]
mod effort;
#[path = "corpus/retry.rs"]
mod retry;
#[path = "corpus/trace.rs"]
mod trace;
#[path = "corpus/width.rs"]
mod width;

struct Model {
    name: &'static str,
    xyz: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    extent: [f64; 3],
}

impl Model {
    // The fixture generator writes plain triangular OFF, without attributes.
    fn read(dir: &Path, name: &'static str) -> Self {
        let text = std::fs::read_to_string(dir.join(format!("{name}.off"))).unwrap();
        // Lightweight fingerprint in the run log. The preparation script
        // pins both downloads and generated fixtures with SHA-256.
        let hash = text.bytes().fold(0xcbf29ce484222325u64, |a, b| {
            (a ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        println!("MODEL,{name},{hash:016x}");
        let mut fields = text.split_whitespace();
        assert_eq!(fields.next(), Some("OFF"));
        let mut number = || fields.next().unwrap().parse::<usize>().unwrap();
        let (nv, nf, _) = (number(), number(), number());
        assert!((4..=1000).contains(&nv) && (4..=1500).contains(&nf));
        let mut xyz: Vec<[f64; 3]> = (0..nv)
            .map(|_| std::array::from_fn(|_| fields.next().unwrap().parse().unwrap()))
            .collect();
        let mut faces = Vec::with_capacity(nf);
        for _ in 0..nf {
            assert_eq!(fields.next(), Some("3"));
            faces.push(std::array::from_fn(|_| {
                let v = fields.next().unwrap().parse::<u32>().unwrap();
                assert!(v < nv as u32);
                v
            }));
        }
        assert!(fields.next().is_none());
        // Center the bounds and give the longest axis extent one.
        let mut lo = xyz[0];
        let mut hi = lo;
        for p in &xyz {
            for k in 0..3 {
                assert!(p[k].is_finite());
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let size = [0, 1, 2].map(|k| hi[k] - lo[k]);
        let longest = size.into_iter().fold(0., f64::max);
        assert!(longest > 0.);
        for p in &mut xyz {
            for k in 0..3 {
                p[k] = (p[k] - (hi[k] + lo[k]) * 0.5) / longest;
            }
        }
        Self {
            name,
            xyz,
            faces,
            extent: size.map(|x| x / longest),
        }
    }

    fn place(&self, size: f64, delta: [f64; 3]) -> Shape {
        // Round the model and translation separately. All placements
        // then have identical edge vectors, even for very thin teeth.
        // Halving the entire frame for the smaller run is exact in f32.
        let grid = if size == 3. { 1048576. } else { 2097152. };
        let origin = delta.map(|d| 4. * size + (d * grid).round_ties_even() / grid);
        let xyz = self
            .xyz
            .iter()
            .map(|p| {
                let [x, y, z] = [0, 1, 2].map(|k| {
                    let x = origin[k] + (p[k] * size * grid).round_ties_even() / grid;
                    assert_eq!(f64::from(x as f32), x);
                    x as f32
                });
                [x, y, z, 1.]
            })
            .collect();
        Shape {
            xyz,
            faces: self.faces.clone(),
        }
    }
}

// Keep the first attempt distinct from the outcome of exact fallback.
// Capacity, precision and topology refusals are not collision witnesses.
fn route(
    row: &Row,
    first: PairReport,
    verdict: RefinementReport,
    retry: PairReport,
) -> &'static str {
    let job = row.output.job;
    assert_eq!((first.job, verdict.job, retry.job), (job, job, job));
    let matched = row.seam.status == SeamStatus::Matched;
    let original = row.seam.candidates;
    if retry.status != PairStatus::Resource {
        assert!(!matched && verdict.status != R::Verified);
        assert_eq!(retry.count, original);
        // The filter can also refuse before submitting any residual cuts.
        return if first.status == PairStatus::Resource {
            "filter_refusal"
        } else {
            assert!(first.count < original);
            "retry"
        };
    }
    if first.status == PairStatus::Resource {
        assert!(matched);
        assert_eq!(verdict.status, R::NoPair);
        return "weld";
    }
    if first.count < original {
        assert!(matched && first.count > 0);
        assert_eq!(verdict.status, R::Verified);
        return "partial";
    }
    assert!(!matched);
    assert_eq!(first.count, original);
    assert_eq!(verdict.status, row.fallback.status);
    "cut"
}

fn run(lab: &Lab, passes: &shared::Passes, shapes: &[Shape], tags: &[String], turns: &[u32]) {
    // Reuse the A capture for the three different translations of B.
    let jobs: Vec<_> = (1..shapes.len() as u32)
        .map(|b| PairJob::new(0, b, 1, 1))
        .collect();
    assert_eq!(jobs.len(), tags.len());
    let stats = check_inputs(shapes);
    let mut src = prepare(lab, shapes, &jobs);
    let e = lab.d.create_command_encoder(&Default::default());
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[src.solid.reports(), src.solid.surface().descriptors()],
    );
    let (solids, surfaces) = raw.split_at(8 * shapes.len());
    let states: Vec<_> = solids
        .as_chunks::<8>()
        .0
        .iter()
        .enumerate()
        .map(|(i, words)| {
            let solid = SolidReport::from_bytes(bytemuck::cast_slice(words)).unwrap();
            if solid.status != SolidStatus::Solid {
                let surface = mopmesh::workgroup::PreparedReport::from_bytes(bytemuck::cast_slice(
                    &surfaces[16 * i..][..16],
                ))
                .unwrap();
                eprintln!("Rejected capture {i} in {tags:?} {surface:?} {solid:?}");
            }
            solid.status
        })
        .collect();
    // Reserve enough space for the largest independent box count.
    // The GPU still discovers its own candidate list.
    src.candidates = stats.iter().map(|t| t.0).max().unwrap().max(1);
    // Ordinary direct Boolean without any seam stages. Use identical
    // prepared inputs, job order, cut capacity and output allocation.
    let direct = lab.run(&src, Op::Difference, src.slots + 1400, false);
    assert_eq!(direct.len(), jobs.len());
    for &turn in turns {
        let mut policy = whole::policy();
        policy.max_normal_change_degrees = turn as f32;
        let attempt = Attempt::shared(lab, &src, &jobs, policy, passes);
        let rows = attempt.run(lab, &src, &jobs, Op::Difference);
        assert_eq!(rows.len(), jobs.len());
        let Schedule::Shared(work) = &attempt.extra else {
            unreachable!()
        };
        let diagnostics = work.diagnostics(lab);
        let proposals = std::env::var_os("MOPMESH_MATCH_TRACE").map(|_| {
            let e = lab.d.create_command_encoder(&Default::default());
            app::finish(&lab.d, &lab.q, e, &[attempt.plan.benchmark_proposal()])
        });
        for (i, row) in rows.iter().enumerate() {
            row.audit();
            let (boxes, contacts, strips) = stats[i];
            let (first, verdict, retry) = diagnostics[i];
            let (sa, sb) = (states[0], states[i + 1]);
            let path = if sa != SolidStatus::Solid || sb != SolidStatus::Solid {
                assert_ne!(row.output.status, S::Valid);
                assert!(matches!(
                    first.status,
                    PairStatus::Stale | PairStatus::NotSolid
                ));
                "input_refusal"
            } else if first.status == PairStatus::VisitLimit {
                assert_ne!(row.output.status, S::Valid);
                "visit_limit"
            } else {
                assert_eq!(row.seam.candidates, boxes, "{tags:?} {first:?}");
                assert!(row.seam.contacts <= contacts);
                route(row, first, verdict, retry)
            };
            let reference = &direct[i];
            if let Some(data) = &proposals {
                let proposal = &data[16 * i..][..16];
                assert_eq!(proposal[6], row.seam.contacts);
                let gate = if proposal[0] == 0 {
                    // Successful proposals retain the missing-face count.
                    if proposal[15] == 0 {
                        "whole"
                    } else {
                        "partial"
                    }
                } else {
                    [
                        "input_or_limit",
                        "contact",
                        "ring",
                        "pair_count",
                        "projection",
                        "chain",
                        "interval",
                        "allocation",
                        "staging",
                    ][proposal[15] as usize]
                };
                if tags[i].starts_with("control,") {
                    assert_eq!(gate, "partial");
                }
                println!(
                    "PROPOSAL,{},{turn},{gate},{},{:?},{path}",
                    tags[i], proposal[7], row.seam.status
                );
            }
            if row.seam.status != SeamStatus::Matched {
                assert_eq!(reference.boolean.status, row.output.status);
                assert_eq!(reference.split.status, row.fallback.status);
                assert_eq!(
                    reference.split.failure.map(|f| f.1),
                    row.fallback.failure.map(|f| f.1)
                );
                assert_eq!(reference.shape.faces, row.faces);
                assert!(
                    reference
                        .shape
                        .xyz
                        .iter()
                        .map(|p| p.map(f32::to_bits))
                        .eq(row.positions.iter().copied())
                );
            } else if reference.boolean.status == S::Valid {
                sat::check(&reference.shape);
            }
            if tags[i].starts_with("control,") {
                assert_eq!(
                    path,
                    if tags[i].contains("collision") {
                        "retry"
                    } else {
                        "partial"
                    }
                );
                assert_eq!(row.output.status, S::Valid);
                if path == "retry" {
                    assert_eq!(
                        verdict.failure.unwrap().1,
                        mopmesh::workgroup::RefinementFault::Intersection
                    );
                    assert_eq!(row.fallback.status, R::Verified);
                }
            }
            let error = |r: RefinementReport| {
                r.failure
                    .map_or_else(String::new, |(_, e)| format!("{e:?}"))
            };
            println!(
                "CORPUS,{},{turn},{},{},{sa:?},{sb:?},{boxes},{contacts},{strips},{},{:?},{},{},{path},{:?},{},{:?},{},{:?},{:?},{},{:?},{:?},{},{:?}",
                tags[i],
                shapes[0].xyz.len(),
                shapes[i + 1].xyz.len(),
                row.seam.contacts,
                row.seam.status,
                row.seam.paired,
                row.seam.changed_faces,
                first.status,
                first.count,
                verdict.status,
                error(verdict),
                retry.status,
                row.fallback.status,
                error(row.fallback),
                row.labels.status,
                row.output.status,
                row.faces.len(),
                reference.boolean.status
            );
        }
    }
}

fn check_inputs(shapes: &[Shape]) -> Vec<(u32, u32, u32)> {
    for s in shapes {
        sat::check(s);
    }
    shapes[1..]
        .iter()
        .map(|b| sat::contacts(&shapes[0], b))
        .collect()
}

fn placements(mut visit: impl FnMut(&[Shape], &[String])) {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS") else {
        eprintln!("Skipping real meshes. See docs/boolean_corpus.md to set MOPMESH_CORPUS.");
        return;
    };
    let dir = Path::new(&root);
    let names = [
        "bunny", "teapot", "spot", "bob", "blub", "oloid", "cable", "holder", "roller", "gear",
        "grille", "spacer",
    ];
    let research = std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1");
    let models: Vec<_> = names
        .into_iter()
        .filter(|&n| n != "bunny" || research)
        .map(|n| Model::read(dir, n))
        .collect();
    for (i, a) in models.iter().enumerate() {
        // Near copies are a separate stress case, not a proxy for
        // translating an unrelated second mesh.
        let own = [a.place(3., [0.; 3]), a.place(3., [0.037, 0.031, 0.019])];
        visit(&own, &[format!("{0},{0},3,copy", a.name)]);
        for b in &models[i + 1..] {
            for size in [3., 1.5] {
                let mut shapes = vec![a.place(size, [0.; 3])];
                let mut tags = Vec::new();
                let mut offset = [0.47, 0.043, -0.029];
                for axis in ["x", "y", "z"] {
                    let delta =
                        [0, 1, 2].map(|k| offset[k] * size * (a.extent[k] + b.extent[k]) * 0.5);
                    shapes.push(b.place(size, delta));
                    tags.push(format!("{},{},{size},{axis}", a.name, b.name));
                    offset.rotate_right(1);
                }
                visit(&shapes, &tags);
            }
        }
    }
}

#[test]
#[ignore = "opt-in real meshes, CPU only"]
fn cpu_inputs() {
    placements(|shapes, tags| {
        for (tag, (boxes, contacts, strips)) in tags.iter().zip(check_inputs(shapes)) {
            println!("INPUT,{tag},{boxes},{contacts},{strips}");
        }
    });
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn real_meshes() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        eprintln!("Skipping real meshes. See docs/boolean_corpus.md to set MOPMESH_CORPUS.");
        return;
    }
    let mut lab = super::super::Experiment::new().lab;
    let passes = shared::Passes::new(&lab.d);
    let mut flags = vec!["bench_loops"];
    if std::env::var_os("MOPMESH_MATCH_TRACE").is_some() {
        flags.push("bench_match_trace");
    }
    lab.runtime = whole::variant(&lab.d, &flags, None);
    println!(
        "CORPUS,a,b,extent,axis,turn,vertices_a,vertices_b,solid_a,solid_b,candidates,contacts,strips,observed,seam,paired,changed,route,cut,cut_pairs,first_split,first_fault,retry_cut,fallback,fallback_fault,labels,output,faces,direct"
    );
    run(
        &lab,
        &passes,
        &rounds::two_loops(4),
        &["control,partial,0,-".into()],
        &[10],
    );
    run(
        &lab,
        &passes,
        &collision(),
        &["control,collision,0,-".into()],
        &[10],
    );
    let mut cases = 2;
    placements(|shapes, tags| {
        run(&lab, &passes, shapes, tags, &[0, 30]);
        cases += 2 * tags.len();
    });
    println!("CORPUS_COMPLETE,{cases}");
}
