//! Compare diagonal repair, wider face rows or candidate lookup.
//! Change the downstream shaders only when the face layout changes.
use super::super::super::super::{Timer, variants};
use super::differences::{
    controls, corpus_cases, difference, for_batches, measure, same_mesh, singleton,
};
use super::{Lab, Op, R, S, Shape, sat};
use crate::trials::{Output, volume};
use mopmesh::workgroup::{
    RefinementFault, SplitPolicy,
    gpu::{Runtime, benchmark},
};

pub(super) fn splitter(lab: &Lab, flag: &str) -> Runtime {
    split_flags(lab, &[flag])
}

fn split_flags(lab: &Lab, flags: &[&str]) -> Runtime {
    let code = variants(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
        "kernels::prepared_corefine",
        flags,
    );
    benchmark::split_experiment(&lab.d, &code).unwrap()
}

#[test]
fn splitter_matches_production_source() {
    // build.rs resolves from the crate root. The experimental resolver
    // starts in shaders/. Compare complete declarations after removing
    // the extra module prefix and allowing for linker emission order.
    let linked = variants(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
        "kernels::prepared_corefine",
        &[],
    );
    let built = include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_corefine.wgsl"));
    let declarations = |source: &str| {
        let unit = source.parse::<wesl::syntax::TranslationUnit>().unwrap();
        assert!(unit.imports.is_empty() && unit.global_directives.is_empty());
        let mut items: Vec<_> = unit
            .global_declarations
            .iter()
            .map(ToString::to_string)
            .collect();
        items.sort_unstable();
        items
    };
    let expected = declarations(&built.replace("package_shaders_", "package_"));
    let actual = declarations(&linked);
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(&expected) {
        assert_eq!(a, b);
    }
}

#[test]
#[ignore = "strict Metal, generated solids"]
fn bent_cut() {
    check_bent_cut(&[]);
}

#[test]
#[ignore = "strict Metal, force whole-face search without greedy repair"]
fn retile_bent_cut() {
    check_bent_cut(&["bench_lex_split", "bench_retile"]);
}

#[test]
#[ignore = "strict Metal, force search undo and step limit"]
fn rollback_bent_cut() {
    check_bent_cut(&["bench_lex_split", "bench_retile", "bench_retile_undo"]);
}

fn check_bent_cut(search: &[&str]) {
    let mut lab = Lab::new();
    let production = lab.runtime.clone();
    let slab = Shape::default().block([8., 8., 8.], [16., 16., 12.], false);
    // The cutter crosses the slab halfway up its height. A small
    // displacement of its upper front corner bends one cut chain.
    // On that side the displacement at normalized (x,z) is
    // bump * max(0,x+z-1). Integrate over x=0..1,z=0..1/2 and
    // multiply by the side area 8. The lost volume is bump / 6.
    let bump = 1. / 8192.;
    let mut cutter = Shape::default().block([9., 9., 10.], [11., 11., 14.], false);
    cutter.xyz[5][1] += bump;
    let overlap = 8. - f64::from(bump) / 6.;
    let va = volume(&slab);
    let vb = volume(&cutter);
    let expected = [va + vb - overlap, overlap, va - overlap, vb - overlap];
    let mut shapes = vec![slab, cutter];
    let jobs = [(0, 1), (1, 0)];
    lab.runtime = splitter(&lab, "bench_lex_split");
    let src = lab.operands(&shapes, &jobs, 144);
    for r in lab.run(&src, Op::Difference, 96, true) {
        assert_eq!(r.split.failure.unwrap().1, RefinementFault::Precision);
        assert!(r.shape.faces.is_empty());
    }
    if search.contains(&"bench_retile_undo") {
        lab.runtime = split_flags(
            &lab,
            &["bench_lex_split", "bench_retile", "bench_retile_tiny"],
        );
        let src = lab.operands(&shapes, &jobs, 144);
        for r in lab.run(&src, Op::Difference, 96, true) {
            assert_eq!(r.split.failure.unwrap().1, RefinementFault::Precision);
            assert_eq!(r.boolean.status, S::NoPair);
            assert!(r.shape.faces.is_empty());
        }
    }
    lab.runtime = if search.is_empty() {
        production
    } else {
        split_flags(&lab, search)
    };
    // A second component has coplanar area overlap on that same
    // source triangle. Only one face sees the troublesome cut chain.
    // Its local retry must stay disabled to preserve the common cell.
    let shared = shapes[1]
        .clone()
        .block([12., 8.5, 12.], [13., 9.5, 13.], false);
    let src = lab.operands(&[shapes[0].clone(), shared], &jobs, 288);
    for r in lab.run(&src, Op::Difference, 96, true) {
        assert!(r.pairs.areas > 0);
        assert_eq!(r.split.failure.unwrap().1, RefinementFault::Precision);
        assert_eq!(r.boolean.status, S::NoPair);
        assert!(r.shape.faces.is_empty());
    }
    for _ in 0..3 {
        let src = lab.operands(&shapes, &jobs, 144);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let cut = lab.classify(&src, true, &mut e);
        lab.q.submit([e.finish()]);
        for (i, op) in [
            Op::Union,
            Op::Intersection,
            Op::Difference,
            Op::ReverseDifference,
        ]
        .into_iter()
        .enumerate()
        {
            let select = || {
                lab.select(
                    &cut,
                    op,
                    96,
                    lab.d.create_command_encoder(&Default::default()),
                )
            };
            for (j, (r, again)) in select().iter().zip(select()).enumerate() {
                assert_eq!(r.split.status, R::Verified);
                assert_eq!(r.boolean.status, S::Valid);
                sat::check(&r.shape);
                let target = expected[if i >= 2 { i ^ j } else { i }];
                assert!(
                    (r.volume - target).abs() < 1e-9,
                    "{op:?} {j} {} {target}",
                    r.volume
                );
                assert_eq!(r.shape.faces, again.shape.faces);
                assert_eq!(r.shape.xyz, again.shape.xyz);
            }
        }
        for shape in &mut shapes {
            for face in &mut shape.faces {
                face.rotate_left(1);
            }
        }
    }
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn compare_diagonals() {
    compare(Trial::Repair);
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn compare_capacity() {
    compare(Trial::Wide);
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn compare_retile() {
    compare(Trial::Retile);
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn compare_lookup() {
    compare(Trial::Blocks);
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn compare_hybrid() {
    compare(Trial::Hybrid);
}

fn verification_runs(lab: &Lab) -> [Runtime; 2] {
    let counts = std::env::var_os("MOPMESH_COUNTS").is_some();
    println!("POLICY,{}", if counts { "counts" } else { "guarded" });
    [
        lab.runtime.clone(),
        if counts {
            super::super::super::super::schedule(Runtime::new(&lab.d), "counts")
        } else {
            Runtime::with_adaptive_verification(&lab.d)
        },
    ]
}

enum Trial {
    Hybrid,
    Repair,
    Wide,
    Blocks,
    Retile,
}

fn same_lookup(old: &Output, new: &Output, tag: &str) {
    assert_eq!(old.pairs, new.pairs, "{tag}");
    assert_eq!(old.split, new.split, "{tag}");
    assert_eq!(old.labels, new.labels, "{tag}");
    assert_eq!(old.boolean, new.boolean, "{tag}");
}

fn compare(trial: Trial) {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let repeats = std::env::var("MOPMESH_DIAGONALS").map_or(0, |x| x.parse::<usize>().unwrap());
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let mut lab = super::super::super::Experiment::new().lab;
    let timer = Timer::new(&lab.d);
    let wide = matches!(trial, Trial::Wide);
    let blocks = matches!(trial, Trial::Blocks);
    let hybrid = matches!(trial, Trial::Hybrid);
    let (runs, modes, series) = if hybrid {
        (verification_runs(&lab), ["scan", "hybrid"], "HYBRID")
    } else if wide {
        (
            [lab.runtime.clone(), lab.runtime.clone()],
            ["24", "32"],
            "WIDE",
        )
    } else if matches!(trial, Trial::Retile) {
        (
            [lab.runtime.clone(), splitter(&lab, "bench_retile")],
            ["greedy", "search"],
            "RETILE",
        )
    } else if blocks {
        (
            [splitter(&lab, "bench_linear_scan"), lab.runtime.clone()],
            ["linear", "blocks"],
            "LOOKUP",
        )
    } else {
        (
            [splitter(&lab, "bench_lex_split"), lab.runtime.clone()],
            ["original", "repair"],
            "DIAGONALS",
        )
    };
    println!("{series},a,b,extent,axis,group,mode,repeat,faces,wall,split,verify,classify");
    let policies = [
        SplitPolicy::Compact,
        if wide {
            SplitPolicy::Wide
        } else {
            SplitPolicy::Compact
        },
    ];
    for (tag, shapes, candidates) in corpus_cases() {
        let tag = tag.as_str();
        let src = singleton(&mut lab, &runs, &shapes, candidates);
        let cap = src[0].slots + 1400;
        let warm = [0, 1].map(|i| difference(&lab, &src[i], cap, policies[i]));
        let [old, new] = &warm;
        if blocks || hybrid {
            same_lookup(old, new, tag);
        }
        assert_eq!(old.pairs.status, super::PairStatus::Intersections, "{tag}");
        assert_eq!(old.pairs.status, new.pairs.status, "{tag}");
        assert_eq!(old.pairs.count, new.pairs.count);
        if hybrid {
            println!(
                "ROWS,{tag},{},{},{}",
                src[0].slots,
                old.split.pieces.iter().sum::<u32>(),
                old.split.checks
            );
        }
        if matches!(trial, Trial::Retile) {
            println!(
                "RETRIED,{tag},{:?},{:?},{},{}",
                old.split.failure.map(|f| f.1),
                new.split.failure.map(|f| f.1),
                old.boolean.faces,
                new.boolean.faces
            );
        }
        if wide {
            assert_eq!(new.split.base, 0);
            assert_eq!(new.split.capacity, src[0].slots);
            for o in &warm {
                assert!(
                    matches!(o.split.status, R::Failed | R::Verified),
                    "{tag} {:?}",
                    o.split
                );
                assert!(o.labels.first.is_none());
                assert_eq!(o.split.status == R::Verified, o.boolean.status == S::Valid);
            }
            println!(
                "CAPACITY,{tag},{:?},{:?},{},{}",
                old.split.failure.map(|f| f.1),
                new.split.failure.map(|f| f.1),
                old.boolean.faces,
                new.boolean.faces
            );
        }
        if new.boolean.status == S::Valid {
            sat::check(&new.shape);
        }
        let group = if old.boolean.status == S::Valid {
            assert_eq!(new.boolean.status, S::Valid);
            same_mesh(&old.shape, &new.shape);
            "retained"
        } else if new.boolean.status == S::Valid {
            if !wide {
                assert_eq!(old.split.failure.unwrap().1, RefinementFault::Precision);
            }
            assert_eq!(new.split.status, R::Verified);
            "recovered"
        } else {
            assert!(new.shape.faces.is_empty() && new.shape.xyz.is_empty());
            assert_eq!(new.boolean.faces, 0);
            "refused"
        };
        println!(
            "AUDITED,{tag},{group},{},{}",
            old.boolean.faces, new.boolean.faces
        );
        for round in 0..repeats {
            for j in 0..2 {
                let m = j ^ (round % 2) ^ usize::from(reverse);
                let sample = measure(
                    &lab,
                    &timer,
                    &src[m],
                    cap,
                    std::slice::from_ref(&warm[m]),
                    policies[m],
                );
                let mode = modes[m];
                println!(
                    "{series},{tag},{group},{mode},{round},{},{:.6},{:.6},{:.6},{:.6}",
                    warm[m].boolean.faces,
                    sample.wall,
                    sample.split,
                    sample.verify,
                    sample.classify
                );
            }
        }
    }
}

// Same order as the singleton matrix, eight independent pairs at a
// time. Finish with a separate small-geometry control.
#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn batched_lookup() {
    batched(false);
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn batched_hybrid() {
    batched(true);
}

fn batched(hybrid: bool) {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let mut lab = super::super::super::Experiment::new().lab;
    let cases = corpus_cases();
    let timer = Timer::new(&lab.d);
    let (runs, modes) = if hybrid {
        (verification_runs(&lab), ["scan", "hybrid"])
    } else {
        (
            [splitter(&lab, "bench_linear_scan"), lab.runtime.clone()],
            ["linear", "blocks"],
        )
    };
    let repeats = std::env::var("MOPMESH_DIAGONALS").map_or(0, |x| x.parse::<usize>().unwrap());
    println!(
        "BATCH,batch,pairs,mode,repeat,wall,{}",
        if hybrid { "verify" } else { "split" }
    );
    for_batches(&cases, |batch, chunk, boxes, shapes, jobs| {
        let candidates = chunk.iter().map(|c| c.2).max().unwrap();
        let src = controls(&mut lab, &runs, &shapes, &jobs, candidates);
        let cap = if boxes { 96 } else { src[0].slots + 1400 };
        let warm = src
            .each_ref()
            .map(|s| lab.run(s, Op::Difference, cap, false));
        for (i, (tag, _, n)) in chunk.iter().enumerate() {
            let (old, new) = (&warm[0][i], &warm[1][i]);
            assert_eq!(old.pairs.status, super::PairStatus::Intersections);
            assert_eq!(old.pairs.count, *n);
            same_lookup(old, new, tag);
            same_mesh(&old.shape, &new.shape);
            if boxes {
                assert_eq!(new.boolean.status, S::Valid);
            }
            if new.boolean.status == S::Valid {
                sat::check(&new.shape);
            } else {
                assert_eq!(new.split.status, R::Failed);
                assert_eq!(new.boolean.faces, 0);
            }
            println!("MEMBER,{batch},{tag},{}", new.boolean.faces);
        }
        for round in 0..repeats {
            for j in 0..2 {
                let m = j ^ (round % 2);
                let sample = measure(&lab, &timer, &src[m], cap, &warm[m], SplitPolicy::Compact);
                println!(
                    "BATCH,{batch},{},{},{round},{:.6},{:.6}",
                    chunk.len(),
                    modes[m],
                    sample.wall,
                    if hybrid { sample.verify } else { sample.split }
                );
            }
        }
    });
}
