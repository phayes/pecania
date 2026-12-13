//! Compare the ordinary splitter with one that stops at the original
//! lexicographic arrangement. Use the very same downstream shaders.
use super::super::super::super::{Timer, variants};
use super::{Lab, Op, PairJob, R, S, Shape, app, placements, prepare, sat};
use crate::trials::volume;
use mopmesh::workgroup::{
    BooleanReport, RefinementFault,
    gpu::{Runtime, benchmark},
};

fn lexicographic(lab: &Lab) -> Runtime {
    let code = variants(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
        "kernels::prepared_corefine",
        &["bench_lex_split"],
    );
    benchmark::split_experiment(&lab.d, &code).unwrap()
}

#[test]
#[ignore = "strict Metal, generated solids"]
fn bent_cut() {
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
    lab.runtime = lexicographic(&lab);
    let src = lab.operands(&shapes, &jobs, 144);
    for r in lab.run(&src, Op::Difference, 96, true) {
        assert_eq!(r.split.failure.unwrap().1, RefinementFault::Precision);
        assert!(r.shape.faces.is_empty());
    }
    lab.runtime = production;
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
    compare(false);
}

#[test]
#[ignore = "opt-in real meshes and strict Metal"]
fn compare_capacity() {
    compare(true);
}

fn compare(wide: bool) {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let repeats = std::env::var("MOPMESH_DIAGONALS").map_or(0, |x| x.parse::<usize>().unwrap());
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let mut lab = super::super::super::Experiment::new().lab;
    let timer = Timer::new(&lab.d);
    let (runs, modes, series) = if wide {
        let expanded = benchmark::direct_experiment(&lab.d, |kernel| {
            variants(
                concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
                &format!("kernels::{kernel}"),
                &["bench_wide_split"],
            )
        })
        .unwrap();
        ([lab.runtime.clone(), expanded], ["24", "32"], "WIDE")
    } else {
        (
            [lexicographic(&lab), lab.runtime.clone()],
            ["original", "repair"],
            "DIAGONALS",
        )
    };
    println!("{series},a,b,extent,axis,group,mode,repeat,faces,wall,split,verify,classify");
    placements(|shapes, tags| {
        if !tags[0].contains(",3,") || tags.len() != 3 {
            return;
        }
        for (tag, b) in tags.iter().zip(&shapes[1..]) {
            let a = &shapes[0];
            let (candidates, contacts, _) = sat::contacts(a, b);
            if contacts == 0 {
                continue;
            }
            let shapes = [a.clone(), b.clone()];
            let mut src = runs.each_ref().map(|rt| {
                lab.runtime = rt.clone();
                let mut s = prepare(&lab, &shapes, &[PairJob::new(0, 1, 1, 1)]);
                s.candidates = candidates.max(1);
                s
            });
            if wide {
                // Only a singleton has base zero for both row strides.
                // Reserve enough bytes via the compact allocator for
                // 59 links and labels, and one 1984-byte face per row.
                let n = src[1].slots;
                let padded = (n * 59).div_ceil(43);
                assert!(u64::from(padded) * 43 >= u64::from(n) * 59);
                assert!(u64::from(padded) * 1472 >= u64::from(n) * 1984);
                src[1].slots = padded;
            }
            let cap = src[0].slots + 1400;
            let warm = src
                .each_ref()
                .map(|s| lab.run(s, Op::Difference, cap, false).pop().unwrap());
            let [old, new] = &warm;
            if old.pairs.status != super::PairStatus::Intersections {
                assert_eq!(old.pairs.status, new.pairs.status);
                continue;
            }
            assert_eq!(old.pairs.count, new.pairs.count);
            if wide {
                assert_eq!(new.split.base, 0);
                assert!(new.split.capacity >= src[0].slots);
                assert_eq!(old.pairs.status, new.pairs.status);
                for o in &warm {
                    // The ordinary host decoders still use 43 for
                    // aggregate limits. Only inspect unambiguous reports.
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
                assert_eq!(new.shape.faces, old.shape.faces);
                assert!(
                    new.shape.xyz.iter().map(|p| p.map(f32::to_bits)).eq(old
                        .shape
                        .xyz
                        .iter()
                        .map(|p| p.map(f32::to_bits)))
                );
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
                    let start = timer.start();
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let classified = lab.classify(&src[m], false, &mut e);
                    let out = classified
                        .pair
                        .select(Op::Difference, cap)
                        .unwrap()
                        .encode(&mut e);
                    let raw = app::finish(&lab.d, &lab.q, e, &[out.reports()]);
                    let sample = timer.stop(&lab, start, false);
                    let report = BooleanReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap();
                    assert_eq!(report, warm[m].boolean);
                    let mode = modes[m];
                    println!(
                        "{series},{tag},{group},{mode},{round},{},{:.6},{:.6},{:.6},{:.6}",
                        report.faces, sample.wall, sample.split, sample.verify, sample.classify
                    );
                }
            }
        }
    });
}
