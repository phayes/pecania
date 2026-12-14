//! A single indexed Fast operation, with full recovery from intact cuts.
use super::*;

#[path = "recovery_chains.rs"]
pub(super) mod history;

#[path = "throughput.rs"]
mod throughput;

const DIRECT: u32 = 0x53454c31;
const COMMON: &[&str] = &[
    "local_links",
    "fine_cut_ranges",
    "ranked_ears",
    "boundary_order",
];
const DISPATCH: &[&str] = &["one_shot", "bench_cells", "bench_recovery_control"];

fn plan(lab: &Lab, layout: SplitLayout, extra: &[&str], mode: Option<&[&str]>) -> Kernels {
    let mut flags = [COMMON, extra].concat();
    if let Some(m) = mode {
        flags.extend_from_slice(DISPATCH);
        flags.extend_from_slice(m);
    }
    Kernels::with_features(lab, layout, true, 256, &flags)
}

struct Run {
    raw: Vec<u32>,
    xyz: Vec<u32>,
    ids: Vec<u32>,
    origins: Vec<u32>,
    checks: Vec<MeshCheckReport>,
}

fn run(lab: &Lab, pair: &Pair, k: &Kernels, op: Op, cap: u32) -> Run {
    let mut e = lab.d.create_command_encoder(&Default::default());
    let out = pair.encode(lab, k, &mut e, op, cap, None);
    let raw = app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts]);
    let jobs = pair.count as usize;
    for (i, r) in raw[..jobs * RESULT]
        .as_chunks::<RESULT>()
        .0
        .iter()
        .enumerate()
    {
        let live = if r[53] == 2 { [r[56], r[55]] } else { [0, 0] };
        assert_eq!(raw[jobs * RESULT + 2 * i..][..2], live);
    }
    Run {
        raw,
        xyz: read(lab, &[&out.positions]),
        ids: read(lab, &[&out.indices]),
        origins: read(lab, &[&out.origins]),
        checks: early::diagnostics(lab, &out, pair.count, cap),
    }
}
impl Run {
    fn report(&self, i: usize) -> &[u32] {
        &self.raw[RESULT * i..][..RESULT]
    }
    fn points(&self, i: usize, cap: u32) -> &[[u32; 4]] {
        self.xyz[12 * i * cap as usize..][..4 * self.report(i)[56] as usize]
            .as_chunks::<4>()
            .0
    }
    fn triangles(&self, i: usize, cap: u32) -> &[[u32; 3]] {
        self.ids[3 * i * cap as usize..][..3 * self.report(i)[55] as usize]
            .as_chunks::<3>()
            .0
    }
    fn same_retry(&self, control: &Self, i: usize, cap: u32) {
        let r = self.report(i);
        let a = control.report(i);
        // The one-shot call never returns a reusable classification.
        assert_eq!(r[36], 2);
        assert_eq!(a[..36], r[..36]);
        assert_eq!(a[37..46], r[37..46]);
        assert_eq!(a[47..], r[47..]);
        if r[20] == DIRECT {
            assert_eq!(r[46], 0);
        } else {
            assert!((1..=7).contains(&(r[46] >> 28)));
        }
        if r[53] == 2 {
            assert!(self.points(i, cap) == control.points(i, cap));
            assert!(self.triangles(i, cap) == control.triangles(i, cap));
            let range = i * cap as usize..i * cap as usize + r[55] as usize;
            assert!(self.origins[range.clone()] == control.origins[range]);
        }
    }
}

// Exercise the exact routing and frame policy used by production_guards.
// The diagnostic status distinguishes true recovery from early routing.
#[test]
#[ignore = "strict Metal, successful late recovery without external meshes"]
fn thin_recovery() {
    let shapes = [
        Shape::default().block([0.; 3], [2.; 3], false),
        crate::booleans::one::thin_overlap(),
    ];
    let jobs = [PairJob::new(0, 1, 1, 1)];
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        let flags = if groups { &["subgroups"][..] } else { &[] };
        let src = prepare(&lab, &shapes, &jobs);
        for layout in [SplitLayout::Compact, SplitLayout::Wide] {
            let pair = Pair::new(&lab, &src, &jobs, layout);
            let full = plan(&lab, layout, flags, None);
            let unguarded = plan(&lab, layout, flags, Some(COUNTED));
            let counted = plan(
                &lab,
                layout,
                flags,
                Some(&[COUNTED, &["bench_one_frame"]].concat()),
            );
            for op in OPS {
                let reference = run(&lab, &pair, &full, op, 96);
                // Code 4 alone also covers ordinary precision refusals.
                // The identical split must succeed with the frame guard off.
                let direct = run(&lab, &pair, &unguarded, op, 96);
                assert_eq!(direct.report(0)[46], 0);
                assert_eq!(direct.report(0)[20], DIRECT);
                let actual = run(&lab, &pair, &counted, op, 96);
                let report = actual.report(0);
                assert_eq!(report[46] >> 20, 0x104); // initial split, frame refusal
                assert_eq!(report[53], 2);
                assert!(actual.checks[0].passed().contains(Checks::SOLID));
                assert_eq!(actual.checks[0].failed, Checks::QUALITY);
                actual.same_retry(&reference, 0, 96);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, one dispatch with clean, failed, stale and short slots"]
fn mixed_recovery() {
    let lab = device();
    let layout = SplitLayout::Compact;
    let a = Shape::default().block([0.; 3], [2.; 3], false);
    let b = Shape::default().block([1., 0.5, 0.25], [3., 2.5, 2.25], false);
    let c = Shape::default().block([1., 0., 0.], [3., 2., 2.], false);
    let d = Shape::default().block([0.25; 3], [1.; 3], false);
    let e = Shape::default().block([2.; 3], [4.; 3], false);
    let f = Shape::default().block([3.; 3], [4.; 3], false);
    let live = PairJob::new(0, 1, 1, 1);
    let jobs = [
        live,
        live,
        PairJob::new(0, 2, 1, 1),
        PairJob::new(0, 0, 1, 1),
        PairJob::new(0, 3, 1, 1),
        PairJob::new(0, 1, 2, 1),
        PairJob::new(0, 4, 1, 1),
        PairJob::new(0, 5, 1, 1),
    ];
    let src = prepare(&lab, &[a, b, c, d, e, f], &jobs);
    let p = Pair::new(&lab, &src, &jobs, layout);
    let full = plan(&lab, layout, &[], None);
    let mixed = plan(
        &lab,
        layout,
        &[],
        Some(&[EDGES, &["bench_mixed_recovery"]].concat()),
    );
    let forced = plan(&lab, layout, &[], Some(&["bench_force_recovery"]));
    for cap in [96, 1, 96] {
        for op in OPS {
            let a = run(&lab, &p, &full, op, cap);
            let b = run(&lab, &p, &mixed, op, cap);
            let c = run(&lab, &p, &forced, op, cap);
            for i in 0..jobs.len() {
                c.same_retry(&a, i, cap);
                let r = b.report(i);
                if r[20] != DIRECT {
                    b.same_retry(&a, i, cap);
                } else {
                    assert_ne!(i, 1);
                    assert_eq!(r[53], 2);
                    assert_eq!(r[36], 2);
                    assert_eq!(r[48..64], a.report(i)[48..64]);
                    let empty =
                        matches!((i, op), (4, Op::ReverseDifference) | (7, Op::Intersection));
                    assert_eq!(r[55] == 0, empty, "slot {i} {op:?} cap {cap}");
                    if empty {
                        assert_eq!(r[56], 0);
                        assert_eq!(b.checks[i].failed, Checks::empty());
                        assert_eq!(
                            b.checks[i].unresolved,
                            Checks::ORIENTATION | Checks::QUALITY
                        );
                    } else {
                        assert!(
                            b.checks[i].passed().contains(Checks::SOLID),
                            "slot {i} {op:?} cap {cap} {:?}",
                            b.checks[i]
                        );
                    }
                }
            }
            assert_ne!(b.report(5)[53], 2);
            if cap == 96 {
                assert_eq!(b.report(0)[20], DIRECT);
                assert_eq!(b.report(1)[46] >> 28, 5); // forced after indexing
                assert_eq!(b.report(2)[46] >> 28, 6); // coplanar, before split
            } else {
                assert_ne!(b.report(0)[53], 2);
            }
        }
    }
}

#[test]
fn recovery_link() {
    for extra in [
        &["bench_mixed_recovery"][..],
        &["wide_split", "bench_one_frame", "subgroups"][..],
        &["wide_split", "bench_route_events", "bench_route_edges"][..],
        COUNTED,
    ] {
        let flags = [
            &[
                "fused_boolean",
                "deferred_quality",
                "packed_split",
                "path_split",
                "linked_only",
            ][..],
            COMMON,
            DISPATCH,
            extra,
        ]
        .concat();
        let code = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shaders"),
            "workgroup_fused",
            &flags,
        );
        let ir = naga::front::wgsl::parse_str(&code)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&ir)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
    }
}

#[test]
#[ignore = "strict Metal, complete Fast fallback compared with the same stand-alone construction"]
fn recovery_batches() {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        let flags = if groups { &["subgroups"][..] } else { &[] };
        for layout in [SplitLayout::Compact, SplitLayout::Wide] {
            let full = plan(&lab, layout, flags, None);
            let tests = [
                plan(&lab, layout, flags, Some(&[])),
                plan(&lab, layout, flags, Some(&["bench_one_frame"])),
                plan(&lab, layout, flags, Some(&["bench_force_recovery"])),
            ];
            let mut totals = [[0u32; 7]; 3];
            let stride = layout.face_bytes() as usize / 4;
            for_batches(&cases, |id, chunk, boxes, shapes, jobs| {
                let mut src = prepare(&lab, &shapes, &jobs);
                src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
                let cap = src.slots + 4096;
                let control = Pair::new(&lab, &src, &jobs, layout);
                let actual = Pair::new(&lab, &src, &jobs, layout);
                for op in OPS {
                    let a = run(&lab, &control, &full, op, cap);
                    let faces = read(&lab, &[&control.bindings[8]]);
                    let sides = read(&lab, &[&control.bindings[12]]);
                    for (variant, k) in tests.iter().enumerate() {
                        let b = run(&lab, &actual, k, op, cap);
                        let chosen = read(&lab, &[&actual.bindings[8]]);
                        let votes = read(&lab, &[&actual.bindings[12]]);
                        let t = &mut totals[variant];
                        for (i, c) in chunk.iter().enumerate() {
                            let d = a.report(i);
                            let r = b.report(i);
                            assert_eq!(r[36], 2);
                            assert_eq!(r[..16], d[..16]);
                            let direct = r[20] == DIRECT;
                            let ok = r[53] == 2;
                            if !direct {
                                if r[37..46] != d[37..46] {
                                    println!("FLOW_JOB,{id},{variant},{i},{op:?},{}", c.0);
                                    print_diff(&lab, &control, &actual, &a, &b, layout, i);
                                }
                                b.same_retry(&a, i, cap);
                                println!(
                                    "FLOW_RETRY,{groups},{layout:?},{variant},{op:?},{},{},{}",
                                    c.0, r[46], r[53]
                                );
                            } else {
                                assert_eq!(r[46], 0);
                            }
                            if variant == 2 {
                                assert!(!direct);
                            }
                            if !boxes {
                                t[0] += u32::from(direct);
                                t[1] += u32::from(!direct && ok);
                                t[2] += u32::from(!ok);
                            } else {
                                assert!(ok);
                                t[6] += 1;
                            }
                            if !ok {
                                assert_ne!(d[53], 2);
                                continue;
                            }
                            let status = b.checks[i];
                            assert!(
                                status.passed().contains(Checks::SOLID),
                                "{groups} {layout:?} {op:?} {} {status:?}",
                                c.0
                            );
                            if !boxes {
                                t[3] += u32::from(status.passed().contains(Checks::ALL));
                            }
                            if !direct {
                                continue;
                            }
                            if variant == 1 {
                                assert!(status.passed().contains(Checks::ALL));
                            }
                            if d[53] == 2 {
                                assert!(status.passed().contains(a.checks[i].passed()));
                                assert_eq!(d[48..64], r[48..64]);
                                let start = d[37] as usize;
                                let end = start + (d[38] + d[39]) as usize;
                                let range = start * stride..end * stride;
                                super::super::survivors::verify(
                                    &faces[range.clone()],
                                    &sides[start * layout.pieces() as usize..],
                                    &chosen[range],
                                    layout,
                                    d[38] as usize,
                                    op,
                                );
                                for f in start..end {
                                    if faces[(f + 1) * stride - 3] == 1 {
                                        let at = f * layout.pieces() as usize;
                                        assert_eq!(sides[at], votes[at]);
                                    }
                                }
                                let points = |s: &Run| {
                                    let mut p = s.points(i, cap).to_vec();
                                    p.sort_unstable();
                                    p
                                };
                                assert!(points(&a) == points(&b));
                            } else {
                                assert_eq!(variant, 0);
                                assert_eq!(c.0, "teapot,blub,3,y");
                                assert_eq!(status.failed, Checks::QUALITY);
                                t[4] += 1;
                            }
                            if !boxes && variant == 0 {
                                let shape = Shape {
                                    xyz: b
                                        .points(i, cap)
                                        .iter()
                                        .map(|p| p.map(f32::from_bits))
                                        .collect(),
                                    faces: b.triangles(i, cap).to_vec(),
                                };
                                let audit =
                                    sat::audit::audit(&c.1[0], &c.1[1], &shape, op).unwrap();
                                assert!(audit.agrees_at_far_samples(), "{audit:?}");
                                t[5] += 1;
                            }
                        }
                    }
                }
                println!("FLOW_PROGRESS,{groups},{layout:?},{id},{totals:?}");
            });
            println!("FLOW_TOTAL,{groups},{layout:?},{totals:?}");
            for t in totals {
                assert_eq!(t[0] + t[1] + t[2], 4 * cases.len() as u32);
                assert_eq!(t[6], 128);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, charge full-size bindings and forced recovery to the call"]
fn recovery_cost() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    for (tag, groups) in [("FLOW_PORTABLE", false), ("FLOW_SUBGROUP", true)] {
        let lab = if groups { subgroup_device() } else { device() };
        let flags = if groups { &["subgroups"][..] } else { &[] };
        let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
        let jobs = [PairJob::new(0, 1, 1, 1)];
        let src = prepare(&lab, &shapes, &jobs);
        let layout = SplitLayout::Wide;
        let kernels = [
            plan(&lab, layout, flags, None),
            plan(&lab, layout, flags, Some(&[])),
            plan(&lab, layout, flags, Some(&["bench_one_frame"])),
            plan(&lab, layout, flags, Some(&["bench_force_recovery"])),
        ];
        let fresh = || Pair::new(&lab, &src, &jobs, layout);
        let cap = 4096;
        let op = Op::Difference;
        let p = fresh();
        let reference = kernels.each_ref().map(|k| run(&lab, &p, k, op, cap));
        reference[3].same_retry(&reference[0], 0, cap);
        for (j, a) in reference.iter().enumerate() {
            assert_eq!(a.report(0)[53], 2);
            assert_eq!(a.report(0)[20] == DIRECT, j == 1 || j == 2);
            assert!(a.checks[0].passed().contains(Checks::ALL));
        }
        println!(
            "FLOW_BYTES,{tag},{},{}",
            p.bindings[6..].iter().map(wgpu::Buffer::size).sum::<u64>(),
            80 * cap
        );
        for turn in 0..26 {
            for j in 0..4 {
                let i = (turn / 2 + j) % 4;
                let i = if turn % 2 == 0 { i } else { 3 - i };
                let start = Instant::now();
                let pair = fresh();
                let mut e = lab.d.create_command_encoder(&Default::default());
                let out = pair.encode(&lab, &kernels[i], &mut e, op, cap, None);
                let words = app::finish(&lab.d, &lab.q, e, &[&out.reports]);
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(words, reference[i].report(0));
                if turn >= 2 {
                    println!("{tag},{i},{turn},{ms:.6}");
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, one fallback among eight independent wide slots"]
fn recovery_throughput() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = subgroup_device();
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1); 8];
    let src = prepare(&lab, &shapes, &jobs);
    let layout = SplitLayout::Wide;
    let cap = 4096;
    let op = Op::Difference;
    let flags = &["subgroups"][..];
    let kernels = [
        plan(&lab, layout, flags, None),
        plan(&lab, layout, flags, Some(&[])),
        plan(&lab, layout, flags, Some(&["bench_mixed_recovery"])),
        plan(&lab, layout, flags, Some(&["bench_force_recovery"])),
    ];
    let fresh = || Pair::new(&lab, &src, &jobs, layout);
    let p = fresh();
    let reference = kernels.each_ref().map(|k| run(&lab, &p, k, op, cap));
    for i in 0..8 {
        for (j, a) in reference.iter().enumerate() {
            assert_eq!(a.report(i)[53], 2);
            let direct = j == 1 || (j == 2 && i != 1);
            assert_eq!(a.report(i)[20] == DIRECT, direct);
            if j != 0 && !direct {
                a.same_retry(&reference[0], i, cap);
            }
            assert!(a.checks[i].passed().contains(Checks::ALL));
        }
    }
    for turn in 0..18 {
        for j in 0..4 {
            let i = (turn / 2 + j) % 4;
            let i = if turn % 2 == 0 { i } else { 3 - i };
            let start = Instant::now();
            let pair = fresh();
            let mut e = lab.d.create_command_encoder(&Default::default());
            let out = pair.encode(&lab, &kernels[i], &mut e, op, cap, None);
            let words = app::finish(&lab.d, &lab.q, e, &[&out.reports]);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(words, reference[i].raw[..8 * RESULT]);
            if turn >= 2 {
                println!("FLOW_EIGHT,{i},{turn},{ms:.6}");
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, detect scratch overlap between adjacent jobs"]
fn recovery_scratch() {
    let lab = device();
    let shapes = [
        Shape::default().block([0.; 3], [2.; 3], false),
        Shape::default().block([1., 0.5, 0.25], [3., 2.5, 2.25], false),
    ];
    // Alternate stale and live slots so a write into the preceding
    // or following slot is visible even without concurrent execution.
    let jobs: [_; 9] =
        std::array::from_fn(|i| PairJob::new(0, 1, if i % 2 == 0 { 2 } else { 1 }, 1));
    let src = prepare(&lab, &shapes, &jobs);
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let slots = Pair::new(&lab, &src, &jobs, layout);
        let scratch = &slots.bindings[11];
        let stride = src.slots as usize * layout.pieces() as usize;
        for force in [false, true] {
            let flags = if force {
                &["bench_force_recovery"][..]
            } else {
                &[]
            };
            let k = plan(&lab, layout, &[], Some(flags));
            lab.q
                .write_buffer(scratch, 0, &vec![0xa5; scratch.size() as usize]);
            let a = run(&lab, &slots, &k, Op::Difference, 96);
            let data = read(&lab, &[scratch]);
            assert_eq!(data.len(), stride * jobs.len());
            for (i, range) in data.chunks_exact(stride).enumerate() {
                let used = if i % 2 == 0 {
                    assert_ne!(a.report(i)[53], 2);
                    0
                } else {
                    assert_eq!(a.report(i)[53], 2);
                    assert_eq!(a.report(i)[46] >> 28, if force { 5 } else { 0 });
                    assert_ne!(range[0], 0xa5a5_a5a5);
                    if force {
                        stride
                    } else {
                        6 * src.slots as usize
                    }
                };
                assert!(
                    range[used..].iter().all(|&word| word == 0xa5a5_a5a5),
                    "scratch outside job {i}, {layout:?}, forced {force}"
                );
            }
        }
    }
}

// With a six-word scratch stride, a concurrent direct attempt could
// overwrite the first job's complete retry in this mixed batch.
#[test]
#[ignore = "strict Metal, repeat the compact forced recovery with the original scratch history"]
fn recovery_repeat() {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let lab = device();
    let layout = SplitLayout::Compact;
    let full = plan(&lab, layout, &[], None);
    let direct = plan(&lab, layout, &[], Some(&[]));
    let guarded = plan(&lab, layout, &[], Some(&["bench_one_frame"]));
    let forced = plan(&lab, layout, &[], Some(&["bench_force_recovery"]));
    let cases = corpus_cases();
    let mut visited = false;
    for_batches(&cases, |id, chunk, _, shapes, jobs| {
        if id != 12 {
            return;
        }
        visited = true;
        println!("FLOW_REPEAT,{}", chunk[0].0);
        let mut src = prepare(&lab, &shapes, &jobs);
        src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
        let cap = src.slots + 4096;
        let control = Pair::new(&lab, &src, &jobs, layout);
        let trial = Pair::new(&lab, &src, &jobs, layout);
        for attempt in 0..32 {
            let op = Op::Difference;
            let a = run(&lab, &control, &full, op, cap);
            for k in [&direct, &guarded] {
                let _ = run(&lab, &trial, k, op, cap);
            }
            let b = run(&lab, &trial, &forced, op, cap);
            for (i, c) in chunk.iter().enumerate() {
                if a.report(i)[37..46] != b.report(i)[37..46] {
                    print_diff(&lab, &control, &trial, &a, &b, layout, i);
                }
                b.same_retry(&a, i, cap);
                if i == 0 {
                    assert_eq!(a.report(i)[41..43], [6, 914], "{attempt} {}", c.0);
                    assert!(a.checks[i].passed().contains(Checks::SOLID));
                }
            }
            println!("FLOW_REPEAT_OK,{attempt}");
        }
    });
    assert!(visited);
}

fn print_diff(lab: &Lab, lhs: &Pair, rhs: &Pair, a: &Run, b: &Run, layout: SplitLayout, i: usize) {
    let r = a.report(i);
    println!(
        "FALL_MISMATCH,slot={i},full={r:?} {:?},trial={:?} {:?}",
        a.checks[i],
        b.report(i),
        b.checks[i]
    );
    let first = r[21] as usize;
    let end = first + (r[23] + r[24]) as usize;
    let stride = layout.face_bytes() as usize / 4;
    let at = layout.corners() as usize * 8;
    let l = read(lab, &[&lhs.bindings[8]]);
    let t = read(lab, &[&rhs.bindings[8]]);
    let mut changed = [0; 4];
    let mut marks = [0; 2];
    let mut live = Vec::new();
    for f in first..end {
        let row = |d: &Vec<u32>| d[(f + 1) * stride - 4..(f + 1) * stride].to_vec();
        let data = row(&l);
        let n = data[0] as usize;
        let m = data[1] as usize;
        let s = f * stride;
        changed[0] += usize::from(data != row(&t));
        changed[1] += usize::from(l[s..s + 8 * n] != t[s..s + 8 * n]);
        changed[2] += usize::from(l[s + at..s + at + 4 * m] != t[s + at..s + at + 4 * m]);
        for j in 0..m {
            let pos = s + at + 4 * j + 3;
            changed[3] += usize::from(l[pos] != t[pos]);
            marks[0] += l[pos].count_ones();
            marks[1] += t[pos].count_ones();
            live.push(f * layout.pieces() as usize + j);
        }
    }
    println!("FALL_ROWS,meta/corners/children/flags={changed:?},marks={marks:?}");
    for binding in [9usize, 10, 12] {
        let l = read(lab, &[&lhs.bindings[binding]]);
        let t = read(lab, &[&rhs.bindings[binding]]);
        let unit = if binding == 9 { 4 } else { 1 };
        let errors = live
            .iter()
            .copied()
            .filter(|&p| l[unit * p..][..unit] != t[unit * p..][..unit])
            .collect::<Vec<_>>();
        println!(
            "FALL_BUFFER,{binding},{},first={:?}",
            errors.len(),
            &errors[..errors.len().min(8)]
        );
    }
}

const COUNTED: &[&str] = &[
    "bench_route_events",
    "bench_route_edges",
    "bench_route_count",
];
const EVENTS: &[&str] = &["bench_route_events"];
const EDGES: &[&str] = &["bench_route_events", "bench_route_edges"];

#[test]
#[ignore = "strict Metal, early routing for every real job and mixed box controls"]
fn route_batches() {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        let flags = if groups { &["subgroups"][..] } else { &[] };
        for layout in [SplitLayout::Compact, SplitLayout::Wide] {
            let normal = plan(&lab, layout, flags, Some(&[]));
            let routed = [EVENTS, EDGES].map(|s| plan(&lab, layout, flags, Some(s)));
            let mut totals = [[0u32; 5]; 2];
            for_batches(&cases, |_, chunk, boxes, shapes, jobs| {
                let mut src = prepare(&lab, &shapes, &jobs);
                src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
                let cap = src.slots + 4096;
                let pair = Pair::new(&lab, &src, &jobs, layout);
                for op in OPS {
                    let a = run(&lab, &pair, &normal, op, cap);
                    for (v, k) in routed.iter().enumerate() {
                        let b = run(&lab, &pair, k, op, cap);
                        for i in 0..jobs.len() {
                            b.same_retry(&a, i, cap);
                            let r = b.report(i);
                            let category = r[46] >> 28;
                            if category < 6 {
                                assert_eq!(r[46], a.report(i)[46]);
                            }
                            let slot = match category {
                                0 => 0,
                                6 => 1,
                                7 => 2,
                                _ => 3,
                            };
                            totals[v][if boxes { 4 } else { slot }] += 1;
                        }
                    }
                }
            });
            // Events alone route no transverse pairs. The edge proof
            // must save ten whole pairs, across all four operations.
            assert_eq!(totals[0][1..3], [0, 0]);
            assert_eq!(totals[1][1..3], [0, 40]);
            assert_eq!(totals[0][0], totals[1][0]);
            assert_eq!(totals[0][3], totals[1][3] + 40);
            for counts in totals {
                assert_eq!(counts[..4].iter().sum::<u32>(), 536);
                assert_eq!(counts[4], 128);
            }
            println!("ROUTE_BATCHES,{groups},{layout:?},{totals:?}");
        }
    }
}

#[test]
#[ignore = "strict Metal, charge the cut decision to a fresh call for three different event patterns"]
fn route_cost() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    use crate::chain;
    let (slab, tools) = chain::holes();
    let (carved, cutters, _) = chain::cuts([4.875, 1.875, 5.5]);
    let samples = [
        (
            "teapot",
            real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]),
        ),
        ("slab", [slab, tools[0].clone()]),
        ("carved", [carved, cutters[0].clone()]),
    ];
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        let flags = if groups { &["subgroups"][..] } else { &[] };
        let layout = SplitLayout::Wide;
        let kernels = [
            plan(&lab, layout, flags, None),
            plan(&lab, layout, flags, Some(&[])),
            plan(&lab, layout, flags, Some(EVENTS)),
            plan(&lab, layout, flags, Some(EDGES)),
        ];
        let jobs = [PairJob::new(0, 1, 1, 1)];
        for (name, shapes) in &samples {
            let src = prepare(&lab, shapes, &jobs);
            let cap = 4096;
            let fresh = || Pair::new(&lab, &src, &jobs, layout);
            let op = Op::Difference;
            let p = fresh();
            let reference = kernels.each_ref().map(|k| run(&lab, &p, k, op, cap));
            for (j, r) in reference.iter().enumerate() {
                assert!(r.checks[0].passed().contains(Checks::ALL));
                if j > 0 {
                    r.same_retry(&reference[1], 0, cap);
                    println!("ROUTE_CHOICE,{name},{groups},{j},{}", r.report(0)[46]);
                }
            }
            for turn in 0..18 {
                for j in 0..4 {
                    let i = (turn / 2 + j) % 4;
                    let i = if turn % 2 == 0 { i } else { 3 - i };
                    let start = Instant::now();
                    let pair = fresh();
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let out = pair.encode(&lab, &kernels[i], &mut e, op, cap, None);
                    let words = app::finish(&lab.d, &lab.q, e, &[&out.reports]);
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(words, reference[i].report(0));
                    if turn >= 2 {
                        println!("ROUTE_COST,{name},{groups},{i},{turn},{ms:.6}");
                    }
                }
            }
        }
    }
}

// Recompute widths from key sets rather than relying on event multiplicity.
fn audit_counts(
    lab: &Lab,
    pair: &Pair,
    layout: SplitLayout,
    result: &Run,
) -> (usize, usize, usize) {
    use super::super::super::super::trace::sizes;
    let raw = read(lab, &[&pair.bindings[6], &pair.bindings[7]]);
    let (ids, cuts) = raw.split_at(2 * pair.candidates as usize * pair.count as usize);
    let mut checked = 0;
    let mut over = 0;
    let mut skipped = 0;
    for i in 0..pair.count as usize {
        let r = result.report(i);
        assert_eq!(r[4], 2);
        let packet = PairReport::from_bytes(bytemuck::cast_slice(&r[..16])).unwrap();
        let a = r[23] as usize;
        let n = a + r[24] as usize;
        let sized = sizes(packet, n, a, ids, cuts);
        // Only transverse segments have the stated multiplicities.
        let mut hits = vec![0usize; n];
        let mut boundary = vec![false; n];
        let mut proper = true;
        for k in packet.base as usize..(packet.base + packet.count) as usize {
            let row = &cuts[124 * k..][..124];
            if row[120] == 0 {
                continue;
            }
            if row[120] != 2 || row[121] != 3 || !matches!(row[56], 1 | 2) {
                proper = false;
                break;
            }
            for (side, f) in [ids[2 * k] as usize, a + ids[2 * k + 1] as usize]
                .into_iter()
                .enumerate()
            {
                for j in [16, 36] {
                    let on_edge = row[j + side] != 7;
                    hits[f] += 1 + usize::from(on_edge);
                    boundary[f] |= on_edge;
                }
            }
        }
        if !proper {
            continue;
        }
        for (f, &w) in sized.iter().enumerate() {
            assert_eq!(hits[f], 2 * (w - 3), "slot {i}, row {f}");
        }
        checked += n;
        let large = sized
            .iter()
            .filter(|&&w| w > layout.corners() as usize)
            .count();
        over += large;
        let capacity = r[46] >> 28 == 7 && r[46] & 4 != 0;
        assert_eq!(capacity, large != 0 && n <= 4096);
        if capacity {
            assert_eq!(r[46], 0x7000_0004);
        }
        if large == 0 && n <= 4096 {
            let isolated = (0..n).any(|j| hits[j] != 0 && !boundary[j]);
            assert_eq!(r[46] >> 28 == 7, isolated);
        }
        skipped += usize::from(capacity);
    }
    (checked, over, skipped)
}

#[test]
#[ignore = "strict Metal, check early width decisions against actual keys and normal replay"]
fn count_batches() {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    assert_eq!(cases.len(), 134);
    let lab = device();
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let normal = plan(&lab, layout, &[], Some(&[]));
        let counted = plan(&lab, layout, &[], Some(COUNTED));
        let mut totals = [0usize; 6];
        let mut stats = [0usize; 3];
        for_batches(&cases, |_, chunk, boxes, shapes, jobs| {
            let mut src = prepare(&lab, &shapes, &jobs);
            src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
            let cap = src.slots + 4096;
            let pair = Pair::new(&lab, &src, &jobs, layout);
            let mut routing = None;
            for op in OPS {
                let a = run(&lab, &pair, &normal, op, cap);
                let b = run(&lab, &pair, &counted, op, cap);
                // Width, boundary and event decisions precede selection.
                // Require all operations to follow the audited cut decision.
                let early = (0..jobs.len())
                    .map(|i| {
                        let reason = b.report(i)[46];
                        if reason >> 28 >= 6 { reason } else { 0 }
                    })
                    .collect::<Vec<_>>();
                if let Some(expected) = &routing {
                    assert_eq!(&early, expected, "{layout:?} {op:?}");
                } else {
                    routing = Some(early);
                }
                if matches!(op, Op::Difference) {
                    let (n, m, k) = audit_counts(&lab, &pair, layout, &b);
                    if !boxes {
                        stats[0] += n;
                        stats[1] += m;
                        stats[2] += k;
                    }
                }
                for i in 0..jobs.len() {
                    b.same_retry(&a, i, cap);
                    let r = b.report(i);
                    let bin = match r[46] >> 28 {
                        0 => 0,
                        6 => 1,
                        7 if r[46] & 4 != 0 => 2,
                        7 => 3,
                        _ => 4,
                    };
                    totals[if boxes { 5 } else { bin }] += 1;
                }
            }
        });
        println!("COUNT_BATCHES,{layout:?},{totals:?},{stats:?}");
    }
}

#[test]
#[ignore = "strict Metal, matched end-to-end cost of real mixed attempts including failed slots"]
fn mixed_cost() {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    assert_eq!(cases.len(), 134);
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        let flags = if groups { &["subgroups"][..] } else { &[] };
        let layout = SplitLayout::Wide;
        let kernels = [
            plan(&lab, layout, flags, None),
            plan(&lab, layout, flags, Some(&[])),
            plan(&lab, layout, flags, Some(EDGES)),
            plan(&lab, layout, flags, Some(COUNTED)),
        ];
        for_batches(&cases, |batch, chunk, boxes, shapes, jobs| {
            let mut src = prepare(&lab, &shapes, &jobs);
            src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
            let cap = src.slots + 4096;
            let fresh = || Pair::new(&lab, &src, &jobs, layout);
            for op in OPS {
                // Keep diagnostics and geometry readback outside the samples.
                // Charge every allocation, refusal and fallback to its batch.
                let p = fresh();
                let reference = kernels.each_ref().map(|k| run(&lab, &p, k, op, cap));
                let [full, trial, edges, routed] = &reference;
                let mut bins = [0u32; 5];
                for j in 0..jobs.len() {
                    routed.same_retry(trial, j, cap);
                    edges.same_retry(trial, j, cap);
                    let r = routed.report(j);
                    if r[20] != DIRECT {
                        routed.same_retry(full, j, cap);
                    }
                    if full.report(j)[53] == 2 {
                        assert_eq!(r[53], 2);
                    }
                    if r[53] == 2 && r[55] != 0 {
                        assert!(routed.checks[j].passed().contains(Checks::SOLID));
                    }
                    let bin = match (r[46] >> 28, r[53] == 2) {
                        (0, true) => 0,
                        (6 | 7, true) => 1,
                        (_, true) => 2,
                        (6 | 7, false) => 3,
                        (_, false) => 4,
                    };
                    bins[bin] += 1;
                }
                let [direct, early, retry, declined, failed] = bins;
                println!(
                    "MIX_ROUTE,{groups},{batch},{boxes},{op:?},{direct},{early},{retry},{declined},{failed}"
                );
                for turn in 0..10 {
                    for j in 0..4 {
                        let k = (turn / 2 + j) % 4;
                        let k = if turn % 2 == 0 { k } else { 3 - k };
                        let start = Instant::now();
                        let pair = fresh();
                        let mut e = lab.d.create_command_encoder(&Default::default());
                        let out = pair.encode(&lab, &kernels[k], &mut e, op, cap, None);
                        let words = app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts]);
                        let ms = start.elapsed().as_secs_f64() * 1000.;
                        assert_eq!(
                            words, reference[k].raw,
                            "{groups} {batch} {op:?} {k} {turn}"
                        );
                        if turn >= 2 {
                            println!("MIX_COST,{groups},{batch},{op:?},{k},{turn},{ms:.6}");
                        }
                    }
                }
            }
        });
    }
}
