//! Preview and sliver experiments. Compute operations on the same split,
//! then run the ordinary solid checks and an independent, stored-f32 audit.
use super::super::super::super::variants;
use super::differences::corpus_cases;
use super::{Lab, Op, PairJob, S, Shape, app, prepare, sat};
use crate::trials::{Classified, Operands};
use mopmesh::workgroup::{
    BooleanReport, SplitPolicy as Policy,
    gpu::{Runtime, benchmark},
};

fn runtime(lab: &Lab, mode: &str) -> (Runtime, Policy) {
    let policy = if mode.starts_with("wide") {
        Policy::Wide
    } else {
        Policy::Compact
    };
    let mut flags = match mode {
        "adaptive" => return (Runtime::new(&lab.d), Policy::Adaptive),
        "strict" | "wide" => return (Runtime::new(&lab.d), policy),
        "links" => vec!["bench_links"],
        "floor" => vec!["bench_allow_thin", "bench_floor"],
        "thin" | "wide_thin" => vec!["bench_allow_thin"],
        "lean" | "wide_lean" => vec!["bench_allow_thin", "bench_links"],
        "raw" => vec!["bench_allow_thin", "bench_lex_split"],
        "fast" | "wide_fast" => vec!["bench_allow_thin", "bench_links", "bench_lex_split"],
        _ => panic!("unknown effort experiment {mode}"),
    };
    if policy == Policy::Wide {
        flags.push("wide_split");
    }
    let code = ["corefine", "verify", "classify", "certify"].map(|k| {
        variants(
            concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
            &format!("kernels::prepared_{k}"),
            &flags,
        )
    });
    (
        benchmark::effort_experiment(&lab.d, policy.layout(), code.each_ref().map(String::as_str))
            .unwrap(),
        policy,
    )
}

fn decode(words: &[u32], policy: Policy) -> BooleanReport {
    BooleanReport::from_bytes_with_layout(bytemuck::cast_slice(&words[..16]), policy.layout())
        .unwrap()
}

struct ResultRow {
    indexed: BooleanReport,
    checked: BooleanReport,
    shape: Shape,
    origins: Vec<u32>,
}

fn evaluate(lab: &Lab, c: &Classified, policy: Policy, op: Op, cap: u32) -> ResultRow {
    let mut e = lab.d.create_command_encoder(&Default::default());
    let pending = c.pair.preview(op, cap).unwrap().encode(&mut e);
    let index = pending.reports().clone();
    let checked = pending.validate().unwrap().encode(&mut e);
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[
            &index,
            checked.reports(),
            checked.positions().values(),
            checked.triangles(),
            checked.origins(),
        ],
    );
    let indexed = decode(&raw, policy);
    let checked = decode(&raw[16..], policy);
    let mut shape = Shape::default();
    let mut origins = vec![];
    if indexed.status == S::Indexed {
        assert_eq!(indexed.epoch, 0);
        let (xyz, rest) = raw[32..].split_at(12 * cap as usize);
        let (tri, ids) = rest.split_at(3 * cap as usize);
        for v in xyz
            .as_chunks::<4>()
            .0
            .iter()
            .take(indexed.vertices as usize)
        {
            shape.xyz.push(v.map(f32::from_bits));
        }
        shape.faces = tri.as_chunks::<3>().0[..indexed.faces as usize].to_vec();
        origins = ids[..indexed.faces as usize].to_vec();
    } else {
        assert_ne!(checked.status, S::Valid);
    }
    ResultRow {
        indexed,
        checked,
        shape,
        origins,
    }
}

fn classify(lab: &Lab, src: &Operands, policy: Policy) -> (Classified, [u32; 16], u32, Vec<u32>) {
    let mut e = lab.d.create_command_encoder(&Default::default());
    let c = lab.classify_with(src, policy, &mut e);
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[c.split.reports(), c.pair.reports(), c.split.faces()],
    );
    let report = raw[..16].try_into().unwrap();
    let stride = policy.layout().face_bytes() as usize / 4;
    let flags = raw[32..]
        .chunks_exact(stride)
        .map(|row| row[stride - 1])
        .collect();
    (c, report, raw[20], flags)
}

fn witness(
    mode: &str,
    tag: &str,
    inputs: &[Shape; 2],
    r: &ResultRow,
    split: &[u32; 16],
    class: u32,
    flags: &[u32],
) {
    let op = r.indexed.operation;
    let mut detail = vec![String::new(); 22];
    if r.indexed.status == S::Indexed {
        assert_eq!(class, 1);
        let diagnostic = matches!(mode, "links" | "lean" | "fast" | "wide_lean" | "wide_fast");
        assert_eq!(split[4], if diagnostic { 9 } else { 8 });
        if diagnostic {
            assert_ne!(r.checked.status, S::Valid);
            assert_eq!(r.checked.epoch, 0);
        }
        let thin: u32 = flags.iter().sum();
        let audit = sat::audit::audit(&inputs[0], &inputs[1], &r.shape, op);
        match audit {
            Ok(a) => {
                if r.checked.status == S::Valid {
                    assert!(a.agrees_at_far_samples(), "{tag} {mode} {op:?} {a:?}");
                }
                let ids = a
                    .thin_faces
                    .iter()
                    .map(|&i| (r.origins[i] & 0x7fff_ffff).to_string())
                    .collect::<Vec<_>>()
                    .join("|");
                let hash = r
                    .shape
                    .xyz
                    .iter()
                    .flat_map(|p| p.map(f32::to_bits))
                    .chain(r.shape.faces.iter().flatten().copied())
                    .chain(r.origins.iter().copied())
                    .fold(0xcbf29ce484222325u64, |h, x| {
                        (h ^ u64::from(x)).wrapping_mul(0x100000001b3)
                    });
                detail = vec![
                    thin.to_string(),
                    a.thin.to_string(),
                    ids,
                    a.topology.to_string(),
                    a.components.to_string(),
                    a.genus.to_string(),
                    a.flat.to_string(),
                    if a.flat > 0 {
                        "unknown".into()
                    } else {
                        a.contact.is_none().to_string()
                    },
                    a.winding.map(|x| x.to_string()).unwrap_or_default(),
                    a.agrees_at_far_samples().to_string(),
                    a.probes.to_string(),
                    a.missed.to_string(),
                    a.near_probes.to_string(),
                    a.near_missed.to_string(),
                    a.ambiguous.to_string(),
                    a.sampled_faces.to_string(),
                    a.total_faces.to_string(),
                    format!("{hash:016x}"),
                    a.shortest.to_string(),
                    a.altitude_ratio.to_string(),
                    crate::trials::volume(&r.shape).to_string(),
                    r.checked.solid.to_string(),
                ];
            }
            Err(e) => panic!("unsupported fixture {mode} {tag} {op:?} {e:?}"),
        }
    }
    println!(
        "AUDIT,{tag},{mode},{op:?},{},{},{class},{:?},{:?},{},{},{}",
        split[4],
        split[12],
        r.indexed.status,
        r.checked.status,
        r.indexed.faces,
        r.indexed.vertices,
        detail.join(",")
    );
}

#[test]
#[ignore = "real meshes, strict Metal"]
fn audit_corpus() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    assert!(mopmesh::geometry_pipeline_options(&[]).metal_strict_math);
    let (d, q) = device();
    let mut lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    let cases = corpus_cases();
    let modes = std::env::var("MOPMESH_EFFORT").unwrap_or_else(|_| "thin".into());
    let four = std::env::var_os("MOPMESH_ALL_OPS").is_some();
    let filter = std::env::var("MOPMESH_ONE").unwrap_or_default();
    println!(
        "AUDIT,a,b,extent,axis,mode,op,split,fault,class,candidate,solid,faces,vertices,relaxed,thin,thin_pieces,topology,components,genus,flat,contact_free,winding,agrees,probes,misses,near,near_misses,ties,sampled,total,digest,shortest,ratio,volume,solid_code"
    );
    for mode in modes.split(',') {
        let (rt, policy) = runtime(&lab, mode);
        lab.runtime = rt;
        let mut ran = 0;
        for (tag, shapes, n) in &cases {
            if !tag.contains(&filter) {
                continue;
            }
            let mut src = prepare(&lab, shapes, &[PairJob::new(0, 1, 1, 1)]);
            src.candidates = *n;
            let (c, report, class, flags) = classify(&lab, &src, policy);
            let mut ops = vec![Op::Difference];
            if four {
                ops.extend([Op::Union, Op::Intersection, Op::ReverseDifference]);
            }
            for op in ops {
                let result = evaluate(&lab, &c, policy, op, src.slots + 4096);
                witness(mode, tag, shapes, &result, &report, class, &flags);
            }
            ran += 1;
        }
        assert!(ran > 0);
        println!("EFFORT_END,{mode},{ran}");
    }
}

// A complete untimed submission audits the indexed result, validates it
// and fingerprints the live adjacency and per-fragment classification.
// Timed submissions read the same 64-byte report at either endpoint.
use super::super::super::super::{Timer, device};
fn stamp(c: &Classified, lab: &Lab, policy: Policy) -> u64 {
    let e = lab.d.create_command_encoder(&Default::default());
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[c.split.faces(), c.split.links(), c.pair.sides()],
    );
    let (faces, rest) = raw.split_at(c.split.faces().size() as usize / 4);
    let (links, sides) = rest.split_at(c.split.links().size() as usize / 4);
    let stride = policy.layout().face_bytes() as usize / 4;
    let mut h = 0xcbf29ce484222325u64;
    for (i, r) in faces.chunks_exact(stride).enumerate() {
        let first = i * policy.layout().pieces() as usize;
        let n = r[stride - 3] as usize;
        assert!(n <= policy.layout().pieces() as usize);
        for &x in std::iter::once(&r[stride - 3])
            .chain(&links[4 * first..][..4 * n])
            .chain(&sides[first..][..n])
        {
            h = (h ^ u64::from(x)).wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn timed(
    lab: &Lab,
    timer: &Timer,
    src: &Operands,
    policy: Policy,
    checked: bool,
    expected: &BooleanReport,
) -> super::super::super::super::Sample {
    let start = timer.start();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let c = lab.classify_with(src, policy, &mut e);
    let cap = expected.capacity;
    let raw = if checked {
        let out = c.pair.select(Op::Difference, cap).unwrap().encode(&mut e);
        app::finish(&lab.d, &lab.q, e, &[out.reports()])
    } else {
        let out = c.pair.preview(Op::Difference, cap).unwrap().encode(&mut e);
        app::finish(&lab.d, &lab.q, e, &[out.reports()])
    };
    let sample = timer.stop(lab, start, false);
    assert_eq!(decode(&raw, policy), *expected);
    sample
}

#[test]
#[ignore = "opt-in real corpus, strict Metal on AC"]
fn time_corpus() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let (d, q) = device();
    let timer = Timer::new(&d);
    let mut lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    let cases = corpus_cases();
    let modes =
        std::env::var("MOPMESH_EFFORT").unwrap_or_else(|_| "strict,links,thin,lean,fast".into());
    let repeats: usize = std::env::var("MOPMESH_REPEATS").map_or(3, |v| v.parse().unwrap());
    let runs = modes
        .split(',')
        .map(|s| (s, runtime(&lab, s)))
        .collect::<Vec<_>>();
    let filter = std::env::var("MOPMESH_ONE").unwrap_or_default();
    let mut complete = 0;
    println!(
        "TIMES,a,b,extent,axis,mode,endpoint,round,wall,search,cuts,split,verify,classify,select,index,build,check"
    );
    println!(
        "AUDIT,a,b,extent,axis,mode,op,split,fault,class,candidate,solid,faces,vertices,relaxed,thin,thin_pieces,topology,components,genus,flat,contact_free,winding,agrees,probes,misses,near,near_misses,ties,sampled,total,digest,shortest,ratio,volume,solid_code"
    );
    for (tag, shapes, n) in &cases {
        if !tag.contains(&filter) {
            continue;
        }
        let mut warm = Vec::new();
        let mut schedule = Vec::new();
        for (i, (mode, (rt, policy))) in runs.iter().enumerate() {
            lab.runtime = rt.clone();
            let mut src = prepare(&lab, shapes, &[PairJob::new(0, 1, 1, 1)]);
            src.candidates = *n;
            let (c, report, class, flags) = classify(&lab, &src, *policy);
            let result = evaluate(&lab, &c, *policy, Op::Difference, src.slots + 4096);
            witness(mode, tag, shapes, &result, &report, class, &flags);
            if class == 1 {
                let links = stamp(&c, &lab, *policy);
                println!("LINKS,{tag},{mode},{links:016x}");
            }
            schedule.push((i, false));
            schedule.push((i, true));
            warm.push((src, result.indexed, result.checked));
        }
        for rep in 0..repeats {
            for j in 0..schedule.len() {
                let order = if rep % 2 == 0 {
                    j
                } else {
                    schedule.len() - 1 - j
                };
                let (i, checked) = schedule[(order + complete + rep / 2) % schedule.len()];
                let (mode, (_, policy)) = &runs[i];
                let (src, preview, valid) = &warm[i];
                let s = timed(
                    &lab,
                    &timer,
                    src,
                    *policy,
                    checked,
                    if checked { valid } else { preview },
                );
                let endpoint = if !checked {
                    "preview"
                } else if matches!(*mode, "links" | "fast" | "lean" | "wide_lean" | "wide_fast") {
                    "diagnostic"
                } else {
                    "checked"
                };
                println!(
                    "TIMES,{tag},{mode},{endpoint},{rep},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                    s.wall,
                    s.search,
                    s.cuts,
                    s.split,
                    s.verify,
                    s.classify,
                    s.select,
                    s.index,
                    s.build,
                    s.check
                );
            }
        }
        complete += 1;
    }
    assert!(complete > 0);
    println!("TIMED_END,{complete},{repeats}");
}

#[test]
#[ignore = "strict Metal, isolated split policies"]
fn never_certify_links() {
    use mopmesh::workgroup::{Batch, gpu::SetupError};
    let mut lab = Lab::new();
    let a = Shape::default().block([8.; 3], [10.; 3], false);
    let b = Shape::default().block([9.; 3], [11.; 3], false);
    for mode in ["links", "wide_lean"] {
        let (rt, policy) = runtime(&lab, mode);
        lab.runtime = rt;
        let job = PairJob::new(0, 1, 1, 1);
        let src = prepare(&lab, &[a.clone(), b.clone()], &[job]);
        let jobs = app::storage(&lab.d, "guard", &job.words());
        let cut = src.solid.intersections(&jobs, 1, 144).unwrap();
        for other in [Policy::Compact, Policy::Wide, Policy::Adaptive] {
            if policy != other {
                assert!(matches!(
                    cut.corefine_with_policy(src.slots, other),
                    Err(SetupError::IncompatibleBenchmarkLayout)
                ));
            }
        }
        let mut e = lab.d.create_command_encoder(&Default::default());
        let c = lab.classify_with(&src, policy, &mut e);
        let candidate = c.pair.preview(Op::Difference, 128).unwrap().encode(&mut e);
        let mut reader = candidate.prepare_readback().unwrap();
        reader.encode(&mut e).unwrap();
        let result = candidate.validate().unwrap().encode(&mut e);
        let raw = app::finish(
            &lab.d,
            &lab.q,
            e,
            &[c.split.reports(), result.reports(), result.batch().mesh()],
        );
        let rows = pollster::block_on(reader.readback()).unwrap();
        assert!(BooleanReport::preview_ready(&rows));
        assert_eq!(raw[4], 9);
        let row = decode(&raw[16..], policy);
        assert_eq!((row.status, row.solid, row.epoch), (S::Indexed, 1, 0));
        let batch = Batch::from_words(raw[32..].to_vec()).unwrap();
        assert_eq!(batch.layout().meshes()[0].face_count, 0);
    }
}
