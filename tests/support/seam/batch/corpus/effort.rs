//! Preview and sliver experiments. Compute operations on the same split,
//! then run the ordinary solid checks and an independent, stored-f32 audit.
use super::super::super::super::variants;
#[path = "mixed_effort.rs"]
mod mixed;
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
        "guarded" => return (Runtime::with_adaptive_verification(&lab.d), policy),
        "reuse" => return (Runtime::with_contact_reuse(&lab.d), policy),
        "adaptive" => return (Runtime::new(&lab.d), Policy::Adaptive),
        "strict" | "wide" => return (Runtime::new(&lab.d), policy),
        "links" => vec!["bench_links"],
        "floor" => vec!["deferred_quality", "bench_floor"],
        "retile" => vec!["deferred_quality", "bench_retile"],
        "thin" | "wide_thin" => vec!["deferred_quality"],
        "lean" | "wide_lean" => vec!["deferred_quality", "bench_links"],
        "raw" => vec!["deferred_quality", "bench_lex_split"],
        "fast" | "wide_fast" => vec!["deferred_quality", "bench_links", "bench_lex_split"],
        _ => panic!("unknown effort experiment {mode}"),
    };
    if flags.contains(&"deferred_quality") {
        flags.push("bench_thin_trace");
    }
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
    cleanup: Option<mopmesh::workgroup::gpu::CleanupReport>,
}

fn evaluate(lab: &Lab, c: &Classified, policy: Policy, op: Op, cap: u32) -> ResultRow {
    let mut e = lab.d.create_command_encoder(&Default::default());
    let pending = c.pair.construct(op, cap).unwrap().encode(&mut e);
    finish_candidate(lab, policy, e, pending)
}

fn finish_candidate(
    lab: &Lab,
    policy: Policy,
    mut e: mopmesh::wgpu::CommandEncoder,
    pending: mopmesh::workgroup::gpu::IndexedMesh,
) -> ResultRow {
    let index = pending.reports().clone();
    let checked = pending
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
    let mut buffers = vec![
        &index,
        checked.reports(),
        checked.positions().values(),
        checked.triangles(),
        checked.origins(),
    ];
    if let Some(edits) = checked.edits() {
        buffers.push(edits.reports());
    }
    let raw = app::finish(&lab.d, &lab.q, e, &buffers);
    let cleanup = checked.edits().map(|_| {
        mopmesh::workgroup::gpu::CleanupReport::from_bytes(bytemuck::cast_slice(
            &raw[raw.len() - 16..],
        ))
        .unwrap()
    });
    let indexed = decode(&raw, policy);
    let cap = indexed.capacity;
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
        cleanup,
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
    expected: &[BooleanReport],
) -> super::super::super::super::Sample {
    let start = timer.start();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let c = lab.classify_with(src, policy, &mut e);
    let cap = expected[0].capacity;
    let raw = if checked {
        let out = c
            .pair
            .construct(Op::Difference, cap)
            .unwrap()
            .encode(&mut e)
            .prepare_geometry()
            .unwrap()
            .validate_solid()
            .unwrap()
            .encode(&mut e);
        app::finish(&lab.d, &lab.q, e, &[out.reports()])
    } else {
        let out = c
            .pair
            .construct(Op::Difference, cap)
            .unwrap()
            .encode(&mut e);
        app::finish(&lab.d, &lab.q, e, &[out.reports()])
    };
    let sample = timer.stop(lab, start, false);
    assert_eq!(raw.len(), expected.len() * 16);
    for (words, report) in raw.as_chunks::<16>().0.iter().zip(expected) {
        assert_eq!(decode(words, policy), *report);
    }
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
                    std::slice::from_ref(if checked { valid } else { preview }),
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
        let candidate = c
            .pair
            .construct(Op::Difference, 128)
            .unwrap()
            .encode(&mut e);
        let mut reader = candidate.prepare_readback().unwrap();
        reader.encode(&mut e).unwrap();
        let result = candidate
            .prepare_geometry()
            .unwrap()
            .validate_solid()
            .unwrap()
            .encode(&mut e);
        let raw = app::finish(
            &lab.d,
            &lab.q,
            e,
            &[c.split.reports(), result.reports(), result.batch().mesh()],
        );
        let rows = pollster::block_on(reader.readback()).unwrap();
        assert!(BooleanReport::mesh_ready(&rows));
        assert_eq!(raw[4], 9);
        let row = decode(&raw[16..], policy);
        assert_eq!((row.status, row.solid, row.epoch), (S::Indexed, 1, 0));
        let batch = Batch::from_words(raw[32..].to_vec()).unwrap();
        assert_eq!(batch.layout().meshes()[0].face_count, 0);
    }
}

// Falsify each part of the certificate on copies. The benchmark kernel
// also requires a live pair and matching row counts before this proof.
#[test]
#[ignore = "strict Metal, instrumented unchanged source proof"]
fn source_proof_inputs() {
    use mopmesh::wgpu;
    use workgroup::config::WorkgroupConfig;
    let lab = Lab::new();
    let shader = variants(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "check_proof",
        &[],
    );
    let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("source proof"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let k = app::Kernel::new(
        &lab.d,
        &module,
        "check_proof",
        Some(WorkgroupConfig::linear(64)),
    );
    let a = Shape::default().block([8.; 3], [10.; 3], false);
    let b = Shape::default().block([11.; 3], [12.; 3], false);
    let traced = variants(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
        "kernels::prepared_verify",
        &["reuse_contacts", "bench_proof_probe"],
    );
    let instrumented = Lab {
        d: lab.d.clone(),
        q: lab.q.clone(),
        runtime: benchmark::source_proof(&lab.d, &traced).unwrap(),
    };
    let input = prepare(
        &instrumented,
        &[a.clone(), b.clone()],
        &[PairJob::new(0, 1, 1, 1)],
    );
    let mut cmd = lab.d.create_command_encoder(&Default::default());
    let trial = instrumented.classify_with(&input, Policy::Compact, &mut cmd);
    let hits = app::finish(&lab.d, &lab.q, cmd, &[trial.split.reports()]);
    assert!(hits[15] > 0, "Verifier did not skip any contacts");
    let src = prepare(&lab, &[a, b], &[PairJob::new(0, 1, 1, 1)]);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let c = lab.classify_with(&src, Policy::Compact, &mut e);
    let s = src.solid.surface();
    let data = app::finish(&lab.d, &lab.q, e, &[c.split.reports(), c.split.faces()]);
    assert_eq!(data[4], 8);
    assert_eq!(&hits[..15], &data[..15]);
    assert_eq!(data[15], 0);
    let proof =
        |rows: &[u32], solid: &wgpu::Buffer, triangles: &wgpu::Buffer, features: &wgpu::Buffer| {
            let prior = app::storage(&lab.d, "prior", &rows[..16]);
            let faces = app::storage(&lab.d, "faces", &rows[16..]);
            let out = app::storage(&lab.d, "bits", &[u32::MAX; 24 * 32]);
            let mut e = lab.d.create_command_encoder(&Default::default());
            k.bind(&[
                (0, s.descriptors()),
                (1, &prior),
                (2, &faces),
                (3, &out),
                (4, solid),
                (5, triangles),
                (6, features),
            ])
            .encode(&mut e, 32);
            let bits = app::finish(&lab.d, &lab.q, e, &[&out]);
            for pair in bits.as_chunks::<48>().0 {
                assert_eq!(&pair[..24], &bits[..24]);
                assert_eq!(&pair[24..], &[0; 24]);
            }
            bits[..24].to_vec()
        };
    let solid = src.solid.reports();
    let features = s.features().unwrap();
    let runs = |r: &[u32]| proof(r, solid, s.triangles(), features);
    assert_eq!(runs(&data), vec![1; 24]);
    let mut stale = data.clone();
    stale[2] += 1;
    assert_eq!(runs(&stale), [vec![0; 12], vec![1; 12]].concat());
    // Point bits, local and opposite keys, order, cut flags and counts.
    for i in [0, 3, 7, 192, 195, 364, 365] {
        let mut broken = data.clone();
        broken[16 + i] ^= 1;
        assert_eq!(runs(&broken), [vec![0], vec![1; 23]].concat(), "{i}");
    }
    let short_t = app::storage(&lab.d, "one triangle", &[0u32; 16]);
    let short_f = app::storage(&lab.d, "one feature", &[0u32; 8]);
    let short_s = app::storage(&lab.d, "no solid", &[0u32; 8]);
    assert_eq!(proof(&data, &short_s, s.triangles(), features), vec![0; 24]);
    assert_eq!(proof(&data, solid, &short_t, features), vec![0; 24]);
    assert_eq!(proof(&data, solid, s.triangles(), &short_f), vec![0; 24]);
}

// Repeat cleanup at several independent edge limits on the exact same
// selected boundary. Never feed a previous candidate into the next cut.
#[test]
#[ignore = "real meshes, strict Metal"]
fn trim_slivers() {
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let (d, q) = device();
    let mut lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    let (rt, policy) = runtime(&lab, "wide_thin");
    lab.runtime = rt;
    println!(
        "TRIM,a,b,extent,axis,control,limit,kind,faces,collapses,simplifications,attempted,rejected,max_move,solid,topology,contact_free,winding,thin,misses,probes,near_misses,near_probes,ties,bound"
    );
    let mut count = 0;
    for (tag, ab, n) in corpus_cases() {
        let mut src = prepare(&lab, &ab, &[PairJob::new(0, 1, 1, 1)]);
        src.candidates = n;
        let (c, _, class, _) = classify(&lab, &src, policy);
        if class != 1 {
            continue;
        }
        let cap = src.slots + 4096;
        let base = evaluate(&lab, &c, policy, Op::Difference, cap);
        assert_eq!(base.indexed.status, S::Indexed);
        let status = base.checked.status;
        let control = sat::audit::audit(&ab[0], &ab[1], &base.shape, Op::Difference).unwrap();
        assert!(control.embedded());
        count += 1;
        for limit in [1. / 65536., 1. / 4096., 1. / 256., 1. / 64.] {
            for kind in ["collapse", "both"] {
                let options = mopmesh::workgroup::gpu::BooleanCleanup {
                    short_edge: limit,
                    simplify_distance: if kind == "both" { limit } else { 0. },
                    simplify_angle_degrees: 1.,
                    ..Default::default()
                };
                let mut e = lab.d.create_command_encoder(&Default::default());
                let candidate = c
                    .pair
                    .construct_with_cleanup(Op::Difference, cap, options, None)
                    .unwrap()
                    .encode(&mut e);
                let result = finish_candidate(&lab, policy, e, candidate);
                assert_eq!(result.indexed.status, S::Indexed);
                let x = result.cleanup.unwrap();
                assert!(x.max_move <= limit);
                if x.short_collapses + x.simplifications == 0 {
                    super::differences::same_mesh(&base.shape, &result.shape);
                }
                let a = sat::audit::audit_with_tolerance(
                    &ab[0],
                    &ab[1],
                    &result.shape,
                    Op::Difference,
                    limit as f64,
                )
                .unwrap();
                if result.checked.status == S::Valid {
                    assert!(a.embedded());
                }
                println!(
                    "TRIM,{tag},{status:?},{},{kind},{},{},{},{},{},{},{:?},{},{},{},{},{},{},{},{},{},{}",
                    f64::from(limit),
                    result.indexed.faces,
                    x.short_collapses,
                    x.simplifications,
                    x.attempted,
                    x.geometry_rejections,
                    f64::from(x.max_move),
                    result.checked.status,
                    a.topology,
                    a.flat == 0 && a.contact.is_none(),
                    a.winding == Some(true),
                    a.thin,
                    a.missed,
                    a.probes,
                    a.near_missed,
                    a.near_probes,
                    a.ambiguous,
                    contraction(&base, &result, limit)
                );
            }
        }
    }
    println!("TRIM_END,{count}");
}
// Recover the actual vertex map from retained piece IDs and local
// corners. Check both directions of the triangle correspondence,
// including the edges left behind by collapsed faces.
fn contraction(before: &ResultRow, after: &ResultRow, limit: f32) -> f64 {
    contraction_bound(
        &before.shape,
        &before.origins,
        &after.shape,
        &after.origins,
        limit,
    )
}

pub(super) fn contraction_bound(
    before: &Shape,
    old_ids: &[u32],
    after: &Shape,
    new_ids: &[u32],
    limit: f32,
) -> f64 {
    use std::collections::{HashMap, HashSet};
    let old: HashMap<_, _> = old_ids.iter().copied().zip(&before.faces).collect();
    assert_eq!(old.len(), before.faces.len());
    let mut map = vec![None; before.xyz.len()];
    let mut edges = HashSet::new();
    for (src, tri) in new_ids.iter().zip(&after.faces) {
        let input = old[src];
        for i in 0..3 {
            let new = tri[i];
            assert_eq!(*map[input[i] as usize].get_or_insert(new), new);
            edges.insert((new, tri[(i + 1) % 3]));
        }
    }
    let mut longest = 0f64;
    for (v, new) in map.iter().enumerate() {
        let p = before.xyz[v];
        let q = after.xyz[new.expect("all old stars retain at least one face") as usize];
        // Recompute travel from stored endpoints in f64, independent of
        // the GPU report's f32 square root.
        let d2: f64 = (0..3)
            .map(|k| (f64::from(p[k]) - f64::from(q[k])).powi(2))
            .sum();
        longest = longest.max(d2);
    }
    assert!(longest <= f64::from(limit).powi(2));
    let mut faces = new_ids.iter();
    for (id, f) in old_ids.iter().zip(&before.faces) {
        let [a, b, c] = f.map(|v| map[v as usize].unwrap());
        if a == b || b == c || c == a {
            for e in [(a, b), (b, c), (c, a)] {
                assert!(e.0 == e.1 || edges.contains(&e));
            }
        } else {
            assert_eq!(faces.next(), Some(id));
        }
    }
    assert_eq!(faces.next(), None);
    longest.sqrt()
}

// Separate the first display, optional validation on the exact same
// allocation, report-only transfer and input capture. Recheck motion
// budgets at different scales. All input transformations must be exact.
#[test]
#[ignore = "strict Metal, translated and scaled real mesh controls"]
fn frame_controls() {
    use mopmesh::workgroup::gpu::BooleanCleanup;
    use std::time::Instant;
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let (d, q) = device();
    let mut lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    let (rt, policy) = runtime(&lab, "wide_thin");
    lab.runtime = rt;
    println!(
        "FRAME,a,b,extent,axis,scale,offset,ulp,shortest,faces,thin,limit,edits,bound,checked,misses,probes,near_misses,near_probes,ties"
    );
    println!("COST,a,b,extent,axis,scale,offset,round,prepare,report,display,validate,checked");
    let targets = [
        "bunny,teapot,3,x",
        "bunny,cable,3,x",
        "bunny,roller,3,z",
        "bunny,holder,3,y",
    ];
    let mut count = 0;
    for (tag, original, n) in corpus_cases() {
        if !targets.contains(&tag.as_str()) {
            continue;
        }
        count += 1;
        for (scale, offset) in [(1f32, 0.), (0.5, 0.), (1., 0.125), (2., -0.25)] {
            let mut ab = original.clone();
            for p in ab.iter_mut().flat_map(|s| &mut s.xyz) {
                for x in &mut p[..3] {
                    let expected = f64::from(*x) * f64::from(scale) + offset;
                    *x = expected as f32;
                    assert_eq!(expected, f64::from(*x));
                    assert!((8. * scale..16. * scale).contains(x));
                }
            }
            let ulp = scale / 1048576.;
            let mut src = prepare(&lab, &ab, &[PairJob::new(0, 1, 1, 1)]);
            src.candidates = n;
            let (c, _, class, _) = classify(&lab, &src, policy);
            assert_eq!(class, 1, "{tag} {scale} {offset}");
            let cap = src.slots + 4096;
            let base = evaluate(&lab, &c, policy, Op::Difference, cap);
            assert_eq!(base.indexed.status, S::Indexed);
            let ref_mesh = sat::audit::audit(&ab[0], &ab[1], &base.shape, Op::Difference).unwrap();
            assert!(ref_mesh.agrees_at_far_samples());
            for limit in [ulp / 4., scale / 4096.] {
                let mut e = lab.d.create_command_encoder(&Default::default());
                let candidate = c
                    .pair
                    .construct_with_cleanup(
                        Op::Difference,
                        cap,
                        BooleanCleanup {
                            short_edge: limit,
                            ..Default::default()
                        },
                        None,
                    )
                    .unwrap()
                    .encode(&mut e);
                let r = finish_candidate(&lab, policy, e, candidate);
                assert_eq!(r.indexed.status, S::Indexed);
                let edits = r.cleanup.unwrap().short_collapses;
                if limit < ulp {
                    assert_eq!(edits, 0);
                    super::differences::same_mesh(&base.shape, &r.shape);
                }
                let a = sat::audit::audit_with_tolerance(
                    &ab[0],
                    &ab[1],
                    &r.shape,
                    Op::Difference,
                    f64::from(limit),
                )
                .unwrap();
                assert!(a.embedded());
                println!(
                    "FRAME,{tag},{scale},{offset},{},{},{},{},{},{edits},{},{:?},{},{},{},{},{}",
                    f64::from(ulp),
                    ref_mesh.shortest,
                    base.indexed.faces,
                    ref_mesh.thin,
                    f64::from(limit),
                    contraction(&base, &r, limit),
                    r.checked.status,
                    a.missed,
                    a.probes,
                    a.near_missed,
                    a.near_probes,
                    a.ambiguous
                );
            }
            let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.;
            for round in 0..3 {
                let t = Instant::now();
                let mut src = prepare(&lab, &ab, &[PairJob::new(0, 1, 1, 1)]);
                src.candidates = n;
                let e = lab.d.create_command_encoder(&Default::default());
                let cert = app::finish(&lab.d, &lab.q, e, &[src.solid.reports()]);
                let prep = ms(t);
                assert_eq!(cert.len(), 16);
                let t = Instant::now();
                let mut e = lab.d.create_command_encoder(&Default::default());
                let c = lab.classify_with(&src, policy, &mut e);
                let pending = c
                    .pair
                    .construct(Op::Difference, cap)
                    .unwrap()
                    .encode(&mut e);
                let first = app::finish(&lab.d, &lab.q, e, &[pending.reports()]);
                let display = ms(t);
                assert_eq!(decode(&first, policy), base.indexed);
                let t = Instant::now();
                let e = lab.d.create_command_encoder(&Default::default());
                let raw = app::finish(&lab.d, &lab.q, e, &[pending.reports()]);
                let report = ms(t);
                assert_eq!(raw, first);
                let t = Instant::now();
                let mut e = lab.d.create_command_encoder(&Default::default());
                let checked = pending
                    .prepare_geometry()
                    .unwrap()
                    .validate_solid()
                    .unwrap()
                    .encode(&mut e);
                let raw = app::finish(&lab.d, &lab.q, e, &[checked.reports()]);
                let validation = ms(t);
                assert_eq!(decode(&raw, policy), base.checked);
                println!(
                    "COST,{tag},{scale},{offset},{round},{prep},{report},{display},{validation},{:?}",
                    base.checked.status
                );
            }
        }
    }
    assert_eq!(count, targets.len());
    println!("FRAME_END,{count}");
}

// Public selection-quality policy compared bit-for-bit to the measured
// candidate path. The trace-only word and experimental runtime stay out
// of the library. Test all four selections on each classified batch.
#[test]
#[ignore = "strict Metal, opt-in corpus and production parity"]
fn public_selection_quality() {
    use super::differences::for_batches;
    use mopmesh::workgroup::SplitLayout;
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let (d, q) = device();
    let mut lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    let cases = corpus_cases();
    for mode in ["thin", "wide_thin"] {
        let (reference, policy) = runtime(&lab, mode);
        let production = Runtime::new(&lab.d);
        let reuse = Runtime::with_contact_reuse(&lab.d);
        let mut accepted = [0u32; 4];
        let mut count = 0;
        for_batches(&cases, |_, chunk, boxes, shapes, jobs| {
            let mut last = None;
            let cap = if boxes {
                96
            } else {
                shapes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| pair[0].faces.len() + pair[1].faces.len())
                    .max()
                    .unwrap() as u32
                    + 4096
            };
            for (test, rt) in [(&reference, false), (&production, true), (&reuse, true)] {
                lab.runtime = test.clone();
                let mut src = prepare(&lab, &shapes, &jobs);
                src.candidates = chunk.iter().map(|x| x.2).max().unwrap();
                let words = jobs.iter().map(|j| j.words()).collect::<Vec<_>>();
                let ids = app::storage(&lab.d, "quality jobs", &words);
                let cuts = src
                    .solid
                    .intersections(&ids, jobs.len() as u32, src.candidates)
                    .unwrap();
                let split = if rt {
                    cuts.corefine_for_selection(src.slots, policy.layout())
                } else {
                    cuts.corefine_with_policy(src.slots, policy)
                }
                .unwrap();
                assert_eq!(
                    split.layout(),
                    if mode == "thin" {
                        SplitLayout::Compact
                    } else {
                        SplitLayout::Wide
                    }
                );
                let pair = split.classify().unwrap();
                let mut e = lab.d.create_command_encoder(&Default::default());
                cuts.encode(&mut e);
                split.encode(&mut e);
                pair.encode(&mut e);
                let raw = app::finish(
                    &lab.d,
                    &lab.q,
                    e,
                    &[
                        split.reports(),
                        pair.reports(),
                        split.faces(),
                        split.links(),
                        pair.sides(),
                    ],
                );
                let (reports, rest) = raw.split_at(jobs.len() * 32);
                let (faces, rest) = rest.split_at(split.faces().size() as usize / 4);
                let (links, sides) = rest.split_at(split.links().size() as usize / 4);
                let mut record = reports.to_vec();
                let stride = split.layout().face_bytes() as usize / 4;
                let pieces = split.layout().pieces() as usize;
                for j in 0..jobs.len() {
                    let r = &reports[16 * j..];
                    let ready = reports[16 * (jobs.len() + j) + 4] == 1;
                    if r[4] != 8 {
                        assert!(!ready);
                        continue;
                    }
                    let base = r[5] as usize;
                    for id in base..base + (r[7] + r[8]) as usize {
                        let row = &faces[id * stride..][..stride];
                        if rt {
                            assert_eq!(row[stride - 1], 0);
                        }
                        let n = row[stride - 3] as usize;
                        let first = id * pieces;
                        // Only compare live split data. This includes all
                        // per-corner weights used for attribute transfer.
                        let vertices = row[stride - 4] as usize;
                        let piece_start = 8 * split.layout().corners() as usize;
                        record.extend_from_slice(&row[stride - 4..stride - 1]);
                        record.extend_from_slice(&row[..vertices * 8]);
                        record.extend_from_slice(&row[piece_start..][..4 * n]);
                        record.extend_from_slice(&links[4 * first..][..4 * n]);
                        if ready {
                            record.extend_from_slice(&sides[first..][..n]);
                        }
                    }
                }
                for (ix, op) in [
                    Op::Difference,
                    Op::Union,
                    Op::Intersection,
                    Op::ReverseDifference,
                ]
                .into_iter()
                .enumerate()
                {
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let candidate = pair.construct(op, cap).unwrap().encode(&mut e);
                    let index = candidate.reports().clone();
                    let out = candidate
                        .prepare_geometry()
                        .unwrap()
                        .validate_solid()
                        .unwrap()
                        .encode(&mut e);
                    let words = app::finish(
                        &lab.d,
                        &lab.q,
                        e,
                        &[
                            &index,
                            out.reports(),
                            out.positions().values(),
                            out.triangles(),
                            out.origins(),
                        ],
                    );
                    let (reports, rows) = words.split_at(32 * jobs.len());
                    record.extend_from_slice(reports);
                    let (points, rest) = rows.split_at(12 * cap as usize * jobs.len());
                    let (faces, origins) = rest.split_at(3 * cap as usize * jobs.len());
                    for (j, (_, ab, _)) in chunk.iter().enumerate() {
                        let p = decode(&reports[16 * j..], policy);
                        let checked = decode(&reports[16 * (j + jobs.len())..], policy);
                        if !BooleanReport::mesh_ready(&[p]) {
                            assert_ne!(checked.status, S::Valid);
                            continue;
                        }
                        let base = j * cap as usize;
                        let v = &points[12 * base..][..4 * p.vertices as usize];
                        let f = &faces[3 * base..][..3 * p.faces as usize];
                        record.extend_from_slice(v);
                        record.extend_from_slice(f);
                        record.extend_from_slice(&origins[base..][..p.faces as usize]);
                        if rt {
                            let shape = Shape {
                                xyz: v
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .map(|p| p.map(f32::from_bits))
                                    .collect(),
                                faces: f.as_chunks::<3>().0.to_vec(),
                            };
                            let audit = sat::audit::audit(&ab[0], &ab[1], &shape, op).unwrap();
                            assert!(audit.agrees_at_far_samples(), "{op:?} {audit:?}");
                            if !boxes && std::ptr::eq(test, &production) {
                                accepted[ix] += u32::from(checked.status == S::Valid);
                            }
                            if boxes {
                                assert_eq!(checked.status, S::Valid);
                            }
                        }
                    }
                }
                if let Some(old) = last.as_ref() {
                    assert!(&record == old, "{} mixed production parity", mode);
                } else {
                    last = Some(record);
                }
            }
            if !boxes {
                count += jobs.len();
            }
        });
        assert_eq!(count, 134);
        {
            assert_eq!(
                accepted,
                if mode == "thin" {
                    [66, 54, 70, 61]
                } else {
                    [74, 62, 79, 69]
                }
            );
        }
        println!("PARITY,{mode},{count},{accepted:?}");
    }
}
