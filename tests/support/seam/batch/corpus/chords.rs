//! Replay the actual visibility requests from the wide x placement.
//! The chronological stream is frozen so no answer affects a later input.
use super::super::super::super::super::fragment::sample;
use super::*;

const LIMIT: usize = 512;
const HEAD: usize = 4 + 20 * 32;
const ROW: usize = HEAD + 36 * LIMIT;

fn kernel(lab: &Lab, name: &str, features: &[&str], entry: &str) -> app::Kernel {
    let src = app::shader_features(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        name,
        features,
    );
    let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    app::Kernel::new(&lab.d, &module, entry, None)
}

struct Stream {
    traces: wgpu::Buffer,
    ids: Vec<u32>,
    clear: Vec<bool>,
    dense: usize,
}

struct Capture {
    traces: wgpu::Buffer,
    raw: Vec<u32>,
    data: Vec<u32>,
    tasks: Vec<[u32; 4]>,
    stride: usize,
}

fn capture_split(lab: &Lab, root: &Path, repair: bool) -> Capture {
    let shapes = real(root, "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let ids = app::storage(&lab.d, "jobs", &jobs[0].words());
    let src = prepare(lab, &shapes, &jobs);
    let layout = SplitLayout::Wide;
    let cuts = src.solid.intersections(&ids, 1, src.candidates).unwrap();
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
    let surface = src.solid.surface();
    let mut e = lab.d.create_command_encoder(&Default::default());
    cuts.encode(&mut e);
    split.encode(&mut e);
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[
            cuts.reports(),
            split.reports(),
            surface.descriptors(),
            split.faces(),
        ],
    );
    assert_eq!((raw[4], raw[20]), (2, 9));
    let stride = layout.face_bytes() as usize / 4;
    let mut tasks = vec![];
    for (i, t) in raw[64..].chunks_exact(stride).enumerate() {
        let side = usize::from(i >= shapes[0].faces.len());
        let face = (i - side * shapes[0].faces.len()) as u32;
        assert_eq!(t[stride - 2], 1);
        if t[stride - 4] > 3 {
            tasks.push([side as u32, face, raw[32 + 16 * side + 1] + face, i as u32]);
        }
    }
    assert_eq!(tasks.len(), 187);
    tasks.sort_by_key(|r| r[3] != 571);
    assert_eq!(tasks[0][3], 571);
    let width = if repair { REPAIR_ROW } else { ROW };
    let traces = app::storage(&lab.d, "polygon queries", &vec![0u32; tasks.len() * width]);
    let faces = app::storage(&lab.d, "source rows", &tasks);
    let capture = kernel(
        lab,
        "flat_chord_capture",
        &[
            "wide_split",
            "path_split",
            "deferred_quality",
            "bench_paths_only",
            if repair {
                "bench_repair_capture"
            } else {
                "bench_chord_capture"
            },
        ],
        "capture",
    );
    let pass = capture.bind(&[
        (0, &traces),
        (1, &faces),
        (2, surface.triangles()),
        (3, surface.features().unwrap()),
        (4, cuts.reports()),
        (5, cuts.faces()),
        (6, cuts.cuts()),
        (7, split.faces()),
    ]);
    let mut e = lab.d.create_command_encoder(&Default::default());
    pass.encode(&mut e, 1);
    let data = app::finish(&lab.d, &lab.q, e, &[&traces]);
    Capture {
        traces,
        raw,
        data,
        tasks,
        stride,
    }
}

fn stream(lab: &Lab, root: &Path) -> Stream {
    let Capture {
        traces,
        raw,
        data,
        tasks,
        stride,
    } = capture_split(lab, root, false);
    let mut ids = vec![];
    let mut clear = vec![];
    let mut dense = 0;
    let mut histogram = [0; 33];
    assert_eq!(data.len(), ROW * tasks.len());
    for (i, row) in data.as_chunks::<ROW>().0.iter().enumerate() {
        let f = tasks[i][3] as usize;
        let end = 64 + (f + 1) * stride;
        assert_eq!([row[1], row[3]], raw[end - 4..end - 2], "face {f}");
        let n = row[1];
        assert!(row[0] < 3 && (5..=32).contains(&n));
        let count = row[2] as usize;
        assert!(count <= LIMIT, "trace overflow on {f}");
        let mut ranks = 0u32;
        for v in row[4..HEAD].as_chunks::<20>().0.iter().take(n as usize) {
            assert!(v[0] < 32768 && v[1] < 32768 && v[2] < n && (1..=7).contains(&v[3]));
            assert_eq!(ranks & (1 << v[2]), 0);
            ranks |= 1 << v[2];
        }
        for (q, query) in row[HEAD..]
            .as_chunks::<36>()
            .0
            .iter()
            .take(count)
            .enumerate()
        {
            let [bits, p, t, ok]: [u32; 4] = query[..4].try_into().unwrap();
            assert!(p < 32u32 && t < 32u32 && p != t && ok < 2u32);
            assert!(bits & (1u32 << p) != 0 && bits & (1u32 << t) != 0);
            assert!(bits.count_ones() >= 4);
            histogram[bits.count_ones() as usize] += 1;
            let mut seen = 0u32;
            for (lane, &v) in query[4..].iter().enumerate() {
                if bits & (1u32 << lane) != 0 {
                    assert!(v < n && seen & (1u32 << v) == 0);
                    seen |= 1u32 << v;
                }
            }
            ids.push((i * LIMIT + q) as u32);
            clear.push(ok == 1);
        }
        if i == 0 {
            dense = ids.len();
            assert_eq!((n, row[3]), (31, 53));
        }
    }
    assert!(dense > 0 && ids.len() > dense);
    println!("CHORD_TRACE,{dense},{},{histogram:?}", ids.len());
    Stream {
        traces,
        ids,
        clear,
        dense,
    }
}

#[test]
#[ignore = "strict Metal, replay actual cut-path diagonal tests and audit ballots"]
fn visibility() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = fusion::subgroup_device();
    let timer = Timer::new(&lab.d);
    let stream = stream(&lab, Path::new(&root));
    let mut words = vec![0u32; 4];
    words.extend(&stream.ids);
    let ops = app::storage(&lab.d, "trace ids", &words);
    let poison = vec![u32::MAX; 4 * stream.ids.len()];
    let results = app::storage(&lab.d, "chord results", &poison);
    let variants = [
        ("walk", &["bench_break"][..]),
        ("serial", &[][..]),
        ("ballot", &["subgroups"][..]),
        ("queue", &["subgroups", "bench_queue"][..]),
        (
            "audit",
            &["subgroups", "bench_queue", "bench_sign_audit"][..],
        ),
    ]
    .map(|(name, features)| {
        let k = kernel(&lab, "flat_chords", features, "replay");
        (
            name,
            k.bind(&[(0, &stream.traces), (1, &ops), (2, &results)]),
        )
    });
    for (subset, n) in [("571", stream.dense), ("all", stream.ids.len())] {
        // Keep the exhaustive blocker sets across forced-exact,
        // fallback, portable and live modes, not just within a mode.
        let mut baseline = None;
        for (mode, budget, portable, exact) in [
            ("emulated", 32, 1, 0),
            ("forced", 0, 0, 1),
            ("exact", 32, 0, 1),
            ("live", 32, 0, 0),
        ] {
            let params = [n as u32, budget, portable, exact];
            lab.q.write_buffer(&ops, 0, bytemuck::cast_slice(&params));
            for (name, k) in &variants {
                lab.q
                    .write_buffer(&results, 0, bytemuck::cast_slice(&poison));
                let (_, raw) = sample(&lab, &timer, k, &[&results]);
                assert_eq!(&raw[n * 4..], &poison[n * 4..]);
                let mut traffic = [0u32; 4];
                let mut masks = vec![];
                for (id, r) in raw[..n * 4].as_chunks::<4>().0.iter().enumerate() {
                    assert_eq!(r[0] == 0, stream.clear[id], "{subset} {mode} {name} {id}");
                    assert_eq!(r[0] & !r[1], 0);
                    let ballot = portable == 0 && !matches!(*name, "serial" | "walk");
                    assert_eq!(r[3] >> 2, u32::from(ballot));
                    assert!(r[3] & 2 == 0 && r[2] <= 4 * r[1].count_ones());
                    masks.push([r[0], r[1]]);
                    traffic[0] += r[0].count_ones();
                    traffic[1] += r[1].count_ones();
                    traffic[2] += r[2];
                    traffic[3] += r[3] & 1;
                }
                if *name != "walk" {
                    assert!(
                        *baseline.get_or_insert_with(|| masks.clone()) == masks,
                        "{subset} {mode} {name}"
                    );
                }
                if matches!(*name, "queue" | "audit") && portable == 0 {
                    match mode {
                        "forced" => assert!(traffic[3] > 0),
                        "exact" if subset == "all" => assert!(traffic[3] > 0),
                        _ => assert_eq!(traffic[3], 0),
                    }
                } else {
                    assert_eq!(traffic[3], 0);
                }
                println!("CHORD_WORK,{subset},{mode},{name},{n},{traffic:?}");
            }
            if mode != "live" {
                continue;
            }
            let variants = &variants[..4];
            for round in 0..20 {
                for offset in 0..variants.len() {
                    let i = (round + offset) % variants.len();
                    let (name, pass) = &variants[if round < 10 {
                        i
                    } else {
                        variants.len() - 1 - i
                    }];
                    lab.q
                        .write_buffer(&results, 0, bytemuck::cast_slice(&poison));
                    let (ms, raw) = sample(&lab, &timer, pass, &[&results]);
                    for (k, r) in raw[..4 * n].as_chunks::<4>().0.iter().enumerate() {
                        assert_eq!(r[0] == 0, stream.clear[k]);
                        assert_eq!(
                            r[3],
                            if matches!(*name, "walk" | "serial") {
                                0
                            } else {
                                4
                            }
                        );
                    }
                    if round % 10 >= 2 {
                        println!("CHORD_TIME,{subset},{name},{round},{ms:.6}");
                    }
                }
            }
        }
    }
}

const REPAIR_ROW: usize = 64 + LIMIT * 4;
const REPAIR_RESULTS: usize = 128 + LIMIT * 4;

// Reconstruct each directed table from triangle incidence on the
// CPU. Every final triangle must survive production's cyclic reorder.
fn verify_repair(capture: &Capture, s: usize, results: &mut [u32]) -> usize {
    let row = &capture.data[s * REPAIR_ROW..][..REPAIR_ROW];
    let [n, pieces, count, flips]: [u32; 4] = row[..4].try_into().unwrap();
    assert!((5..=32).contains(&n) && (1..=59).contains(&pieces));
    assert!((1..=LIMIT).contains(&(count as usize)));
    let unpack = |t: u32| [t & 31, (t >> 5) & 31, (t >> 10) & 31];
    let encode = |[i, j, k]: [u32; 3]| i | (j << 5) | (k << 10);
    let mut tris = row[4..][..pieces as usize]
        .iter()
        .copied()
        .map(unpack)
        .collect::<Vec<_>>();
    for t in &tris {
        assert!(t.iter().all(|&i| i < n));
    }
    let mut writes = 0;
    for (q, &[edge, a, b, changed]) in row[64..]
        .as_chunks::<4>()
        .0
        .iter()
        .take(count as usize)
        .enumerate()
    {
        let i = edge & 31;
        let j = edge >> 5;
        assert!(i < n && j < n && i != j && changed <= 1);
        let mut expected = [0; 4];
        for (id, t) in tris.iter().enumerate() {
            if !t.contains(&i) || !t.contains(&j) {
                continue;
            }
            let x = t.iter().position(|&v| v == i).unwrap();
            let side = usize::from(t[(x + 1) % 3] != j);
            assert_eq!(expected[side], 0);
            expected[side] = ((id as u32 + 1) << 5) | t[(x + 2 - side) % 3];
            expected[2 + id / 32] |= 1 << (id % 32);
        }
        assert_eq!([a, b], expected[..2], "trace {s} step {q}");
        results[128 + 4 * q..][..4].copy_from_slice(&expected);
        if changed == 1 {
            assert!(a > 0 && b > 0);
            let (k, l) = (a & 31, b & 31);
            tris[(a >> 5) as usize - 1] = [k, l, j];
            tris[(b >> 5) as usize - 1] = [l, k, i];
            writes += 1;
        }
    }
    assert_eq!(writes, flips);
    results[..128].fill(0);
    for (id, &tri) in tris.iter().enumerate() {
        for v in tri {
            results[4 * v as usize + id / 32] |= 1 << (id % 32);
        }
        results[4 * (id % 32) + 2 + id / 32] = encode(tri);
    }
    let canonical = |[i, j, k]: [u32; 3]| [i, j, k].min([j, k, i]).min([k, i, j]);
    let mut ours = tris.into_iter().map(canonical).collect::<Vec<_>>();
    let face = capture.tasks[s][3] as usize;
    let production = &capture.raw[64 + capture.stride * face + 8 * 32..][..4 * pieces as usize];
    let mut reference = production
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[i, j, k, _]| canonical([i, j, k]))
        .collect::<Vec<_>>();
    ours.sort_unstable();
    reference.sort_unstable();
    assert_eq!(ours, reference, "production pieces for {face}");
    flips as usize
}

#[test]
#[ignore = "strict Metal, shared incidence on the original sequence of flips"]
fn repair_owners() {
    use workgroup::config::WorkgroupConfig;
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = fusion::subgroup_device();
    let timer = Timer::new(&lab.d);
    let capture = capture_split(&lab, Path::new(&root), true);
    let mut active = vec![];
    let mut total = 0u32;
    for (s, row) in capture.data.as_chunks::<REPAIR_ROW>().0.iter().enumerate() {
        let face = capture.tasks[s][3] as usize;
        let end = 64 + capture.stride * (face + 1);
        assert_eq!(row[..2], capture.raw[end - 4..end - 2], "face {face}");
        if row[2] > 0 {
            active.push(s as u32);
            total += row[2];
            println!(
                "REPAIR_WORK,{face},{},{},{},{}",
                row[0], row[1], row[2], row[3]
            );
        }
    }
    active.sort_by_key(|&i| std::cmp::Reverse(capture.data[i as usize * REPAIR_ROW + 2]));
    assert_eq!(active.len(), 12);
    assert!(active.contains(&0));
    println!("REPAIR_STEPS,{total}");
    let build = |name: &str, shared: bool, slots: u32, short: bool, audit: bool| {
        let mut flags = vec![];
        let mut config = WorkgroupConfig::linear(256);
        if slots > 0 {
            flags.push("subgroups");
        }
        if name == "table" {
            flags.push("bench_owner_table");
        }
        if audit {
            flags.push("bench_owner_audit");
        }
        if shared {
            flags.push("bench_shared_masks");
            config = config.with_scratch_words((slots * 64).max(256) - u32::from(short));
        }
        let src = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
            "flat_repair_owners",
            &flags,
        );
        let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("repair index replay"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        app::Kernel::new(&lab.d, &module, "replay", Some(config))
    };
    let options = [
        ("table", false, 0),
        ("table", false, 1),
        ("table", false, 3),
        ("table", false, 8),
        ("private", false, 0),
        ("shuffle", false, 1),
        ("shuffle", false, 3),
        ("shuffle", false, 8),
        ("scratch", true, 1),
        ("scratch", true, 3),
        ("scratch", true, 8),
    ];
    let kernels = options.map(|(tag, shared, slots)| {
        (
            tag,
            slots,
            build(tag, shared, slots, false, false),
            build(tag, shared, slots, false, true),
        )
    });
    for (tag, ids) in [("571", &[0][..]), ("all", active.as_slice())] {
        let poison = vec![u32::MAX; ids.len() * REPAIR_RESULTS];
        let mut expected = poison.clone();
        let mut flips = 0;
        for (&s, row) in ids.iter().zip(expected.as_chunks_mut::<REPAIR_RESULTS>().0) {
            flips += verify_repair(&capture, s as usize, row);
        }
        assert_eq!(flips, if tag == "571" { 46 } else { 224 });
        let out = app::storage(&lab.d, "checked repair trace", &poison);
        let bind = |slots: u32, k: &app::Kernel| {
            let mut input = vec![ids.len() as u32, slots];
            input.extend_from_slice(ids);
            // The replay can precompute the union of publication
            // points for every slot in each workgroup round. A live
            // algorithm would have to discover the flips online.
            if slots > 0 {
                let mut published = 0;
                for round in ids.chunks(slots as usize) {
                    let mut updates = [0u32; LIMIT / 32];
                    updates[0] = 1;
                    for &s in round {
                        let row = &capture.data[s as usize * REPAIR_ROW..][..REPAIR_ROW];
                        for q in 1..row[2] as usize {
                            if row[64 + 4 * (q - 1) + 3] != 0 {
                                updates[q / 32] |= 1 << (q % 32);
                            }
                        }
                    }
                    published += updates.iter().map(|x| x.count_ones()).sum::<u32>();
                    input.extend_from_slice(&updates);
                }
                assert!(published > 0);
            }
            let plan = app::storage(&lab.d, "repair order", &input);
            k.bind(&[(0, &capture.traces), (1, &plan), (2, &out)])
        };
        let passes = kernels
            .each_ref()
            .map(|(name, slots, k, _)| (*name, *slots, bind(*slots, k)));
        let short = bind(8, &build("scratch", true, 8, true, false));
        assert!(sample(&lab, &timer, &short, &[&out]).1 == poison);
        for (name, slots, _, audit) in &kernels {
            lab.q.write_buffer(&out, 0, bytemuck::cast_slice(&poison));
            let pass = bind(*slots, audit);
            let data = sample(&lab, &timer, &pass, &[&out]).1;
            assert!(data == expected, "{tag} {name} {slots} full audit");
        }
        // Timed versions return every directed pair and triangle,
        // omitting the extra membership reconstruction on tables.
        for (&s, row) in ids.iter().zip(expected.as_chunks_mut::<REPAIR_RESULTS>().0) {
            for owner in row[..128].as_chunks_mut::<4>().0 {
                owner[..2].fill(0);
            }
            let count = capture.data[s as usize * REPAIR_ROW + 2] as usize;
            for query in row[128..][..4 * count].as_chunks_mut::<4>().0 {
                query[2..].fill(0);
            }
        }
        for round in 0..20 {
            for j in 0..passes.len() {
                let i = (round + j) % passes.len();
                let (name, slots, pass) =
                    &passes[if round < 10 { i } else { passes.len() - 1 - i }];
                lab.q.write_buffer(&out, 0, bytemuck::cast_slice(&poison));
                let (ms, raw) = sample(&lab, &timer, pass, &[&out]);
                assert_eq!(raw.len(), expected.len());
                if let Some(i) = raw.iter().zip(&expected).position(|(a, b)| a != b) {
                    panic!(
                        "{tag} {name} {slots} record {} word {} got {} expected {}",
                        i / REPAIR_RESULTS,
                        i % REPAIR_RESULTS,
                        raw[i],
                        expected[i]
                    );
                }
                if round % 10 >= 2 {
                    println!("REPAIR_REPLAY,{tag},{name},{slots},{round},{ms:.6}");
                }
            }
        }
    }
}
