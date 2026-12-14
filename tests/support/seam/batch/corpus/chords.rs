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

fn stream(lab: &Lab, root: &Path) -> Stream {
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
    let traces = app::storage(&lab.d, "polygon queries", &vec![0u32; tasks.len() * ROW]);
    let faces = app::storage(&lab.d, "source rows", &tasks);
    let capture = kernel(
        lab,
        "flat_chord_capture",
        &[
            "wide_split",
            "path_split",
            "deferred_quality",
            "bench_paths_only",
            "bench_chord_capture",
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
