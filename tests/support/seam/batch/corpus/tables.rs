//! Strict differential tests for graph placement variants.
use super::*;

const COMMON: &[&str] = &[
    "local_links",
    "ranked_ears",
    "boundary_order",
    "fine_cut_ranges",
];

fn make(lab: &Lab, layout: SplitLayout, fast: bool, extra: &[&str]) -> Kernels {
    Kernels::with_features(lab, layout, fast, 256, &[COMMON, extra].concat())
}

// Compare logical records. Verification owns every live neighbor
// after handoff. Unused neighbors may still contain old table entries.
pub(super) fn run(lab: &Lab, k: &Kernels, pair: &Pair, cap: u32, inspect: bool) -> (f64, Vec<u32>) {
    let start = Instant::now();
    let mut e = lab.d.create_command_encoder(&Default::default());
    let out = pair.encode(lab, k, &mut e, Op::Difference, cap, None);
    let raw = app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts]);
    let elapsed = start.elapsed().as_secs_f64() * 1000.;
    let mut result = raw.clone();
    if inspect {
        let mut cols: [Vec<u32>; 4] = Default::default();
        for row in raw[..pair.count as usize * RESULT].as_chunks::<RESULT>().0 {
            for (i, col) in cols.iter_mut().enumerate() {
                col.extend_from_slice(&row[16 * i..][..16]);
            }
        }
        let [cuts, split, labels, mut record] = cols;
        let b = &pair.bindings;
        parallel::append_live(
            lab,
            k.layout,
            &mut record,
            &[split, labels].concat(),
            &cuts,
            [
                &b[6],
                &b[7],
                &b[8],
                &b[9],
                &b[10],
                &b[12],
                &out.positions,
                &out.indices,
                &out.origins,
            ],
        );
        result.extend(record);
    }
    (elapsed, result)
}

fn compare_words(actual: &[u32], expected: &[u32]) {
    assert_eq!(actual.len(), expected.len());
    if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
        panic!("first mismatch at {i}: {} vs {}", actual[i], expected[i]);
    }
}

fn poison(lab: &Lab, b: &wgpu::Buffer) {
    lab.q.write_buffer(b, 0, &vec![0xa5; b.size() as usize]);
}

fn trace(lab: &Lab, pair: &Pair) -> Vec<[u32; 4]> {
    let b = &pair.bindings[11];
    let raw = read(lab, &[b]);
    let n = raw.len() / pair.count as usize;
    raw.chunks_exact(n)
        .map(|s| {
            let mut totals = [0; 4];
            for r in s[..4 * 256].as_chunks::<4>().0 {
                for i in 0..4 {
                    totals[i] += r[i];
                }
            }
            totals
        })
        .collect()
}

#[test]
#[ignore = "strict Metal, poison, short table, stale and concurrent jobs"]
fn device_table_guards() {
    let lab = device();
    let cube = |l, h| Shape::default().block([l; 3], [h; 3], false);
    let shapes = [cube(8., 10.), cube(9., 11.)];
    let jobs = [
        PairJob::new(0, 1, 2, 1),
        PairJob::new(0, 1, 1, 1),
        PairJob::new(1, 0, 1, 1),
    ];
    let src = prepare(&lab, &shapes, &jobs);
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        for fast in [true, false] {
            let pair = Pair::new(&lab, &src, &jobs, layout);
            let general = &["bench_table_general"][..];
            let control = make(&lab, layout, fast, general);
            let (_, expected) = run(&lab, &control, &pair, 96, true);
            assert_eq!(
                [
                    expected[53],
                    expected[RESULT + 53],
                    expected[2 * RESULT + 53]
                ],
                [4, 2, 2]
            );
            for extra in [&[][..], &["bench_table_striped"][..]] {
                let mut k = make(
                    &lab,
                    layout,
                    fast,
                    &[general, &["bench_device_table", "bench_table_trace"], extra].concat(),
                );
                let size = 3 * k.table_bytes;
                let b = buffer(&lab, size);
                poison(&lab, &b);
                k.supplied_table = Some(b.clone());
                for _ in 0..2 {
                    let (_, v) = run(&lab, &k, &pair, 96, true);
                    compare_words(&v, &expected);
                    let traffic = trace(&lab, &pair);
                    assert_eq!(traffic[0], [0; 4]);
                    assert!(
                        traffic[1..].iter().all(|r| r[0] == 12
                            && r[1] != 0
                            && r[2] > 12 * layout.corners().pow(2))
                    );
                }
                let short = buffer(&lab, size - 4);
                poison(&lab, &short);
                k.supplied_table = Some(short.clone());
                let (_, r) = run(&lab, &k, &pair, 96, false);
                assert_eq!(&r[..2 * RESULT], &expected[..2 * RESULT]);
                assert_eq!(r[2 * RESULT + 20], 5);
                assert_eq!(&r[2 * RESULT + 25..2 * RESULT + 27], &[0, 0]);
                assert_ne!(r[2 * RESULT + 53], 2);
                assert_eq!(&r[3 * RESULT + 4..], &[0, 0]);
                let data = read(&lab, &[&short]);
                let words = k.table_bytes as usize / 4;
                assert!(
                    data[..words]
                        .iter()
                        .chain(&data[2 * words..])
                        .all(|&v| v == 0xa5a5_a5a5)
                );
            }
            let borrow = make(
                &lab,
                layout,
                fast,
                &["bench_device_table", "bench_table_borrow"],
            );
            poison(&lab, &pair.bindings[9]);
            let (_, r) = run(&lab, &borrow, &pair, 96, false);
            for i in 1..3 {
                assert_eq!(r[i * RESULT + 20], 5);
                assert_ne!(r[i * RESULT + 53], 2);
            }
            assert!(
                read(&lab, &[&pair.bindings[9]])
                    .iter()
                    .all(|&v| v == 0xa5a5_a5a5)
            );
        }
    }
}

// Keep allocations, waits and the terminal readback inside the timer.
// Comparisons also cover counts and the in-shader vertex witness.
const NATURAL: (&str, &[&str]) = ("normal", &[]);
const SINGLE: (&str, &[&str]) = ("single", &["bench_table_single"]);
const FORCED: (&str, &[&str]) = ("forced", &["bench_table_force"]);

fn stress(lab: &Lab, tag: &str, variants: &[&[&str]], cases: &[(&str, &[&str])]) {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let layout = SplitLayout::Wide;
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let mut separated = shapes.clone();
    for p in &mut separated[1].xyz {
        p[0] += 4.;
    }
    for fast in [true, false] {
        for &(label, force) in cases {
            let kernels = variants
                .iter()
                .map(|&flags| make(lab, layout, fast, &[force, flags].concat()))
                .collect::<Vec<_>>();
            for (name, models) in [(label, &shapes), ("zero", &separated)] {
                if name == "zero" && (label != "normal" || tag == "DEVICE_PEAK") {
                    continue;
                }
                // 31 is the largest whole wide pair count under the
                // default 128 MiB storage binding limit (2150 rows).
                let sizes = if tag == "DEVICE_PEAK" {
                    &[24usize, 31][..]
                } else {
                    &[1usize, 8, 16][..]
                };
                for &jobs in sizes {
                    let ids = vec![PairJob::new(0, 1, 1, 1); jobs];
                    let src = prepare(lab, models, &ids);
                    let fresh = || Pair::new(lab, &src, &ids, layout);
                    let pair = fresh();
                    let (_, expected) = run(lab, &kernels[0], &pair, 4096, true);
                    let active = jobs * (RESULT + 2);
                    for r in expected[..jobs * RESULT].as_chunks::<RESULT>().0 {
                        assert_eq!(r[53], 2, "{name} {r:?}");
                    }
                    for k in &kernels[1..] {
                        poison(lab, &pair.bindings[9]);
                        for _ in 0..2 {
                            compare_words(&run(lab, k, &pair, 4096, true).1, &expected);
                        }
                    }
                    let n = kernels.len();
                    for turn in 0..if jobs == 1 { 18 } else { 8 } {
                        for j in 0..n {
                            let i = (j + turn / 2) % n;
                            let i = if turn % 2 == 0 { i } else { n - 1 - i };
                            let start = Instant::now();
                            let (_, raw) = run(lab, &kernels[i], &fresh(), 4096, false);
                            let total = start.elapsed().as_secs_f64() * 1000.;
                            compare_words(&raw, &expected[..active]);
                            if turn >= 2 {
                                println!("{tag},{fast},{name},{jobs},{i},{turn},{total:.6}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, one to sixteen pairs, normal, zero and forced fallback"]
fn device_table_load() {
    per_lane(&[NATURAL, FORCED]);
}

#[test]
#[ignore = "strict Metal, one repair on the 31-corner row"]
fn device_table_single() {
    per_lane(&[SINGLE]);
}

fn per_lane(cases: &[(&str, &[&str])]) {
    stress(
        &device(),
        "DEVICE_LOAD",
        &[
            &[],
            &["bench_device_table"],
            &["bench_device_table", "bench_table_striped"],
            &["bench_device_table", "bench_table_borrow"],
        ],
        cases,
    );
}

#[test]
#[ignore = "strict Metal, count exact loads, stores and clears separately"]
fn device_table_trace() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = device();
    let layout = SplitLayout::Wide;
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let mut separated = shapes.clone();
    for p in &mut separated[1].xyz {
        p[0] += 4.;
    }
    let ids = [PairJob::new(0, 1, 1, 1); 2];
    for (label, extra) in [NATURAL, SINGLE, FORCED] {
        let flags = [&["bench_device_table", "bench_table_trace"][..], extra].concat();
        let mut k = make(&lab, layout, true, &flags);
        let b = buffer(&lab, 2 * k.table_bytes);
        k.supplied_table = Some(b.clone());
        for (name, models) in [("normal", &shapes), ("zero", &separated)] {
            if name == "zero" && label != "normal" {
                continue;
            }
            let src = prepare(&lab, models, &ids);
            let pair = Pair::new(&lab, &src, &ids, layout);
            poison(&lab, &b);
            let (_, record) = run(&lab, &k, &pair, 4096, true);
            let stats = trace(&lab, &pair);
            assert_eq!(stats[0], stats[1]);
            let [init, reads, writes, _] = stats[0];
            let data = read(&lab, &[&b]);
            let mut used = 0;
            for tab in data.as_chunks::<1024>().0 {
                if tab[0] == 0xa5a5_a5a5 {
                    assert!(tab.iter().all(|&v| v == 0xa5a5_a5a5));
                } else {
                    used += 1;
                }
            }
            println!(
                "DEVICE_TRAFFIC,{name},{label},{init},{reads},{writes},{used},{}",
                record[53]
            );
            if name == "zero" || label == "normal" {
                assert_eq!((init, reads, writes, used), (0, 0, 0, 0));
            } else {
                assert_eq!(init, if label == "forced" { 187 } else { 1 });
                assert!(reads > 0 && writes >= init * 1024);
            }
            assert!(used <= init * 2);
            assert_eq!(record[53], 2);
            compare_words(&run(&lab, &k, &pair, 4096, true).1, &record);
        }
    }
}

#[test]
#[ignore = "strict Metal, up to the storage limit with fresh wide allocations"]
fn device_table_peak() {
    stress(
        &device(),
        "DEVICE_PEAK",
        &[
            &[],
            &["bench_device_table"],
            &["bench_device_table", "bench_table_striped"],
            &["bench_device_table", "bench_table_borrow"],
        ],
        &[NATURAL],
    );
}
