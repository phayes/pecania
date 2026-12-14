//! Isolate workgroup width from the rest of the prepared pipeline.
use super::super::super::differences::{corpus_cases, for_batches};
use super::*;

pub(super) fn batch(
    lab: &Lab,
    timer: &Timer,
    src: &Operands,
    jobs: &[PairJob],
    layout: SplitLayout,
    inspect: bool,
) -> (Sample, Vec<u32>) {
    batch_mode(lab, timer, src, jobs, layout, inspect, Mode::Fast)
}

pub(super) fn batch_mode(
    lab: &Lab,
    timer: &Timer,
    src: &Operands,
    jobs: &[PairJob],
    layout: SplitLayout,
    inspect: bool,
    mode: Mode,
) -> (Sample, Vec<u32>) {
    batch_order(
        lab,
        timer,
        src,
        jobs,
        layout,
        inspect,
        (mode, BooleanTriangulation::Lexicographic),
    )
}

pub(super) fn batch_order(
    lab: &Lab,
    timer: &Timer,
    src: &Operands,
    jobs: &[PairJob],
    layout: SplitLayout,
    inspect: bool,
    (mode, triangulation): (Mode, BooleanTriangulation),
) -> (Sample, Vec<u32>) {
    let words = jobs.iter().map(|j| j.words()).collect::<Vec<_>>();
    let start = timer.start();
    let ids = app::storage(&lab.d, "batch", &words);
    let cuts = src
        .solid
        .intersections(&ids, jobs.len() as u32, src.candidates)
        .unwrap();
    let split = cuts
        .corefine_with_options(
            src.slots,
            BooleanOptions {
                effort: if mode == Mode::Verified { 0.5 } else { 0. },
                triangulation,
                layout: Some(layout),
                ..Default::default()
            },
        )
        .unwrap();
    let pair = split.classify().unwrap();
    let mut e = lab.d.create_command_encoder(&Default::default());
    cuts.encode(&mut e);
    split.encode(&mut e);
    pair.encode(&mut e);
    let mesh = pair
        .construct(Op::Difference, src.slots + 4096)
        .unwrap()
        .encode(&mut e);
    let mut record = app::finish(&lab.d, &lab.q, e, &[mesh.reports()]);
    let sample = timer.stop(lab, start, false);
    assert_eq!(record.len(), 16 * words.len());
    if record
        .as_chunks::<16>()
        .0
        .iter()
        .zip(&words)
        .any(|(r, w)| r[..4] != *w)
    {
        let detail = read(lab, &[cuts.reports(), split.reports(), pair.reports()]);
        panic!("missing capture in terminal report, stages {detail:?}");
    }
    if inspect {
        let reports = read(lab, &[split.reports(), pair.reports()]);
        let cut_reports = read(lab, &[cuts.reports()]);
        append_live(
            lab,
            layout,
            &mut record,
            &reports,
            &cut_reports,
            [
                cuts.faces(),
                cuts.cuts(),
                split.faces(),
                split.links(),
                pair.labels(),
                pair.sides(),
                mesh.positions(),
                mesh.triangles(),
                mesh.origins(),
            ],
        );
    }
    (sample, record)
}

pub(super) fn append_live(
    lab: &Lab,
    layout: SplitLayout,
    record: &mut Vec<u32>,
    reports: &[u32],
    cut_reports: &[u32],
    buffers: [&wgpu::Buffer; 9],
) {
    let stride = layout.face_bytes() as usize / 4;
    let offset = layout.corners() as usize * 8;
    let [
        candidates,
        contacts,
        faces,
        links,
        labels,
        sides,
        positions,
        indices,
        origins,
    ] = buffers.map(|b| read(lab, &[b]));
    let count = cut_reports.len() / 16;
    assert_eq!(record.len(), 16 * count);
    assert_eq!(reports.len(), 32 * count);
    record.extend_from_slice(reports);
    record.extend_from_slice(cut_reports);
    for j in 0..count {
        let c = &cut_reports[16 * j..][..16];
        if c[4] == 2 {
            // INTERSECTIONS
            for i in c[6] as usize..(c[6] + c[5]) as usize {
                record.extend_from_slice(&candidates[2 * i..][..2]);
                // Six 20-word vertices, then count, kind and
                // coplanarity. Exclude unused vertices and padding.
                let cut = &contacts[124 * i..][..124];
                record.extend_from_slice(&cut[120..123]);
                record.extend_from_slice(&cut[..20 * cut[120] as usize]);
            }
        }
        let result = BooleanReport::from_bytes_with_layout(
            bytemuck::cast_slice(&record[16 * j..][..16]),
            layout,
        )
        .unwrap();
        if result.status == Status::Indexed {
            let base = j * result.capacity as usize;
            record.extend_from_slice(&positions[12 * base..][..4 * result.vertices as usize]);
            record.extend_from_slice(&indices[3 * base..][..3 * result.faces as usize]);
            record.extend_from_slice(&origins[base..][..result.faces as usize]);
        }
        let r = RefinementReport::from_bytes_with_layout(
            bytemuck::cast_slice(&reports[16 * j..][..16]),
            layout,
        )
        .unwrap();
        let ready = reports[16 * (count + j) + 4] == 1;
        if !matches!(r.status, R::Linked | R::Verified) {
            assert!(!ready);
            assert_eq!(r.pieces, [0, 0]);
            continue;
        }
        for i in r.base..r.base + r.faces[0] + r.faces[1] {
            let row = &faces[i as usize * stride..][..stride];
            let n = row[stride - 3] as usize;
            let first = i as usize * layout.pieces() as usize;
            record.extend_from_slice(&row[stride - 4..]);
            record.extend_from_slice(&row[..8 * row[stride - 4] as usize]);
            record.extend_from_slice(&row[offset..][..4 * n]);
            record.extend_from_slice(&links[4 * first..][..4 * n]);
            if ready {
                record.extend_from_slice(&labels[first..][..n]);
                record.extend_from_slice(&sides[first..][..n]);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, triangle and quadrilateral path shortcuts"]
fn ear_cost() {
    let cells = &[
        "width256",
        "packed_split",
        "path_split",
        "bench_direct_cells",
    ][..];
    measure(
        [
            ("stack", Mode::Fast, &cells[..3]),
            ("cells", Mode::Fast, cells),
            ("production", Mode::Fast, &[][..]),
            ("cells", Mode::Verified, cells),
            ("production", Mode::Verified, &[][..]),
        ],
        &[],
        false,
    );
}

#[test]
#[ignore = "strict Metal, compare small cells with the general stack"]
fn ear_batches() {
    compare_batches(&[
        &[],
        &[
            "width128",
            "packed_split",
            "path_split",
            "bench_direct_cells",
        ],
    ]);
}

#[test]
#[ignore = "strict Metal, active storage across portable and subgroup collectives"]
fn collective_batches() {
    for mode in [Mode::Fast, Mode::Verified] {
        measure_batches(&[&["collective128"], &["collective128", "subgroups"]], mode);
    }
}

#[test]
#[ignore = "strict Metal, compare all coordinates and witnesses with bitwise division"]
fn rounding_batches() {
    compare_batches(&[
        &[
            "width128",
            "packed_split",
            "path_split",
            "bench_long_division",
        ],
        &[],
    ]);
}

#[test]
#[ignore = "strict Metal, collect repeated events without changing seam order"]
fn event_batches() {
    compare_batches(&[
        &[
            "width128",
            "packed_split",
            "path_split",
            "bench_general_events",
        ],
        &[
            "width128",
            "packed_split",
            "path_split",
            "bench_linear_keys",
        ],
        &[],
        &["width256", "packed_split", "path_split"],
    ]);
}

#[test]
#[ignore = "strict Metal, compare active rows on independent pairs"]
fn widths() {
    compare_batches(&[
        &["width64"],
        &["width64", "packed_split"],
        &["width128", "packed_split"],
        &["width256", "packed_split"],
    ]);
}

#[test]
#[ignore = "strict Metal, compare cooperative rays and lane counts"]
fn lanes_batched() {
    compare_batches(&[
        &["lanes64", "bench_serial_rays"],
        &["lanes64"],
        &["lanes128"],
        &["lanes256"],
    ]);
}

#[test]
#[ignore = "strict Metal, compare path cells with complete arrangements"]
fn paths_batched() {
    compare_batches(&[
        &["width128", "packed_split"],
        &["width64", "packed_split", "path_split"],
        &["width128", "packed_split", "path_split"],
        &["width256", "packed_split", "path_split"],
    ]);
}

#[test]
#[ignore = "strict Metal, queued and immediate order checks on the same split"]
fn edges_batched() {
    compare_batches(&[&["verify", "local_links", "bench_corner_scan"], &[]]);
}

#[test]
#[ignore = "strict Metal, compare diagonal schedules to the complete graph"]
fn diagonal_batches() {
    compare_batches(&[
        &["width128", "packed_split"],
        &[
            "width128",
            "packed_split",
            "path_split",
            "bench_insertion_order",
            "bench_all_diagonals",
            "bench_full_visibility",
        ],
        &[],
        &["width256", "packed_split", "path_split"],
    ]);
}

fn compare_batches<const N: usize>(variants: &[&[&str]; N]) {
    measure_batches(variants, Mode::Fast);
}

#[test]
#[ignore = "strict Metal, compare interval signs to segment tests"]
fn interval_batches() {
    measure_batches(
        &[&["verify", "local_links", "bench_segment_contacts"], &[]],
        Mode::Verified,
    );
}

#[test]
#[ignore = "strict Metal, independent contacts compared against directed scan"]
fn contact_batches() {
    measure_batches(&[&["verify"], &[]], Mode::Verified);
}

// Repeat one mixed admission/refusal batch with fresh output allocations.
// Keep complete witnesses as well as checking every terminal report.
#[test]
#[ignore = "strict Metal, repeated mixed Verified batch, requires corpus"]
fn contact_replay() {
    let (d, q) = super::super::super::super::super::super::device();
    let timer = Timer::new(&d);
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    assert!(cases.len() >= 80);
    for_batches(&cases, |id, chunk, _, shapes, jobs| {
        if id != 9 {
            return;
        }
        for layout in [SplitLayout::Compact, SplitLayout::Wide] {
            let mut expected = None;
            for flags in [&["verify"][..], &[][..]] {
                let lab = Lab {
                    runtime: control(&d, layout, Mode::Verified, flags),
                    d: d.clone(),
                    q: q.clone(),
                };
                let mut src = prepare(&lab, &shapes, &jobs);
                src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
                for round in 0..if flags.is_empty() { 32 } else { 1 } {
                    let inspect = round % 10 == 0;
                    let (_, record) =
                        batch_mode(&lab, &timer, &src, &jobs, layout, inspect, Mode::Verified);
                    let want = expected.get_or_insert_with(|| record.clone());
                    let end = if inspect { want.len() } else { jobs.len() * 16 };
                    assert!(record == want[..end], "{layout:?} replay {round}");
                }
            }
        }
    });
}

pub(super) fn measure_batches<const N: usize>(variants: &[&[&str]; N], mode: Mode) {
    let (d, q) = test_device(variants);
    let timer = Timer::new(&d);
    let cases = if std::env::var_os("MOPMESH_CORPUS").is_some() {
        corpus_cases()
    } else {
        Vec::new()
    };
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let labs = variants.map(|flags| Lab {
            runtime: control(&d, layout, mode, flags),
            d: d.clone(),
            q: q.clone(),
        });
        for_batches(&cases, |id, chunk, boxes, shapes, jobs| {
            let mut reference: Option<Vec<u32>> = None;
            let inputs = labs.each_ref().map(|lab| {
                let mut src = prepare(lab, &shapes, &jobs);
                src.candidates = chunk.iter().map(|c| c.2).max().unwrap();
                let (_, record) = batch_mode(lab, &timer, &src, &jobs, layout, true, mode);
                if let Some(want) = &reference {
                    if *want != record {
                        let first = record.iter().zip(want).position(|(v, w)| v != w);
                        if let Some(i) = first.filter(|i| *i < jobs.len() * 64) {
                            let start = i / 16 * 16;
                            panic!(
                                "{layout:?} batch {id} report mismatch at {i}, expected {:?}, got {:?}",
                                &want[start..][..16],
                                &record[start..][..16]
                            );
                        }
                        panic!(
                            "{layout:?} batch {id} changed live rows at word {first:?}"
                        );
                    }
                } else {
                    reference = Some(record);
                }
                src
            });
            let want = reference.unwrap();
            if mode == Mode::Verified {
                let statuses: Vec<u32> = want[16 * jobs.len()..32 * jobs.len()]
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(|r| r[4])
                    .collect();
                println!("CONTACT_STATUS,{layout:?},{id},{statuses:?}");
            }
            for round in 0..if boxes { 20 } else { 2 } {
                for j in 0..labs.len() {
                    let order = if round % 2 == 0 {
                        j
                    } else {
                        labs.len() - 1 - j
                    };
                    let i = (order + id + round / 2) % labs.len();
                    let (s, reports) =
                        batch_mode(&labs[i], &timer, &inputs[i], &jobs, layout, false, mode);
                    assert_eq!(
                        reports,
                        want[..16 * jobs.len()],
                        "{layout:?} {id} variant {i} round {round}"
                    );
                    println!(
                        "PARALLEL,{layout:?},{id},{boxes},{},{round},{i},{:.6},{:.6}",
                        jobs.len(),
                        s.wall,
                        if mode == Mode::Verified {
                            s.verify
                        } else {
                            s.split
                        }
                    );
                }
            }
        });
    }
}

// Exercise the splitter alone without preparing a very large solid.
// Repeat one valid source row. Put the only candidate on the last A
// face and the only B face, straddling the bitmap limit in the second run.
#[test]
#[ignore = "strict Metal, exercise the bitmap boundary at 128 lanes"]
fn bitmap_limit() {
    exercise_bitmap(&[], &[16384, 16385]);
}

#[test]
#[ignore = "strict Metal, check band storage with a partial and a full last word"]
fn bands_limit() {
    for &i in &[1, 2, 4, 5] {
        exercise_bitmap(BAND_FLAGS[i].1, &[4095, 4096, 4097, 16384, 16385]);
    }
    exercise_bitmap(
        &[BAND_FLAGS[5].1, &["bench_force_band_layout"]].concat(),
        &[4095, 4096],
    );
}

#[test]
#[ignore = "strict Metal, aliasing, stride and fallback boundaries"]
fn row_mask_limit() {
    exercise_bitmap(&["fine_cut_ranges"], &[4095, 4096, 4097, 16384, 16385]);
}

fn exercise_bitmap(flags: &[&str], limits: &[u32]) {
    use workgroup::config::WorkgroupConfig;
    let (d, q) = test_device(&[flags]);
    let code = app::shader_features(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
        "kernels::prepared_corefine",
        &[
            &["deferred_quality", "packed_split", "path_split"][..],
            flags,
        ]
        .concat(),
    );
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("row fallback"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let kernel = app::Kernel::new(
        &d,
        &module,
        "prepared_corefine",
        Some(WorkgroupConfig::linear(128).with_scratch_words(128)),
    );
    const CAP: usize = 16385;
    let one = 1f32.to_bits();
    let t = [0, 0, 0, one, one, 0, 0, 1, 0, one, 0, 0, 0, 0, one, 0];
    let triangles = app::storage(&d, "triangles", &t.repeat(CAP));
    let features = app::storage(&d, "features", &[0u32, 1, 2, 0, 0, 2, 4, 0].repeat(CAP));
    let output = app::storage(&d, "rows", &vec![0xdeadbeefu32; CAP * 368]);
    let report = app::storage(&d, "report", &[0u32; 16]);
    let prior = app::storage(
        &d,
        "pair",
        &[
            0u32,
            1,
            1,
            1,
            2,
            1,
            0,
            1,
            150,
            150,
            150,
            1,
            0,
            0,
            0,
            u32::MAX,
        ],
    );
    for &n in limits {
        let mut desc = [0u32; 32];
        desc[2] = n - 1;
        desc[16 + 1] = n - 1;
        desc[16 + 2] = 1;
        for offset in [0, 16] {
            desc[offset + 13] = 1;
            desc[offset + 15] = 1;
        }
        let surfaces = app::storage(&d, "descriptors", &desc);
        if n == 4096 {
            // 127 expensive A rows and the lone B row occupy the
            // first 128 scheduled positions. Lane zero must still
            // see the cheaper failure on A row zero after its own.
            let mut ids = vec![[0u32, 0]];
            for _ in 0..13 {
                ids.extend((1..128).map(|i| [i, 0]));
            }
            let count = ids.len() as u32;
            let mixed = app::storage(&d, "two bands", &ids);
            let mut cut = [0u32; 124];
            cut[120] = 1;
            cut[121] = 5;
            let unresolved = app::storage(&d, "faults", &cut.repeat(count as usize));
            let many = app::storage(
                &d,
                "many",
                &[
                    0u32,
                    1,
                    1,
                    1,
                    2,
                    count,
                    0,
                    count,
                    150,
                    150,
                    150,
                    count,
                    0,
                    0,
                    0,
                    u32::MAX,
                ],
            );
            let pass = kernel.bind(&[
                (0, &surfaces),
                (1, &triangles),
                (2, &features),
                (3, &many),
                (4, &mixed),
                (5, &unresolved),
                (6, &output),
                (7, &report),
            ]);
            let mut e = d.create_command_encoder(&Default::default());
            pass.encode(&mut e, 1);
            let raw = app::finish(&d, &q, e, &[&report]);
            assert_eq!(raw[4], 6);
            assert_eq!(raw[9..13], [0, 0, 0, 3]);
        }
        if flags.contains(&"fine_cut_ranges") && (4095..=4097).contains(&n) {
            for count in [
                0u32, 1, 31, 32, 33, 63, 64, 65, 991, 992, 993, 1023, 1024, 1025,
            ] {
                // The last candidate is the earliest failing source
                // face. Other faults collide in the coarse and/or
                // fine table. All other records are empty.
                let mut pairs = vec![[n - 2, 0]; count.max(1) as usize];
                let mut events = vec![[0u32; 124]; pairs.len()];
                for row in &mut events {
                    row[121] = 1;
                }
                if count > 0 {
                    for (k, i) in [(0, 523), (count / 2, 1547), (count - 1, 11)] {
                        pairs[k as usize][0] = i;
                        events[k as usize][121] = 5;
                    }
                }
                let ids = app::storage(&d, "collision ids", &pairs);
                let cuts = app::storage(&d, "last fault", &events);
                let pair = app::storage(
                    &d,
                    "row limit",
                    &[
                        0u32,
                        1,
                        1,
                        1,
                        2,
                        count,
                        0,
                        count.max(1),
                        150,
                        150,
                        150,
                        count,
                        0,
                        0,
                        0,
                        u32::MAX,
                    ],
                );
                let pass = kernel.bind(&[
                    (0, &surfaces),
                    (1, &triangles),
                    (2, &features),
                    (3, &pair),
                    (4, &ids),
                    (5, &cuts),
                    (6, &output),
                    (7, &report),
                ]);
                let mut e = d.create_command_encoder(&Default::default());
                pass.encode(&mut e, 1);
                let raw = app::finish(&d, &q, e, &[&report]);
                if count == 0 {
                    assert_eq!(raw[4], 1);
                    assert_eq!(raw[9..11], [n - 1, 1]);
                } else {
                    assert_eq!(raw[4], 6, "{n} {count}");
                    assert_eq!(raw[9..13], [0, 0, 11, 3], "{n} {count}");
                }
            }
        }
        let candidate = app::storage(&d, "last rows", &[n - 2, 0]);
        for kind in [5u32, 1] {
            // unresolved, then empty in the same allocation
            let mut cut = [0u32; 124];
            cut[121] = kind;
            let cuts = app::storage(&d, "cut", &cut);
            let pass = kernel.bind(&[
                (0, &surfaces),
                (1, &triangles),
                (2, &features),
                (3, &prior),
                (4, &candidate),
                (5, &cuts),
                (6, &output),
                (7, &report),
            ]);
            let mut e = d.create_command_encoder(&Default::default());
            pass.encode(&mut e, 1);
            let raw = app::finish(&d, &q, e, &[&report, &output]);
            if kind == 5 {
                assert_eq!(raw[4], 6);
                assert_eq!(raw[9..13], [0, 0, n - 2, 3]);
            } else {
                assert_eq!(raw[4], 1);
                assert_eq!(raw[9..11], [n - 1, 1]);
                for row in raw[16..].as_chunks::<368>().0.iter().take(n as usize) {
                    assert_eq!(row[364..], [3, 1, 1, 0]);
                    assert_eq!(row[192..196], [0, 1, 2, 0]);
                }
            }
        }
    }
}
