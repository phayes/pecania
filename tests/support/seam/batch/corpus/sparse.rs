//! Live-row retention after the fused classifier.
use super::*;

const SAVED: usize = 20;
struct Archive {
    pack: app::Kernel,
    select: app::Kernel,
    check: app::Kernel,
}
impl Archive {
    fn new(lab: &Lab, layout: SplitLayout) -> Self {
        let mut flags = vec!["fused_boolean", "bench_retained_check"];
        if layout == SplitLayout::Wide {
            flags.push("wide_split");
        }
        let source = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shaders"),
            "workgroup_retained",
            &flags,
        );
        let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("retained classified pair"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let kernel = |name| {
            app::Kernel::new(
                &lab.d,
                &module,
                name,
                Some(WorkgroupConfig::linear(256).with_scratch_words(256)),
            )
        };
        Self {
            pack: kernel("retain"),
            select: kernel("again"),
            check: kernel("donors"),
        }
    }
}

struct Saved {
    reports: wgpu::Buffer,
    rows: wgpu::Buffer,
    scratch: wgpu::Buffer,
}
impl Saved {
    fn new(lab: &Lab, jobs: u32, words: u32, scratch: u32) -> Self {
        let buf = |len: u32| buffer(lab, 4 * u64::from(jobs) * u64::from(len));
        Self {
            reports: buf(SAVED as u32),
            rows: buf(words),
            scratch: buf(scratch),
        }
    }
    fn pack(&self, lab: &Lab, shaders: &Archive, pair: &Pair, prior: &wgpu::Buffer) -> Vec<u32> {
        let b = &pair.bindings;
        let mut e = lab.d.create_command_encoder(&Default::default());
        shaders
            .pack
            .bind(&[
                (1, &b[1]),
                (2, &b[2]),
                (3, &b[3]),
                (8, &b[8]),
                (12, &b[12]),
                (14, &self.scratch),
                (19, prior),
                (20, &self.reports),
                (21, &self.rows),
            ])
            .encode(&mut e, pair.count);
        app::finish(&lab.d, &lab.q, e, &[&self.reports])
    }
    fn select(
        &self,
        lab: &Lab,
        shaders: &Archive,
        pair: &Pair,
        e: &mut wgpu::CommandEncoder,
        op: Op,
        cap: u32,
    ) -> Output {
        let b = &pair.bindings;
        let m = u64::from(pair.count) * u64::from(cap);
        let output = Output {
            origins: buffer(lab, 4 * m),
            positions: buffer(lab, 48 * m),
            indices: buffer(lab, 12 * m),
            counts: buffer(lab, 8 * u64::from(pair.count)),
            reports: buffer(lab, 64 * u64::from(pair.count)),
        };
        let args = app::storage(&lab.d, "selection", &[op as u32, cap]);
        // Match Pair::encode. Each selection owns fresh scratch and output.
        let scratch = buffer(lab, self.scratch.size());
        shaders
            .select
            .bind(&[
                (1, &b[1]),
                (2, &b[2]),
                (3, &b[3]),
                (13, &output.origins),
                (14, &scratch),
                (15, &output.positions),
                (16, &output.indices),
                (17, &output.counts),
                (18, &args),
                (20, &self.reports),
                (21, &self.rows),
                (22, &output.reports),
            ])
            .encode(e, pair.count);
        output
    }
    fn donors(&self, lab: &Lab, shaders: &Archive, pair: &Pair, out: &Output) {
        let b = &pair.bindings;
        let errors = buffer(lab, 4 * u64::from(pair.count));
        let mut e = lab.d.create_command_encoder(&Default::default());
        shaders
            .check
            .bind(&[
                (1, &b[1]),
                (2, &b[2]),
                (3, &b[3]),
                (8, &b[8]),
                (13, &out.origins),
                (20, &self.reports),
                (21, &self.rows),
                (22, &out.reports),
                (23, &errors),
            ])
            .encode(&mut e, pair.count);
        assert_eq!(
            app::finish(&lab.d, &lab.q, e, &[&errors]),
            vec![0; pair.count as usize]
        );
    }
}

fn compare(
    lab: &Lab,
    rows: &Saved,
    archive: &Archive,
    pair: &Pair,
    dense: &Kernels,
    first: &Output,
    cap: u32,
) {
    for op in OPS {
        let mut e = lab.d.create_command_encoder(&Default::default());
        let a = pair.encode(lab, dense, &mut e, op, cap, Some(&first.reports));
        let b = rows.select(lab, archive, pair, &mut e, op, cap);
        let raw = app::finish(&lab.d, &lab.q, e, &[&a.reports, &b.reports]);
        let (prior, saved) = raw.split_at(RESULT * pair.count as usize);
        let snapshot = |o: &Output| read(lab, &[&o.counts, &o.origins, &o.indices, &o.positions]);
        let x = snapshot(&a);
        let y = snapshot(&b);
        let n = pair.count as usize;
        let m = n * cap as usize;
        for i in 0..n {
            let from = &prior[RESULT * i + 48..][..16];
            let to = &saved[16 * i..][..16];
            assert_eq!(from, to, "{op:?} slot {i}");
            let faces = from[7] as usize;
            let verts = from[8] as usize;
            let start = i * cap as usize;
            let eq = |lo, len| {
                assert_eq!(
                    &x[lo..lo + len],
                    &y[lo..lo + len],
                    "{op:?} slot {i} offset {lo}"
                )
            };
            eq(2 * i, 2);
            if from[5] == 2 {
                eq(2 * n + start, faces);
                eq(2 * n + m + 3 * start, 3 * faces);
                eq(2 * n + 4 * m + 12 * start, 4 * verts);
            }
        }
        rows.donors(lab, archive, pair, &b);
    }
}

#[test]
#[ignore = "strict Metal, dead slots, exact arena sizing, empty intersections and poisoned reuse"]
fn archive_guards() {
    let lab = device();
    let cube = |l, h| Shape::default().block([l; 3], [h; 3], false);
    let shapes = [cube(8., 10.), cube(9., 11.), cube(12., 13.)];
    let jobs = [
        PairJob::new(0, 1, 1, 1),
        PairJob::new(0, 1, 2, 1),
        PairJob::new(1, 0, 1, 1),
        PairJob::new(0, 2, 1, 1),
    ];
    let src = prepare(&lab, &shapes, &jobs);
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let dense = Kernels::new(&lab, layout, true, 256);
        let archive = Archive::new(&lab, layout);
        let pair = Pair::new(&lab, &src, &jobs, layout);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let first = pair.encode(&lab, &dense, &mut e, OPS[0], 96, None);
        let initial = app::finish(&lab.d, &lab.q, e, &[&first.reports]);
        assert_eq!(initial[53], 2);
        let small = Saved::new(&lab, pair.count, 1, 1);
        let short = small.pack(&lab, &archive, &pair, &first.reports);
        assert_eq!(short[16], 6);
        assert_eq!(short[SAVED + 16], 4);
        let words = short
            .as_chunks::<SAVED>()
            .0
            .iter()
            .map(|s| s[18])
            .max()
            .unwrap();
        assert!(words > src.slots);
        let rows = Saved::new(&lab, pair.count, words, 3 * src.slots + words);
        for poison in [0, 0xffff_fffeu32] {
            for b in [&rows.rows, &rows.scratch, &rows.reports] {
                lab.q.write_buffer(
                    b,
                    0,
                    bytemuck::cast_slice(&vec![poison; b.size() as usize / 4]),
                );
            }
            let saved = rows.pack(&lab, &archive, &pair, &first.reports);
            let status: Vec<_> = saved.as_chunks::<SAVED>().0.iter().map(|r| r[16]).collect();
            assert_eq!(status, [1, 4, 1, 1]);
            assert_eq!(saved[3 * SAVED + 19], 0);
            compare(&lab, &rows, &archive, &pair, &dense, &first, 96);
            compare(&lab, &rows, &archive, &pair, &dense, &first, 1);
        }
        let reject = |saved: &Saved, op, status| {
            let mut e = lab.d.create_command_encoder(&Default::default());
            let out = saved.select(&lab, &archive, &pair, &mut e, op, 96);
            let got = app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts]);
            assert_eq!(got[5], status);
            assert_eq!(&got[jobs.len() * 16..][..2], &[0, 0]);
            got
        };
        reject(&small, OPS[0], 4);
        reject(&rows, Op::Xor, 7);
        let one_short = Saved::new(&lab, pair.count, words - 1, words + 3 * src.slots);
        let fault = one_short.pack(&lab, &archive, &pair, &first.reports);
        assert!(
            fault
                .as_chunks::<SAVED>()
                .0
                .iter()
                .any(|r| r[16] == 6 && r[18] == words)
        );
        let n = initial[38] + initial[39];
        let no_space = Saved::new(&lab, pair.count, words, n + words - 1);
        let fail = no_space.pack(&lab, &archive, &pair, &first.reports);
        assert!(fail.as_chunks::<SAVED>().0.iter().any(|r| r[16] == 6));
        let stale = |field: u64, value: u32, status| {
            let original = read(&lab, &[&rows.reports]);
            lab.q
                .write_buffer(&rows.reports, field * 4, bytemuck::bytes_of(&value));
            let got = reject(&rows, OPS[0], status);
            assert_eq!(got[2 * 16 + 5], 2);
            lab.q
                .write_buffer(&rows.reports, 0, bytemuck::cast_slice(&original));
        };
        stale(2, 0, 5);
        stale(5, 1, 7);
        stale(17, words - 1, 7);
        stale(18, words + 1, 7);
        let saved = read(&lab, &[&rows.reports]);
        let tiny = Saved {
            reports: rows.reports.clone(),
            rows: rows.rows.clone(),
            scratch: buffer(
                &lab,
                4 * u64::from(pair.count) * u64::from(saved[18] + 3 * n - 1),
            ),
        };
        reject(&tiny, OPS[0], 7);

        // Deliberately alter one original occurrence of a vertex on
        // the last disjoint box. It now needs explicit storage, but
        // must still agree with the implicit copies of the same key.
        let last = 3 * RESULT;
        let base = initial[last + 37];
        let at = layout.face_bytes() * u64::from(base);
        lab.q
            .write_buffer(&pair.bindings[8], at, bytemuck::bytes_of(&42f32));
        let fault = rows.pack(&lab, &archive, &pair, &first.reports);
        assert_eq!(fault[3 * SAVED + 16], 1);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let out = rows.select(&lab, &archive, &pair, &mut e, Op::Difference, 96);
        let report = app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts]);
        assert_eq!(report[3 * 16 + 5], 12);
        assert_eq!(&report[4 * 16 + 6..], &[0, 0]);
    }
}

#[test]
#[ignore = "strict Metal, immutable sparse pair and subsequent selections"]
fn archive_cost() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = device();
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let src = prepare(&lab, &shapes, &jobs);
    let layout = SplitLayout::Wide;
    let dense = Kernels::new(&lab, layout, true, 256);
    let archive = Archive::new(&lab, layout);
    let pair = Pair::new(&lab, &src, &jobs, layout);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let first = pair.encode(&lab, &dense, &mut e, OPS[0], 4096, None);
    let raw = app::finish(&lab.d, &lab.q, e, &[&first.reports]);
    assert_eq!((raw[36], raw[40], raw[53]), (1, 3042, 2));
    let small = Saved::new(&lab, 1, 1, 1);
    let short = small.pack(&lab, &archive, &pair, &first.reports);
    assert_eq!(short[16], 6);
    assert_eq!(short[19], 187);
    let words = short[18];
    let rows = Saved::new(&lab, 1, words, 3 * src.slots + words);
    let saved = rows.pack(&lab, &archive, &pair, &first.reports);
    assert_eq!(saved[16], 1);
    println!(
        "ARCHIVE_BYTES,{},{},{},{},{}",
        words * 4 + 80,
        rows.scratch.size(),
        pair.bindings[2].size(),
        pair.bindings[3].size(),
        saved[19]
    );
    compare(&lab, &rows, &archive, &pair, &dense, &first, 4096);
    for round in 0..24 {
        let start = Instant::now();
        let report = rows.pack(&lab, &archive, &pair, &first.reports);
        let ms = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!(report, saved);
        if round % 12 >= 3 {
            println!("PACK,{round},{ms:.6}");
        }
        for j in 0..8 {
            let i = if round < 12 { j } else { 7 - j };
            let i = (i + round) % 8;
            let sparse = i % 2 == 1;
            let op = OPS[i / 2];
            let start = Instant::now();
            let mut e = lab.d.create_command_encoder(&Default::default());
            let out = if sparse {
                rows.select(&lab, &archive, &pair, &mut e, op, 4096)
            } else {
                pair.encode(&lab, &dense, &mut e, op, 4096, Some(&first.reports))
            };
            let words = app::finish(&lab.d, &lab.q, e, &[&out.reports]);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let mesh = if sparse { &words[..16] } else { &words[48..64] };
            assert_eq!(mesh[5], 2);
            if round % 12 >= 3 {
                println!("ARCHIVE,{sparse},{},{round},{ms:.6}", op as u32);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, compact and wide snapshots across the placement corpus"]
fn archive_batches() {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let cases = corpus_cases();
    let lab = device();
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let dense = Kernels::new(&lab, layout, true, 256);
        let archive = Archive::new(&lab, layout);
        let mut ok = 0;
        let mut slots = 0;
        for_batches(&cases, |id, chunk, boxes, shapes, jobs| {
            let mut src = prepare(&lab, &shapes, &jobs);
            src.candidates = chunk.iter().map(|x| x.2).max().unwrap();
            let pair = Pair::new(&lab, &src, &jobs, layout);
            let mut e = lab.d.create_command_encoder(&Default::default());
            let cap = src.slots + 4096;
            let first = pair.encode(&lab, &dense, &mut e, OPS[0], cap, None);
            let initial = app::finish(&lab.d, &lab.q, e, &[&first.reports]);
            let sizing = Saved::new(&lab, pair.count, 1, 1);
            let dry = sizing.pack(&lab, &archive, &pair, &first.reports);
            let words = dry
                .as_chunks::<SAVED>()
                .0
                .iter()
                .map(|r| r[18])
                .max()
                .unwrap()
                .max(1);
            let rows = Saved::new(&lab, pair.count, words, words + 3 * src.slots);
            let saved = rows.pack(&lab, &archive, &pair, &first.reports);
            for (r, s) in initial
                .as_chunks::<RESULT>()
                .0
                .iter()
                .zip(saved.as_chunks::<SAVED>().0)
            {
                if r[36] == 1 {
                    assert_eq!(s[16], 1, "{layout:?} batch {id}");
                    ok += 1;
                } else {
                    assert_eq!(s[16], 4);
                }
                slots += 1;
            }
            compare(&lab, &rows, &archive, &pair, &dense, &first, cap);
            println!("ARCHIVE_BATCH,{layout:?},{id},{boxes},{words},{ok},{slots}");
        });
        assert!(ok > 32);
    }
}
