//! Caller-owned WESL entry point. Exercise both the fused call and
//! additional selections with the original pair and separate outputs.
use super::*;
use std::time::Instant;
use workgroup::config::WorkgroupConfig;

#[path = "complete.rs"]
mod complete;

#[path = "early.rs"]
mod early;

#[path = "boundary_selection.rs"]
mod boundary_selection;

#[path = "production.rs"]
mod production;

#[path = "recovery.rs"]
mod recovery;

#[path = "sparse.rs"]
mod sparse;

#[path = "tables.rs"]
mod tables;

const RESULT: usize = 68;
// Confirm the actual mapping before interpreting timings. Neither the
// caller nor the library requires this layout on other devices.
pub(super) fn subgroup_device() -> Lab {
    let lab = device_with(wgpu::Features::SUBGROUP);
    for lanes in [64, 128, 256] {
        probe(&lab, lanes);
    }
    lab
}

fn probe(lab: &Lab, lanes: u32) {
    let code = r#"
        @group(0) @binding(0) var<storage, read_write> stats: array<vec4u>;
        @compute @workgroup_size(256)
        fn widths(@builtin(local_invocation_index) i: u32,
                  @builtin(subgroup_id) group: u32,
                  @builtin(subgroup_size) width: u32,
                  @builtin(num_subgroups) count: u32) {
            stats[i] = vec4u(width, count, group, subgroupExclusiveAdd(1u));
        }
    "#;
    let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("subgroup layout"),
        source: wgpu::ShaderSource::Wgsl(
            code.replace("size(256)", &format!("size({lanes})")).into(),
        ),
    });
    let kernel = app::Kernel::new(&lab.d, &module, "widths", None);
    let stats = buffer(lab, u64::from(lanes) * 16);
    let mut encoder = lab.d.create_command_encoder(&Default::default());
    kernel.bind(&[(0, &stats)]).encode(&mut encoder, 1u32);
    let raw = app::finish(&lab.d, &lab.q, encoder, &[&stats]);
    let mapped = raw
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .all(|(i, v)| v[2] * v[0] + v[3] == i as u32);
    println!("SUBGROUP,{lanes},{},{},ordered={mapped}", raw[0], raw[1]);
    assert!(
        mapped
            && raw
                .as_chunks::<4>()
                .0
                .iter()
                .all(|v| v[0] == 32 && v[1] == lanes / 32),
        "this comparison requires ordered 32-lane subgroups"
    );
}

fn device() -> Lab {
    device_with(wgpu::Features::empty())
}

pub(super) fn device_with(features: wgpu::Features) -> Lab {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    assert_eq!(adapter.get_info().backend, wgpu::Backend::Metal);
    assert!(adapter.features().contains(features));
    println!(
        "FUSION_STORAGE_LIMIT,{}",
        adapter.limits().max_storage_buffers_per_shader_stage
    );
    let (d, q) = pollster::block_on(
        adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TIMESTAMP_QUERY | features,
            required_limits: wgpu::Limits {
                max_storage_buffers_per_shader_stage: adapter
                    .limits()
                    .max_storage_buffers_per_shader_stage
                    .clamp(20, 21),
                ..Default::default()
            },
            ..Default::default()
        }),
    )
    .unwrap();
    Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    }
}

struct Kernels {
    first: app::Kernel,
    again: app::Kernel,
    layout: SplitLayout,
    fast: bool,
    skip_rays: bool,
    row_sides: bool,
    row_sizes: bool,
    row_masks: bool,
    audit_heads: Option<u32>,
    table_bytes: u64,
    // Only diagnostic runs supply an existing or deliberately short table.
    supplied_table: Option<wgpu::Buffer>,
}

impl Kernels {
    fn new(lab: &Lab, layout: SplitLayout, fast: bool, width: u32) -> Self {
        Self::with_features(lab, layout, fast, width, &["local_links"])
    }

    fn with_features(
        lab: &Lab,
        layout: SplitLayout,
        fast: bool,
        width: u32,
        features: &[&str],
    ) -> Self {
        let start = Instant::now();
        let mut flags = vec![
            "fused_boolean",
            "deferred_quality",
            "packed_split",
            "path_split",
        ];
        flags.extend_from_slice(features);
        if fast {
            flags.push("linked_only");
        }
        if layout == SplitLayout::Wide {
            flags.push("wide_split");
        }
        let source = app::shader_features(
            concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shaders"),
            "workgroup_fused",
            &flags,
        );
        let table_bytes =
            if flags.contains(&"bench_device_table") && !flags.contains(&"bench_table_borrow") {
                assert!(lab.d.limits().max_storage_buffers_per_shader_stage >= 21);
                u64::from(width) * u64::from(layout.corners()).pow(2) * 4
            } else {
                0
            };
        let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("caller"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let mut config = WorkgroupConfig::linear(width).with_scratch_words(width);
        if flags.contains(&"shared_boolean_scratch") {
            let words = if flags.contains(&"compact_link_heads") {
                1024
            } else {
                2048
            };
            config = config.with_atomic_scratch_words(words);
            if flags.contains(&"bench_arena_caller") {
                config = config
                    .with_atomic_scratch_words(
                        words + 7 - u32::from(flags.contains(&"bench_atomic_short")),
                    )
                    .with_scratch_words(
                        width + 5 - u32::from(flags.contains(&"bench_ordinary_short")),
                    );
            }
        }
        let kernel = |name| app::Kernel::new(&lab.d, &module, name, Some(config));
        let first = kernel("subtract_or_combine");
        let again = kernel("select_again");
        println!(
            "FUSION_COMPILE,{layout:?},{fast},{width},{:.2}",
            start.elapsed().as_secs_f64() * 1000.
        );
        Self {
            first,
            again,
            layout,
            fast,
            table_bytes,
            supplied_table: None,
            audit_heads: (fast && features.contains(&"shared_boolean_scratch")).then_some(
                if features.contains(&"bench_packed_heads") {
                    2046
                } else if features.contains(&"compact_link_heads") {
                    1023
                } else {
                    2047
                },
            ),
            row_masks: features.contains(&"fine_cut_ranges"),
            row_sides: features.contains(&"bench_row_sides"),
            row_sizes: features.contains(&"bench_row_sizes"),
            skip_rays: features.contains(&"bench_seeds")
                && !features.contains(&"bench_seed_audit")
                && !features.contains(&"bench_seed_inline")
                && !features.contains(&"bench_seed_touch"),
        }
    }
}

fn buffer(lab: &Lab, bytes: u64) -> wgpu::Buffer {
    lab.d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Boolean caller storage"),
        size: bytes.max(4),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

struct Pair {
    bindings: Vec<wgpu::Buffer>,
    count: u32,
    candidates: u32,
}
impl Pair {
    fn new(lab: &Lab, src: &Operands, jobs: &[PairJob], layout: SplitLayout) -> Self {
        Self::allocate(lab, src, jobs, layout, false)
    }
    fn allocate(
        lab: &Lab,
        src: &Operands,
        jobs: &[PairJob],
        layout: SplitLayout,
        slim: bool,
    ) -> Self {
        let count = jobs.len() as u32;
        let n = u64::from(count);
        let slots = u64::from(src.slots) * n;
        let candidates = src.candidates.max(1);
        let surface = src.solid.surface();
        let ids = app::storage(
            &lab.d,
            "jobs",
            &jobs.iter().map(|j| j.words()).collect::<Vec<_>>(),
        );
        let words = slots * u64::from(layout.pieces()) * 4;
        let cuts = u64::from(candidates) * n;
        let bindings = vec![
            ids,
            surface.descriptors().clone(),
            surface.triangles().clone(),
            surface.features().unwrap().clone(),
            surface.nodes().clone(),
            src.solid.reports().clone(),
            buffer(lab, 8 * cuts),
            buffer(lab, Intersections::CUT_BYTES * cuts),
            buffer(lab, layout.face_bytes() * slots),
            // One-shot directed selections never read links or
            // component labels. Bind a minimum-length placeholder
            // for each, six scratch words and a side per source row.
            buffer(lab, layout.link_bytes() * if slim { 1 } else { slots }),
            buffer(lab, if slim { 4 } else { words }),
            buffer(lab, if slim { 24 * slots } else { words }),
            buffer(lab, if slim { 4 * slots } else { words }),
        ];
        Self {
            bindings,
            count,
            candidates,
        }
    }
    fn encode(
        &self,
        lab: &Lab,
        kernels: &Kernels,
        encoder: &mut wgpu::CommandEncoder,
        op: Op,
        cap: u32,
        previous: Option<&wgpu::Buffer>,
    ) -> Output {
        let n = u64::from(self.count);
        let m = n * u64::from(cap);
        let args = app::storage(
            &lab.d,
            "options",
            &[self.candidates, 262144u32, op as u32, cap],
        );
        let output = Output {
            origins: buffer(lab, 4 * m),
            positions: buffer(lab, 48 * m),
            indices: buffer(lab, 12 * m),
            counts: buffer(lab, 8 * n),
            reports: buffer(lab, 4 * RESULT as u64 * n),
        };
        let temp = buffer(lab, 16 * m);
        let mut bindings: Vec<_> = self
            .bindings
            .iter()
            .enumerate()
            .filter(|(i, _)| previous.is_none() || matches!(i, 1 | 8 | 12))
            .map(|(i, b)| (i as u32, b))
            .collect();
        bindings.extend([
            (13, &output.origins),
            (14, &temp),
            (15, &output.positions),
            (16, &output.indices),
            (17, &output.counts),
            (18, &args),
        ]);
        let scratch;
        if previous.is_none() && kernels.table_bytes != 0 {
            scratch = kernels
                .supplied_table
                .clone()
                .unwrap_or_else(|| buffer(lab, n * kernels.table_bytes));
            bindings.push((21, &scratch));
        }
        let kernel = if let Some(reports) = previous {
            bindings.extend([(19, reports), (20, &output.reports)]);
            &kernels.again
        } else {
            bindings.push((19, &output.reports));
            &kernels.first
        };
        kernel.bind(&bindings).encode(encoder, self.count);
        output
    }
}

struct Output {
    origins: wgpu::Buffer,
    positions: wgpu::Buffer,
    indices: wgpu::Buffer,
    counts: wgpu::Buffer,
    reports: wgpu::Buffer,
}

#[test]
#[ignore = "strict Metal, one custom dispatch followed by three reused selections"]
fn fused_boxes() {
    let lab = device();
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        check_boxes(&lab, &Kernels::with_features(&lab, layout, false, 256, &[]));
        for fast in [true, false] {
            for width in [64, 128, 256] {
                let kernels = Kernels::new(&lab, layout, fast, width);
                check_boxes(&lab, &kernels);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, fused subgroup failures and stale epochs"]
fn collective_guards() {
    let lab = subgroup_device();
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        for fast in [true, false] {
            for width in [64, 128, 256] {
                check_boxes(
                    &lab,
                    &Kernels::with_features(
                        &lab,
                        layout,
                        fast,
                        width,
                        &["local_links", "subgroups"],
                    ),
                );
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, caller chooses Nibe subgroup collectives"]
fn fused_collectives() {
    compare_fused(
        "COLLECTIVE",
        [
            (128, "false", &[][..]),
            (128, "true", &["subgroups"][..]),
            (256, "false", &[][..]),
            (256, "true", &["subgroups"][..]),
        ],
    );
}

#[test]
#[ignore = "strict Metal, retain short candidate lists inside a fused dispatch"]
fn candidate_tables() {
    compare_fused(
        "FUSED_CANDIDATES",
        [
            (256, "replay", &["bench_walk_replay"][..]),
            (256, "empty", &["bench_walk_empty"][..]),
            (256, "32", &["bench_walk_32"][..]),
            (256, "64", &[][..]),
        ],
    );
}

#[test]
#[ignore = "strict Metal, dense schedules in the caller's shader"]
fn bands_fused() {
    compare_fused(
        "BANDS_FUSED",
        BAND_FLAGS.map(|(tag, flags)| (256, tag, flags)),
    );
}

#[test]
#[ignore = "strict Metal, compare the peak workgroup allocation for a fused pair"]
fn arena_cost() {
    compare_fused(
        "ARENA",
        [
            (256, "static", &["subgroups"][..]),
            (256, "reuse", &["subgroups", "shared_boolean_scratch"][..]),
            (
                256,
                "small",
                &["subgroups", "shared_boolean_scratch", "compact_link_heads"][..],
            ),
            (
                256,
                "portable",
                &["shared_boolean_scratch", "compact_link_heads"][..],
            ),
        ],
    );
}

fn compare_fused<const N: usize>(tag: &str, variants: [(u32, &str, &[&str]); N]) {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = subgroup_device();
    let timer = Timer::new(&lab.d);
    let layout = SplitLayout::Wide;
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let case = Fixture {
        lab: &lab,
        timer: &timer,
        name: "teapot",
        profile: Some(&shapes),
        source: prepare(&lab, &shapes, &[PairJob::new(0, 1, 1, 1)]),
        cap: 4096,
        layout,
    };
    for mode in [Mode::Fast, Mode::Verified] {
        let reference = case.ordered(mode, 4, true);
        let kernels = variants.map(|(width, _, options)| {
            let flags = [&["local_links"][..], options].concat();
            let features = flags.as_slice();
            let k = Kernels::with_features(&lab, layout, mode == Mode::Fast, width, features);
            trial(&k, &case, 4, &reference, true);
            k
        });
        for round in 0..20 {
            for j in 0..2 * N {
                let i = (j + round) % (2 * N);
                let i = if round < 10 { i } else { 2 * N - 1 - i };
                let n = if i < N { 1 } else { 4 };
                let k = i % N;
                let (width, label, _) = variants[k];
                let ms = trial(&kernels[k], &case, n, &reference, false);
                if round % 10 >= 2 {
                    println!("{tag},{mode:?},{width},{label},{n},{round},{ms:.6}");
                }
            }
        }
    }
}

fn check_boxes(lab: &Lab, kernels: &Kernels) {
    let cube = |l, h| Shape::default().block([l; 3], [h; 3], false);
    let shapes = [cube(8., 10.), cube(9., 11.)];
    let jobs = [
        PairJob::new(0, 1, 2, 1), // stale slot followed by two live jobs
        PairJob::new(0, 1, 1, 1),
        PairJob::new(1, 0, 1, 1),
    ];
    let src = prepare(lab, &shapes, &jobs);
    let mut pair = Pair::new(lab, &src, &jobs, kernels.layout);
    let mut encoder = lab.d.create_command_encoder(&Default::default());
    // Insufficient output capacity must leave the classified pair
    // reusable. The fourth operation only needs one materialized slot.
    let first = pair.encode(lab, kernels, &mut encoder, OPS[0], 1, None);
    let rest = OPS
        .iter()
        .map(|&op| pair.encode(lab, kernels, &mut encoder, op, 96, Some(&first.reports)))
        .collect::<Vec<_>>();
    let outputs = std::iter::once(&first).chain(&rest).collect::<Vec<_>>();
    let raw = app::finish(
        &lab.d,
        &lab.q,
        encoder,
        &outputs
            .iter()
            .flat_map(|o| [&o.reports, &o.counts])
            .collect::<Vec<_>>(),
    );
    let n = jobs.len();
    for (operation, words) in raw.chunks_exact((RESULT + 2) * n).enumerate() {
        let (rows, counts) = words.split_at(RESULT * n);
        for (i, r) in rows.as_chunks::<RESULT>().0.iter().enumerate() {
            let sizes = &counts[i * 2..][..2];
            if i == 0 {
                assert_eq!((r[4], r[20], r[36], r[53]), (3, 2, 2, 4));
                assert_eq!(sizes, [0, 0]);
            } else {
                assert_eq!(
                    (r[4], r[20], r[36]),
                    (2, if kernels.fast { 9 } else { 8 }, 1)
                );
                assert_eq!(r[..48], raw[i * RESULT..][..48]);
                if operation == 0 {
                    assert_eq!(r[53], 6);
                    assert_eq!(sizes, [0, 0]);
                } else {
                    let (v, f) = [(14, 24), (8, 12), (20, 36), (14, 24)][operation - 1];
                    assert_eq!(r[52], OPS[operation - 1] as u32);
                    assert_eq!(r[53], 2);
                    assert_eq!(sizes, [v, f]);
                }
            }
        }
    }
    // A repeat in a later submission can rely solely on retained rows.
    // Destroy construction scratch, then check a second valid result.
    for i in [6, 7, 9, 10, 11] {
        let b = &pair.bindings[i];
        lab.q.write_buffer(b, 0, &vec![0xff; b.size() as usize]);
    }
    let again = |op| {
        let mut e = lab.d.create_command_encoder(&Default::default());
        let out = pair.encode(lab, kernels, &mut e, op, 96, Some(&first.reports));
        app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts])
    };
    let retry = again(OPS[0]);
    assert_eq!(retry, raw[(RESULT + 2) * n..][..(RESULT + 2) * n]);
    let invalid = again(Op::Xor);
    assert_eq!([invalid[53], invalid[RESULT + 53]], [7, 7]);
    assert_eq!(invalid[RESULT + 52], Op::Xor as u32);
    assert!(invalid[RESULT * n..].iter().all(|v| *v == 0));
    // A classification from another slot has the right epochs and
    // capacity, but the wrong base. Never expose that slot's output.
    let replace = |job: usize| {
        lab.q.write_buffer(
            &first.reports,
            4 * (RESULT + 32) as u64,
            bytemuck::cast_slice(&raw[RESULT * job + 32..][..16]),
        )
    };
    replace(2);
    let swapped = again(OPS[1]);
    assert_eq!([swapped[RESULT + 53], swapped[2 * RESULT + 53]], [7, 2]);
    assert_eq!(&swapped[RESULT * n + 2..][..4], [0, 0, 8, 12]);
    replace(1);
    // A plausible base does not authorize walking into the next slot.
    // Also check an overflowing combined face count.
    for counts in [[src.slots, 1], [u32::MAX, 2]] {
        lab.q.write_buffer(
            &first.reports,
            4 * (RESULT + 38) as u64,
            bytemuck::cast_slice(&counts),
        );
        let invalid = again(OPS[1]);
        assert_eq!([invalid[RESULT + 53], invalid[2 * RESULT + 53]], [7, 2]);
        assert_eq!(&invalid[RESULT * n + 2..][..4], [0, 0, 8, 12]);
    }
    replace(1);
    // Recapture invalidates the old pair, including both input orders.
    let mut desc = read(lab, &[&pair.bindings[1]]);
    desc[13] += 1;
    lab.q
        .write_buffer(&pair.bindings[1], 0, bytemuck::cast_slice(&desc));
    let stale = again(OPS[2]);
    assert_eq!([stale[RESULT + 53], stale[2 * RESULT + 53]], [5, 5]);
    assert!(stale[RESULT * n..].iter().all(|v| *v == 0));
    desc[13] -= 1;
    lab.q
        .write_buffer(&pair.bindings[1], 0, bytemuck::cast_slice(&desc));
    // Reuse the poisoned buffers with too few candidates, then recover.
    let candidates = pair.candidates;
    for limit in [1, candidates] {
        pair.candidates = limit;
        let mut e = lab.d.create_command_encoder(&Default::default());
        let out = pair.encode(lab, kernels, &mut e, OPS[2], 96, None);
        let r = app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts]);
        if limit == 1 {
            assert_eq!([r[RESULT + 4], r[RESULT + 53]], [6, 4]);
            assert!(r[RESULT * n..].iter().all(|v| *v == 0));
        } else {
            assert_eq!(r, raw[3 * (RESULT + 2) * n..][..(RESULT + 2) * n]);
        }
    }
}

// The exhaustive schedule charges every visit against its work
// budget, but its check counter excludes disjoint bounding boxes.
fn scan_report(case: &Fixture<'_>) -> Vec<u32> {
    let lab = case.lab;
    let pair = Pair::new(lab, &case.source, &[PairJob::new(0, 1, 1, 1)], case.layout);
    let scan = Kernels::with_features(lab, case.layout, true, 256, &[]);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let out = pair.encode(lab, &scan, &mut e, OPS[0], case.cap, None);
    app::finish(&lab.d, &lab.q, e, &[&out.reports])
}

fn trial(k: &Kernels, case: &Fixture<'_>, n: usize, verified: &Trial, inspect: bool) -> f64 {
    let lab = case.lab;
    let start = Instant::now();
    let pair = Pair::new(lab, &case.source, &[PairJob::new(0, 1, 1, 1)], k.layout);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let mut outputs = vec![pair.encode(lab, k, &mut e, OPS[0], case.cap, None)];
    for &op in &OPS[1..n] {
        outputs.push(pair.encode(lab, k, &mut e, op, case.cap, Some(&outputs[0].reports)));
    }
    let raw = app::finish(
        &lab.d,
        &lab.q,
        e,
        &outputs.iter().map(|o| &o.reports).collect::<Vec<_>>(),
    );
    let elapsed = start.elapsed().as_secs_f64() * 1000.;
    let mut record = Vec::new();
    assert_eq!(raw[20], if k.fast { 9 } else { 8 });
    assert_eq!(raw[36], 1);
    if inspect && k.row_masks && case.name == "teapot" {
        assert!(uses_masks(&raw));
    }
    if let Some(heads) = k.audit_heads {
        println!("HEAD_CHECKS,{heads},{},{}", raw[25] + raw[26], raw[30]);
    }
    if inspect {
        let b = &pair.bindings;
        let rows = read(lab, &[&b[8], &b[9], &b[10], &b[12]]);
        let (faces, rest) = rows.split_at(b[8].size() as usize / 4);
        let (links, rest) = rest.split_at(b[9].size() as usize / 4);
        let (labels, sides) = rest.split_at(b[10].size() as usize / 4);
        record = live_rows(k.layout, faces, links, labels, sides);
        if let Some(heads) = k.audit_heads {
            let total = raw[25] + raw[26];
            if raw[30] == crate::booleans::directed_pairs(faces, k.layout) {
                let actual = if heads == 2046 && total > 16384 {
                    1023
                } else {
                    heads
                };
                chain_load(faces, k.layout, actual);
            } else {
                assert_eq!(raw[16..32], scan_report(case)[16..32]);
                println!("ARENA_REPLAY,{heads},{total}");
            }
        }
        record.extend_from_slice(&raw[..16]);
        record.extend_from_slice(&read(lab, &[&b[6]])[..2 * raw[5] as usize]);
        record.extend_from_slice(&raw[32..48]);
        if k.skip_rays {
            // Require the same labels, decisions and terminals on this fixture.
            // Seeded components need no exact parity tests.
            let t = record.len() - 4;
            assert!(record[t] <= verified.record[t]);
            println!("RAY_TESTS,{},{},{}", k.fast, verified.record[t], record[t]);
            record[t] = verified.record[t];
        }
    }
    for (i, output) in outputs.iter().enumerate() {
        let r = &raw[RESULT * i..][..RESULT];
        assert_eq!(&r[..48], &raw[..48]);
        assert_eq!(&r[48..64], &verified.terminal[16 * i..][..16]);
        if inspect {
            let data = read(
                lab,
                &[
                    &output.counts,
                    &output.positions,
                    &output.indices,
                    &output.origins,
                ],
            );
            assert_eq!(data[..2], [r[56], r[55]]);
            let (xyz, rest) = data[2..].split_at(12 * case.cap as usize);
            let (ids, origins) = rest.split_at(3 * case.cap as usize);
            if r[55] != 0 {
                let first = 4 * ids[0] as usize;
                assert_eq!(&r[64..], &xyz[first..first + 4]);
            } else {
                assert_eq!(r[64..], [0; 4]);
            }
            record.extend_from_slice(&r[48..64]);
            record.extend_from_slice(&xyz[..4 * r[56] as usize]);
            record.extend_from_slice(&ids[..3 * r[55] as usize]);
            record.extend_from_slice(&origins[..r[55] as usize]);
        }
    }
    if inspect && record != verified.record {
        assert_eq!(record.len(), verified.record.len());
        let i = record
            .iter()
            .zip(&verified.record)
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "{} first mismatched active word {i}, got {} expected {}",
            case.name, record[i], verified.record[i]
        );
    }
    elapsed
}

#[test]
#[ignore = "strict Metal, compare one fused dispatch with seven staged dispatches"]
fn fused_profile() {
    let lab = device();
    let timer = Timer::new(&lab.d);
    let cube = |l, h| Shape::default().block([l; 3], [h; 3], false);
    let mut fixtures = vec![(
        "boxes",
        [cube(8., 10.), cube(9., 11.)],
        SplitLayout::Compact,
        96,
    )];
    if let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    {
        let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
        fixtures.push(("teapot", shapes, SplitLayout::Wide, 4096));
    }
    for (name, shapes, layout, cap) in fixtures {
        let case = Fixture {
            lab: &lab,
            timer: &timer,
            name,
            profile: Some(&shapes),
            source: prepare(&lab, &shapes, &[PairJob::new(0, 1, 1, 1)]),
            cap,
            layout,
        };
        let widths = [64, 128, 256];
        for mode in [Mode::Fast, Mode::Verified] {
            let reference = case.ordered(mode, 4, true);
            let kernels = widths.map(|width| Kernels::new(&lab, layout, mode == Mode::Fast, width));
            for k in &kernels {
                trial(k, &case, 4, &reference, true);
            }
            for round in 0..18 {
                for j in 0..8 {
                    let i = (j + round) % 8;
                    let i = if round < 9 { i } else { 7 - i };
                    let n = if i < 4 { 1 } else { 4 };
                    let w = i % 4;
                    let width = if w == 3 { 0 } else { widths[w] };
                    let ms = if w == 3 {
                        case.ordered(mode, n, false).stages[0]
                    } else {
                        trial(&kernels[w], &case, n, &reference, false)
                    };
                    if round % 9 >= 2 {
                        println!("FUSED,{name},{mode:?},{width},{n},{round},{ms:.6}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, compare crossing seeds with ray classification and force conflicts"]
fn crossing_seeds() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = device();
    let timer = Timer::new(&lab.d);
    let layout = SplitLayout::Wide;
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let case = Fixture {
        lab: &lab,
        timer: &timer,
        name: "teapot",
        profile: Some(&shapes),
        source: prepare(&lab, &shapes, &jobs),
        cap: 4096,
        layout,
    };
    for mode in [Mode::Fast, Mode::Verified] {
        let reference = case.ordered(mode, 4, true);
        let make =
            |flags: &[&str]| Kernels::with_features(&lab, layout, mode == Mode::Fast, 256, flags);
        let rays = make(&["local_links"]);
        let seeded = make(&["local_links", "bench_seeds"]);
        for k in [&rays, &seeded] {
            trial(k, &case, 4, &reference, true);
        }
        for round in 0..20 {
            for j in 0..4 {
                let i = (j + round) % 4;
                let i = if round < 10 { i } else { 3 - i };
                let n = if i < 2 { 1 } else { 4 };
                let k = if i % 2 == 0 { &rays } else { &seeded };
                let time = trial(k, &case, n, &reference, false);
                if round % 10 >= 2 {
                    println!("SEED,{mode:?},{},{n},{round},{time:.6}", i % 2);
                }
            }
        }
        let audit = make(&["local_links", "bench_seeds", "bench_seed_audit"]);
        trial(&audit, &case, 4, &reference, true);
        {
            let touch = make(&["local_links", "bench_seeds", "bench_seed_touch"]);
            trial(&touch, &case, 4, &reference, true);
            let inline = make(&["local_links", "bench_seeds", "bench_seed_inline"]);
            trial(&inline, &case, 4, &reference, true);
            for extra in ["bench_seed_counts", "bench_seed_conflict"] {
                let k = make(&["local_links", "bench_seeds", extra]);
                let pair = Pair::new(&lab, &case.source, &jobs, layout);
                let mut e = lab.d.create_command_encoder(&Default::default());
                let output = pair.encode(&lab, &k, &mut e, OPS[0], case.cap, None);
                let report = app::finish(&lab.d, &lab.q, e, &[&output.reports]);
                let class = ClassificationReport::from_bytes_with_layout(
                    bytemuck::cast_slice(&report[32..48]),
                    layout,
                )
                .unwrap();
                if extra == "bench_seed_counts" {
                    assert_eq!(report[36], 1);
                    assert_eq!((class.tests, class.queries), (8, 8));
                    println!("SEEDED,{},{},{}", class.tests, class.queries, class.pieces);
                } else {
                    assert_eq!(report[36], 5);
                    assert!(class.first.is_some());
                    assert_eq!(&report[55..57], &[0, 0]);
                }
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, check seeds, unseeded rays and all active rows on both layouts"]
fn seed_batches() {
    compare_fused_batches(&["local_links", "bench_seeds", "bench_seed_audit"]);
    compare_fused_batches(&["local_links", "bench_seeds"]);
}

#[test]
#[ignore = "strict Metal, compare one dispatch with staged batches and all refusals"]
fn fused_batches() {
    compare_fused_batches(&["local_links"]);
}

fn compare_fused_batches(flags: &[&str]) {
    compare_mode_batches(flags, Mode::Fast);
}

#[test]
#[ignore = "strict Metal, shared scratch on the complete suite in both verification modes"]
fn arena_batches() {
    for mode in [Mode::Fast, Mode::Verified] {
        for small in [false, true] {
            let mut flags = vec!["local_links", "subgroups", "shared_boolean_scratch"];
            if small {
                flags.push("compact_link_heads");
            }
            println!("ARENA_CASE,{mode:?},{small}");
            compare_mode_batches(&flags, mode);
        }
    }
}

fn compare_mode_batches(flags: &[&str], mode: Mode) {
    use super::super::super::differences::{corpus_cases, for_batches};
    let lab = if flags.contains(&"subgroups") {
        subgroup_device()
    } else {
        device()
    };
    let timer = Timer::new(&lab.d);
    let cases = if std::env::var_os("MOPMESH_CORPUS").is_some() {
        corpus_cases()
    } else {
        Vec::new()
    };
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let kernels = Kernels::with_features(&lab, layout, mode == Mode::Fast, 256, flags);
        let saved = std::cell::Cell::new(0u64);
        let eligible = std::cell::Cell::new(0usize);
        for_batches(&cases, |id, chunk, boxes, shapes, jobs| {
            let mut src = prepare(&lab, &shapes, &jobs);
            src.candidates = chunk.iter().map(|x| x.2).max().unwrap();
            let order = if flags.contains(&"ranked_ears") {
                BooleanTriangulation::Ranked
            } else {
                BooleanTriangulation::Lexicographic
            };
            let staged = |inspect| {
                parallel::batch_order(&lab, &timer, &src, &jobs, layout, inspect, (mode, order))
            };
            let (_, reference) = staged(true);
            let run = |inspect| {
                let start = Instant::now();
                let pair = Pair::new(&lab, &src, &jobs, layout);
                let mut e = lab.d.create_command_encoder(&Default::default());
                let out = pair.encode(
                    &lab,
                    &kernels,
                    &mut e,
                    Op::Difference,
                    src.slots + 4096,
                    None,
                );
                let raw = app::finish(&lab.d, &lab.q, e, &[&out.reports]);
                let time = start.elapsed().as_secs_f64() * 1000.;
                let column = |i: usize| {
                    raw.as_chunks::<RESULT>()
                        .0
                        .iter()
                        .flat_map(|r| r[16 * i..][..16].iter().copied())
                        .collect::<Vec<_>>()
                };
                let mut record = column(3);
                assert_eq!(record, reference[..16 * jobs.len()]);
                if inspect {
                    if kernels.row_masks {
                        let n = raw
                            .as_chunks::<RESULT>()
                            .0
                            .iter()
                            .filter(|r| uses_masks(&r[..]))
                            .count();
                        if boxes {
                            assert_eq!(n, jobs.len());
                        } else {
                            eligible.set(eligible.get() + n);
                        }
                    }
                    let b = &pair.bindings;
                    parallel::append_live(
                        &lab,
                        layout,
                        &mut record,
                        &[column(1), column(2)].concat(),
                        &column(0),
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
                    if kernels.skip_rays {
                        for j in 0..jobs.len() {
                            let t = 32 * jobs.len() + 16 * j + 12;
                            assert!(record[t] <= reference[t]);
                            saved.set(saved.get() + u64::from(reference[t] - record[t]));
                            record[t] = reference[t];
                        }
                    }
                    if reference != record {
                        let index = reference.iter().zip(&record).position(|(a, b)| a != b);
                        panic!("batch {id} {layout:?} changed word {index:?}");
                    }
                }
                time
            };
            run(true);
            // Auditing recomputes every consumed cache entry. Only
            // time the variants intended to remove work.
            if flags.contains(&"bench_cache_audit")
                || flags.contains(&"bench_four_audit")
                || flags.contains(&"bench_edge_audit")
            {
                return;
            }
            for round in 0..if boxes { 12 } else { 2 } {
                let staged = || staged(false).0.wall;
                let (a, b) = if (round + id) % 2 == 0 {
                    (staged(), run(false))
                } else {
                    let b = run(false);
                    (staged(), b)
                };
                println!("F_BATCH,{id},{layout:?},{boxes},{round},{a:.5},{b:.5}");
            }
        });
        if kernels.row_masks && !cases.is_empty() {
            println!("MASK_ELIGIBLE,{mode:?},{layout:?},{}", eligible.get());
            assert!(eligible.get() > 0);
        }
        if kernels.skip_rays && !cases.is_empty() {
            assert!(saved.get() > 0);
            println!("SAVED,{layout:?},{}", saved.get());
        }
    }
}

// Time an additional selection in its own submission, with fresh
// outputs, no host inspection of the pair and no allocated neighbors.
#[test]
#[ignore = "strict Metal, incremental latency with a retained classification"]
fn retained_selection() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = device();
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let src = prepare(&lab, &shapes, &jobs);
    let kernels = Kernels::new(&lab, SplitLayout::Wide, true, 256);
    let pair = Pair::new(&lab, &src, &jobs, kernels.layout);
    let mut encoder = lab.d.create_command_encoder(&Default::default());
    let first = pair.encode(&lab, &kernels, &mut encoder, OPS[0], 4096, None);
    let reports = first.reports;
    let raw = app::finish(&lab.d, &lab.q, encoder, &[&reports]);
    assert_eq!(raw[53], 2);
    for i in [0, 6, 7, 9, 10, 11] {
        pair.bindings[i].destroy();
    }
    let bytes = pair.bindings[8].size() + pair.bindings[12].size() + reports.size();
    println!("RETAINED_BYTES,{},{}", src.slots, bytes);
    for round in 0..26 {
        for j in 0..OPS.len() {
            let op = OPS[(round + j) % OPS.len()];
            let start = Instant::now();
            let mut e = lab.d.create_command_encoder(&Default::default());
            let out = pair.encode(&lab, &kernels, &mut e, op, 4096, Some(&reports));
            let words = app::finish(&lab.d, &lab.q, e, &[&out.reports]);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(words[..48], raw[..48]);
            assert_eq!(words[53], 2);
            assert_eq!(words[52], op as u32);
            if op == OPS[0] {
                assert_eq!(words, raw);
            }
            if round >= 5 {
                println!("RETAINED,{},{round},{ms:.6}", op as u32);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, collision paths, budgets and corrupt shared positions"]
fn vertex_guards() {
    let lab = device();
    let cube = |l, h| Shape::default().block([l; 3], [h; 3], false);
    let shapes = [cube(8., 10.), cube(12., 14.)];
    let jobs = [PairJob::new(0, 1, 1, 1), PairJob::new(1, 0, 1, 1)];
    let src = prepare(&lab, &shapes, &jobs);
    for layout in [SplitLayout::Compact, SplitLayout::Wide] {
        let dense = Kernels::with_features(
            &lab,
            layout,
            true,
            256,
            &["local_links", "bench_chain_index"],
        );
        let pair = Pair::new(&lab, &src, &jobs, layout);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let first = pair.encode(&lab, &dense, &mut e, OPS[0], 96, None);
        let initial = app::finish(&lab.d, &lab.q, e, &[&first.reports]);
        assert_eq!(initial[53], 2);
        let select = |kernels: &Kernels, cap| {
            let mut e = lab.d.create_command_encoder(&Default::default());
            let out = pair.encode(&lab, kernels, &mut e, OPS[0], cap, Some(&first.reports));
            app::finish(
                &lab.d,
                &lab.q,
                e,
                &[
                    &out.reports,
                    &out.counts,
                    &out.positions,
                    &out.indices,
                    &out.origins,
                ],
            )
        };
        for flags in [
            &["local_links", "bench_direct_index"][..],
            &["local_links"][..],
            &["local_links", "bench_index_collision"][..],
            &["local_links", "bench_probe_retry"][..],
        ] {
            let test = Kernels::with_features(&lab, layout, true, 256, flags);
            check_boxes(&lab, &test);
            for cap in [12, 13, 96] {
                // Both cubes have twelve faces. Leave no unused
                // capacity, then two direct slots per side, then all.
                let expected = select(&dense, cap);
                let got = select(&test, cap);
                assert_eq!(got[55], 12);
                assert_eq!(got, expected);
            }
            let saved = read(&lab, &[&pair.bindings[8]]);
            let original = saved[0];
            lab.q
                .write_buffer(&pair.bindings[8], 0, bytemuck::bytes_of(&42f32));
            for cap in [12, 13, 96] {
                let got = select(&test, cap);
                assert_eq!([got[53], got[RESULT + 53]], [12, 2]);
                assert_eq!(&got[2 * RESULT..][..4], &[0, 0, 8, 12]);
            }
            lab.q
                .write_buffer(&pair.bindings[8], 0, bytemuck::bytes_of(&original));
            // Make every selected corner in slot zero a distinct
            // identity. With one starting bucket at the final slot,
            // 36 keys force wraparound and natural probe exhaustion.
            let mut unique = saved.clone();
            let stride = layout.face_bytes() as usize / 4;
            for i in 0..36 {
                unique[(i / 3) * stride + (i % 3) * 8 + 3] = i as u32;
            }
            lab.q
                .write_buffer(&pair.bindings[8], 0, bytemuck::cast_slice(&unique));
            let got = select(&test, 12);
            assert_eq!(got[56], 36);
            assert_eq!(got, select(&dense, 12));
            // The first occurrence now has no partner. A bad position
            // must still prevent publication, even for a lone key.
            for invalid in [0x7fc00000u32, 0xff800000] {
                lab.q
                    .write_buffer(&pair.bindings[8], 0, bytemuck::bytes_of(&invalid));
                let got = select(&test, 12);
                assert_eq!([got[53], got[RESULT + 53]], [12, 2]);
                assert_eq!(&got[2 * RESULT..][..4], &[0, 0, 8, 12]);
            }
            lab.q
                .write_buffer(&pair.bindings[8], 0, bytemuck::cast_slice(&saved));
            if flags.len() > 1 {
                continue;
            }
            let flags = [flags, &["bench_short_index"]].concat();
            let short = Kernels::with_features(&lab, layout, true, 256, &flags);
            let got = select(&short, 12);
            assert_eq!([got[53], got[RESULT + 53]], [8, 8]);
            assert_eq!(&got[2 * RESULT..][..4], &[0; 4]);
        }
    }
}

#[test]
#[ignore = "strict Metal, arena guard words, stale reuse, caller-owned memory and exhaustion"]
fn arena_limits() {
    arena_checks(false, &[]);
}

#[test]
#[ignore = "strict Metal, two one-shot calls around caller-held scratch"]
fn one_shot_arena() {
    let lab = subgroup_device();
    let shapes = [
        Shape::default().block([0.; 3], [2.; 3], false),
        Shape::default().block([1., 0.5, 0.25], [3., 2.5, 2.25], false),
        Shape::default().block([1., 0., 0.], [3., 2., 2.], false),
    ];
    // Transverse, coplanar recovery, stale capture.
    let jobs = [
        PairJob::new(0, 1, 1, 1),
        PairJob::new(0, 2, 1, 1),
        PairJob::new(0, 1, 2, 1),
    ];
    let src = prepare(&lab, &shapes, &jobs);
    let pair = Pair::new(&lab, &src, &jobs, SplitLayout::Wide);
    for short in ["", "bench_atomic_short", "bench_ordinary_short"] {
        let mut flags = vec![
            "one_shot",
            "ranked_ears",
            "boundary_order",
            "fine_cut_ranges",
            "local_links",
            "shared_boolean_scratch",
            "compact_link_heads",
            "bench_arena_caller",
            "bench_arena_one",
            "subgroups",
        ];
        if !short.is_empty() {
            flags.push(short);
        }
        let k = Kernels::with_features(&lab, SplitLayout::Wide, true, 256, &flags);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let out = pair.encode(&lab, &k, &mut e, Op::Difference, 96, None);
        let data = app::finish(&lab.d, &lab.q, e, &[&out.reports, &out.counts]);
        let (rows, counts) = data.split_at(RESULT * jobs.len());
        for (i, row) in rows.as_chunks::<RESULT>().0.iter().enumerate() {
            let success = short.is_empty() && i < 2;
            assert_eq!(row[53] == 2, success, "{short} job {i}");
            assert_eq!(
                row[64..68],
                [
                    u32::from(short == "bench_atomic_short"),
                    u32::from(short == "bench_ordinary_short"),
                    1,
                    row[53]
                ]
            );
            if success {
                assert!(row[55] > 0);
                assert_eq!(counts[2 * i..2 * i + 2], [row[56], row[55]]);
            } else {
                assert_eq!(counts[2 * i..2 * i + 2], [0, 0]);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal, nonzero caller offset with paired incident heads"]
fn packed_offsets() {
    arena_checks(true, &[]);
}

fn uses_masks(r: &[u32]) -> bool {
    r[4] == 2 && r[5] > 0 && r[5] <= 1024 && r[23] + r[24] > 0 && r[23] + r[24] <= 4096
}

#[test]
#[ignore = "strict Metal, caller prefix, stale masks and failed reservations"]
fn row_mask_arena() {
    arena_checks(false, &["fine_cut_ranges"]);
}

fn arena_checks(packed: bool, extra: &[&str]) {
    let lab = subgroup_device();
    let cube = |l, h| Shape::default().block([l; 3], [h; 3], false);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let src = prepare(&lab, &[cube(8., 10.), cube(9., 11.)], &jobs);
    for (layout, fast, width) in [
        (SplitLayout::Compact, true, 64),
        (SplitLayout::Wide, false, 256),
    ] {
        let pair = Pair::new(&lab, &src, &jobs, layout);
        let run = |flags: &[&str]| {
            let k = Kernels::with_features(&lab, layout, fast, width, flags);
            let mut e = lab.d.create_command_encoder(&Default::default());
            let out = pair.encode(&lab, &k, &mut e, Op::Difference, 96, None);
            app::finish(
                &lab.d,
                &lab.q,
                e,
                &[
                    &out.reports,
                    &out.counts,
                    &out.positions,
                    &out.indices,
                    &out.origins,
                ],
            )
        };
        let reference = run(&["local_links"]);
        assert_eq!(reference[53], 2);
        for small in [false, true] {
            for short in ["", "bench_atomic_short", "bench_ordinary_short"] {
                let mut flags = vec![
                    "local_links",
                    "shared_boolean_scratch",
                    "bench_arena_caller",
                ];
                flags.extend_from_slice(extra);
                if packed {
                    if !small || !short.is_empty() {
                        continue;
                    }
                    flags.push("bench_packed_heads");
                }
                if !fast {
                    flags.push("subgroups");
                }
                if small {
                    flags.push("compact_link_heads");
                }
                if !short.is_empty() {
                    flags.push(short);
                }
                let r = run(&flags);
                println!(
                    "ARENA_LIMIT,{layout:?},{small},{short},{:?},{:?}",
                    [r[4], r[20], r[36], r[53]],
                    &r[64..70]
                );
                assert_eq!(
                    r[64..67],
                    [
                        u32::from(short == "bench_atomic_short"),
                        u32::from(short == "bench_ordinary_short"),
                        1
                    ]
                );
                assert_eq!(r[67], r[53]);
                if short.is_empty() {
                    assert_eq!(r[..64], reference[..64]);
                    assert_eq!(r[68..], reference[68..]);
                } else {
                    assert_ne!(r[53], 2);
                    assert_eq!(&r[68..70], &[0, 0]);
                    if short == "bench_atomic_short" {
                        assert_eq!(r[20], 5);
                        assert_eq!(r[25..30], [0, 0, u32::MAX, 0, u32::MAX]);
                        let set_job = |job: PairJob| {
                            lab.q.write_buffer(
                                &pair.bindings[0],
                                0,
                                bytemuck::cast_slice(&job.words()),
                            )
                        };
                        set_job(PairJob::new(0, 1, 2, 1));
                        let stale = run(&flags);
                        assert_eq!(stale[20], 2);
                        assert_eq!(stale[68..70], [0, 0]);
                        set_job(jobs[0]);
                    }
                }
            }
        }
    }
}

// Each successful owner traverses a full chain at each corner.
// Squaring bucket lengths counts visits without depending on insert order.
fn chain_load(faces: &[u32], layout: SplitLayout, heads: u32) {
    let stride = layout.face_bytes() as usize / 4;
    let offset = layout.corners() as usize * 8;
    let mut buckets = vec![0u64; heads as usize];
    let mut stars = std::collections::BTreeMap::new();
    for row in faces.chunks_exact(stride) {
        for t in row[offset..]
            .as_chunks::<4>()
            .0
            .iter()
            .take(row[stride - 3] as usize)
        {
            for &v in &t[..3] {
                let c = &row[v as usize * 8..];
                let (a, b) = (c[3], c[7]);
                let h = (a.wrapping_mul(2654435761) ^ b.wrapping_mul(2246822519))
                    >> heads.leading_zeros();
                buckets[h.min(heads - 1) as usize] += 1;
                *stars.entry((a, b)).or_insert(0u64) += 1;
            }
        }
    }
    let visits = buckets.iter().map(|n| n * n).sum::<u64>();
    let hits = stars.values().map(|n| n * n).sum::<u64>();
    let live = buckets.iter().filter(|&&n| n != 0).count();
    let peak = *buckets.iter().max().unwrap();
    println!(
        "ARENA_LOAD,{heads},{visits},{},{live},{peak}",
        visits - hits
    );
}

#[test]
#[ignore = "strict Metal, 16-bit incident chain capacity and mixed half-word collisions"]
fn packed_boundaries() {
    let lab = device();
    let code = app::shader_features(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "flat_packed_heads",
        &[
            "deferred_quality",
            "local_links",
            "compact_link_heads",
            "bench_packed_heads",
            "bench_head_probe",
            "wide_split",
        ],
    );
    let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("pack heads"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let kernel = app::Kernel::new(
        &lab.d,
        &module,
        "test_heads",
        Some(WorkgroupConfig::linear(256)),
    );
    for n in [16383u32, 16384, 16385] {
        let packed = n <= 16384;
        let output = buffer(&lab, u64::from(n) * 16);
        let mut e = lab.d.create_command_encoder(&Default::default());
        kernel.bind(&[(0, &output)]).encode(&mut e, 1);
        let raw = app::finish(&lab.d, &lab.q, e, &[&output]);
        let mut bins =
            std::collections::BTreeMap::<u32, (u32, std::collections::BTreeMap<u32, u32>)>::new();
        for (i, &[prev, first, failed, small]) in raw.as_chunks::<4>().0.iter().enumerate() {
            let i = i as u32;
            assert_eq!((failed, small), (0, u32::from(packed)));
            let h = i.wrapping_mul(2654435761) ^ 37u32.wrapping_mul(2246822519);
            let b = if packed {
                (h >> 21).min(2045)
            } else {
                (h >> 22).min(1022)
            };
            let slot = ((i % 4096) << 6) | (58 - i / 4096);
            let (start, chain) = bins.entry(b).or_insert_with(|| (first, Default::default()));
            assert_eq!(*start, first);
            let corner = if i + 1 == n { 2 } else { i % 3 };
            assert!(chain.insert((slot << 2) | corner, prev).is_none());
        }
        assert_eq!(bins.len(), if packed { 2046 } else { 1023 });
        for (_, (mut id, mut chain)) in bins {
            assert!(chain.len() > 1);
            while id != u32::MAX {
                id = chain.remove(&id).expect("head or link outside its bucket");
            }
            assert!(chain.is_empty());
        }
    }
}

#[test]
#[ignore = "strict Metal, compare full and packed incident heads in one dispatch"]
fn packed_cost() {
    compare_fused(
        "HALVES",
        [
            (256, "reuse", &["subgroups", "shared_boolean_scratch"][..]),
            (
                256,
                "small",
                &["subgroups", "shared_boolean_scratch", "compact_link_heads"][..],
            ),
            (
                256,
                "halves",
                &[
                    "subgroups",
                    "shared_boolean_scratch",
                    "compact_link_heads",
                    "bench_packed_heads",
                ][..],
            ),
        ],
    );
}

#[test]
#[ignore = "strict Metal, packed verification, live links and refusals"]
fn packed_batches() {
    for mode in [Mode::Fast, Mode::Verified] {
        println!("PACKED_CASE,{mode:?}");
        compare_mode_batches(
            &[
                "local_links",
                "subgroups",
                "shared_boolean_scratch",
                "compact_link_heads",
                "bench_packed_heads",
            ],
            mode,
        );
    }
}

#[test]
#[ignore = "strict Metal, compare per-crossing and subgroup ticket reservations"]
fn reservation_cost() {
    compare_fused(
        "RESERVATIONS",
        [
            (256, "portable", &[][..]),
            (256, "subgroups", &["subgroups"][..]),
            (256, "ballot", &["subgroups", "bench_group_requests"][..]),
            (
                256,
                "both",
                &[
                    "subgroups",
                    "bench_group_requests",
                    "shared_boolean_scratch",
                    "compact_link_heads",
                    "bench_packed_heads",
                ][..],
            ),
        ],
    );
}

#[test]
#[ignore = "strict Metal, compare the reference on all placements including refused jobs"]
fn reservation_batches() {
    for mode in [Mode::Fast, Mode::Verified] {
        for packed in [false, true] {
            let mut flags = vec!["subgroups", "local_links", "bench_group_requests"];
            if packed {
                flags.extend([
                    "shared_boolean_scratch",
                    "compact_link_heads",
                    "bench_packed_heads",
                ]);
            }
            println!("GROUP_CASE,{mode:?},{packed}");
            compare_mode_batches(&flags, mode);
        }
    }
}

#[test]
#[ignore = "strict Metal, count reservations and force queue overflow and layout fallback"]
fn reservation_guards() {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let lab = subgroup_device();
    let timer = Timer::new(&lab.d);
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let layout = SplitLayout::Wide;
    let case = Fixture {
        lab: &lab,
        timer: &timer,
        name: "teapot",
        profile: Some(&shapes),
        source: prepare(&lab, &shapes, &jobs),
        cap: 4096,
        layout,
    };
    let reference = case.ordered(Mode::Fast, 4, true);
    let pair = Pair::new(&lab, &case.source, &jobs, layout);
    let mut expected = None;
    let mut normal_adds = 0;
    for tag in [
        "bench_group_disabled",
        "",
        "bench_group_empty",
        "bench_group_single",
        "bench_group_reject",
        "bench_group_lost",
        "bench_group_mixed",
        "packed",
        "seeds",
    ] {
        let mut flags = vec![
            "local_links",
            "subgroups",
            "bench_group_requests",
            "bench_group_counts",
        ];
        match tag {
            "packed" => flags.extend([
                "shared_boolean_scratch",
                "compact_link_heads",
                "bench_packed_heads",
            ]),
            "seeds" => flags.extend(["bench_seeds", "bench_seed_audit"]),
            "" => {}
            _ => flags.push(tag),
        }
        let k = Kernels::with_features(&lab, layout, true, 256, &flags);
        trial(&k, &case, 4, &reference, true);
        let mut e = lab.d.create_command_encoder(&Default::default());
        let out = pair.encode(&lab, &k, &mut e, Op::Difference, case.cap, None);
        let data = app::finish(&lab.d, &lab.q, e, &[&out.reports]);
        assert_eq!(data[53], 2);
        if matches!(tag, "bench_group_reject" | "bench_group_lost") {
            let control = scan_report(&case);
            assert_eq!(data[..64], control[..64]);
            println!("GROUP_RECOVERY,{tag},{}", data[30]);
            continue;
        }
        let requests = data[31] & 65535;
        let adds = data[31] >> 16;
        assert!(adds > 0);
        assert_eq!(requests, *expected.get_or_insert(requests));
        println!("GROUP_GUARD,{tag},{requests},{adds}");
        if tag.is_empty() {
            normal_adds = adds;
        }
        if tag == "bench_group_mixed" {
            assert!(adds > normal_adds && normal_adds > 0);
        }
        if tag == "bench_group_disabled" {
            assert_eq!(adds, requests);
        } else {
            assert!(adds < requests);
        }
    }
}

#[test]
#[ignore = "strict Metal, convert segment endpoints during candidate construction"]
fn endpoint_cost() {
    compare_fused(
        "ENDPOINTS",
        [
            (256, "face", &["subgroups"][..]),
            (256, "round", &["subgroups", "bench_cache_rounding"][..]),
            (
                256,
                "project",
                &[
                    "subgroups",
                    "bench_cache_rounding",
                    "bench_cache_projection",
                ][..],
            ),
        ],
    );
}

#[test]
#[ignore = "strict Metal, endpoint values, barycentrics and refusals across all placements"]
fn endpoint_batches() {
    for mode in [Mode::Fast, Mode::Verified] {
        for (project, audit) in [(false, true), (true, true), (false, false), (true, false)] {
            let mut flags = vec!["local_links", "subgroups", "bench_cache_rounding"];
            if project {
                flags.push("bench_cache_projection");
            }
            if audit {
                flags.push("bench_cache_audit");
            }
            println!("ENDPOINT_CASE,{mode:?},{project},{audit}");
            compare_mode_batches(&flags, mode);
        }
    }
}

#[test]
#[ignore = "strict Metal, 256-lane fused wall cost of finer cut masks"]
fn row_mask_cost() {
    compare_fused(
        "MASK_TIME",
        [
            (256, "ranges", &[][..]),
            (256, "masks", &["fine_cut_ranges"][..]),
            (256, "subgroups", &["subgroups"][..]),
            (256, "both", &["subgroups", "fine_cut_ranges"][..]),
        ],
    );
}

#[test]
#[ignore = "strict Metal, compare all reports and live records with and without the arena"]
fn row_mask_batches() {
    for mode in [Mode::Fast, Mode::Verified] {
        for arena in [false, true] {
            let mut flags = vec!["local_links", "fine_cut_ranges"];
            if arena {
                flags.extend(["subgroups", "shared_boolean_scratch", "compact_link_heads"]);
            }
            println!("ROW_MASK_CASE,{mode:?},{arena}");
            compare_mode_batches(&flags, mode);
        }
    }
}
