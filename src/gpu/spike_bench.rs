//! The benchmark that times edge flips on many small meshes with the
//! library's flip kernel, its benchmark-only variants and the legacy patch
//! path, and a correctness test of the legacy path on the same inputs.
//! Results, and those of the retired spike kernels, are reported in
//! `docs/spike_workgroup_mesh.md`.
use super::bench::wait;
use super::bench_meshes::BenchMesh;
use super::flat::kernel::{FlipKernel, Params as FlatParams, Rule as FlatRule};
use super::flat::layout::{FlatBatch as PackedBatch, MeshInput};
use super::flat::validate::{Violations, check_edited, check_relations, violations};
use super::flat::variants::{Variant, VariantBatch};
use super::spike_baseline::{Baseline, BaselineBatch, BaselineInput, BaselineStats};
use super::spike_mesh;
use super::spike_support::{PassTimer, read_words};
use super::test_support;
use std::time::Duration;

/// Selection rounds allowed per pass of the library kernel.
const MAX_ROUNDS: u32 = 48;
/// Batches allowed before a settle is reported as not finished.
const MAX_BATCHES: u32 = 400;
/// The note on rows that settle in one dispatch.
const IN_KERNEL_NOTE: &str =
    "one dispatch; batches = passes of the mesh that ran most; rounds not recorded";

/// A mixed batch for the correctness tests: the four inputs at about `faces`
/// triangles, each nudged differently, so every mesh in the batch differs
/// in size or shape from its neighbours.
fn mixed(faces: u32) -> Vec<BenchMesh> {
    spike_mesh::inputs(faces)
        .iter()
        .enumerate()
        .map(|(i, mesh)| spike_mesh::varied(mesh, i as u32))
        .collect()
}

/// Panics unless each mesh's `triangles` are a valid surface over the
/// vertices, faces and edge counts of its input. Returns each mesh's
/// remaining Delaunay violations.
fn check_triangles(
    kernel: &str,
    inputs: &[BenchMesh],
    triangles: &[Vec<[u32; 3]>],
) -> Vec<Violations> {
    assert_eq!(inputs.len(), triangles.len());
    inputs
        .iter()
        .zip(triangles)
        .enumerate()
        .map(|(m, (input, triangles))| {
            check_edited(&input.triangles, input.positions.len(), triangles)
                .unwrap_or_else(|e| panic!("{kernel}, mesh {m} ({}): {e}", input.name));
            let positions: Vec<[f32; 4]> = input
                .positions
                .iter()
                .map(|&[x, y, z]| [x, y, z, 1.])
                .collect();
            violations(&positions, triangles)
        })
        .collect()
}

/// How a library-kernel row runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    /// One dispatch of one pass requesting every edge.
    AllEdges,
    /// Delaunay batches, one pass per dispatch, the seed set to the batch's
    /// index, a readback between dispatches, until a batch flips nothing.
    PerDispatch,
    /// Delaunay passes in one dispatch, seed 0, until each mesh settles.
    InKernel,
}

/// Lays `meshes` out in the library's packed layout with no spare rows.
fn packed(meshes: &[BenchMesh]) -> PackedBatch {
    let inputs: Vec<_> = meshes
        .iter()
        .map(|m| MeshInput::new(&m.positions, &m.triangles))
        .collect();
    PackedBatch::build(&inputs).expect("the benchmark's inputs lay out")
}

/// Panics unless every mesh of `words`, a packed buffer in `batch`'s
/// layout, has consistent relations and is still a valid surface over the
/// vertices, faces and edge counts of its input. Returns each mesh's
/// remaining Delaunay violations.
fn check_packed(
    kernel: &str,
    inputs: &[BenchMesh],
    batch: &PackedBatch,
    words: &[u32],
) -> Vec<Violations> {
    assert_eq!(inputs.len(), batch.descs.len());
    inputs
        .iter()
        .zip(&batch.descs)
        .enumerate()
        .map(|(m, (input, d))| {
            let fail = |e: String| panic!("{kernel}, mesh {m} ({}): {e}", input.name);
            let relations = batch.relations(words, m);
            check_relations(&relations.ev, &relations.fe, &relations.ef).unwrap_or_else(fail);
            let triangles = relations.triangles();
            check_edited(&input.triangles, input.positions.len(), &triangles).unwrap_or_else(fail);
            let positions = &batch.positions[d.vertex_base as usize..][..d.vertex_count as usize];
            violations(positions, &triangles)
        })
        .collect()
}

/// Runs baseline Delaunay batches until one flips nothing. Returns every
/// batch's outcome counts.
fn settle_baseline(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &Baseline,
    batch: &mut BaselineBatch,
) -> Vec<BaselineStats> {
    let mut batches = Vec::new();
    loop {
        let mut encoder = device.create_command_encoder(&Default::default());
        let statuses = kernel.encode_delaunay(device, &mut encoder, batch);
        queue.submit([encoder.finish()]);
        let stats = Baseline::stats(&read_words(device, queue, &statuses));
        batches.push(stats);
        if stats.flipped == 0 {
            return batches;
        }
        assert!(
            batches.len() < MAX_BATCHES as usize,
            "the baseline did not settle"
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn spike_baseline_keeps_meshes_valid_and_settles() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let kernel = Baseline::new(&device);
    let inputs = mixed(8192);
    let input = BaselineInput::new(&inputs);

    // One batch requesting every edge.
    let mut batch = input.upload(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let edges = input.mesh.edge_count() as u32;
    let statuses = kernel.encode_all(&device, &mut encoder, &mut batch, edges);
    queue.submit([encoder.finish()]);
    let stats = Baseline::stats(&read_words(&device, &queue, &statuses));
    println!("baseline, all edges of {edges}: {stats:?}");
    check_triangles(
        "baseline, all edges",
        &inputs,
        &input.read(&device, &queue, &batch),
    );
    assert!(stats.flipped > 0);

    // Delaunay batches until one flips nothing.
    let mut batch = input.upload(&device);
    let batches = settle_baseline(&device, &queue, &kernel, &mut batch);
    let left = check_triangles(
        "baseline, settle",
        &inputs,
        &input.read(&device, &queue, &batch),
    );
    let flipped: u32 = batches.iter().map(|b| b.flipped).sum();
    println!(
        "baseline: settled in {} batches, {flipped} flips, last batch {:?}",
        batches.len(),
        batches.last().unwrap()
    );
    for (m, left) in left.iter().enumerate() {
        println!("baseline, {}: left {left:?}", inputs[m].name);
    }
}

/// What one timed run of a kernel on one batch cost and did.
#[derive(Clone, Copy, Default)]
struct Run {
    /// Sum of the GPU time of every compute pass.
    gpu: Duration,
    /// Wall time of the timed submissions; readbacks between settle batches
    /// are not counted.
    wall: Duration,
    /// Batches run; a settle counts its last batch, which flips nothing.
    batches: u32,
    /// Compute passes recorded.
    passes: u32,
    flips: u64,
    /// Selection rounds, summed over batches, of the mesh that ran the
    /// most. Zero for a settle run in one dispatch, which does not record
    /// them.
    rounds: u32,
    /// Requests that reported a patch out of room.
    out_of_room: u32,
}

/// The result of a kernel's runs on one batch: every timed run, and the
/// violations left in each mesh by the last one.
struct Outcome {
    runs: Vec<Run>,
    left: Vec<Violations>,
    /// Bytes of resident topology storage, and of per-batch scratch.
    resident: u64,
    scratch: u64,
}

/// Benchmark settings and the timer.
struct Bench<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    timer: PassTimer,
    warmup: usize,
    runs: usize,
}

impl Bench<'_> {
    /// Times `kernel`, the library's flip kernel or a variant of it, on fresh
    /// uploads of `batch` in `variant`'s layout. `schedule` says whether it
    /// requests every edge once or settles the Delaunay rule, and how.
    /// Returns the outcome and the last run's meshes as a packed buffer in
    /// `batch`'s layout.
    fn flat(
        &self,
        kernel: &FlipKernel,
        variant: Variant,
        inputs: &[BenchMesh],
        batch: &PackedBatch,
        schedule: Schedule,
    ) -> (Outcome, Vec<u32>) {
        let (device, queue) = (self.device, self.queue);
        let mut out = Outcome {
            runs: Vec::new(),
            left: Vec::new(),
            resident: 0,
            scratch: 0,
        };
        let mut words = Vec::new();
        for run in 0..self.warmup + self.runs {
            let gpu = VariantBatch::upload(device, batch, variant, 0);
            wait(device);
            let mut total = Run::default();
            let mut rounds = vec![0; batch.descs.len()];
            loop {
                // One dispatch: one batch, or every pass of an in-kernel settle.
                let params = match schedule {
                    Schedule::AllEdges => FlatParams::once(FlatRule::All, 0),
                    Schedule::PerDispatch => FlatParams::once(FlatRule::Delaunay, total.batches),
                    Schedule::InKernel => FlatParams {
                        passes: MAX_BATCHES,
                        ..FlatParams::once(FlatRule::Delaunay, 0)
                    },
                };
                let params = FlatParams {
                    rounds: MAX_ROUNDS,
                    ..params
                };
                let sample = self.timer.sample(device, queue, |encoder| {
                    gpu.encode(device, encoder, kernel, params);
                });
                let results = gpu.result_blocks(device, queue);

                // Count what it did.
                for (sum, r) in rounds.iter_mut().zip(&results) {
                    *sum += r.last.rounds;
                    assert_eq!(r.last.retry, 0, "{} ran out of rounds", variant.name());
                    if schedule == Schedule::InKernel {
                        assert!(r.settled, "{} did not settle", variant.name());
                    }
                }
                total.gpu += sample.gpu;
                total.wall += sample.wall;
                total.passes += sample.passes;
                if schedule == Schedule::InKernel {
                    total.batches = results.iter().map(|r| r.passes).max().unwrap_or(0);
                    total.flips = results.iter().map(|r| u64::from(r.flips_total)).sum();
                    break;
                }
                let flipped: u64 = results.iter().map(|r| u64::from(r.last.flipped)).sum();
                total.batches += 1;
                total.flips += flipped;
                if schedule == Schedule::AllEdges || flipped == 0 {
                    break;
                }
                assert!(
                    total.batches < MAX_BATCHES,
                    "{} did not settle",
                    variant.name()
                );
            }
            if schedule != Schedule::InKernel {
                total.rounds = rounds.into_iter().max().unwrap_or(0);
            }
            if run >= self.warmup {
                out.runs.push(total);
            }
            if run + 1 == self.warmup + self.runs {
                words = gpu.mesh_words(device, queue);
                out.left = check_packed(variant.name(), inputs, batch, &words);
                out.resident = gpu.resident_bytes();
                out.scratch = gpu.scratch_bytes();
            }
        }
        (out, words)
    }

    /// Times today's flip query on fresh uploads of `input`: one batch
    /// requesting every edge, or Delaunay batches until one flips nothing.
    fn baseline(
        &self,
        kernel: &Baseline,
        inputs: &[BenchMesh],
        input: &BaselineInput,
        settle: bool,
    ) -> Outcome {
        let (device, queue) = (self.device, self.queue);
        let edges = input.mesh.edge_count() as u32;
        let mut out = Outcome {
            runs: Vec::new(),
            left: Vec::new(),
            resident: 0,
            scratch: 0,
        };
        for run in 0..self.warmup + self.runs {
            let mut batch = input.upload(device);
            wait(device);
            let mut total = Run::default();
            loop {
                let mut statuses = None;
                let sample = self.timer.sample(device, queue, |encoder| {
                    statuses = Some(if settle {
                        kernel.encode_delaunay(device, encoder, &mut batch)
                    } else {
                        kernel.encode_all(device, encoder, &mut batch, edges)
                    });
                });
                let stats = Baseline::stats(&read_words(device, queue, &statuses.unwrap()));
                total.gpu += sample.gpu;
                total.wall += sample.wall;
                total.passes += sample.passes;
                total.batches += 1;
                total.flips += u64::from(stats.flipped);
                total.out_of_room += stats.out_of_room;
                if !settle || stats.flipped == 0 {
                    break;
                }
                assert!(total.batches < MAX_BATCHES, "the baseline did not settle");
            }
            if run >= self.warmup {
                out.runs.push(total);
            }
            if run + 1 == self.warmup + self.runs {
                out.left = check_triangles("baseline", inputs, &input.read(device, queue, &batch));
                out.resident = batch.topology_bytes();
                out.scratch = batch.scratch_bytes();
            }
        }
        out
    }
}

/// Formats the smallest, median and largest of `values` as `min–max (median)`.
fn range(mut values: Vec<f64>) -> String {
    values.sort_by(f64::total_cmp);
    let (min, max) = (values[0], values[values.len() - 1]);
    format!("{min:.2}–{max:.2} ({:.2})", values[values.len() / 2])
}

/// Prints one table row for a kernel's runs on a batch of `faces` faces.
fn print_row(input: &str, meshes: usize, faces: usize, kernel: &str, out: &Outcome, note: &str) {
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let gpu: Vec<f64> = out.runs.iter().map(|r| ms(r.gpu)).collect();
    let wall: Vec<f64> = out.runs.iter().map(|r| ms(r.wall)).collect();
    let mut by_gpu = out.runs.clone();
    by_gpu.sort_by_key(|r| r.gpu);
    let median = by_gpu[by_gpu.len() / 2];
    let counts = |of: fn(&Run) -> u64| {
        let (min, max) = out
            .runs
            .iter()
            .map(of)
            .fold((u64::MAX, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
        if min == max {
            format!("{min}")
        } else {
            format!("{min}–{max}")
        }
    };
    let total: usize = out.left.iter().map(|v| v.total).sum();
    let blocked: usize = out.left.iter().map(|v| v.blocked).sum();
    println!(
        "| {input} | {meshes} | {kernel} | {} | {:.3} | {} | {} | {} | {} | {} | {:.0} | {} | {total} ({blocked}) | {:.1} | {:.1} | {note} |",
        range(gpu),
        ms(median.gpu) / f64::from(median.batches),
        range(wall),
        counts(|r| u64::from(r.batches)),
        counts(|r| u64::from(r.passes)),
        counts(|r| u64::from(r.rounds)),
        counts(|r| r.flips),
        median.flips as f64 / ms(median.gpu),
        counts(|r| u64::from(r.out_of_room)),
        out.resident as f64 / faces as f64,
        out.scratch as f64 / faces as f64,
    );
}

/// Run: `MOPMESH_BENCH=1 cargo test --release --lib spike_workgroup_mesh_benchmark -- --ignored --nocapture`.
/// Without `MOPMESH_BENCH` it returns at once. Settings, all optional:
/// - `MOPMESH_BENCH_FACES`: target faces per mesh, default `8192`.
/// - `SPIKE_BATCHES`: comma-separated meshes per batch, default `1,8,64,256`.
/// - `SPIKE_LANES`: comma-separated workgroup sizes, default `128,256`.
/// - `SPIKE_KERNELS`: any of
///   `baseline,lib,pending,double,one-word,wg,split`, default all. `baseline`
///   is the legacy patch path. `lib`
///   is the library's flip kernel (`flat_flip`); the last five are its
///   benchmark-only variants in `flat::variants`, which
///   run only where `lib` runs too, since their output is checked against it.
/// - `MOPMESH_BENCH_RUNS`: timed runs per row, default 5, after 1 warm-up.
#[test]
#[ignore = "benchmark; run in release with --ignored --nocapture"]
fn spike_workgroup_mesh_benchmark() {
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        println!("set MOPMESH_BENCH=1 to run the workgroup-mesh spike benchmark");
        return;
    }
    let setting =
        |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
    let numbers = |name: &str, default: &str| -> Vec<u32> {
        setting(name, default)
            .split(',')
            .map(|s| {
                s.trim()
                    .parse()
                    .expect("a comma-separated list of integers")
            })
            .collect()
    };
    let faces = numbers("MOPMESH_BENCH_FACES", "8192")[0];
    let batch_sizes = numbers("SPIKE_BATCHES", "1,8,64,256");
    let lane_counts = numbers("SPIKE_LANES", "128,256");
    let kernels = setting(
        "SPIKE_KERNELS",
        "baseline,lib,pending,double,one-word,wg,split",
    );
    let wants = |kernel: &str| kernels.split(',').any(|k| k.trim() == kernel);

    // Open the default adapter with its own limits and timestamps.
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("GPU adapter required");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    assert!(device.features().contains(wgpu::Features::TIMESTAMP_QUERY));
    let bench = Bench {
        timer: PassTimer::new(&device, &queue),
        device: &device,
        queue: &queue,
        warmup: 1,
        runs: numbers("MOPMESH_BENCH_RUNS", "5")[0] as usize,
    };
    let info = adapter.get_info();
    println!("# Workgroup-mesh spike benchmark");
    if cfg!(debug_assertions) {
        println!("WARNING: debug build; timings are not representative");
    }
    println!(
        "adapter: {} ({:?}); {} timed runs after {} warm-up",
        info.name, info.backend, bench.runs, bench.warmup
    );
    let baseline = wants("baseline").then(|| Baseline::new(&device));
    let library: Vec<(u32, FlipKernel)> = lane_counts
        .iter()
        .filter(|_| wants("lib"))
        .map(|&l| (l, Variant::Library.kernel(&device, l, false, 0)))
        .collect();
    // Each variant, and whether its pipeline zero-fills workgroup memory.
    let variants: Vec<(Variant, bool)> = [
        ("pending", Variant::PendingClear, false),
        ("double", Variant::DoubleClear, false),
        ("one-word", Variant::OneWord, false),
        ("split", Variant::Split, false),
        ("wg", Variant::WorkgroupClaims, false),
        ("wg", Variant::WorkgroupClaims, true),
    ]
    .into_iter()
    .filter(|&(name, _, _)| wants(name))
    .map(|(_, variant, zero_fill)| (variant, zero_fill))
    .collect();
    println!(
        "the library kernel and its variants skip workgroup zero-fill unless a row says otherwise; workgroup memory limit {} bytes",
        device.limits().max_compute_workgroup_storage_size
    );

    for settle in [false, true] {
        println!(
            "\n## {}\n",
            if settle {
                "Delaunay settle: batches until one flips nothing"
            } else {
                "One batch requesting every edge"
            }
        );
        println!(
            "| input | meshes | kernel | GPU ms: min–max (median) | GPU ms per batch | wall ms | batches | dispatches | rounds | flips | flips per GPU ms | out of room | violations left (blocked) | resident B/face | scratch B/face | notes |"
        );
        println!("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");
        for input in spike_mesh::inputs(faces) {
            for &meshes in &batch_sizes {
                let meshes = meshes as usize;
                let copies: Vec<BenchMesh> = (0..meshes as u32)
                    .map(|i| spike_mesh::varied(&input, i))
                    .collect();
                let total_faces = meshes * input.triangles.len();
                if let Some(kernel) = &baseline {
                    let joined = BaselineInput::new(&copies);
                    let out = bench.baseline(kernel, &copies, &joined, settle);
                    let owned = joined.mesh.patches().iter().map(|p| p.owned_face_count());
                    let note = format!(
                        "{} patches owning {}–{} faces",
                        joined.mesh.patches().len(),
                        owned.clone().min().unwrap_or(0),
                        owned.max().unwrap_or(0)
                    );
                    print_row(&input.name, meshes, total_faces, "baseline", &out, &note);
                }
                if !library.is_empty() {
                    let batch = packed(&copies);
                    for (lanes, kernel) in &library {
                        // The library kernel: one pass per dispatch, and for
                        // a settle also with every pass in one dispatch.
                        let schedules = if settle {
                            vec![Schedule::PerDispatch, Schedule::InKernel]
                        } else {
                            vec![Schedule::AllEdges]
                        };
                        let mut reference = Vec::new();
                        for schedule in schedules {
                            let (out, words) =
                                bench.flat(kernel, Variant::Library, &copies, &batch, schedule);
                            let (name, note) = if schedule == Schedule::InKernel {
                                reference = words;
                                (format!("L {lanes}, in-kernel"), IN_KERNEL_NOTE)
                            } else {
                                if schedule == Schedule::AllEdges {
                                    reference = words;
                                }
                                (format!("L {lanes}"), "")
                            };
                            print_row(&input.name, meshes, total_faces, &name, &out, note);
                        }

                        // Its variants, each checked against its output.
                        let schedule = if settle {
                            Schedule::InKernel
                        } else {
                            Schedule::AllEdges
                        };
                        let claim_words = Variant::claim_words(&batch);
                        for &(variant, zero_fill) in &variants {
                            let kernel = variant.kernel(&device, *lanes, zero_fill, claim_words);
                            let (out, words) =
                                bench.flat(&kernel, variant, &copies, &batch, schedule);
                            assert!(
                                words == reference,
                                "{} differs from the library kernel",
                                variant.name()
                            );
                            let mut name = format!("L {lanes} {}", variant.name());
                            if zero_fill {
                                name += ", zero-fill";
                            }
                            let mut notes = Vec::new();
                            if variant == Variant::WorkgroupClaims {
                                notes.push(format!("{} B of workgroup claims", 4 * claim_words));
                            }
                            if settle {
                                name += ", in-kernel";
                                notes.push(IN_KERNEL_NOTE.to_string());
                            }
                            let note = notes.join("; ");
                            print_row(&input.name, meshes, total_faces, &name, &out, &note);
                        }
                    }
                }
            }
        }
    }
}
