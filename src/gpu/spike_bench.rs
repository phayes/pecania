//! Cross-tier comparisons on the same input geometry. The historical
//! spike is recorded in docs/spike_workgroup_mesh.md. Use both runtimes.
mod faces;

use super::bench_meshes::BenchMesh;
use super::spike_baseline::{Baseline, BaselineInput, BaselineStats};
use super::{GpuError, pipeline};
use crate::test_support::{read_buffer as read_words, wait};
use crate::workgroup::harness::kernel::{
    FlipKernel, GpuBatch, Params as FlatParams, Rule as FlatRule,
};
use crate::workgroup::harness::layout::{
    DESC_WORDS, FlatBatch as PackedBatch, HEADER_WORDS, MeshInput,
};
use crate::workgroup::harness::spike_mesh;
use crate::workgroup::harness::timing::PassTimer;
use crate::workgroup::harness::validate::{Violations, check_edited, violations};
use std::collections::HashSet;
use std::time::{Duration, Instant};

const MAX_ROUNDS: u32 = 48;
const MAX_BATCHES: u32 = 400;

fn mixed(faces: u32) -> Vec<BenchMesh> {
    spike_mesh::inputs(faces)
        .iter()
        .enumerate()
        .map(|(i, mesh)| spike_mesh::varied(mesh, i as u32))
        .collect()
}

fn packed(meshes: &[BenchMesh]) -> PackedBatch {
    let inputs: Vec<_> = meshes
        .iter()
        .map(|m| MeshInput::new(&m.positions, &m.triangles))
        .collect();
    PackedBatch::build(&inputs).expect("the benchmark's inputs lay out")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Schedule {
    AllEdges,
    PerDispatch,
    InKernel,
}

/// One fresh upload, including all submissions needed for a settle.
/// Outstanding requests are counted on the last pass of each mesh.
/// The in-kernel path returns cumulative flips but only final statuses.
#[derive(Default, Debug)]
struct Run {
    span: Duration,
    gpu: Duration,
    wall: Duration,
    through_readback: Duration,
    passes: u32,
    batches: u32,
    flips: u64,
    last: BaselineStats,
    fan_limit: u32,
    refused: u64,
    limited: bool,
    left: Violations,
    resident: u64,
    scratch: u64,
}

impl Run {
    fn outstanding(&self) -> u32 {
        self.last.lost + self.last.retry + self.last.joined + self.last.out_of_room + self.fan_limit
    }

    fn stop(&self, schedule: Schedule) -> &'static str {
        if schedule == Schedule::AllEdges {
            "once"
        } else if self.limited {
            "budget"
        } else if self.last.joined != 0 && self.outstanding() == self.last.joined {
            "blocked"
        } else if self.outstanding() != 0 {
            "stalled"
        } else if self.left.total != 0 {
            "residual"
        } else {
            "clean"
        }
    }

    /// An all-edges batch selects disjoint quads. Each flip removes
    /// exactly one original diagonal, and no other flip can recreate it.
    fn check(&mut self, inputs: &[BenchMesh], triangles: &[Vec<[u32; 3]>], schedule: Schedule) {
        let edges = |tris: &[[u32; 3]]| {
            tris.iter()
                .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
                .map(|[a, b]| [a.min(b), a.max(b)])
                .collect::<HashSet<_>>()
        };
        assert_eq!(inputs.len(), triangles.len());
        let mut removed = 0;
        for (m, (input, faces)) in inputs.iter().zip(triangles).enumerate() {
            check_edited(&input.triangles, input.positions.len(), faces)
                .unwrap_or_else(|e| panic!("mesh {m} ({}): {e}", input.name));
            removed += edges(&input.triangles).difference(&edges(faces)).count() as u64;
            let positions: Vec<_> = input
                .positions
                .iter()
                .map(|&[x, y, z]| [x, y, z, 1.])
                .collect();
            let v = violations(&positions, faces);
            self.left.total += v.total;
            self.left.blocked += v.blocked;
            self.left.worst_excess = self.left.worst_excess.max(v.worst_excess);
        }
        if schedule == Schedule::AllEdges {
            assert_eq!(removed, self.flips, "reported flips vs removed diagonals");
        } else {
            // Later flips can undo earlier ones.
            assert!(
                removed <= self.flips,
                "more missing diagonals than reported flips"
            );
        }
    }
}

#[test]
fn no_flips_alone_does_not_prove_convergence() {
    let mut run = Run::default();
    let schedule = Schedule::PerDispatch;
    run.left.total = 1;
    assert_eq!(run.stop(schedule), "residual");
    run.last.joined = 1;
    assert_eq!(run.stop(schedule), "blocked");
    run.last.out_of_room = 2;
    assert_eq!(run.stop(schedule), "stalled");
    assert_eq!(run.outstanding(), 3);
    run.limited = true;
    assert_eq!(run.stop(schedule), "budget");
    assert_eq!(run.stop(Schedule::AllEdges), "once");
}

fn check_flat(limits: &wgpu::Limits, batch: &PackedBatch) -> Result<(), GpuError> {
    if batch.descs.len() > limits.max_compute_workgroups_per_dimension as usize {
        return Err(GpuError::LimitsExceeded {
            resource: "mesh groups",
        });
    }
    // Match harness::kernel::GpuBatch::upload, including its padding row.
    for (name, bytes) in [
        ("mesh", 4 * batch.words.len() as u64),
        ("claims", 4 * u64::from(batch.claim_words.max(1))),
        ("edits", 4 * u64::from(batch.edit_words.max(1))),
        ("positions", 16 * (batch.positions.len() as u64 + 1)),
        ("valence", 4 * batch.positions.len().max(1) as u64),
    ] {
        pipeline::check_binding(limits, bytes, name)?;
    }
    Ok(())
}

#[test]
fn flip_limits_cover_scratch_and_mesh_count() {
    let mut batch = packed(&mixed(512));
    let mut limits = wgpu::Limits::default();
    check_flat(&limits, &batch).unwrap();
    // Isolate the edit binding even when the topology is larger.
    batch.edit_words = batch.words.len() as u32 + 1;
    limits.max_buffer_size = 4 * u64::from(batch.edit_words) - 1;
    assert_eq!(
        check_flat(&limits, &batch),
        Err(GpuError::LimitsExceeded { resource: "edits" })
    );
    limits.max_compute_workgroups_per_dimension = 3;
    assert_eq!(
        check_flat(&limits, &batch),
        Err(GpuError::LimitsExceeded {
            resource: "mesh groups"
        })
    );
}

struct Bench<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    timer: Option<PassTimer>,
    limit: u32,
}

impl Bench<'_> {
    fn after_upload(&self) -> Instant {
        // Flush mapped-at-creation staging copies before timing the first edit.
        self.queue.submit([]).expect("initial upload failed");
        wait(self.device);
        Instant::now()
    }

    fn submit<T>(
        &self,
        run: &mut Run,
        record: impl FnOnce(&mut wgpu::CommandEncoder) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        if let Some(timer) = &self.timer {
            let mut result = None;
            let sample = timer.sample(self.device, self.queue, |enc| result = Some(record(enc)));
            // Setup can legitimately hit a limit before recording any passes.
            let output = result.unwrap()?;
            assert!(sample.passes != 0);
            run.passes += sample.passes;
            run.span += sample.span;
            run.gpu += sample.gpu;
            run.wall += sample.wall;
            Ok(output)
        } else {
            // The correctness suite also runs on adapters without timestamps.
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let output = record(&mut encoder)?;
            self.queue
                .submit([encoder.finish()])
                .expect("flip submission failed");
            Ok(output)
        }
    }

    fn flat(
        &self,
        kernel: &FlipKernel,
        inputs: &[BenchMesh],
        batch: &PackedBatch,
        schedule: Schedule,
    ) -> Result<Run, GpuError> {
        let (device, queue) = (self.device, self.queue);
        check_flat(&device.limits(), batch)?;
        let gpu = GpuBatch::upload(device, batch, 0);
        let mut run = Run {
            resident: gpu.resident_bytes(),
            scratch: gpu.scratch_bytes() + gpu.valence.size(),
            ..Default::default()
        };
        let fused = schedule == Schedule::InKernel;
        let start = self.after_upload();
        loop {
            let rule = if schedule == Schedule::AllEdges {
                FlatRule::All
            } else {
                FlatRule::Delaunay
            };
            let params = FlatParams {
                passes: if fused { self.limit } else { 1 },
                rounds: MAX_ROUNDS,
                // Keep the same ranking in both workgroup schedules.
                ..FlatParams::once(rule, 0)
            };
            self.submit(&mut run, |enc| {
                gpu.encode(device, enc, kernel, params);
                Ok(())
            })?;
            let results = gpu.result_blocks(device, queue);
            assert_eq!(results.len(), batch.descs.len());
            run.last = BaselineStats::default();
            run.fan_limit = 0;
            for (r, d) in results.iter().zip(&batch.descs) {
                let p = r.last;
                assert!((1..=params.passes).contains(&r.passes));
                assert_eq!(p.invalid, 0);
                assert_eq!(r.settled, p.settled());
                assert_eq!(r.converged, p.requested == 0);
                assert_eq!(
                    p.requested,
                    p.flipped + p.lost + p.retry + p.joined + p.fan_limit
                );
                let offered = p.requested + p.boundary + p.degenerate;
                assert!(offered <= d.edge_count);
                if schedule == Schedule::AllEdges {
                    assert_eq!(offered, d.edge_count);
                }
                if !fused {
                    assert_eq!(p.flipped, r.flips_total);
                }
                run.flips += u64::from(r.flips_total);
                run.last.flipped += p.flipped;
                run.last.lost += p.lost;
                run.last.retry += p.retry;
                run.last.joined += p.joined;
                run.last.ineligible += p.boundary + p.degenerate;
                run.fan_limit += p.fan_limit;
            }
            if fused {
                run.batches = results.iter().map(|r| r.passes).max().unwrap();
                run.limited = results.iter().any(|r| !r.settled);
                break;
            }
            run.batches += 1;
            if schedule == Schedule::AllEdges || results.iter().all(|r| r.settled) {
                break;
            }
            if run.batches == self.limit {
                run.limited = true;
                break;
            }
        }
        run.through_readback = start.elapsed();
        let words = read_words(device, queue, &gpu.mesh);
        let prefix = HEADER_WORDS + DESC_WORDS * inputs.len();
        assert_eq!(&words[..prefix], &batch.words[..prefix], "layout changed");
        let triangles: Vec<_> = (0..inputs.len())
            .map(|m| {
                let relations = batch.relations(&words, m);
                relations.check().unwrap();
                relations.triangles()
            })
            .collect();
        run.check(inputs, &triangles, schedule);
        Ok(run)
    }

    fn baseline(
        &self,
        kernel: &Baseline,
        inputs: &[BenchMesh],
        input: &BaselineInput,
        schedule: Schedule,
    ) -> Result<Run, GpuError> {
        assert_ne!(schedule, Schedule::InKernel);
        let (device, queue) = (self.device, self.queue);
        let edges = input.mesh.edge_count() as u32;
        let all = schedule == Schedule::AllEdges;
        let mut batch = input.upload(device)?;
        let mut run = Run {
            resident: batch.topology_bytes(),
            scratch: batch.scratch_bytes(all),
            ..Default::default()
        };
        let start = self.after_upload();
        loop {
            let statuses = self.submit(&mut run, |encoder| {
                if all {
                    kernel.encode_all(device, encoder, &mut batch, edges)
                } else {
                    kernel.encode_delaunay(device, encoder, &mut batch)
                }
            })?;
            let words = read_words(device, queue, &statuses);
            assert_eq!(words.len(), batch.gpu.edge_capacity() as usize);
            run.last = Baseline::stats(&words, edges, all);
            run.batches += 1;
            run.flips += u64::from(run.last.flipped);
            run.refused += u64::from(run.last.out_of_room);
            if all || (run.last.flipped == 0 && run.last.retry == 0 && run.last.lost == 0) {
                break;
            }
            if run.batches == self.limit {
                run.limited = true;
                break;
            }
        }
        run.through_readback = start.elapsed();
        run.check(inputs, &input.read(device, queue, &batch), schedule);
        Ok(run)
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn shared_flip_inputs_count_progress_and_distinguish_budget_from_convergence() {
    let (device, queue) = crate::test_support::device(wgpu::Limits::default());
    let mut bench = Bench {
        device: &device,
        queue: &queue,
        timer: None,
        limit: MAX_BATCHES,
    };
    let patch = Baseline::new(&device);
    let flat = FlipKernel::without_zero_fill(&device, 128);
    for inputs in [mixed(8192), vec![spike_mesh::inputs(32768).swap_remove(0)]] {
        let batch = packed(&inputs);
        let joined = BaselineInput::new(&inputs);
        let edges = joined.mesh.edge_count() as u32;
        assert_eq!(edges, batch.descs.iter().map(|d| d.edge_count).sum::<u32>());
        let mut counts = None;
        for schedule in [
            Schedule::AllEdges,
            Schedule::PerDispatch,
            Schedule::InKernel,
        ] {
            let mut runs = vec![bench.flat(&flat, &inputs, &batch, schedule).unwrap()];
            let work = (runs[0].flips, runs[0].batches, runs[0].left);
            if schedule == Schedule::PerDispatch {
                counts = Some(work);
            }
            if schedule == Schedule::InKernel {
                assert_eq!(Some(work), counts);
            }
            if schedule != Schedule::InKernel {
                runs.push(bench.baseline(&patch, &inputs, &joined, schedule).unwrap());
            }
            for run in runs {
                assert!(run.flips > 0 && !run.limited, "{run:?}");
                if schedule == Schedule::AllEdges {
                    assert_eq!(
                        run.last.flipped + run.outstanding() + run.last.ineligible,
                        edges
                    );
                } else {
                    assert_eq!(run.last.flipped + run.last.retry, 0);
                    if inputs.len() == 1 {
                        assert_eq!(run.stop(schedule), "clean", "{run:?}");
                    }
                }
            }
        }
    }
    let inputs = mixed(512);
    let batch = packed(&inputs);
    bench.limit = 1;
    for run in [
        bench.flat(&flat, &inputs, &batch, Schedule::InKernel),
        bench.flat(&flat, &inputs, &batch, Schedule::PerDispatch),
        bench.baseline(
            &patch,
            &inputs,
            &BaselineInput::new(&inputs),
            Schedule::PerDispatch,
        ),
    ] {
        let run = run.unwrap();
        assert_eq!(run.stop(Schedule::PerDispatch), "budget");
        assert!(run.flips > 0 && run.left.total > 0);
    }
}

/// Each pair runs in opposite order. Rotate the starting point between
/// pairs. Over 2*n repetitions each path occupies each position twice.
fn order(n: usize, run: usize) -> Vec<usize> {
    let mut paths = (0..n).collect::<Vec<_>>();
    paths.rotate_left((run / 2) % n);
    if run % 2 == 1 {
        paths.reverse();
    }
    paths
}

#[test]
fn comparisons_balance_run_positions() {
    for n in 1..=5 {
        let mut counts = vec![vec![0; n]; n];
        for run in 0..2 * n {
            for (i, p) in order(n, run).into_iter().enumerate() {
                counts[i][p] += 1;
            }
        }
        assert_eq!(counts, vec![vec![2; n]; n]);
    }
}

fn setting(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.into())
}

fn numbers(name: &str, default: &str) -> Vec<u32> {
    setting(name, default)
        .split(',')
        .map(|s| {
            s.trim()
                .parse()
                .expect("a comma-separated list of integers")
        })
        .collect()
}

/// See docs/flip_comparison.md for the input filters and CSV columns.
#[test]
#[ignore = "benchmark, requires timestamps and MOPMESH_BENCH=1"]
fn spike_workgroup_mesh_benchmark() {
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let adapter =
        pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    let bench = Bench {
        timer: Some(PassTimer::new(&device, &queue)),
        device: &device,
        queue: &queue,
        limit: MAX_BATCHES,
    };
    let info = adapter.get_info();
    let limits = device.limits();
    println!(
        "# {} {:?}, binding={} buffer={} lanes={} groups={}",
        info.name,
        info.backend,
        limits.max_storage_buffer_binding_size,
        limits.max_buffer_size,
        limits.max_compute_invocations_per_workgroup,
        limits.max_compute_workgroups_per_dimension
    );
    if cfg!(debug_assertions) {
        println!("# WARNING: debug timings");
    }
    let kernels = setting("SPIKE_KERNELS", "baseline,lib");
    let wants = |kernel: &str| kernels.split(',').any(|k| k.trim() == kernel);
    let baseline = wants("baseline").then(|| Baseline::new(&device));
    let lane_limit = limits
        .max_compute_invocations_per_workgroup
        .min(limits.max_compute_workgroup_size_x);
    let library: Vec<_> = numbers("SPIKE_LANES", "128,256")
        .into_iter()
        .filter(|_| wants("lib"))
        .filter(|&l| {
            if (1..=lane_limit).contains(&l) {
                return true;
            }
            println!(
                "# skipped all workgroup cases at {l} lanes, supported range 1..={lane_limit}"
            );
            false
        })
        .map(|l| (l, FlipKernel::without_zero_fill(&device, l)))
        .collect();
    let runs = numbers("MOPMESH_BENCH_RUNS", "0")[0] as usize;
    assert!(wants("baseline") || wants("lib"));
    if baseline.is_none() && library.is_empty() {
        return;
    }
    let shapes = numbers("SPIKE_INPUTS", "0,1,2,3");
    assert!(shapes.iter().all(|&i| i < 4));
    let batch_sizes = numbers("SPIKE_BATCHES", "1,8,64,256");
    println!(
        "shape,meshes,faces,edges,patches,path,lanes,run,span_ms,gpu_sum_ms,wall_ms,through_readback_ms,batches,passes,flips,flips_per_ms,outstanding,lost,retry,joined,fan_limit,refused_last,refused_total,violations,blocked,worst_rad,stop,topology_bytes,scratch_bytes"
    );
    for faces in numbers("MOPMESH_BENCH_FACES", "8192") {
        let shapes_in = spike_mesh::inputs(faces);
        for &shape in &shapes {
            let input = &shapes_in[shape as usize];
            for &meshes in &batch_sizes {
                assert!(meshes > 0);
                let copies: Vec<_> = (0..meshes).map(|i| spike_mesh::varied(input, i)).collect();
                let count = copies.len() * input.triangles.len();
                let batch = packed(&copies);
                let edges = batch.descs.iter().map(|d| d.edge_count).sum::<u32>();
                let joined = baseline.as_ref().map(|_| BaselineInput::new(&copies));
                let patches = joined.as_ref().map_or(0, |j| {
                    assert_eq!(edges as usize, j.mesh.edge_count());
                    j.mesh.patches().len()
                });
                let case = Case {
                    shape,
                    inputs: &copies,
                    batch: &batch,
                    edges,
                    faces: count,
                    patches,
                };
                for settle in [false, true] {
                    let schedule = if settle {
                        Schedule::PerDispatch
                    } else {
                        Schedule::AllEdges
                    };
                    let mut paths = Vec::new();
                    if let Some((kernel, input)) = baseline.as_ref().zip(joined.as_ref()) {
                        paths.push(Method::Patch(kernel, input, schedule));
                    }
                    for (lanes, kernel) in &library {
                        paths.push(Method::Mesh(*lanes, kernel, schedule));
                        if settle {
                            paths.push(Method::Mesh(*lanes, kernel, Schedule::InKernel));
                        }
                    }
                    case.measure(&bench, paths, runs);
                }
            }
        }
    }
}

struct Case<'a> {
    shape: u32,
    inputs: &'a [BenchMesh],
    batch: &'a PackedBatch,
    edges: u32,
    faces: usize,
    patches: usize,
}

#[derive(Clone, Copy)]
enum Method<'a> {
    Patch(&'a Baseline, &'a BaselineInput, Schedule),
    Mesh(u32, &'a FlipKernel, Schedule),
}

impl Case<'_> {
    fn measure(&self, bench: &Bench<'_>, mut paths: Vec<Method<'_>>, runs: usize) {
        let key = format!(
            "{},{},{},{},{}",
            self.shape,
            self.inputs.len(),
            self.faces,
            self.edges,
            self.patches
        );
        let run = |method: Method<'_>, rep: usize| {
            let (path, lanes, schedule, result) = match method {
                Method::Patch(kernel, input, s) => (
                    if s == Schedule::AllEdges {
                        "patch-all"
                    } else {
                        "patch-settle"
                    },
                    0,
                    s,
                    bench.baseline(kernel, self.inputs, input, s),
                ),
                Method::Mesh(l, kernel, s) => (
                    match s {
                        Schedule::AllEdges => "mesh-all",
                        Schedule::PerDispatch => "mesh-settle",
                        Schedule::InKernel => "mesh-fused",
                    },
                    l,
                    s,
                    bench.flat(kernel, self.inputs, self.batch, s),
                ),
            };
            let r = match result {
                Ok(r) => r,
                Err(GpuError::LimitsExceeded { resource }) if rep == 0 => {
                    println!("# skipped {key},{path},{lanes} at device limit for {resource}");
                    return false;
                }
                Err(e) => panic!("{key},{path},{lanes}: {e:?}"),
            };
            if rep != 0 {
                let ms = |d: Duration| d.as_secs_f64() * 1e3;
                let span = ms(r.span);
                assert!(span > 0.);
                println!(
                    "{key},{path},{lanes},{rep},{span:.4},{:.4},{:.4},{:.4},{},{},{},{:.2},{},{},{},{},{},{},{},{},{},{:.8},{},{},{}",
                    ms(r.gpu),
                    ms(r.wall),
                    ms(r.through_readback),
                    r.batches,
                    r.passes,
                    r.flips,
                    r.flips as f64 / span,
                    r.outstanding(),
                    r.last.lost,
                    r.last.retry,
                    r.last.joined,
                    r.fan_limit,
                    r.last.out_of_room,
                    r.refused,
                    r.left.total,
                    r.left.blocked,
                    r.left.worst_excess,
                    r.stop(schedule),
                    r.resident,
                    r.scratch
                );
            }
            true
        };
        // A failed preflight removes only this method. Every successful
        // warmup and timing run gets a fresh upload and the same checks.
        paths.retain(|&path| run(path, 0));
        if paths.is_empty() {
            return;
        }
        let runs = if runs == 0 { 2 * paths.len() } else { runs };
        if !runs.is_multiple_of(2) || (!runs.is_multiple_of(paths.len()) && paths.len() > 2) {
            println!("# {key} uses a partial order cycle, position counts may differ");
        }
        for rep in 0..runs {
            for i in order(paths.len(), rep) {
                run(paths[i], rep + 1);
            }
        }
    }
}
