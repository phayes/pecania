//! Spike: correctness tests and the benchmark comparing three ways to flip
//! edges of many small meshes, reported in `docs/spike_workgroup_mesh.md`.
//!
//! Correctness: `cargo test --lib spike_ -- --ignored --nocapture`.
use super::bench::wait;
use super::bench_meshes::BenchMesh;
use super::flat::kernel::{FlipKernel, Params as FlatParams, Rule as FlatRule};
use super::flat::layout::{FlatBatch as PackedBatch, MeshInput};
use super::flat::validate::check_relations;
use super::flat::variants::{Variant, VariantBatch};
use super::spike_a::{Rule, ScratchA, SpikeA, StatsA};
use super::spike_b::{BatchB, ScratchB2, SpikeB, SpikeB2, StatsB, StatsB2};
use super::spike_baseline::{Baseline, BaselineBatch, BaselineInput, BaselineStats};
use super::spike_mesh::{self, FlatBatch, FlatMesh, Violations};
use super::spike_support::{PassTimer, read_words};
use super::test_support;
use std::time::Duration;

/// Selection rounds allowed per variant A batch.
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

fn flatten(meshes: &[BenchMesh]) -> Vec<FlatMesh> {
    meshes
        .iter()
        .map(|m| FlatMesh::build(&m.positions, &m.triangles))
        .collect()
}

/// Panics unless every mesh of `results` has consistent relations and is
/// still a valid surface over the vertices, faces and edge counts of its
/// original. Returns each mesh's remaining Delaunay violations.
fn check_flat(kernel: &str, inputs: &[BenchMesh], results: &[FlatMesh]) -> Vec<Violations> {
    assert_eq!(inputs.len(), results.len());
    inputs
        .iter()
        .zip(results)
        .enumerate()
        .map(|(m, (input, result))| {
            let fail = |e: String| panic!("{kernel}, mesh {m} ({}): {e}", input.name);
            result.check_relations().unwrap_or_else(fail);
            let triangles = result.triangles();
            spike_mesh::check_edited(&input.triangles, input.positions.len(), &triangles)
                .unwrap_or_else(fail);
            spike_mesh::violations(&result.positions, &triangles)
        })
        .collect()
}

/// Runs variant A batches with `rule` until one flips nothing, or for one
/// batch if `single`. Returns every batch's per-mesh results.
fn run_a(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &SpikeA,
    batch: &FlatBatch,
    rule: Rule,
    single: bool,
) -> Vec<Vec<StatsA>> {
    let scratch = ScratchA::new(device, batch);
    let mut batches = Vec::new();
    loop {
        let mut encoder = device.create_command_encoder(&Default::default());
        let seed = batches.len() as u32;
        kernel.encode(
            device,
            &mut encoder,
            batch,
            &scratch,
            rule,
            seed,
            MAX_ROUNDS,
        );
        queue.submit([encoder.finish()]);
        wait(device);
        let stats = ScratchA::decode(&read_words(device, queue, &scratch.stats));
        let flipped: u32 = stats.iter().map(|s| s.flipped).sum();
        batches.push(stats);
        if single || flipped == 0 {
            return batches;
        }
        assert!(
            batches.len() < MAX_BATCHES as usize,
            "variant A did not settle"
        );
    }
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
            spike_mesh::check_edited(&input.triangles, input.positions.len(), triangles)
                .unwrap_or_else(|e| panic!("{kernel}, mesh {m} ({}): {e}", input.name));
            let positions: Vec<[f32; 4]> = input
                .positions
                .iter()
                .map(|&[x, y, z]| [x, y, z, 1.])
                .collect();
            spike_mesh::violations(&positions, triangles)
        })
        .collect()
}

/// How a library-kernel row runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    /// One dispatch of one pass requesting every edge.
    AllEdges,
    /// Delaunay batches as variant A runs them: one pass per dispatch, the
    /// seed set to the batch's index, a readback between dispatches, until
    /// a batch flips nothing.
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
    PackedBatch::build(&inputs).expect("the spike's inputs lay out")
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
            spike_mesh::check_edited(&input.triangles, input.positions.len(), &triangles)
                .unwrap_or_else(fail);
            let positions = &batch.positions[d.vertex_base as usize..][..d.vertex_count as usize];
            spike_mesh::violations(positions, &triangles)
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

/// Splits each mesh's vertices into at most `lanes` groups and renumbers it
/// so each group is contiguous. Returns the renumbered meshes and their
/// vertices' groups.
fn group(meshes: &[BenchMesh], lanes: u32) -> (Vec<BenchMesh>, Vec<Vec<u32>>) {
    meshes
        .iter()
        .map(|mesh| {
            let labels =
                spike_mesh::partition(mesh.positions.len(), &mesh.triangles, lanes as usize);
            spike_mesh::grouped(mesh, &labels)
        })
        .unzip()
}

/// Runs variant B batches with `rule` until one flips nothing, or for one
/// batch if `single`. Returns every batch's per-mesh results.
fn run_b(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &SpikeB,
    batch: &BatchB,
    rule: Rule,
    sweeps: u32,
    single: bool,
) -> Vec<Vec<StatsB>> {
    let mut batches = Vec::new();
    loop {
        let mut encoder = device.create_command_encoder(&Default::default());
        kernel.encode(device, &mut encoder, batch, rule, sweeps);
        queue.submit([encoder.finish()]);
        wait(device);
        let stats = BatchB::decode(&read_words(device, queue, &batch.stats));
        let flipped: u32 = stats.iter().map(|s| s.flipped).sum();
        batches.push(stats);
        if single || flipped == 0 {
            return batches;
        }
        assert!(
            batches.len() < MAX_BATCHES as usize,
            "variant B did not settle"
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn spike_b_keeps_meshes_valid_and_settles_its_groups() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    for lanes in [128, 256] {
        // Meshes large enough that every one has edges inside a group.
        let kernel = SpikeB::new(&device, lanes);
        for faces in [4096, 8192] {
            let (inputs, labels) = group(&mixed(faces), lanes);
            let flats = flatten(&inputs);

            // One batch requesting every edge.
            let batch = BatchB::upload(&device, &flats, &labels, lanes);
            let stats = &run_b(&device, &queue, &kernel, &batch, Rule::All, 1, true)[0];
            check_flat(
                "B, all edges",
                &inputs,
                &batch.flat.read(&device, &queue, &flats),
            );
            for (m, s) in stats.iter().enumerate() {
                let can = spike_mesh::eligible(&flats[m], &labels[m]);
                println!(
                    "B {lanes} lanes, {}: all edges {s:?}, {can:?}, {:?}",
                    inputs[m].name, batch.work[m]
                );
                assert!(s.flipped > 0 && (s.flipped + s.joined) as usize <= can.same_group);
            }

            // Delaunay batches until one flips nothing, with one sweep per
            // batch and with lanes sweeping until they flip nothing.
            for sweeps in [1, 64] {
                let batch = BatchB::upload(&device, &flats, &labels, lanes);
                let batches = run_b(
                    &device,
                    &queue,
                    &kernel,
                    &batch,
                    Rule::Delaunay,
                    sweeps,
                    false,
                );
                let results = batch.flat.read(&device, &queue, &flats);
                check_flat("B, settle", &inputs, &results);
                for (m, result) in results.iter().enumerate() {
                    let flipped: u32 = batches.iter().map(|b| b[m].flipped).sum();
                    let left = spike_mesh::violations_in(
                        &result.positions,
                        &result.triangles(),
                        Some(&labels[m]),
                    );
                    println!(
                        "B {lanes} lanes, {}: {sweeps} sweeps, {} batches, {flipped} flips, left {left:?}",
                        inputs[m].name,
                        batches.len()
                    );
                    assert_eq!(left.in_group, 0, "{}", inputs[m].name);
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn spike_b2_keeps_meshes_valid_and_settles() {
    let (device, queue) = test_support::device(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 10,
        ..Default::default()
    });
    for lanes in [128, 256] {
        let kernel = SpikeB2::new(&device, lanes);
        for faces in [512, 8192] {
            let (inputs, labels) = group(&mixed(faces), lanes);
            let flats = flatten(&inputs);
            let run = |rule, sweeps, single: bool| {
                let batch = BatchB::upload(&device, &flats, &labels, lanes);
                let scratch = ScratchB2::new(&device, &batch);
                let mut batches: Vec<Vec<StatsB2>> = Vec::new();
                loop {
                    let mut encoder = device.create_command_encoder(&Default::default());
                    let seed = batches.len() as u32;
                    kernel.encode(
                        &device,
                        &mut encoder,
                        &batch,
                        &scratch,
                        rule,
                        sweeps,
                        seed,
                        MAX_ROUNDS,
                    );
                    queue.submit([encoder.finish()]);
                    wait(&device);
                    let stats = ScratchB2::decode(&read_words(&device, &queue, &scratch.stats));
                    let flipped: u32 = stats.iter().map(|s| s.lane_flips + s.flipped).sum();
                    batches.push(stats);
                    if single || flipped == 0 {
                        break;
                    }
                    assert!(
                        batches.len() < MAX_BATCHES as usize,
                        "variant B2 did not settle"
                    );
                }
                (batches, batch.flat.read(&device, &queue, &flats))
            };

            // One batch requesting every edge, each at most once.
            let (batches, results) = run(Rule::All, 1, true);
            check_flat("B2, all edges", &inputs, &results);
            for (m, s) in batches[0].iter().enumerate() {
                println!("B2 {lanes} lanes, {}: all edges {s:?}", inputs[m].name);
                assert!(s.flipped > 0 && s.undecided == 0);
                assert_eq!(s.flipped + s.joined + s.lost, s.candidates);
            }

            // Delaunay batches until one flips nothing.
            let (batches, results) = run(Rule::Delaunay, 64, false);
            let left = check_flat("B2, settle", &inputs, &results);
            for (m, left) in left.iter().enumerate() {
                let flipped: u32 = batches.iter().map(|b| b[m].lane_flips + b[m].flipped).sum();
                println!(
                    "B2 {lanes} lanes, {}: settled in {} batches, {flipped} flips, left {left:?}",
                    inputs[m].name,
                    batches.len()
                );
                assert_eq!(left.total, left.blocked, "{}", inputs[m].name);
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn spike_checks_catch_a_flip_that_misses_one_relation() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    let kernel = SpikeA::with_fault(&device, 128, true);
    let inputs = mixed(512);
    let flats = flatten(&inputs);
    let batch = FlatBatch::upload(&device, &flats);
    let stats = &run_a(&device, &queue, &kernel, &batch, Rule::All, true)[0];
    assert!(stats.iter().all(|s| s.flipped > 0));
    for result in batch.read(&device, &queue, &flats) {
        let fault = result.check_relations().unwrap_err();
        assert!(fault.contains("EF slot"), "{fault}");
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn spike_a_keeps_meshes_valid_and_settles() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    for lanes in [128, 256] {
        let kernel = SpikeA::new(&device, lanes);
        for faces in [512, 8192] {
            let inputs = mixed(faces);
            let flats = flatten(&inputs);

            // One batch requesting every edge.
            let batch = FlatBatch::upload(&device, &flats);
            let stats = &run_a(&device, &queue, &kernel, &batch, Rule::All, true)[0];
            check_flat(
                "A, all edges",
                &inputs,
                &batch.read(&device, &queue, &flats),
            );
            for (m, s) in stats.iter().enumerate() {
                println!("A {lanes} lanes, {}: all edges {s:?}", inputs[m].name);
                assert!(s.flipped > 0 && s.undecided == 0);
                assert_eq!(s.flipped + s.joined + s.lost, s.candidates);
            }

            // Delaunay batches until one flips nothing.
            let batch = FlatBatch::upload(&device, &flats);
            let batches = run_a(&device, &queue, &kernel, &batch, Rule::Delaunay, false);
            let left = check_flat("A, settle", &inputs, &batch.read(&device, &queue, &flats));
            for (m, left) in left.iter().enumerate() {
                let flipped: u32 = batches.iter().map(|b| b[m].flipped).sum();
                println!(
                    "A {lanes} lanes, {}: settled in {} batches, {flipped} flips, left {left:?}",
                    inputs[m].name,
                    batches.len()
                );
                assert_eq!(left.total, left.blocked, "{}", inputs[m].name);
                if std::env::var_os("SPIKE_TRACE").is_some() {
                    for b in &batches {
                        println!("  {:?}", b[m]);
                    }
                }
            }
        }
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
    /// Variant A: selection rounds, summed over batches, of the mesh that
    /// ran the most.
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
    /// Times variant A on fresh uploads of `flats`: one batch requesting
    /// every edge, or Delaunay batches until one flips nothing.
    fn variant_a(
        &self,
        kernel: &SpikeA,
        inputs: &[BenchMesh],
        flats: &[FlatMesh],
        settle: bool,
    ) -> Outcome {
        let (device, queue) = (self.device, self.queue);
        let rule = if settle { Rule::Delaunay } else { Rule::All };
        let mut out = Outcome {
            runs: Vec::new(),
            left: Vec::new(),
            resident: 0,
            scratch: 0,
        };
        for run in 0..self.warmup + self.runs {
            let batch = FlatBatch::upload(device, flats);
            let scratch = ScratchA::new(device, &batch);
            wait(device);
            let mut total = Run::default();
            let mut rounds = vec![0; flats.len()];
            loop {
                let sample = self.timer.sample(device, queue, |encoder| {
                    kernel.encode(
                        device,
                        encoder,
                        &batch,
                        &scratch,
                        rule,
                        total.batches,
                        MAX_ROUNDS,
                    );
                });
                let stats = ScratchA::decode(&read_words(device, queue, &scratch.stats));
                let flipped: u64 = stats.iter().map(|s| u64::from(s.flipped)).sum();
                for (sum, s) in rounds.iter_mut().zip(&stats) {
                    *sum += s.rounds;
                    assert_eq!(s.undecided, 0, "variant A ran out of rounds");
                }
                total.gpu += sample.gpu;
                total.wall += sample.wall;
                total.passes += sample.passes;
                total.batches += 1;
                total.flips += flipped;
                if !settle || flipped == 0 {
                    break;
                }
                assert!(total.batches < MAX_BATCHES, "variant A did not settle");
            }
            total.rounds = rounds.into_iter().max().unwrap_or(0);
            if run >= self.warmup {
                out.runs.push(total);
            }
            if run + 1 == self.warmup + self.runs {
                out.left = check_flat("A", inputs, &batch.read(device, queue, flats));
                out.resident = batch.topology_bytes();
                out.scratch = scratch.bytes();
            }
        }
        out
    }

    /// Times variant B on fresh uploads of `flats`, like
    /// [`variant_a`](Self::variant_a). Each lane walks its edges up to
    /// `sweeps` times per batch.
    fn variant_b(
        &self,
        kernel: &SpikeB,
        inputs: &[BenchMesh],
        flats: &[FlatMesh],
        labels: &[Vec<u32>],
        settle: bool,
        sweeps: u32,
    ) -> (Outcome, Vec<Violations>) {
        let (device, queue) = (self.device, self.queue);
        let rule = if settle { Rule::Delaunay } else { Rule::All };
        let mut out = Outcome {
            runs: Vec::new(),
            left: Vec::new(),
            resident: 0,
            scratch: 0,
        };
        let mut left_in_groups = Vec::new();
        for run in 0..self.warmup + self.runs {
            let batch = BatchB::upload(device, flats, labels, kernel.lanes);
            wait(device);
            let mut total = Run::default();
            loop {
                let sample = self.timer.sample(device, queue, |encoder| {
                    kernel.encode(device, encoder, &batch, rule, sweeps);
                });
                let stats = BatchB::decode(&read_words(device, queue, &batch.stats));
                let flipped: u64 = stats.iter().map(|s| u64::from(s.flipped)).sum();
                total.gpu += sample.gpu;
                total.wall += sample.wall;
                total.passes += sample.passes;
                total.batches += 1;
                total.flips += flipped;
                if !settle || flipped == 0 {
                    break;
                }
                assert!(total.batches < MAX_BATCHES, "variant B did not settle");
            }
            if run >= self.warmup {
                out.runs.push(total);
            }
            if run + 1 == self.warmup + self.runs {
                let results = batch.flat.read(device, queue, flats);
                out.left = check_flat("B", inputs, &results);
                left_in_groups = results
                    .iter()
                    .zip(labels)
                    .map(|(r, l)| spike_mesh::violations_in(&r.positions, &r.triangles(), Some(l)))
                    .collect();
                out.resident = batch.flat.topology_bytes() + batch.extra_bytes();
                out.scratch = batch.stats.size();
            }
        }
        (out, left_in_groups)
    }

    /// Times variant B with stage 2 on fresh uploads of `flats`, like
    /// [`variant_b`](Self::variant_b).
    fn variant_b2(
        &self,
        kernel: &SpikeB2,
        inputs: &[BenchMesh],
        flats: &[FlatMesh],
        labels: &[Vec<u32>],
        settle: bool,
        sweeps: u32,
    ) -> Outcome {
        let (device, queue) = (self.device, self.queue);
        let rule = if settle { Rule::Delaunay } else { Rule::All };
        let mut out = Outcome {
            runs: Vec::new(),
            left: Vec::new(),
            resident: 0,
            scratch: 0,
        };
        for run in 0..self.warmup + self.runs {
            let batch = BatchB::upload(device, flats, labels, kernel.lanes);
            let scratch = ScratchB2::new(device, &batch);
            wait(device);
            let mut total = Run::default();
            let mut rounds = vec![0; flats.len()];
            loop {
                let sample = self.timer.sample(device, queue, |encoder| {
                    kernel.encode(
                        device,
                        encoder,
                        &batch,
                        &scratch,
                        rule,
                        sweeps,
                        total.batches,
                        MAX_ROUNDS,
                    );
                });
                let stats = ScratchB2::decode(&read_words(device, queue, &scratch.stats));
                let flipped: u64 = stats
                    .iter()
                    .map(|s| u64::from(s.lane_flips + s.flipped))
                    .sum();
                for (sum, s) in rounds.iter_mut().zip(&stats) {
                    *sum += s.rounds;
                    assert_eq!(s.undecided, 0, "variant B stage 2 ran out of rounds");
                }
                total.gpu += sample.gpu;
                total.wall += sample.wall;
                total.passes += sample.passes;
                total.batches += 1;
                total.flips += flipped;
                if !settle || flipped == 0 {
                    break;
                }
                assert!(
                    total.batches < MAX_BATCHES,
                    "variant B stage 2 did not settle"
                );
            }
            total.rounds = rounds.into_iter().max().unwrap_or(0);
            if run >= self.warmup {
                out.runs.push(total);
            }
            if run + 1 == self.warmup + self.runs {
                out.left = check_flat("B2", inputs, &batch.flat.read(device, queue, flats));
                out.resident = batch.flat.topology_bytes() + batch.extra_bytes();
                out.scratch = scratch.bytes();
            }
        }
        out
    }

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

                // Count what it did, the way variant A is counted.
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

    /// Times today's flip query on fresh uploads of `input`, like
    /// [`variant_a`](Self::variant_a).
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
///   `baseline,a,b,lib,pending,double,one-word,wg,split`, default all. `lib`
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
        "baseline,a,b,lib,pending,double,one-word,wg,split",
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
    let a: Vec<SpikeA> = lane_counts
        .iter()
        .filter(|_| wants("a"))
        .map(|&l| SpikeA::new(&device, l))
        .collect();
    let b: Vec<SpikeB> = lane_counts
        .iter()
        .filter(|_| wants("b"))
        .map(|&l| SpikeB::new(&device, l))
        .collect();
    let b2: Vec<SpikeB2> = b.iter().map(|k| SpikeB2::new(&device, k.lanes)).collect();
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
        "A and the library kernel and its variants skip workgroup zero-fill unless a row says otherwise; workgroup memory limit {} bytes",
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
            "| input | meshes | kernel | GPU ms: min–max (median) | GPU ms per batch | wall ms | batches | dispatches | A rounds | flips | flips per GPU ms | out of room | violations left (blocked) | resident B/face | scratch B/face | notes |"
        );
        println!("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");
        for input in spike_mesh::inputs(faces) {
            // Variant B's groups depend only on connectivity, which the
            // copies in a batch share.
            let grouped: Vec<_> = b
                .iter()
                .map(|kernel| {
                    let labels = spike_mesh::partition(
                        input.positions.len(),
                        &input.triangles,
                        kernel.lanes as usize,
                    );
                    spike_mesh::grouped(&input, &labels)
                })
                .collect();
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
                if !a.is_empty() {
                    let flats = flatten(&copies);
                    for kernel in &a {
                        let out = bench.variant_a(kernel, &copies, &flats, settle);
                        print_row(
                            &input.name,
                            meshes,
                            total_faces,
                            &format!("A {}", kernel.lanes),
                            &out,
                            "",
                        );
                    }
                }
                if !library.is_empty() {
                    let batch = packed(&copies);
                    for (lanes, kernel) in &library {
                        // The library kernel: as variant A runs, and for a
                        // settle also with every pass in one dispatch.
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
                for (kernel, (grouped, labels)) in b.iter().zip(&grouped) {
                    let copies: Vec<BenchMesh> = (0..meshes as u32)
                        .map(|i| spike_mesh::varied(grouped, i))
                        .collect();
                    let flats = flatten(&copies);
                    let all_labels = vec![labels.clone(); meshes];
                    let can = spike_mesh::eligible(&flats[0], labels);
                    for sweeps in if settle { vec![1, 64] } else { vec![1] } {
                        let (out, in_groups) =
                            bench.variant_b(kernel, &copies, &flats, &all_labels, settle, sweeps);
                        assert!(in_groups.iter().all(|v| !settle || v.in_group == 0));
                        let work =
                            BatchB::upload(&device, &flats[..1], &all_labels[..1], kernel.lanes)
                                .work[0];
                        let note = format!(
                            "{} of {} interior edges in one group ({} under ribbon rules); lanes walk {}–{} edges, {} idle",
                            can.same_group,
                            can.interior_edges,
                            can.patch_interior,
                            work.smallest,
                            work.largest,
                            work.idle
                        );
                        let name = format!(
                            "B {}, {sweeps} sweep{}",
                            kernel.lanes,
                            if sweeps == 1 { "" } else { "s" }
                        );
                        print_row(&input.name, meshes, total_faces, &name, &out, &note);
                    }

                    // The same groups, with stage 2 for edges spanning them.
                    let kernel = &b2[b.iter().position(|k| k.lanes == kernel.lanes).unwrap()];
                    for sweeps in if settle { vec![1, 64] } else { vec![1] } {
                        let out =
                            bench.variant_b2(kernel, &copies, &flats, &all_labels, settle, sweeps);
                        let name = format!(
                            "B2 {}, {sweeps} sweep{}",
                            kernel.lanes,
                            if sweeps == 1 { "" } else { "s" }
                        );
                        print_row(&input.name, meshes, total_faces, &name, &out, "");
                    }
                }
            }
        }
    }
}
