//! Spike: correctness tests and the benchmark comparing three ways to flip
//! edges of many small meshes, reported in `docs/spike_workgroup_mesh.md`.
//!
//! Correctness: `cargo test --lib spike_ -- --ignored --nocapture`.
use super::bench::wait;
use super::bench_meshes::BenchMesh;
use super::spike_a::{Rule, ScratchA, SpikeA, StatsA};
use super::spike_b::{BatchB, SpikeB, StatsB};
use super::spike_baseline::{Baseline, BaselineBatch, BaselineInput, BaselineStats};
use super::spike_mesh::{self, FlatBatch, FlatMesh, Violations};
use super::spike_support::read_words;
use super::test_support;

/// Selection rounds allowed per variant A batch.
const MAX_ROUNDS: u32 = 48;
/// Batches allowed before a settle is reported as not finished.
const MAX_BATCHES: u32 = 400;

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
