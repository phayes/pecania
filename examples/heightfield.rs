//! Adaptive refinement of a sampled heightfield. One encoder, one
//! submission and one readback for a batch of independent tiles.
//! Run with `cargo run --release --no-default-features --features flat-gpu --example heightfield`.
#[cfg(test)]
#[path = "support/heightfield_bench.rs"]
mod benchmark;
#[path = "support/workgroup.rs"]
mod support;
#[cfg(test)]
#[path = "support/heightfield_tests.rs"]
mod tests;

use bytemuck::{Pod, Zeroable};
use mopmesh::{
    ElementKind,
    flat::{
        Batch, Counts, INVALID, MeshInput, ValidationReport,
        gpu::{AttributeCopy, GpuBatch, Validator},
    },
    wgpu::{self, Buffer, BufferUsages as Usage},
};
use std::{collections::BTreeMap, num::NonZeroU32};
use support::{Kernel, storage};
use workgroup::config::WorkgroupConfig;

const RUN: u32 = 0;
const MEASURE: u32 = 1;
const DONE: u32 = 2;
const BREAKLINE: u32 = 42;

#[derive(Clone)]
struct Tile {
    side: i32,
    samples: Vec<[i32; 3]>,
    tolerance: u32,
}

fn terrain(side: i32, tolerance: u32) -> Tile {
    let mut samples = Vec::new();
    for y in 0..=side {
        for x in 0..=side {
            // Two ridges. The taller one crosses the protected diagonal.
            let height = (30 - 6 * (x - 2).abs() - 5 * (y - 2).abs()).max(0)
                + (21 - 5 * (x - 4).abs() - 6 * (y - 1).abs()).max(0);
            samples.push([x, y, height]);
        }
    }
    Tile {
        side,
        samples,
        tolerance,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
struct Sample {
    point: [i32; 3],
    id: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
struct Vertex {
    value: Sample,
    parents: [u32; 3],
    level: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
struct Error {
    numerator: [u32; 4],
    denominator: [u32; 2],
    site: u32,
    slot: u32,
}
impl Error {
    fn parts(&self) -> (u128, u128) {
        let wide = |words: &[u32]| {
            words
                .iter()
                .rev()
                .fold(0u128, |n, &x| n << 32 | u128::from(x))
        };
        (wide(&self.numerator), wide(&self.denominator).max(1))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
struct State {
    status: u32,
    first: u32,
    samples: u32,
    tolerance: u32,
    base: u32,
    capacity: u32,
    passes: u32,
    flips: u32,
    evaluated: u32,
    full_work: u32,
    splits: u32,
    inserted: u32,
    peak: Error,
    winner: u32,
    pauses: u32,
    measurements: u32,
    full_mode: u32,
}

struct Scene {
    batch: Batch,
    vertices: Vec<Vertex>,
    labels: Vec<u32>,
    samples: Vec<Sample>,
    states: Vec<State>,
    capacities: Vec<Counts>,
    dirty_words: usize,
}

impl Scene {
    // Small example limits bound storage and diagnostic counters. Every
    // extra sample costs at most one vertex, three edges and two faces.
    fn new(tiles: &[Tile], first_room: u32, last_room: u32, full: bool) -> Self {
        const FACES: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
        assert!(!tiles.is_empty() && tiles.len() <= 256 && first_room <= last_room);
        let mut samples = Vec::new();
        let mut states = Vec::new();
        let mut capacities = Vec::new();
        let mut inputs = Vec::new();
        let mut corners = Vec::new();
        let mut dirty_words = 0u32;
        for tile in tiles {
            let n = tile.side;
            assert!(n > 0 && (4..=4096).contains(&tile.samples.len()));
            let mut map = BTreeMap::new();
            for &[x, y, h] in &tile.samples {
                assert!((0..=n).contains(&x) && (0..=n).contains(&y));
                assert!(
                    map.insert([x, y], (h, 0)).is_none(),
                    "one elevation per position"
                );
            }
            // Identify samples by coordinates, independently of upload order.
            for (id, entry) in map.values_mut().enumerate() {
                entry.1 = id as u32;
            }
            let value = |[x, y]: [i32; 2]| {
                let (z, id) = map[&[x, y]];
                Sample {
                    point: [x, y, z],
                    id,
                }
            };
            corners.push([[0, 0], [n, 0], [n, n], [0, n]].map(value));
            let count = tile.samples.len() as u32;
            let extra = first_room.min(count - 4);
            inputs.push(MeshInput::new(4, &FACES).with_spare(Counts {
                vertices: extra,
                edges: 3 * extra,
                faces: 2 * extra,
            }));
            let extra = last_room.min(count - 4);
            let cap = Counts {
                vertices: 4 + extra,
                edges: 5 + 3 * extra,
                faces: 2 + 2 * extra,
            };
            capacities.push(cap);
            states.push(State {
                first: samples.len() as u32,
                samples: count,
                tolerance: tile.tolerance,
                base: dirty_words,
                capacity: cap.faces,
                full_mode: u32::from(full),
                winner: INVALID,
                ..State::zeroed()
            });
            dirty_words += 1 + cap.faces.div_ceil(32) + cap.faces;
            samples.extend(tile.samples.iter().map(|&[x, y, _]| value([x, y])));
        }
        let batch = Batch::build(&inputs).unwrap();
        let rows = batch.layout().sizes().rows;
        let mut vertices = vec![Vertex::zeroed(); rows.vertices as usize];
        let mut labels = vec![0; rows.edges as usize];
        for (&d, quad) in batch.layout().meshes().iter().zip(corners) {
            for (i, value) in quad.into_iter().enumerate() {
                vertices[d.vertex_base as usize + i] = Vertex {
                    value,
                    parents: [INVALID; 3],
                    level: 0,
                };
            }
            // First appearance order leaves the diagonal at local edge 2.
            labels[d.edge_base as usize..][..5].copy_from_slice(&[1, 1, 0, 1, 1]);
        }
        Self {
            batch,
            vertices,
            labels,
            samples,
            states,
            capacities,
            dirty_words: dirty_words as usize,
        }
    }
}

struct App {
    device: wgpu::Device,
    queue: wgpu::Queue,
    refine: wgpu::ShaderModule,
    recover: wgpu::ShaderModule,
    validator: Validator,
    #[cfg(test)]
    timer: Option<benchmark::Timer>,
}

struct Buffers {
    gpu: GpuBatch,
    vertices: Buffer,
    labels: Buffer,
    cache: Buffer,
}

fn reserve(device: &wgpu::Device, name: &str, size: u64) -> Buffer {
    assert!(size <= device.limits().max_storage_buffer_binding_size);
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(name),
        size,
        usage: Usage::COPY_SRC | Usage::COPY_DST | Usage::STORAGE,
        mapped_at_creation: false,
    })
}

impl Buffers {
    fn grow(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        capacities: &[Counts],
    ) -> Self {
        let larger = self.gpu.layout().grow_to(capacities).unwrap().sizes().rows;
        let vertices = reserve(
            device,
            "larger vertex array",
            u64::from(larger.vertices) * 32,
        );
        let labels = reserve(device, "larger edge labels", u64::from(larger.edges) * 4);
        let cache = reserve(device, "larger face errors", u64::from(larger.faces) * 48);
        let attributes = [
            AttributeCopy {
                kind: ElementKind::Vertex,
                row_bytes: 32,
                source: &self.vertices,
                destination: &vertices,
            },
            AttributeCopy {
                kind: ElementKind::Edge,
                row_bytes: 4,
                source: &self.labels,
                destination: &labels,
            },
            AttributeCopy {
                kind: ElementKind::Face,
                row_bytes: 48,
                source: &self.cache,
                destination: &cache,
            },
        ];
        let growth = self
            .gpu
            .prepare_growth(device, capacities, &attributes)
            .unwrap();
        let gpu = growth.encode(encoder);
        Self {
            gpu,
            vertices,
            labels,
            cache,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
#[repr(C)]
struct Cached {
    error: Error,
    sample_index: u32,
    parent: u32,
    material: u32,
    padding: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct ChildRequest {
    tolerance: u32,
    cutoff: i32,
}

struct Child<'a> {
    requests: &'a [ChildRequest],
    passes: u32,
}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
struct Output {
    cache: Vec<Cached>,
    batch: Batch,
    vertices: Vec<Vertex>,
    labels: Vec<u32>,
    states: Vec<State>,
    pending: u32,
}

// The coarse allocation remains immutable after the child starts.
// Both levels are validated and collected in the same final readback.
struct Level {
    data: Buffers,
    states: Buffer,
    jobs: Buffer,
    reports: Buffer,
}
impl Level {
    fn outputs(&self) -> [&Buffer; 7] {
        [
            self.data.gpu.mesh(),
            &self.data.vertices,
            &self.data.labels,
            &self.data.cache,
            &self.states,
            &self.jobs,
            &self.reports,
        ]
    }

    fn read(&self, tail: &mut &[u32]) -> Output {
        let layout = self.data.gpu.layout();
        let sizes = layout.sizes();
        let n = layout.meshes().len();
        let batch = Batch::from_words(support::take(tail, sizes.mesh_words as usize)).unwrap();
        let vertices = support::take(tail, sizes.rows.vertices as usize);
        let labels = support::take(tail, sizes.rows.edges as usize);
        let cache = support::take(tail, sizes.rows.faces as usize);
        let states: Vec<State> = support::take(tail, n);
        let jobs: Vec<u32> = support::take(tail, n + 3);
        // A final compaction is mandatory even after a partial group of
        // rounds. Its prefix must contain each unfinished tile once.
        let pending = jobs[0] as usize;
        assert!(pending <= n);
        assert_eq!(jobs[1..3], [1, 1]);
        let mut listed = vec![false; n];
        for &m in &jobs[3..3 + pending] {
            let slot = &mut listed[m as usize];
            assert!(!*slot, "duplicate active tile {m}");
            *slot = true;
        }
        for (state, active) in states.iter().zip(listed) {
            assert_ne!(state.status, MEASURE, "incomplete edit round");
            assert_eq!(state.status == RUN, active);
        }
        let reports: Vec<[u32; ValidationReport::WORDS]> = support::take(tail, n);
        for r in reports {
            let report = ValidationReport::from_words(&r).unwrap();
            assert!(report.valid(), "{report:?}");
        }
        Output {
            batch,
            vertices,
            labels,
            cache,
            states,
            pending: jobs[0],
        }
    }
}

impl App {
    fn new() -> Self {
        let (device, queue) = support::device();
        Self::with_device(device, queue)
    }

    fn with_device(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let shader = |name| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(support::shader(name).into()),
            })
        };
        let refine = shader("heightfield");
        let recover = shader("recover");
        let validator = Validator::new(&device, 64).unwrap();
        Self {
            device,
            queue,
            refine,
            recover,
            validator,
            #[cfg(test)]
            timer: None,
        }
    }

    fn prepare(&self, lanes: u32) -> Refinement<'_> {
        assert!((1..=256).contains(&lanes));
        let d = &self.device;
        let config = Some(WorkgroupConfig::linear(lanes));
        let kernel = |name| Kernel::new(d, &self.refine, name, config);
        Refinement {
            app: self,
            rounds_per_list: NonZeroU32::new(16).unwrap(),
            schedule: Kernel::new(d, &self.refine, "schedule", None),
            resume: Kernel::new(d, &self.refine, "resume", None),
            recover: Kernel::new(d, &self.recover, "recover", config),
            begin: kernel("begin"),
            promote: kernel("begin_child"),
            legalize: kernel("legalize"),
            refine: kernel("refine"),
        }
    }
}

// One lane configuration. No scene buffers or bind groups survive a run.
struct Refinement<'a> {
    app: &'a App,
    rounds_per_list: NonZeroU32,
    schedule: Kernel,
    resume: Kernel,
    recover: Kernel,
    begin: Kernel,
    promote: Kernel,
    legalize: Kernel,
    refine: Kernel,
}

impl Refinement<'_> {
    #[cfg(test)]
    fn run(&self, scene: &Scene, before: u32, after: u32) -> Output {
        self.run_levels(scene, before, after, None).0
    }

    // Each phase is a bounded number of indirect batches. The CPU knows
    // the backing allocations and upper bounds only. All decisions about
    // active mesh IDs, interpolation errors and edits stay on the device.
    fn run_levels(
        &self,
        scene: &Scene,
        before: u32,
        after: u32,
        child: Option<Child<'_>>,
    ) -> (Output, Option<Output>) {
        let d = &self.app.device;
        #[cfg(test)]
        let timing = self.app.timer.as_ref().map(|t| &t.queries);
        #[cfg(not(test))]
        let timing: Option<&wgpu::QuerySet> = None;
        let n = scene.states.len();
        let count = n as u32;
        let mut buffers = Buffers {
            gpu: GpuBatch::upload(d, &scene.batch).unwrap(),
            vertices: storage(d, "vertex stencils", &scene.vertices),
            labels: storage(d, "protected edges", &scene.labels),
            cache: reserve(
                d,
                "face errors",
                u64::from(scene.batch.layout().sizes().rows.faces) * 48,
            ),
        };
        let dirty = reserve(d, "dirty faces", scene.dirty_words as u64 * 4);
        let states = storage(d, "per-mesh state", &scene.states);
        let samples = storage(d, "samples", &scene.samples);
        let mut empty = vec![0u32; 3 + n];
        empty[1..3].fill(1);
        let jobs = storage(d, "active mesh IDs", &empty);
        let args = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("indirect workgroup counts"),
            size: 12,
            usage: Usage::COPY_DST | Usage::INDIRECT,
            mapped_at_creation: false,
        });
        let schedule = self.schedule.bind(&[(4, &states), (5, &jobs)]);
        let resume = self.resume.bind(&[(4, &states)]);
        let update_jobs = |encoder: &mut wgpu::CommandEncoder, last: bool| {
            encoder.clear_buffer(&jobs, 0, Some(4));
            let end = timing
                .filter(|_| last)
                .map(|query_set| wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(1),
                });
            schedule.encode_timed(encoder, count, end);
        };

        let mut encoder = d.create_command_encoder(&Default::default());
        // Force a breakline opposite to the free tie choice of the square.
        let check = self.app.validator.for_batch(&buffers.gpu).unwrap();
        let points: Vec<_> = scene
            .vertices
            .iter()
            .map(|v| [v.value.point[0], v.value.point[1]])
            .collect();
        let points = storage(d, "initial grid positions", &points);
        let requests = storage(d, "breaklines", &vec![[1u32, 3, BREAKLINE, 1]; n]);
        let segments = storage(d, "recovery reports", &vec![[INVALID; 3]; n]);
        let recover = self.recover.bind(&[
            (0, buffers.gpu.mesh()),
            (1, check.reports()),
            (2, &points),
            (3, &buffers.labels),
            (4, &requests),
            (5, &segments),
        ]);
        let begin = self.begin.bind(&[
            (0, buffers.gpu.mesh()),
            (3, &dirty),
            (4, &states),
            (8, &buffers.cache),
            (10, &segments),
            (11, check.reports()),
        ]);
        check.encode(&mut encoder);
        let start = timing.map(|query_set| wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: None,
        });
        recover.encode_timed(&mut encoder, count, start);
        check.encode(&mut encoder);
        begin.encode(&mut encoder, count);

        let mut parent = None;
        let mut budgets = vec![before, after];
        if let Some(child) = &child {
            assert_eq!(child.requests.len(), n);
            budgets.push(child.passes);
        }
        for (phase, budget) in budgets.into_iter().enumerate() {
            if phase == 1
                && scene
                    .capacities
                    .iter()
                    .zip(buffers.gpu.layout().meshes())
                    .any(|(cap, base)| cap.vertices > base.vertex_capacity)
            {
                buffers = buffers.grow(d, &mut encoder, &scene.capacities);
                resume.encode(&mut encoder, count);
            }
            if phase == 2 {
                update_jobs(&mut encoder, false);
                let check = self.app.validator.for_batch(&buffers.gpu).unwrap();
                check.encode(&mut encoder);
                // Reuse relocation with equal capacities to copy every live
                // GPU field without bringing any counts back to the CPU.
                let child_data = buffers.grow(d, &mut encoder, &scene.capacities);
                let mut snapshot = |source: &Buffer| {
                    let dest = reserve(d, "parent snapshot", source.size());
                    encoder.copy_buffer_to_buffer(source, 0, &dest, 0, source.size());
                    dest
                };
                parent = Some(Level {
                    data: std::mem::replace(&mut buffers, child_data),
                    states: snapshot(&states),
                    jobs: snapshot(&jobs),
                    reports: check.reports().clone(),
                });
                let requests = storage(d, "child levels", child.as_ref().unwrap().requests);
                let promote = self.promote.bind(&[
                    (0, buffers.gpu.mesh()),
                    (1, &buffers.vertices),
                    (2, &buffers.labels),
                    (4, &states),
                    (8, &buffers.cache),
                    (11, check.reports()),
                    (12, &requests),
                ]);
                promote.encode(&mut encoder, count);
            }
            if budget == 0 {
                continue;
            }
            let common = [
                (0, buffers.gpu.mesh()),
                (1, &buffers.vertices),
                (2, &buffers.labels),
                (3, &dirty),
                (4, &states),
                (5, &jobs),
            ];
            let mut a = common.to_vec();
            a.extend([(6, buffers.gpu.claims()), (7, buffers.gpu.edits())]);
            let legalize = self.legalize.bind(&a);
            let mut b = common.to_vec();
            b.extend([(8, &buffers.cache), (9, &samples)]);
            let refine = self.refine.bind(&b);
            // Within a phase the active set can only shrink. A stale
            // entry exits both kernels before touching the mesh. Growth
            // and child promotion start new phases with new lists.
            let mut remaining = budget;
            while remaining != 0 {
                let rounds = remaining.min(self.rounds_per_list.get());
                remaining -= rounds;
                update_jobs(&mut encoder, false);
                encoder.copy_buffer_to_buffer(&jobs, 0, &args, 0, 12);
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for _ in 0..rounds {
                    legalize.dispatch(&mut pass, &args);
                    refine.dispatch(&mut pass, &args);
                }
            }
        }
        update_jobs(&mut encoder, true);
        let check = self.app.validator.for_batch(&buffers.gpu).unwrap();
        check.encode(&mut encoder);
        let last = Level {
            data: buffers,
            states,
            jobs,
            reports: check.reports().clone(),
        };
        let mut reads = Vec::new();
        if let Some(coarse) = &parent {
            reads.extend(coarse.outputs());
        }
        reads.extend(last.outputs());
        #[cfg(test)]
        if let Some(timer) = &self.app.timer {
            encoder.resolve_query_set(&timer.queries, 0..2, &timer.resolved, 0);
            reads.push(&timer.resolved);
            timer.recorded();
        }
        let words = support::finish(d, &self.app.queue, encoder, &reads);
        let mut tail = words.as_slice();
        let levels = if let Some(coarse) = parent {
            (coarse.read(&mut tail), Some(last.read(&mut tail)))
        } else {
            (last.read(&mut tail), None)
        };
        #[cfg(test)]
        if let Some(timer) = &self.app.timer {
            timer.read(&mut tail, self.app.queue.get_timestamp_period());
        }
        assert!(tail.is_empty());
        levels
    }
}

fn main() {
    let scene = Scene::new(
        &[terrain(5, 2), terrain(4, 4), terrain(3, 32)],
        1,
        64,
        false,
    );
    let requests = [1, 1, 2].map(|tolerance| ChildRequest {
        tolerance,
        cutoff: 18,
    });
    let (out, fine) = App::new().prepare(64).run_levels(
        &scene,
        8,
        128,
        Some(Child {
            requests: &requests,
            passes: 128,
        }),
    );
    for (m, (s, d)) in out
        .states
        .iter()
        .zip(out.batch.layout().meshes())
        .enumerate()
    {
        let (num, den) = s.peak.parts();
        let depth = out.vertices[d.vertex_base as usize..][..d.vertex_count as usize]
            .iter()
            .map(|v| v.level)
            .max()
            .unwrap();
        let segments = out.labels[d.edge_base as usize..][..d.edge_count as usize]
            .iter()
            .filter(|&&label| label == BREAKLINE)
            .count();
        println!(
            "tile {m}   vertices {}   depth {depth}   breakline edges {segments}   peak {num}/{den}   tolerance {}   evaluated {}/{} faces   growth pauses {}",
            d.vertex_count, s.tolerance, s.evaluated, s.full_work, s.pauses
        );
        assert_eq!(s.status, DONE, "{s:?}");
        assert!(num <= den * u128::from(s.tolerance));
    }
    assert_eq!(out.pending, 0);
    let fine = fine.unwrap();
    assert_eq!(fine.pending, 0);
    for (m, (d, s)) in fine
        .batch
        .layout()
        .meshes()
        .iter()
        .zip(&fine.states)
        .enumerate()
    {
        let parent = out.batch.layout().meshes()[m];
        assert_eq!(s.status, DONE, "child {m}   {s:?}");
        let (num, den) = s.peak.parts();
        assert!(num <= den * u128::from(s.tolerance));
        let cache = &fine.cache[d.face_base as usize..][..d.face_count as usize];
        assert!(cache.iter().all(|row| row.parent < parent.face_count));
        println!(
            "child {m}   parent faces {}   child faces {}   peak {num}/{den}   tolerance {}",
            parent.face_count, d.face_count, s.tolerance
        );
    }
}
