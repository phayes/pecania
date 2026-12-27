//! Build levels of detail by grouping meshlets, aiming to halve each group's triangle count and
//! splitting the simplified surfaces into new meshlets.

// Provenance: follows clodBuild in meshoptimizer's demo/clusterlod.h, MIT. See
// THIRD_PARTY_NOTICES.
use super::groups::{Level, Places};
use super::grow::{GrownVertex, Surface, grow};
use super::meshlets::{ChunkPass, chunk_words, cut_into_chunks};
use super::simplify::{job_bytes, job_workgroups};
use super::{
    DEFAULT_LANES, Input, Kernel, MeshletInput, Runtime, SetupError, SimplificationInput,
    VertexAttributes, input, storage, storage_limit, wait,
};
use crate::meshlets::build::{Draft, assemble, enclose, raise, widen};
use crate::workgroup::{
    Meshlet, MeshletBounds, MeshletGroup, MeshletGroupStatus, MeshletHierarchy, MeshletLodOptions,
    MeshletReport, MeshletStatus, SimplificationJob, SimplificationReport, SimplificationStop,
    WeldBy, WeldReport, WeldStatus,
};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::ops::Range;
use wgpu::util::DeviceExt;

// Retry or carry forward groups that keep more than this fraction of their triangles.
const MOST_KEPT: f64 = 0.85;
// Stop if accepted replacements remove less than this fraction of the level. A lower cutoff
// retries more groups. A higher one can miss progress in small regions.
const LEAST_REMOVED: f64 = 0.01;
// Allow this many rounds to halve a group's triangle count. Most groups need four to eight.
const ROUNDS: u32 = 16;
// Cycle the first window length across levels so neighboring meshlets separated by a window
// boundary can join a group later.
const LEADS: [u32; 4] = [512, 256, 384, 128];
const PIECES_PER_TILE: u32 = 64;
const NONE: u32 = u32::MAX;

/// Failure while building a hierarchy or compressing meshlet lists.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum MeshletError {
    /// Invalid options or buffers, or a workload beyond the device limits.
    Setup(SetupError),
    /// A build found an invalid index or a nonfinite position component or weighted attribute,
    /// or a magnitude above 2³⁰. For compression, a list exceeds 256 entries or extends beyond
    /// its buffer.
    BadInput,
    /// GPU submission, readback or output validation failed.
    Device(String),
}

impl fmt::Display for MeshletError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Setup(error) => error.fmt(f),
            Self::BadInput => f.write_str("an index, position, attribute or meshlet is invalid"),
            Self::Device(reason) => write!(f, "the GPU did not finish: {reason}"),
        }
    }
}

impl std::error::Error for MeshletError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Setup(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SetupError> for MeshletError {
    fn from(error: SetupError) -> Self {
        Self::Setup(error)
    }
}

/// Source mesh and optional data to preserve. Use distinct buffers with `STORAGE` usage and
/// keep them unchanged throughout the build.
#[derive(Clone, Copy, Debug)]
pub struct MeshletLodInput<'a> {
    /// The vertices and triangles.
    pub mesh: MeshletInput<'a>,
    /// Optional attributes, such as normals, to preserve shading at coarser levels. A single
    /// meshlet needs no simplification, so its attribute values go unchecked.
    pub attributes: Option<VertexAttributes<'a>>,
    /// Optional flags, one u32 per vertex. Use 0 for no restriction, 1 to fix the position, 2
    /// to preserve seams during permissive retries or 3 for both. Flags apply to all vertices
    /// at the same position across levels. A fixed vertex may disappear if all its triangles
    /// collapse.
    pub locks: Option<&'a wgpu::Buffer>,
}

impl<'a> From<MeshletInput<'a>> for MeshletLodInput<'a> {
    /// Builds from geometry alone, with no attributes or caller locks.
    fn from(mesh: MeshletInput<'a>) -> Self {
        Self {
            mesh,
            attributes: None,
            locks: None,
        }
    }
}

/// Completed hierarchy with CPU tables and GPU storage buffers that support `COPY_SRC`.
#[derive(Debug)]
pub struct MeshletLod {
    /// CPU tables and guidance for selecting meshlets to draw.
    pub hierarchy: MeshletHierarchy,
    /// Meshlet rows in the same order as `hierarchy`. Empty meshlet, bounds, group and node
    /// tables each have one unused zero row on the GPU.
    pub meshlets: wgpu::Buffer,
    /// One [`MeshletBounds`] per meshlet.
    pub bounds: wgpu::Buffer,
    /// One [`MeshletGroup`] per group.
    pub groups: wgpu::Buffer,
    /// One [`MeshletNode`](crate::workgroup::MeshletNode) per node.
    pub nodes: wgpu::Buffer,
    /// Vertex lists across all levels. Each u32 indexes the original mesh. Numbers from the
    /// original vertex count on refer to [`grown`](Self::grown) instead.
    pub vertices: wgpu::Buffer,
    /// One u32 per triangle, as [`Meshlet::first_triangle`] describes.
    pub triangles: wgpu::Buffer,
    /// Vertices added by [`MeshletLodOptions::keep_area`]. Each row has the new position as
    /// three f32 and the original vertex as a u32, whose normal, UV and other attributes still
    /// apply. Append one vertex per row to your vertex buffer before drawing. If
    /// [`grown_count`](Self::grown_count) is 0, the buffer has one unused zero row.
    pub grown: wgpu::Buffer,
    /// Number of rows in `grown`.
    pub grown_count: u32,
}

impl Runtime {
    /// Builds levels of detail from the first `triangles` triangles of the index list. Each
    /// level reuses the original vertices, except those that
    /// [`keep_area`](MeshletLodOptions::keep_area) adds. Positions shared across groups stay
    /// fixed while those groups simplify independently. Groups that cannot simplify enough may
    /// remain in the coarsest representation.
    ///
    /// Use the queue belonging to this runtime's device. The build submits work repeatedly and
    /// waits for intermediate results. Run it during asset preparation where blocking is
    /// acceptable. Browser use is unsupported.
    ///
    /// If another thread draws frames on this queue, enable
    /// [`share_queue`](MeshletLodOptions::share_queue) so the GPU can draw a frame before
    /// the whole batch of meshlets finishes.
    pub fn build_meshlet_lod(
        &self,
        queue: &wgpu::Queue,
        source: MeshletLodInput<'_>,
        triangles: u32,
        options: MeshletLodOptions,
    ) -> Result<MeshletLod, MeshletError> {
        let MeshletLodInput {
            mesh,
            attributes,
            locks,
        } = source;
        if !options.valid() {
            return Err(SetupError::InvalidMeshletOptions.into());
        }
        let device = &self.0.device;
        let limits = device.limits();
        let index_bytes = 12 * u64::from(triangles);
        super::require("indices", index_bytes, storage_limit(&limits))?;
        let positions = Input::bound("positions", mesh.positions, mesh.positions.size());
        let indices = Input::bound("indices", mesh.indices, index_bytes.max(4));

        // Check buffer sizes and weights before submitting work. The shaders check the data.
        let vertices = (mesh.positions.size() / 16) as u32;
        let attributes = attributes.filter(|attributes| !attributes.weights.is_empty());
        let mut inputs = vec![positions, indices];
        if let Some(attributes) = attributes {
            attributes.check()?;
            let words = attributes.weights.len() as u64 * u64::from(vertices);
            let values = attributes.values;
            inputs.push(Input::bound("vertex attributes", values, 4 * words));
        }
        if let Some(locks) = locks {
            let bytes = 4 * u64::from(vertices);
            inputs.push(Input::bound("vertex locks", locks, bytes));
        }
        Input::check(&inputs, None, &limits)?;
        if options.keep_area > 0. {
            // Growing reads the vertices on the CPU. It never reads the source indices.
            let vertex_data = inputs.iter().filter(|input| input.name != "indices");
            for input in vertex_data {
                let copied = |b: &wgpu::Buffer| b.usage().contains(wgpu::BufferUsages::COPY_SRC);
                if !input.buffer.is_some_and(copied) {
                    let resource = input.name;
                    return Err(SetupError::MissingCopyUsage { resource }.into());
                }
            }
        }
        let no_locks = storage(device, "vertex locks", 4);
        let mut build = Build {
            runtime: self,
            queue,
            positions: mesh.positions.clone(),
            values: attributes.map(|a| a.values.clone()),
            weights: attributes.map_or(&[], |a| a.weights),
            locks: locks.unwrap_or(&no_locks).clone(),
            // The weld replaces this before its first use.
            places: no_locks,
            place_count: 0,
            grower: None,
            vertices,
            options,
            meshlets: Vec::new(),
            bounds: Vec::new(),
            origins: Vec::new(),
            drafts: Vec::new(),
            lists: List::new(device, "meshlet vertices", 3 * u64::from(triangles)),
            packed: List::new(device, "meshlet triangles", 2 * u64::from(triangles)),
        };
        if triangles != 0 {
            build.run([positions, indices], triangles)?;
        }
        build.finish()
    }
}

// GPU list that grows as the build appends levels.
struct List {
    label: &'static str,
    buffer: wgpu::Buffer,
    used: u32,
}

impl List {
    fn new(device: &wgpu::Device, label: &'static str, words: u64) -> Self {
        // Binding a buffer larger than the limit would fail, so start within it.
        let bytes = (4 * words.max(1)).min(storage_limit(&device.limits()));
        Self {
            label,
            buffer: storage(device, label, bytes),
            used: 0,
        }
    }

    fn append(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Buffer,
        words: u32,
    ) -> Result<(), SetupError> {
        let used = 4 * u64::from(self.used);
        let needed = used + 4 * u64::from(words);
        if needed > self.buffer.size() {
            let limit = storage_limit(&device.limits());
            super::require(self.label, needed, limit)?;
            let larger = storage(device, self.label, (2 * needed).min(limit));
            encoder.copy_buffer_to_buffer(&self.buffer, 0, &larger, 0, used);
            self.buffer = larger;
        }
        encoder.copy_buffer_to_buffer(source, 0, &self.buffer, used, needed - used);
        self.used += words;
        Ok(())
    }
}

// Match the six words of `Piece` in the gather shader.
type PieceRow = [u32; 6];

// A group of one level while it is being simplified.
struct Candidate {
    members: Vec<u32>,
    // First triangle in the level's index list.
    first: u32,
    triangles: u32,
    // Sum of the lengths of the vertex lists.
    entries: u32,
}

// Triangle counts and estimated error for one simplification attempt.
struct Attempt {
    before: u32,
    left: u32,
    error: f32,
}

impl Attempt {
    // Has the group lost enough triangles to use its replacement?
    fn small(&self) -> bool {
        f64::from(self.left) <= MOST_KEPT * f64::from(self.before)
    }

    fn share(&self) -> f32 {
        self.left as f32 / self.before as f32
    }
}

// CPU copies of the vertex data, including the vertices added so far.
struct Grower {
    points: Vec<[f32; 4]>,
    values: Vec<f32>,
    places: Vec<u32>,
    lists: [List; 4],
    // One row per added vertex, in the layout of `MeshletLod::grown`.
    rows: Vec<[u32; 4]>,
    // Vertex count of the input mesh.
    originals: u32,
}

impl Grower {
    // The original vertex that `v` is or was copied from.
    fn source(&self, v: u32) -> u32 {
        match v.checked_sub(self.originals) {
            Some(row) => self.rows[row as usize][3],
            None => v,
        }
    }
}

// Farthest distances that growing moved a vertex of one group.
#[derive(Clone, Copy, Default)]
struct Movement {
    // In this step.
    step: f32,
    // In all steps so far, measured from the original vertex.
    total: f32,
}

struct Build<'a> {
    runtime: &'a Runtime,
    queue: &'a wgpu::Queue,
    // Vertex data. Growing replaces each buffer with a longer copy.
    positions: wgpu::Buffer,
    values: Option<wgpu::Buffer>,
    weights: &'a [f32],
    locks: wgpu::Buffer,
    // Position IDs, one per vertex.
    places: wgpu::Buffer,
    vertices: u32,
    place_count: u32,
    grower: Option<Grower>,
    options: MeshletLodOptions,
    // All meshlets so far. Their lists are in `lists` and `packed`.
    meshlets: Vec<Meshlet>,
    bounds: Vec<MeshletBounds>,
    // Each meshlet's share of the input mesh's area, in square mesh units.
    // This stays tied to the original surface even as simplification removes area.
    origins: Vec<f64>,
    // Completed groups in build order, ending with the groups that have no replacement.
    drafts: Vec<Draft>,
    lists: List,
    packed: List,
}

impl Build<'_> {
    fn device(&self) -> &wgpu::Device {
        &self.runtime.0.device
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device().create_command_encoder(&Default::default())
    }

    fn run(&mut self, source: [Input<'_>; 2], triangles: u32) -> Result<(), MeshletError> {
        // Assign shared position IDs and sort nearby triangles together.
        let weld = self
            .runtime
            .weld(&self.positions, self.vertices, WeldBy::Position)?;
        let arranged = storage(
            self.device(),
            "arranged triangles",
            12 * u64::from(triangles),
        );
        let arrange =
            self.runtime
                .arrange_triangles(source, &arranged, triangles, DEFAULT_LANES)?;
        let mut encoder = self.encoder();
        weld.encode(&mut encoder);
        for pass in &arrange {
            pass.encode(&mut encoder);
        }
        let [report] = self.read(encoder, [(weld.reports(), WeldReport::BYTES as u64)])?;
        let report = WeldReport::from_bytes(&report).ok_or_else(unfinished)?;
        match report.status {
            WeldStatus::Welded => {}
            WeldStatus::NonFinite => return Err(MeshletError::BadInput),
            status => return Err(MeshletError::Device(format!("{status:?}"))),
        }
        self.places = weld.remap().clone();
        self.place_count = report.vertices;
        if self.options.keep_area > 0. {
            self.grower = Some(self.start_growing()?);
        }

        let mut chunks = Vec::new();
        cut_into_chunks(0, triangles, &mut chunks);
        let sources = vec![NONE; chunks.len()];
        let mut pending: Vec<u32> = self
            .add_meshlets(&arranged, &chunks, &sources)?
            .into_iter()
            .flatten()
            .collect();
        self.origins = self.bounds.iter().map(|b| b.area.into()).collect();
        for level in 0.. {
            if pending.len() == 1 {
                self.end(vec![(pending, 1.)], level, MeshletGroupStatus::Root);
                break;
            }
            match self.add_level(&pending, level)? {
                Some(next) => pending = next,
                None => break,
            }
        }
        Ok(())
    }

    // Record terminal groups with the no-replacement error.
    fn end(&mut self, groups: Vec<(Vec<u32>, f32)>, level: u32, status: MeshletGroupStatus) {
        for (members, kept) in groups {
            self.drafts.push(Draft {
                sphere: self.sphere_around(&members),
                error: f32::MAX,
                level,
                kept,
                area_left: share_of(self.area_of(&members), self.origin_of(&members)),
                status,
                members,
            });
        }
    }

    fn area_of(&self, members: &[u32]) -> f64 {
        let areas = members.iter().map(|&m| self.bounds[m as usize].area);
        areas.map(f64::from).sum()
    }

    fn origin_of(&self, members: &[u32]) -> f64 {
        members.iter().map(|&m| self.origins[m as usize]).sum()
    }

    // Record the fraction of the original area retained by the replacement. Divide
    // the original area among the new meshlets in proportion to their areas, or
    // equally if their total area is zero. `made` must start at `origins.len()`.
    fn pass_on_area(&mut self, source: u32, made: Range<u32>) {
        debug_assert_eq!(self.origins.len(), made.start as usize);
        let origin = self.origin_of(&self.drafts[source as usize].members);
        let made: Vec<u32> = made.collect();
        let area = self.area_of(&made);
        self.drafts[source as usize].area_left = share_of(area, origin);
        for &m in &made {
            let part = match area {
                0. => 1. / made.len() as f64,
                _ => f64::from(self.bounds[m as usize].area) / area,
            };
            self.origins.push(origin * part);
        }
    }

    // Builds meshlets and returns their index ranges in chunk order. Each entry of `sources`
    // identifies the finer group that produced the corresponding chunk.
    fn add_meshlets(
        &mut self,
        indices: &wgpu::Buffer,
        chunks: &[[u32; 2]],
        sources: &[u32],
    ) -> Result<Vec<Range<u32>>, MeshletError> {
        let options = self.options.meshlets;
        // Budget for one workgroup per chunk and one per 64 meshlets in the finish pass.
        let weights = chunks.iter().map(|&[_, triangles]| {
            let bounds = size_of::<MeshletBounds>() as u64;
            let rows = u64::from(options.most_meshlets(triangles));
            Weight {
                bytes: (4 * chunk_words(triangles, &options)).max(bounds * rows),
                workgroups: rows.div_ceil(DEFAULT_LANES.into()).max(1),
            }
        });
        let positions = self.positions.clone();
        let positions = input("positions", &positions);
        let mut added = Vec::with_capacity(chunks.len());
        for batch in batches(weights, &self.device().limits()) {
            let pass = self.runtime.build_chunks(
                positions,
                indices,
                &chunks[batch.clone()],
                options,
                None,
            )?;
            self.add_batch(&pass, &sources[batch], &mut added)?;
        }
        Ok(added)
    }

    fn add_batch(
        &mut self,
        pass: &ChunkPass,
        sources: &[u32],
        added: &mut Vec<Range<u32>>,
    ) -> Result<(), MeshletError> {
        const BYTES: u64 = MeshletReport::BYTES as u64;

        let mut encoder = self.encoder();
        if self.options.share_queue {
            // Wait before submitting the next part so a new frame only has to wait for
            // the current part of this batch.
            let last = pass.parts() - 1;
            for part in 0..last {
                pass.encode_part(&mut encoder, part);
                let part = std::mem::replace(&mut encoder, self.encoder());
                let [] = self.read(part, [])?;
            }
            pass.encode_part(&mut encoder, last);
        } else {
            pass.encode(&mut encoder);
        }

        // Read the results in the same submission as the last part or the whole batch.
        let outputs = [
            (pass.report(), BYTES),
            (pass.chunk_reports(), BYTES * sources.len() as u64),
            (&pass.meshlets, pass.meshlets.size()),
            (&pass.bounds, pass.bounds.size()),
        ];
        let [total, reports, rows, bounds] = self.read(encoder, outputs)?;
        let total = MeshletReport::from_bytes(&total).ok_or_else(unfinished)?;
        match total.status {
            MeshletStatus::Built => {}
            MeshletStatus::BadInput => return Err(MeshletError::BadInput),
            MeshletStatus::Resource => return Err(unfinished()),
        }

        // Append each chunk's rows immediately after the previous chunk's rows.
        let rows: Vec<Meshlet> = bytemuck::pod_collect_to_vec(&rows);
        let bounds: Vec<MeshletBounds> = bytemuck::pod_collect_to_vec(&bounds);
        let mut next = 0;
        for (report, &source) in reports.chunks(BYTES as usize).zip(sources) {
            let report = MeshletReport::from_bytes(report).ok_or_else(unfinished)?;
            let end = next + report.meshlets as usize;
            let first = self.meshlets.len() as u32;
            for row in rows.get(next..end).ok_or_else(unfinished)? {
                self.meshlets.push(Meshlet {
                    first_vertex: self.lists.used + row.first_vertex,
                    first_triangle: self.packed.used + row.first_triangle,
                    source,
                    ..*row
                });
            }
            self.bounds.extend_from_slice(&bounds[next..end]);
            added.push(first..self.meshlets.len() as u32);
            next = end;
        }

        let mut encoder = self.encoder();
        let device = &self.runtime.0.device;
        self.lists
            .append(device, &mut encoder, &pass.vertices, total.vertices)?;
        self.packed
            .append(device, &mut encoder, &pass.triangles, total.triangles)?;
        self.submit(encoder)?;
        Ok(())
    }

    // Returns the next level's meshlet indices, or `None` when too few triangles could be
    // removed.
    fn add_level(&mut self, pending: &[u32], level: u32) -> Result<Option<Vec<u32>>, MeshletError> {
        let limit = storage_limit(&self.device().limits());
        let numbers = self.places.clone();
        let places = &Places {
            numbers: &numbers,
            vertices: self.vertices,
            count: self.place_count,
        };

        // Collect the vertex lists and find groups.
        let rows: Vec<Meshlet> = pending
            .iter()
            .scan(0, |entries, &m| {
                let row = self.meshlets[m as usize];
                let first_vertex = *entries;
                *entries += row.vertex_count;
                Some(Meshlet {
                    first_vertex,
                    ..row
                })
            })
            .collect();
        let entries = rows.iter().map(|row| row.vertex_count).sum();
        let boxes: Vec<_> = pending.iter().map(|&m| self.bounds[m as usize]).collect();
        let list = storage(
            self.device(),
            "level vertices",
            4 * u64::from(entries).max(1),
        );
        let pieces: Vec<PieceRow> = pending
            .iter()
            .zip(&rows)
            .map(|(&m, row)| self.piece(m, row.first_vertex, NONE))
            .collect();
        let gather = self.gather(&pieces, &list, &self.unused())?;
        let pass = self.runtime.group_meshlets(
            Level {
                meshlets: &self.upload(&rows)?,
                bounds: &self.upload(&boxes)?,
                vertices: &list,
                meshlet_count: rows.len() as u32,
                entries,
            },
            places,
            self.options.group_size,
            LEADS[level as usize % LEADS.len()],
            DEFAULT_LANES,
        )?;
        let mut encoder = self.encoder();
        gather.encode(&mut encoder);
        pass.encode(&mut encoder);
        let [roots] = self.read(encoder, [(pass.groups(), 4 * rows.len() as u64)])?;
        let candidates = self.candidates(pending, &bytemuck::pod_collect_to_vec(&roots))?;

        // Lock shared positions and expand each group's triangles into mesh vertex indices.
        let tags = storage(self.device(), "vertex tags", 8 * u64::from(self.vertices));
        let lock =
            self.runtime
                .lock_groups(&pass, entries, places, &self.locks, &tags, DEFAULT_LANES)?;
        let triangles: u32 = candidates.iter().map(|group| group.triangles).sum();
        super::require("level indices", 12 * u64::from(triangles), limit)?;
        let indices = storage(self.device(), "level indices", 12 * u64::from(triangles));
        let everyone: Vec<_> = candidates.iter().collect();
        let gather = self.gather_triangles(&everyone, &indices)?;
        let mut encoder = self.encoder();
        lock.encode(&mut encoder);
        gather.encode(&mut encoder);
        self.submit(encoder)?;
        let mut kept = self.simplify(&everyone, &tags, &indices, false)?;

        // Restore the original indices for groups that missed the reduction target before
        // retrying with relaxed seam rules.
        let stuck: Vec<usize> = (0..kept.len()).filter(|&g| !kept[g].small()).collect();
        if self.options.permissive && !stuck.is_empty() {
            let again: Vec<_> = stuck.iter().map(|&g| &candidates[g]).collect();
            let gather = self.gather_triangles(&again, &indices)?;
            let mut encoder = self.encoder();
            gather.encode(&mut encoder);
            self.submit(encoder)?;
            for (g, second) in stuck
                .into_iter()
                .zip(self.simplify(&again, &tags, &indices, true)?)
            {
                kept[g] = second;
            }
        }
        self.replace(candidates, &kept, level, indices, &tags)
    }

    // Reads the vertex data and prepares longer lists for it.
    fn start_growing(&self) -> Result<Grower, MeshletError> {
        let count = u64::from(self.vertices);
        let words = self.weights.len() as u64 * count;
        let values = self.values.as_ref().unwrap_or(&self.places);
        let locks = self.locks.size().min(4 * count);
        let [points, values, locks, places] = self.read(
            self.encoder(),
            [
                (&self.positions, 16 * count),
                (values, 4 * words.max(1)),
                (&self.locks, locks),
                (&self.places, 4 * count),
            ],
        )?;
        // Without caller locks there is a single unused word.
        let mut locks: Vec<u32> = bytemuck::pod_collect_to_vec(&locks);
        locks.resize(count as usize, 0);
        // Without attributes the read still returned one word.
        let mut values: Vec<f32> = bytemuck::pod_collect_to_vec(&values);
        values.truncate(words as usize);

        let device = self.device();
        let list = |label, words: u64| List::new(device, label, words);
        let mut grower = Grower {
            points: Vec::new(),
            values: Vec::new(),
            places: Vec::new(),
            lists: [
                list("positions", 8 * count),
                list("vertex attributes", 2 * words),
                list("vertex locks", 2 * count),
                list("position numbers", 2 * count),
            ],
            rows: Vec::new(),
            originals: self.vertices,
        };
        let mut encoder = self.encoder();
        self.extend(
            &mut grower,
            &mut encoder,
            bytemuck::pod_collect_to_vec(&points),
            values,
            &locks,
            bytemuck::pod_collect_to_vec(&places),
        )?;
        self.submit(encoder)?;
        Ok(grower)
    }

    // Adds vertices to the CPU copies and the GPU lists.
    fn extend(
        &self,
        grower: &mut Grower,
        encoder: &mut wgpu::CommandEncoder,
        points: Vec<[f32; 4]>,
        values: Vec<f32>,
        locks: &[u32],
        places: Vec<u32>,
    ) -> Result<(), SetupError> {
        let words: [&[u32]; 4] = [
            bytemuck::cast_slice(&points),
            bytemuck::cast_slice(&values),
            locks,
            &places,
        ];
        for (list, words) in grower.lists.iter_mut().zip(words) {
            if !words.is_empty() {
                let source = self.upload(words)?;
                list.append(self.device(), encoder, &source, words.len() as u32)?;
            }
        }
        grower.points.extend(points);
        grower.values.extend(values);
        grower.places.extend(places);
        Ok(())
    }

    // Grows the separate pieces of each replacement that lost too much area. Returns the new
    // index list and how far the vertices of each group moved.
    fn grow_groups(
        &mut self,
        groups: &[Candidate],
        attempts: &[Attempt],
        indices: wgpu::Buffer,
        tags: &wgpu::Buffer,
    ) -> Result<(wgpu::Buffer, Vec<Movement>), MeshletError> {
        let mut moved = vec![Movement::default(); groups.len()];
        let Some(mut grower) = self.grower.take() else {
            return Ok((indices, moved));
        };
        let bytes = 8 * u64::from(self.vertices);
        let read = self.read(self.encoder(), [(&indices, indices.size()), (tags, bytes)])?;
        let mut rows: Vec<[u32; 3]> = bytemuck::pod_collect_to_vec(&read[0]);
        let tags: Vec<[u32; 2]> = bytemuck::pod_collect_to_vec(&read[1]);

        // Vertices at one position move together, so their copies share a position ID.
        let mut added: Vec<GrownVertex> = Vec::new();
        let (mut places, mut place_count) = (Vec::new(), self.place_count);
        for ((group, attempt), moved) in groups.iter().zip(attempts).zip(&mut moved) {
            if !attempt.small() {
                continue;
            }
            // The indexing below relies on valid output from the GPU.
            let first = group.first as usize;
            let rows = rows[first..first + group.triangles as usize]
                .get_mut(..attempt.left as usize)
                .filter(|rows| rows.as_flattened().iter().all(|&v| v < self.vertices))
                .ok_or_else(unfinished)?;
            let origin = self.origin_of(&group.members);
            let error = f64::from(self.step_error(group, attempt));
            let limit = match self.options.growth_limit {
                f32::INFINITY => f64::INFINITY,
                times => f64::from(times) * error,
            };
            let growth = grow(
                &Surface {
                    positions: &grower.points,
                    places: &grower.places,
                    fixed: &|v| tags[v as usize][1] & 1 != 0,
                },
                rows,
                f64::from(self.options.keep_area) * origin,
                limit,
                self.vertices + added.len() as u32,
            );
            moved.step = growth.moved;
            let mut numbers = HashMap::new();
            for vertex in &growth.vertices {
                let home = grower.points[grower.source(vertex.from) as usize];
                moved.total = moved.total.max(apart(vertex.position, home));
                let place = grower.places[vertex.from as usize];
                let number = *numbers.entry(place).or_insert_with(|| {
                    place_count += 1;
                    place_count - 1
                });
                places.push(number);
            }
            added.extend(growth.vertices);
        }
        if added.is_empty() {
            self.grower = Some(grower);
            return Ok((indices, moved));
        }

        // Copy everything except the position from the vertex that each new one replaces.
        let points = added.iter().map(|v| {
            let [x, y, z] = v.position;
            [x, y, z, grower.points[v.from as usize][3]]
        });
        let points = points.collect();
        let width = self.weights.len();
        let values = added
            .iter()
            .flat_map(|v| &grower.values[v.from as usize * width..][..width])
            .copied()
            .collect();
        let locks: Vec<u32> = added.iter().map(|v| tags[v.from as usize][1]).collect();
        for vertex in &added {
            let source = grower.source(vertex.from);
            let [x, y, z] = vertex.position.map(f32::to_bits);
            // Rows added by this loop don't change earlier sources.
            grower.rows.push([x, y, z, source]);
        }
        let mut encoder = self.encoder();
        self.extend(&mut grower, &mut encoder, points, values, &locks, places)?;
        self.submit(encoder)?;

        let [positions, values, locks, places] = &grower.lists;
        self.positions = positions.buffer.clone();
        self.values = self.values.take().map(|_| values.buffer.clone());
        self.locks = locks.buffer.clone();
        self.places = places.buffer.clone();
        self.vertices += added.len() as u32;
        self.place_count = place_count;
        self.grower = Some(grower);
        Ok((self.upload(&rows)?, moved))
    }

    // Error of a replacement before growing, no less than the errors of the finer groups.
    fn step_error(&self, group: &Candidate, attempt: &Attempt) -> f32 {
        let earlier = group.members.iter().map(|&m| self.error_of(m));
        attempt.error.max(raise(earlier.fold(0., f32::max)))
    }

    // Copies the triangles of each group to its place in the index list of the level.
    fn gather_triangles(
        &self,
        groups: &[&Candidate],
        indices: &wgpu::Buffer,
    ) -> Result<super::DevicePass, SetupError> {
        let mut pieces: Vec<PieceRow> = Vec::new();
        for group in groups {
            let mut first = group.first;
            for &m in &group.members {
                pieces.push(self.piece(m, NONE, first));
                first += self.meshlets[m as usize].triangle_count;
            }
        }
        self.gather(&pieces, &self.unused(), indices)
    }

    // Collect meshlets by representative index, ordering groups by their first member.
    fn candidates(&self, pending: &[u32], roots: &[u32]) -> Result<Vec<Candidate>, MeshletError> {
        let mut places = BTreeMap::new();
        let mut candidates: Vec<Candidate> = Vec::new();
        for (&m, &root) in pending.iter().zip(roots) {
            // Each representative must name itself. The size check below also catches all-zero
            // output when the level cannot fit in one group.
            if roots.get(root as usize) != Some(&root) {
                return Err(unfinished());
            }
            let c = *places.entry(root).or_insert_with(|| {
                candidates.push(Candidate {
                    members: Vec::new(),
                    first: 0,
                    triangles: 0,
                    entries: 0,
                });
                candidates.len() - 1
            });
            let row = self.meshlets[m as usize];
            let group = &mut candidates[c];
            group.members.push(m);
            group.triangles += row.triangle_count;
            group.entries += row.vertex_count;
        }
        let mut first = 0;
        for group in &mut candidates {
            if group.members.len() > self.options.most_in_group() as usize {
                return Err(unfinished());
            }
            group.first = first;
            first += group.triangles;
        }
        Ok(candidates)
    }

    fn simplify(
        &self,
        groups: &[&Candidate],
        tags: &wgpu::Buffer,
        indices: &wgpu::Buffer,
        permissive: bool,
    ) -> Result<Vec<Attempt>, MeshletError> {
        let jobs: Vec<_> = groups
            .iter()
            .map(|group| SimplificationJob {
                first_index: 3 * group.first,
                index_count: 3 * group.triangles,
                vertices: group.entries,
                goal: group.triangles / 2,
                max_error: f32::INFINITY,
                permissive,
                avoid_contacts: false,
            })
            .collect();
        let source = SimplificationInput {
            positions: &self.positions,
            tags,
            indices,
            attributes: self.values.as_ref().map(|values| VertexAttributes {
                values,
                weights: self.weights,
            }),
            fitted_positions: None,
        };
        let attributes = self.weights.len() as u32;
        // Use the same workgroup size as the pass so each batch fits the dispatch limit.
        let lanes = self.runtime.simplification_lanes();
        let weights = jobs.iter().map(|job| Weight {
            bytes: job_bytes(job, attributes),
            workgroups: job_workgroups(job, lanes),
        });
        let mut attempts = Vec::with_capacity(jobs.len());
        for batch in batches(weights, &self.device().limits()) {
            let pass = self
                .runtime
                .simplify(source, &jobs[batch.clone()], ROUNDS)?;
            let mut encoder = self.encoder();
            pass.encode(&mut encoder);
            let bytes = (batch.len() * SimplificationReport::BYTES) as u64;
            let [rows] = self.read(encoder, [(pass.reports(), bytes)])?;
            for (row, group) in rows.chunks(SimplificationReport::BYTES).zip(&groups[batch]) {
                let report = SimplificationReport::from_bytes(row).ok_or_else(unfinished)?;
                // Earlier passes checked positions and indices. Attribute values are first
                // checked here.
                if report.stop == SimplificationStop::BadInput {
                    return Err(MeshletError::BadInput);
                }
                if !report.usable() {
                    return Err(unfinished());
                }
                // Treat a complete collapse as no reduction so the whole group stays visible.
                let left = match report.triangles {
                    0 => group.triangles,
                    left => left,
                };
                attempts.push(Attempt {
                    before: group.triangles,
                    left,
                    error: report.error,
                });
            }
        }
        Ok(attempts)
    }

    // Rebuild meshlets for groups that shrank enough. Carry the others forward unchanged so
    // they can try again with new neighbors.
    fn replace(
        &mut self,
        groups: Vec<Candidate>,
        attempts: &[Attempt],
        level: u32,
        indices: wgpu::Buffer,
        tags: &wgpu::Buffer,
    ) -> Result<Option<Vec<u32>>, MeshletError> {
        let total: u32 = attempts.iter().map(|attempt| attempt.before).sum();
        let removed: u32 = attempts
            .iter()
            .filter(|attempt| attempt.small())
            .map(|attempt| attempt.before - attempt.left)
            .sum();
        if f64::from(removed) < LEAST_REMOVED * f64::from(total) {
            let last = groups.into_iter().map(|group| group.members);
            self.end(
                last.zip(attempts.iter().map(Attempt::share)).collect(),
                level,
                MeshletGroupStatus::Stalled,
            );
            return Ok(None);
        }

        // Record the groups, then build all their new meshlets together.
        let (indices, moved) = self.grow_groups(&groups, attempts, indices, tags)?;
        let (mut chunks, mut sources) = (Vec::new(), Vec::new());
        let mut replaced = vec![false; groups.len()];
        let rows = groups.iter().zip(attempts).zip(&moved);
        for (((group, attempt), &moved), replaced) in rows.zip(&mut replaced) {
            if !attempt.small() {
                continue;
            }
            *replaced = true;
            cut_into_chunks(group.first, attempt.left, &mut chunks);
            sources.resize(chunks.len(), self.drafts.len() as u32);
            let mut sphere = self.sphere_around(&group.members);
            let mut error = self.step_error(group, attempt);
            if moved.step > 0. {
                sphere = widen(sphere, moved.step);
                // Finer groups already include their own movement, so add only the distance
                // from the original surface to this one.
                error = error.max((attempt.error + moved.total).next_up());
            }
            self.drafts.push(Draft {
                sphere,
                error,
                level,
                kept: attempt.share(),
                // pass_on_area fills this in once all replacement meshlets are built.
                area_left: 0.,
                status: MeshletGroupStatus::Simplified,
                members: group.members.clone(),
            });
        }
        let mut added = self
            .add_meshlets(&indices, &chunks, &sources)?
            .into_iter()
            .zip(sources)
            .peekable();

        // Keep the order of the groups, so that close meshlets stay close.
        let mut next = Vec::new();
        for (group, replaced) in groups.into_iter().zip(replaced) {
            if !replaced {
                next.extend(group.members);
                continue;
            }
            let Some((range, source)) = added.next() else {
                return Err(unfinished());
            };
            let mut made = range;
            while let Some((range, _)) = added.next_if(|(_, other)| *other == source) {
                made.end = range.end;
            }
            self.pass_on_area(source, made.clone());
            next.extend(made);
        }
        Ok(Some(next))
    }

    // Return the source group's replacement error, or zero for original triangles.
    fn error_of(&self, m: u32) -> f32 {
        match self.meshlets[m as usize].source {
            NONE => 0.,
            source => self.drafts[source as usize].error,
        }
    }

    fn sphere_around(&self, members: &[u32]) -> [f32; 4] {
        let mut sources = Vec::new();
        let mut spheres = Vec::new();
        for &m in members {
            match self.meshlets[m as usize].source {
                NONE => spheres.push(self.bounds[m as usize].sphere),
                source => sources.push(source),
            }
        }
        sources.sort_unstable();
        sources.dedup();
        spheres.extend(sources.iter().map(|&s| self.drafts[s as usize].sphere));
        enclose(&spheres)
    }

    fn piece(&self, m: u32, to_vertex: u32, to_triangle: u32) -> PieceRow {
        let row = self.meshlets[m as usize];
        [
            row.first_vertex,
            row.vertex_count,
            row.first_triangle,
            row.triangle_count,
            to_vertex,
            to_triangle,
        ]
    }

    fn gather(
        &self,
        pieces: &[PieceRow],
        list: &wgpu::Buffer,
        indices: &wgpu::Buffer,
    ) -> Result<super::DevicePass, SetupError> {
        let count = pieces.len() as u32;
        self.runtime.phases(
            Kernel::MeshletsGather,
            DEFAULT_LANES,
            &[([count, 0, 0, 0], count.div_ceil(PIECES_PER_TILE))],
            [
                input("pieces", &self.upload(pieces)?),
                input("meshlet vertices", &self.lists.buffer),
                input("meshlet triangles", &self.packed.buffer),
                input("level vertices", list),
                input("level indices", indices),
            ],
        )
    }

    fn unused(&self) -> wgpu::Buffer {
        storage(self.device(), "unused", 4)
    }

    fn upload<T: bytemuck::Pod>(&self, rows: &[T]) -> Result<wgpu::Buffer, SetupError> {
        let empty = [T::zeroed()];
        let rows = if rows.is_empty() { &empty } else { rows };
        let limit = storage_limit(&self.device().limits());
        super::require("meshlet table", size_of_val(rows) as u64, limit)?;
        let descriptor = wgpu::util::BufferInitDescriptor {
            label: Some("meshlet table"),
            contents: bytemuck::cast_slice(rows),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        };
        Ok(self.device().create_buffer_init(&descriptor))
    }

    fn submit(&self, encoder: wgpu::CommandEncoder) -> Result<wgpu::SubmissionIndex, MeshletError> {
        wait::submit(self.queue, encoder).map_err(MeshletError::Device)
    }

    // Submit and wait for the requested byte prefix of each buffer.
    fn read<const N: usize>(
        &self,
        encoder: wgpu::CommandEncoder,
        buffers: [(&wgpu::Buffer, u64); N],
    ) -> Result<[Vec<u8>; N], MeshletError> {
        wait::read(self.device(), self.queue, encoder, buffers).map_err(MeshletError::Device)
    }

    fn finish(self) -> Result<MeshletLod, MeshletError> {
        let hierarchy = assemble(&self.meshlets, &self.bounds, &self.drafts);
        if let Err(fault) = hierarchy.validate() {
            return Err(MeshletError::Device(format!("bad output, {fault:?}")));
        }
        // Copy the used portion of each growing list into a final buffer.
        let mut encoder = self.encoder();
        let [vertices, triangles] = [&self.lists, &self.packed].map(|list| {
            let bytes = 4 * u64::from(list.used);
            let exact = storage(self.device(), list.label, bytes.max(4));
            if bytes != 0 {
                encoder.copy_buffer_to_buffer(&list.buffer, 0, &exact, 0, bytes);
            }
            exact
        });
        self.submit(encoder)?;
        let grown = self.grower.as_ref().map_or(&[][..], |grower| &grower.rows);
        Ok(MeshletLod {
            grown: self.upload(grown)?,
            grown_count: grown.len() as u32,
            meshlets: self.upload(&hierarchy.meshlets)?,
            bounds: self.upload(&hierarchy.bounds)?,
            groups: self.upload::<MeshletGroup>(&hierarchy.groups)?,
            nodes: self.upload(&hierarchy.nodes)?,
            vertices,
            triangles,
            hierarchy,
        })
    }
}

// Return 1 for zero original area because there was no area to lose.
fn share_of(area: f64, origin: f64) -> f32 {
    if origin == 0. {
        return 1.;
    }
    (area / origin) as f32
}

// Distance between two positions, rounded up.
fn apart(a: [f32; 3], b: [f32; 4]) -> f32 {
    let squared = |k: usize| (f64::from(a[k]) - f64::from(b[k])).powi(2);
    ((squared(0) + squared(1) + squared(2)).sqrt() as f32).next_up()
}

// The GPU left an output unwritten or inconsistent.
fn unfinished() -> MeshletError {
    MeshletError::Device("incomplete output".into())
}

// Resource budget for one item in a batch.
#[derive(Clone, Copy)]
struct Weight {
    // Bytes contributed to the largest buffer.
    bytes: u64,
    // Upper bound on workgroups contributed to any one dispatch.
    workgroups: u64,
}

// Split consecutive items at device limits. Leave an oversized item in a batch of its own so
// pass setup can report the limit it exceeds.
fn batches(weights: impl Iterator<Item = Weight>, limits: &wgpu::Limits) -> Vec<Range<usize>> {
    let most_bytes = storage_limit(limits);
    let most_workgroups = u64::from(limits.max_compute_workgroups_per_dimension);
    let mut runs: Vec<Range<usize>> = Vec::new();
    let (mut bytes, mut workgroups) = (0, 0);
    for (i, weight) in weights.enumerate() {
        bytes += weight.bytes;
        workgroups += weight.workgroups;
        match runs.last_mut() {
            Some(run) if bytes <= most_bytes && workgroups <= most_workgroups => run.end = i + 1,
            _ => {
                runs.push(i..i + 1);
                (bytes, workgroups) = (weight.bytes, weight.workgroups);
            }
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::super::testing::{
        Gpu, device, device_with, distance, read, scramble, seamed_torus, torus, upload,
    };
    use super::*;
    use std::collections::HashMap;

    type Mesh = (Vec<[f32; 4]>, Vec<[u32; 3]>);

    struct Lod {
        hierarchy: MeshletHierarchy,
        vertices: Vec<u32>,
        triangles: Vec<u32>,
        // Positions of the input vertices, then of the grown ones.
        points: Vec<[f32; 4]>,
        // The original vertex of each grown one.
        sources: Vec<u32>,
    }

    fn try_build(gpu: &Gpu, mesh: &Mesh) -> Result<Lod, MeshletError> {
        try_build_with(gpu, mesh, MeshletLodOptions::default())
    }

    // Without permissive edits.
    fn strict() -> MeshletLodOptions {
        MeshletLodOptions {
            permissive: false,
            ..Default::default()
        }
    }

    fn try_build_with(
        gpu: &Gpu,
        mesh: &Mesh,
        options: MeshletLodOptions,
    ) -> Result<Lod, MeshletError> {
        try_build_from(gpu, mesh, None, None, options)
    }

    fn try_build_from(
        gpu: &Gpu,
        (points, list): &Mesh,
        normals: Option<&[[f32; 3]]>,
        locks: Option<&[u32]>,
        options: MeshletLodOptions,
    ) -> Result<Lod, MeshletError> {
        let normals = normals.map(|normals| upload(gpu, normals));
        let locks = locks.map(|locks| upload(gpu, locks));
        let source = MeshletLodInput {
            mesh: MeshletInput {
                positions: &upload(gpu, points),
                indices: &upload(gpu, list),
            },
            attributes: normals.as_ref().map(|values| VertexAttributes {
                values,
                weights: &[0.5; 3],
            }),
            locks: locks.as_ref(),
        };
        let count = list.len() as u32;
        let lod = Runtime::new(&gpu.0).build_meshlet_lod(&gpu.1, source, count, options)?;
        let encoder = gpu.0.create_command_encoder(&Default::default());
        let buffers = [
            &lod.vertices,
            &lod.triangles,
            &lod.meshlets,
            &lod.bounds,
            &lod.groups,
            &lod.nodes,
            &lod.grown,
        ];
        let [vertices, triangles, meshlets, bounds, groups, nodes, grown] =
            read(gpu, encoder, buffers);
        assert_eq!(meshlets, bytemuck::cast_slice(&lod.hierarchy.meshlets));
        assert_eq!(bounds, bytemuck::cast_slice(&lod.hierarchy.bounds));
        assert_eq!(groups, bytemuck::cast_slice(&lod.hierarchy.groups));
        assert_eq!(nodes, bytemuck::cast_slice(&lod.hierarchy.nodes));
        assert_eq!(lod.hierarchy.validate(), Ok(()));
        let mut grown: Vec<[u32; 4]> = bytemuck::pod_collect_to_vec(&grown);
        assert_eq!(grown.len(), lod.grown_count.max(1) as usize);
        grown.truncate(lod.grown_count as usize);
        let moved = grown.iter().map(|&[x, y, z, source]| {
            let [x, y, z] = [x, y, z].map(f32::from_bits);
            [x, y, z, points[source as usize][3]]
        });
        Ok(Lod {
            points: points.iter().copied().chain(moved).collect(),
            sources: grown.iter().map(|row| row[3]).collect(),
            hierarchy: lod.hierarchy,
            vertices: bytemuck::pod_collect_to_vec(&vertices),
            triangles: bytemuck::pod_collect_to_vec(&triangles),
        })
    }

    impl Lod {
        fn corners(&self, meshlet: &Meshlet) -> Vec<[u32; 3]> {
            let first = meshlet.first_triangle as usize;
            let packed = &self.triangles[first..first + meshlet.triangle_count as usize];
            let corner = |packed: u32, shift: u32| {
                let local = packed >> shift & 255;
                assert!(local < meshlet.vertex_count);
                self.vertices[(meshlet.first_vertex + local) as usize]
            };
            packed
                .iter()
                .map(|&packed| [0, 8, 16].map(|shift| corner(packed, shift)))
                .collect()
        }

        // Select meshlets using the projected error supplied by `seen`.
        fn drawn(&self, seen: impl Fn(&MeshletGroup) -> f64, threshold: f64) -> Vec<&Meshlet> {
            let groups = &self.hierarchy.groups;
            let drawn = |meshlet: &&Meshlet| {
                let finer = groups.get(meshlet.source as usize).map_or(0., &seen);
                finer <= threshold && seen(&groups[meshlet.group as usize]) > threshold
            };
            self.hierarchy.meshlets.iter().filter(drawn).collect()
        }

        // Select meshlets for a camera by walking the tree.
        fn reached(&self, eye: [f32; 3], threshold: f64) -> Vec<&Meshlet> {
            let MeshletHierarchy { groups, nodes, .. } = &self.hierarchy;
            let hidden = |sphere, error| f64::from(seen_error(sphere, error, eye)) <= threshold;
            let (mut found, mut open) = (Vec::new(), vec![nodes[0]]);
            while let Some(node) = open.pop() {
                if hidden(node.sphere, node.error) {
                    continue;
                }
                let first = node.first_child as usize;
                open.extend_from_slice(&nodes[first..first + node.child_count as usize]);
                if let Some(group) = groups.get(node.group as usize) {
                    let first = group.first_meshlet;
                    found.extend(first..first + group.meshlet_count);
                }
            }
            found.sort_unstable();
            let meshlets = found.iter().map(|&m| &self.hierarchy.meshlets[m as usize]);
            let ready = |meshlet: &&Meshlet| {
                let finer = groups.get(meshlet.source as usize);
                finer.is_none_or(|finer| hidden(finer.sphere, finer.error))
            };
            meshlets.filter(ready).collect()
        }

        // The triangles of the meshlets that `drawn` returns.
        fn cut(&self, seen: impl Fn(&MeshletGroup) -> f64, threshold: f64) -> Vec<[u32; 3]> {
            let drawn = self.drawn(seen, threshold);
            drawn
                .iter()
                .flat_map(|meshlet| self.corners(meshlet))
                .collect()
        }
    }

    // The formula of the shader's `seen_error`.
    fn seen_error(sphere: [f32; 4], error: f32, eye: [f32; 3]) -> f32 {
        if error == f32::MAX {
            return error;
        }
        let apart = [0, 1, 2].map(|k| sphere[k] - eye[k]);
        let squared = apart[0] * apart[0] + apart[1] * apart[1] + apart[2] * apart[2];
        error / (squared.sqrt() - sphere[3]).max(0.01)
    }

    fn name(p: [f32; 4]) -> [u32; 3] {
        [p[0], p[1], p[2]].map(f32::to_bits)
    }

    // Find edges whose two directions occur different numbers of times. A consistently oriented
    // closed surface has none.
    fn open_edges(points: &[[f32; 4]], triangles: &[[u32; 3]]) -> usize {
        let mut sides: HashMap<_, i32> = HashMap::new();
        for v in triangles {
            for k in 0..3 {
                let [a, b] = [v[k], v[(k + 1) % 3]].map(|v| name(points[v as usize]));
                if a < b {
                    *sides.entry([a, b]).or_default() += 1;
                } else {
                    *sides.entry([b, a]).or_default() -= 1;
                }
            }
        }
        sides.values().filter(|&&count| count != 0).count()
    }

    // Check that the selected surface stays closed just below and at each error threshold and
    // from several camera positions.
    fn assert_no_cracks(points: &[[f32; 4]], lod: &Lod) {
        let groups = &lod.hierarchy.groups;
        let mut errors: Vec<f64> = groups.iter().map(|g| g.error.into()).collect();
        errors.sort_by(f64::total_cmp);
        errors.dedup();
        errors.pop();
        let step = errors.len().div_ceil(60).max(1);
        for &error in errors.iter().step_by(step) {
            for threshold in [error * 0.999_999, error] {
                let cut = lod.cut(|group| group.error.into(), threshold);
                assert!(!cut.is_empty());
                assert_eq!(open_edges(points, &cut), 0, "error {threshold}");
            }
        }
        let mut mixed = 0;
        for eye in [[1.5, 0., 0.1], [0., 0., 0.], [-3., 2., 1.]] {
            let seen = |group: &MeshletGroup| f64::from(seen_error(group.sphere, group.error, eye));
            let finite = groups.iter().filter(|group| group.error < f32::MAX);
            let exact = finite.map(seen).step_by(groups.len().div_ceil(12));
            let even = (0..24).map(|power| f64::from(1e-3 * 1.3f32.powi(power)));
            for threshold in even.chain(exact) {
                let cut = lod.cut(seen, threshold);
                assert!(!cut.is_empty());
                assert_eq!(
                    open_edges(points, &cut),
                    0,
                    "eye {eye:?}, error {threshold}"
                );
                let drawn = lod.drawn(seen, threshold);
                assert_eq!(lod.reached(eye, threshold), drawn);
                let mut levels: Vec<_> = drawn
                    .iter()
                    .map(|m| groups[m.group as usize].level)
                    .collect();
                levels.sort_unstable();
                levels.dedup();
                mixed += u32::from(levels.len() > 1);
            }
        }
        assert!(mixed > 5, "only {mixed} cuts mix several levels");
    }

    fn sorted_faces(points: &[[f32; 4]], triangles: &[[u32; 3]]) -> Vec<[[u32; 3]; 3]> {
        let turned = |v: &[u32; 3]| {
            let mut face = v.map(|v| name(points[v as usize]));
            let least = (0..3).min_by_key(|&k| face[k]).unwrap();
            face.rotate_left(least);
            face
        };
        let mut faces: Vec<_> = triangles.iter().map(turned).collect();
        faces.sort_unstable();
        faces
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_torus_has_a_hierarchy_without_cracks() {
        let gpu = device();
        let mesh = torus();
        let lod = try_build(&gpu, &mesh).unwrap();
        for group in &lod.hierarchy.groups {
            println!(
                "level {} {:?}: {} meshlets, error {:.5}, kept {:.2}",
                group.level,
                group.status(),
                group.meshlet_count,
                group.error,
                group.kept
            );
        }

        // The finest level is the original surface.
        let finest = lod.cut(|group| group.error.into(), 0.);
        assert!(sorted_faces(&mesh.0, &finest) == sorted_faces(&mesh.0, &mesh.1));
        assert_no_cracks(&mesh.0, &lod);
        // The reference tool's `geometry torus20k` gives these errors per level and
        // these numbers of triangles.
        let reference = [
            0.0127, 0.0147, 0.0177, 0.0213, 0.0287, 0.0438, 0.0844, 0.159,
        ];
        for (level, error) in (0..).zip(reference) {
            let groups = lod.hierarchy.groups.iter().filter(|g| g.level == level);
            let worst = groups.map(|g| g.error).fold(0., f32::max);
            assert!(
                worst > 0. && worst <= 1.25 * error,
                "level {level}: {worst}"
            );
        }
        for (error, triangles) in [(0.03, 646.), (0.1, 160.), (1., 80.)] {
            let drawn = lod.cut(|group| group.error.into(), error).len();
            assert!(drawn as f64 <= 1.1 * triangles, "error {error}: {drawn}");
        }
    }

    // Both sides of the seam must keep the same edge.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn vertices_at_the_same_position_do_not_come_apart() {
        let gpu = device();
        let mesh = seamed_torus();
        let lod = try_build(&gpu, &mesh).unwrap();
        assert!(lod.hierarchy.groups.last().unwrap().level > 3);
        assert_no_cracks(&mesh.0, &lod);
    }

    // With small bindings, each level takes several passes. That must not matter.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn small_buffers_give_the_same_hierarchy() {
        let mesh = torus();
        let small = device_with(wgpu::Limits {
            max_storage_buffer_binding_size: 1 << 20,
            ..Default::default()
        });
        let [a, b] = [device(), small].map(|gpu| try_build(&gpu, &mesh).unwrap());
        assert!(a.hierarchy == b.hierarchy);
        assert!(a.vertices == b.vertices);
        assert!(a.triangles == b.triangles);
    }

    // Splitting a batch across submissions must preserve the hierarchy and its mesh data.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn sharing_the_queue_gives_the_same_hierarchy() {
        // Lower the storage buffer binding limit so a level can span several batches.
        let small = device_with(wgpu::Limits {
            max_storage_buffer_binding_size: 1 << 20,
            ..Default::default()
        });
        for gpu in [device(), small] {
            for (mesh, options) in [
                (torus(), MeshletLodOptions::default()),
                (seamed_torus(), strict()),
                (shoot(60), growing()),
            ] {
                let [a, b] = [false, true].map(|share_queue| {
                    let options = MeshletLodOptions {
                        share_queue,
                        ..options
                    };
                    try_build_with(&gpu, &mesh, options).unwrap()
                });
                assert!(a.hierarchy.groups.last().unwrap().level > 1);
                assert!(a.hierarchy == b.hierarchy);
                assert!(a.vertices == b.vertices);
                assert!(a.triangles == b.triangles);
                assert!(a.points == b.points);
                assert!(a.sources == b.sources);
            }
        }
    }

    // Put opposite faces of one triangle in different meshlets. Removing both would erase the
    // surface. Keeping just one would leave it open.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_surface_that_would_vanish_stays_whole() {
        let gpu = device();
        let points = vec![[0.; 4], [1., 0., 0., 0.], [0., 1., 0., 0.]];
        let mesh = (points, vec![[0, 1, 2], [2, 1, 0]]);
        let mut options = MeshletLodOptions::default();
        options.meshlets.max_triangles = 1;
        options.meshlets.min_triangles = 1;
        let lod = try_build_with(&gpu, &mesh, options).unwrap();
        assert!(lod.hierarchy.meshlets.len() > 1);
        for error in [0., 1e30] {
            let cut = lod.cut(|group| group.error.into(), error);
            assert_eq!(cut.len(), 2);
            assert_eq!(open_edges(&mesh.0, &cut), 0);
        }
    }

    fn area(points: &[[f32; 4]], triangles: &[[u32; 3]]) -> f64 {
        let areas = triangles.iter().map(|corners| {
            let [a, b, c] = corners.map(|v| points[v as usize].map(f64::from));
            let [u, v] = [b, c].map(|p| [0, 1, 2].map(|k| p[k] - a[k]));
            let normal = [(1, 2), (2, 0), (0, 1)].map(|(i, j)| u[i] * v[j] - u[j] * v[i]);
            normal.iter().map(|x| x * x).sum::<f64>().sqrt() / 2.
        });
        areas.sum()
    }

    // A 40 by 40 grid of separate leaves. Each leaf bends along the middle and
    // consists of eight triangles.
    fn leaves() -> Mesh {
        let (mut points, mut list) = (Vec::new(), Vec::new());
        for leaf in 0..1600 {
            let (x, y) = ((leaf % 40) as f32, (leaf / 40) as f32);
            let base = points.len() as u32;
            for i in 0..9 {
                let (u, v) = ((i % 3) as f32 / 4., (i / 3) as f32 / 4.);
                points.push([x + u, y + v, (u - 0.25).abs() + 0.3 * v * v, 0.]);
            }
            for i in [0, 1, 3, 4].map(|i| base + i) {
                list.extend([[i, i + 1, i + 4], [i, i + 4, i + 3]]);
            }
        }
        (points, list)
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn groups_tell_how_much_surface_is_left() {
        let gpu = device();
        let large = MeshletLodOptions {
            group_size: 64,
            ..Default::default()
        };
        let mut left = Vec::new();
        for (mesh, options) in [
            (leaves(), MeshletLodOptions::default()),
            (torus(), MeshletLodOptions::default()),
            (torus(), large),
            (half_loose_torus(), strict()),
        ] {
            let lod = try_build_with(&gpu, &mesh, options).unwrap();
            let MeshletHierarchy {
                meshlets,
                bounds,
                groups,
                ..
            } = &lod.hierarchy;
            let areas: Vec<_> = meshlets
                .iter()
                .map(|m| area(&mesh.0, &lod.corners(m)))
                .collect();
            for (bounds, area) in bounds.iter().zip(&areas) {
                assert!((f64::from(bounds.area) - area).abs() < 1e-5 * area);
            }

            // Reconstruct each group's original area from the triangles. Groups appear
            // in build order, so each source assigns its share of the original area to
            // its replacement meshlets before the next group uses them.
            let mut origins = areas.clone();
            for (g, group) in (0..).zip(groups) {
                let first = group.first_meshlet as usize;
                let own = first..first + group.meshlet_count as usize;
                let origin: f64 = origins[own.clone()].iter().sum();
                let made: Vec<_> = (0..areas.len())
                    .filter(|&m| meshlets[m].source == g)
                    .collect();
                let after: f64 = match group.status() {
                    MeshletGroupStatus::Simplified => made.iter().map(|&m| areas[m]).sum(),
                    _ => areas[own].iter().sum(),
                };
                let share = after / origin;
                let found = f64::from(group.area_left);
                assert!((found - share).abs() < 1e-4, "{share}, {group:?}");
                for m in made {
                    origins[m] = areas[m] / share;
                }
            }

            // Groups with no replacement must together account for the full input area.
            let whole = area(&mesh.0, &mesh.1);
            let ends = |m: &usize| groups[meshlets[*m].group as usize].error == f32::MAX;
            let total: f64 = (0..areas.len()).filter(ends).map(|m| origins[m]).sum();
            assert!((total - whole).abs() < 1e-4 * whole, "{total} of {whole}");
            let coarsest = lod.cut(|group| group.error.into(), 1e30);
            let share = area(&mesh.0, &coarsest) / whole;
            println!("{} triangles keep {share:.3} of the area", coarsest.len());
            left.push(share);

            // Check that the test covers a replacement spanning multiple chunks.
            // Each chunk holds at most 4096 triangles.
            if options.group_size == 64 {
                let triangles = |g| -> u32 {
                    let made = meshlets.iter().filter(|m| m.source == g);
                    made.map(|m| m.triangle_count).sum()
                };
                assert!((0..groups.len() as u32).any(|g| triangles(g) > 4096));
            }
        }
        // At the coarsest level, the leaves retain less than 20% of their original
        // area and the torus retains more than 80% with the default settings.
        assert!(left[0] < 0.2 && left[1] > 0.8, "{left:?}");
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_surface_without_area_has_lost_none() {
        let gpu = device();
        let points = (0..600).map(|i| [i as f32, 0., 0., 0.]).collect();
        let list = (0..598).map(|i| [i, i + 1, i + 2]).collect();
        let lod = try_build(&gpu, &(points, list)).unwrap();
        assert!(lod.hierarchy.groups.iter().all(|g| g.area_left == 1.));
    }

    #[test]
    fn batches_respect_both_limits() {
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: 100,
            max_compute_workgroups_per_dimension: 5,
            ..Default::default()
        };
        let split = |rows: &[(u64, u64)]| {
            let weights = rows
                .iter()
                .map(|&(bytes, workgroups)| Weight { bytes, workgroups });
            batches(weights, &limits)
        };
        assert_eq!(split(&[(50, 1), (50, 1), (1, 1)]), [0..2, 2..3]);
        assert_eq!(split(&[(1, 1); 11]), [0..5, 5..10, 10..11]);
        assert_eq!(split(&[(1, 1), (900, 1), (1, 9), (1, 1)]).len(), 4);
        assert!(split(&[]).is_empty());
    }

    // A torus where every triangle of one half has its own vertices.
    fn half_loose_torus() -> Mesh {
        let (mut points, mut list) = torus();
        let half = list.len() / 2;
        for corner in list[..half].as_flattened_mut() {
            points.push(points[*corner as usize]);
            *corner = points.len() as u32 - 1;
        }
        (points, list)
    }

    // A closed cube with waves in its surface. Each side has its own vertices and
    // a normal, so three seams meet at every corner.
    fn hard_cube() -> (Mesh, Vec<[f32; 3]>) {
        const SIDE: u32 = 32;
        let (mut points, mut list, mut normals) = (Vec::new(), Vec::new(), Vec::new());
        for face in 0..6 {
            let (axis, sign) = (face / 2, [-1f32, 1.][face % 2]);
            let base = points.len() as u32;
            for y in 0..=SIDE {
                for x in 0..=SIDE {
                    let mut p = [0.; 4];
                    p[axis] = sign;
                    p[(axis + 1) % 3] = 2. * x as f32 / SIDE as f32 - 1.;
                    p[(axis + 2) % 3] = 2. * y as f32 / SIDE as f32 - 1.;
                    // The waves depend only on the position, so the sides still meet.
                    let wave = 1. + 0.03 * (7. * p[0] + 5. * p[1]).sin() * (6. * p[2]).cos();
                    points.push(p.map(|x| x * wave));
                    let mut normal = [0.; 3];
                    normal[axis] = sign;
                    normals.push(normal);
                }
            }
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let [a, b] = [0, 1].map(|dy| base + (y + dy) * (SIDE + 1) + x);
                    let two = [[a, a + 1, b + 1], [a, b + 1, b]];
                    list.extend(two.map(|[p, q, r]| if sign > 0. { [p, q, r] } else { [p, r, q] }));
                }
            }
        }
        ((points, list), normals)
    }

    // The cube faces share positions but use separate vertex indices. Check that all three
    // seams at each corner remain joined with and without normals.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn hard_edges_and_normals_leave_no_cracks() {
        let gpu = device();
        let (mesh, normals) = hard_cube();
        assert_eq!(open_edges(&mesh.0, &mesh.1), 0);
        for (normals, options) in [
            (Some(&normals[..]), MeshletLodOptions::default()),
            (Some(&normals[..]), strict()),
            (None, MeshletLodOptions::default()),
        ] {
            let lod = try_build_from(&gpu, &mesh, normals, None, options).unwrap();
            let coarsest = lod.cut(|group| group.error.into(), 1e30).len();
            println!(
                "permissive {}, normals {}: {coarsest} triangles left at level {}",
                options.permissive,
                normals.is_some(),
                lod.hierarchy.groups.last().unwrap().level
            );
            assert!(coarsest <= 128, "{coarsest} triangles left");
            assert_no_cracks(&mesh.0, &lod);
        }
    }

    // The largest error of each level from `statistics torus20k` of the reference tool.
    const NORMAL_ERRORS: [f32; 8] = [0.0131, 0.0155, 0.0213, 0.0348, 0.0611, 0.111, 0.189, 0.277];

    // From the fourth level on, these errors are far above those without normals.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn normals_raise_the_error_as_in_the_reference() {
        let gpu = device();
        let mesh = torus();
        let normals = smooth_normals(&mesh);
        let lod = try_build_from(&gpu, &mesh, Some(&normals), None, strict()).unwrap();
        assert_no_cracks(&mesh.0, &lod);
        for (level, error) in (0..).zip(NORMAL_ERRORS) {
            let groups = lod.hierarchy.groups.iter().filter(|g| g.level == level);
            let worst = groups.map(|g| g.error).fold(0., f32::max);
            println!("level {level}: error {worst:.4}, reference {error}");
            assert!(worst >= 0.75 * error && worst <= 1.25 * error);
        }
    }

    // Area-weighted, as in the reference meshes.
    fn smooth_normals((points, list): &Mesh) -> Vec<[f32; 3]> {
        let mut normals = vec![[0f32; 3]; points.len()];
        for v in list {
            let [a, b, c] = v.map(|v| points[v as usize]);
            let [u, w] = [b, c].map(|p| [0, 1, 2].map(|k| p[k] - a[k]));
            let n = [0, 1, 2].map(|k| {
                let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                u[i] * w[j] - u[j] * w[i]
            });
            for &v in v {
                for k in 0..3 {
                    normals[v as usize][k] += n[k];
                }
            }
        }
        normals
            .iter()
            .map(|n| {
                let length = n.iter().map(|x| x * x).sum::<f32>().sqrt();
                n.map(|x| x / length)
            })
            .collect()
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn permissive_edits_simplify_loose_triangles_without_cracks() {
        let gpu = device();
        let mesh = half_loose_torus();
        let coarsest = |lod: &Lod| lod.cut(|group| group.error.into(), 1e30).len();
        let strict = try_build_with(&gpu, &mesh, strict()).unwrap();
        let free = try_build(&gpu, &mesh).unwrap();
        println!(
            "{} and {} triangles left",
            coarsest(&strict),
            coarsest(&free)
        );
        // Half of the 20,736 triangles cannot go without breaking seams.
        assert!(coarsest(&strict) > 10_000);
        assert!(coarsest(&free) <= 128);
        assert_no_cracks(&mesh.0, &free);

        // Protecting every vertex should give the same result as disabling permissive retries.
        let locks = vec![2; mesh.0.len()];
        let options = MeshletLodOptions::default();
        let guarded = try_build_from(&gpu, &mesh, None, Some(&locks), options).unwrap();
        assert!(guarded.hierarchy == strict.hierarchy);
        assert!(guarded.triangles == strict.triangles);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn locked_vertices_stay_at_every_level() {
        let gpu = device();
        let mesh = torus();
        let kept: Vec<_> = (0..mesh.0.len()).step_by(500).collect();
        let mut locks = vec![0; mesh.0.len()];
        for &v in &kept {
            locks[v] = 1;
        }
        let options = MeshletLodOptions::default();
        let lod = try_build_from(&gpu, &mesh, None, Some(&locks), options).unwrap();
        assert!(lod.hierarchy.groups.last().unwrap().level > 3);
        let coarsest = lod.cut(|group| group.error.into(), 1e30);
        for v in kept {
            let used = coarsest.as_flattened().contains(&(v as u32));
            assert!(used, "vertex {v} is gone");
        }
        assert_no_cracks(&mesh.0, &lod);
    }

    // Without permissive edits the disconnected half stays fixed. Its meshlets must remain
    // available as other groups simplify.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn stalled_groups_fit_the_simplified_ones_beside_them() {
        let gpu = device();
        let mesh = half_loose_torus();
        let lod = try_build_with(&gpu, &mesh, strict()).unwrap();
        let MeshletHierarchy {
            meshlets, groups, ..
        } = &lod.hierarchy;
        let last = groups.last().unwrap().level;
        let original = |m: &&Meshlet| m.source == u32::MAX;
        let waited = meshlets
            .iter()
            .filter(original)
            .filter(|m| groups[m.group as usize].level == last)
            .count();
        println!("{waited} meshlets waited until level {last}");
        assert!(last >= 3 && waited > 100);
        assert_no_cracks(&mesh.0, &lod);
    }

    // Triangles that touch only at their corners. Without permissive edits, no vertex
    // inside may move.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_surface_that_cannot_be_simplified_stalls() {
        const SIDE: u32 = 80;
        let gpu = device();
        let points = (0..(SIDE + 1) * (SIDE + 1))
            .map(|i| [(i % (SIDE + 1)) as f32, (i / (SIDE + 1)) as f32, 0., 0.])
            .collect::<Vec<_>>();
        let list = (0..SIDE * SIDE)
            .map(|i| i / SIDE * (SIDE + 1) + i % SIDE)
            .map(|corner| [corner, corner + 1, corner + SIDE + 1])
            .collect::<Vec<_>>();
        let mesh = (points, list);
        let lod = try_build_with(&gpu, &mesh, strict()).unwrap();

        // The first level stalls. Each group must report that outcome.
        assert!(lod.hierarchy.groups.len() > 1);
        for group in &lod.hierarchy.groups {
            assert_eq!(group.level, 0);
            assert_eq!(group.status(), MeshletGroupStatus::Stalled);
            assert!(group.kept > 0.85 && group.kept <= 1., "{}", group.kept);
            assert_eq!(group.area_left, 1.);
        }
        // Even the largest tested error budget must draw every stalled meshlet.
        let coarsest = lod.cut(|group| group.error.into(), 1e30);
        assert!(sorted_faces(&mesh.0, &coarsest) == sorted_faces(&mesh.0, &mesh.1));
    }

    fn growing() -> MeshletLodOptions {
        MeshletLodOptions {
            keep_area: 0.9,
            ..Default::default()
        }
    }

    // A straight twig with closed needles in a spiral, each with 216 triangles.
    fn shoot(needles: u32) -> Mesh {
        const RINGS: u32 = 11;
        const SIDES: u32 = 10;
        let (mut points, mut list) = (Vec::new(), Vec::new());
        for needle in 0..needles {
            let (s, c) = (2.4 * needle as f32).sin_cos();
            let along = [0.5, 0.866 * c, 0.866 * s];
            let (u, v) = ([0., -s, c], [-0.866, 0.5 * c, 0.5 * s]);
            let first = points.len() as u32;
            for ring in 0..RINGS {
                let out = 0.05 + 0.4 * ring as f32 / (RINGS - 1) as f32;
                for side in 0..SIDES {
                    let (s, c) = (std::f32::consts::TAU * side as f32 / SIDES as f32).sin_cos();
                    let at = |k: usize| out * along[k] + 0.012 * (c * u[k] + s * v[k]);
                    points.push([at(0) + 0.01 * needle as f32 - 0.75, at(1), at(2), 0.]);
                }
            }
            for ring in 0..RINGS - 1 {
                for side in 0..SIDES {
                    let at = |r, s| first + r * SIDES + s % SIDES;
                    let [a, b] = [at(ring, side), at(ring, side + 1)];
                    let [c, d] = [at(ring + 1, side + 1), at(ring + 1, side)];
                    list.extend([[a, b, c], [a, c, d]]);
                }
            }
            let end = first + (RINGS - 1) * SIDES;
            for side in 1..SIDES - 1 {
                list.push([first, first + side + 1, first + side]);
                list.push([end, end + side, end + side + 1]);
            }
        }
        (points, list)
    }

    // 1,500 flat leaves of 18 triangles in a cube, turned in all directions, with one normal
    // for each leaf.
    fn leaf_cloud() -> (Mesh, Vec<[f32; 3]>) {
        let (mut points, mut list, mut normals) = (Vec::new(), Vec::new(), Vec::new());
        for leaf in 0..1500 {
            let random = |k: u32| (scramble(5 * leaf + k) % 10_000) as f32 / 10_000.;
            let center = [0, 1, 2].map(|k| 2. * random(k) - 1.);
            let (s, c) = (std::f32::consts::TAU * random(3)).sin_cos();
            let up = 2. * random(4) - 1.;
            let flat = (1. - up * up).sqrt();
            let (u, v) = ([-s, c, 0.], [-up * c, -up * s, flat]);
            let first = points.len() as u32;
            for i in 0..16 {
                let (x, y) = ((i % 4) as f32 / 3. - 0.5, (i / 4) as f32 / 3. - 0.5);
                let at = |k: usize| center[k] + 0.08 * x * u[k] + 0.12 * y * v[k];
                points.push([at(0), at(1), at(2), 0.]);
                normals.push([flat * c, flat * s, up]);
            }
            for i in (0..11).filter(|i| i % 4 != 3).map(|i| first + i) {
                list.extend([[i, i + 1, i + 5], [i, i + 5, i + 4]]);
            }
        }
        ((points, list), normals)
    }

    // Check bounds, errors and vertex numbers against the triangles and the original mesh.
    fn assert_growth_is_accounted_for(lod: &Lod) {
        let originals = lod.points.len() - lod.sources.len();
        let MeshletHierarchy {
            meshlets,
            bounds,
            groups,
            ..
        } = &lod.hierarchy;
        let mut most = 0f64;
        for (meshlet, bounds) in meshlets.iter().zip(bounds) {
            for v in lod.corners(meshlet).into_flattened() {
                let p = lod.points[v as usize];
                assert!(distance(p, bounds.sphere) <= f64::from(bounds.sphere[3]) * 1.000_01);
                for k in 0..3 {
                    assert!(bounds.low[k] <= p[k] && p[k] <= bounds.high[k]);
                }
                // A replaced group must cover its replacement.
                let Some(group) = groups.get(meshlet.source as usize) else {
                    continue;
                };
                assert!(distance(p, group.sphere) <= f64::from(group.sphere[3]) * 1.000_01);
                // Its error includes the whole distance from the original vertex.
                if let Some(row) = (v as usize).checked_sub(originals) {
                    let home = lod.points[lod.sources[row] as usize];
                    let moved = distance(p, home) / f64::from(group.error);
                    assert!(moved <= 1., "{moved} of the error");
                    most = most.max(moved);
                }
            }
        }
        assert!(lod.sources.iter().all(|&v| (v as usize) < originals));
        // The errors must not be far too large either.
        assert!(most > 0.3, "vertices moved by at most {most} of the error");
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn small_pieces_keep_their_area_when_asked() {
        let gpu = device();
        let (cloud, normals) = leaf_cloud();
        let needles = shoot(150);
        let smooth = smooth_normals(&needles);
        let free = MeshletLodOptions {
            growth_limit: f32::INFINITY,
            ..growing()
        };
        // The default limit may stop a step before it reaches the wanted area.
        for (name, mesh, normals, options, least) in [
            ("shoot", &needles, None, free, 0.899),
            ("limited shoot", &needles, None, growing(), 0.8),
            (
                "shoot with normals",
                &needles,
                Some(&smooth[..]),
                free,
                0.899,
            ),
            ("leaves", &cloud, None, free, 0.899),
            ("limited leaves", &cloud, None, growing(), 0.8),
            (
                "leaves with normals",
                &cloud,
                Some(&normals[..]),
                free,
                0.899,
            ),
        ] {
            let whole = area(&mesh.0, &mesh.1);
            let not_asked = MeshletLodOptions::default();
            let thin = try_build_from(&gpu, mesh, normals, None, not_asked).unwrap();
            assert!(thin.sources.is_empty());
            let full = try_build_from(&gpu, mesh, normals, None, options).unwrap();
            assert!(!full.sources.is_empty());

            // Draw one level at a time. Each keeps the area.
            let last = full.hierarchy.groups.last().unwrap().level;
            assert!(last > 3);
            for level in 1..=last {
                let seen = |group: &MeshletGroup| f64::from(group.level + 1);
                let cut = full.cut(seen, f64::from(level) + 0.5);
                let share = area(&full.points, &cut) / whole;
                println!("{name}, level {level}: {} triangles, {share:.3}", cut.len());
                assert!((least..1.01).contains(&share), "{share}");
            }
            let mut groups = full.hierarchy.groups.iter();
            assert!(options.growth_limit == 1. || groups.all(|g| g.area_left > 0.899));

            // Without the option, the coarsest level loses most of it.
            let coarsest = |lod: &Lod| lod.cut(|group| group.error.into(), 1e30);
            let rest = coarsest(&thin);
            let share = area(&mesh.0, &rest) / whole;
            println!("{name}, not asked: {} triangles, {share:.3}", rest.len());
            assert!(share < 0.5);
            // Growing must not get in the way of removing triangles.
            assert!(coarsest(&full).len() <= 128);
            assert_growth_is_accounted_for(&full);
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn growing_leaves_no_cracks() {
        let gpu = device();
        // Groups that hold needles and a part of the torus can only grow the needles.
        let needles = shoot(60);
        assert_eq!(open_edges(&needles.0, &needles.1), 0);
        let (mut points, mut list) = seamed_torus();
        let first = points.len() as u32;
        points.extend(&needles.0);
        list.extend(needles.1.iter().map(|v| v.map(|v| v + first)));
        let lod = try_build_with(&gpu, &(points, list), growing()).unwrap();
        assert!(!lod.sources.is_empty());
        assert_no_cracks(&lod.points, &lod);
        assert_growth_is_accounted_for(&lod);
    }

    // A connected surface reaches other groups or the locked vertex at every level.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_piece_with_a_locked_vertex_does_not_grow() {
        let gpu = device();
        let mesh = torus();
        let mut locks = vec![0; mesh.0.len()];
        locks[4000] = 1;
        let build = |options| try_build_from(&gpu, &mesh, None, Some(&locks), options).unwrap();
        let all = MeshletLodOptions {
            keep_area: 1.,
            ..Default::default()
        };
        let [asked, not_asked] = [build(all), build(MeshletLodOptions::default())];
        assert!(asked.sources.is_empty());
        assert!(asked.hierarchy == not_asked.hierarchy);
        assert!(asked.triangles == not_asked.triangles);
        // Some area was missing, and the last level grows without the lock.
        let groups = &asked.hierarchy.groups;
        assert!(groups.iter().any(|group| group.area_left < 0.95));
        let free = try_build_with(&gpu, &mesh, all).unwrap();
        assert!(!free.sources.is_empty());
        assert_no_cracks(&free.points, &free);
    }

    // Vertices added during growth must inherit their originals' locks, position IDs and
    // attributes so later levels preserve seams and use the right values for each vertex.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn grown_vertices_behave_like_their_originals() {
        let gpu = device();
        // Give every triangle of the needles its own vertices.
        let (smooth, mut list) = shoot(60);
        let mut points = Vec::new();
        for corner in list.as_flattened_mut() {
            points.push(smooth[*corner as usize]);
            *corner = points.len() as u32 - 1;
        }
        let free = try_build_with(&gpu, &(points, list), growing()).unwrap();
        assert!(!free.sources.is_empty());
        assert_no_cracks(&free.points, &free);

        // Create seams on the first 40 triangles of each needle. Protecting those seams in
        // permissive mode should produce the same hierarchy as strict mode.
        let (mut points, mut list) = shoot(150);
        for needle in list.chunks_mut(216) {
            for v in needle[..40].as_flattened_mut() {
                points.push(points[*v as usize]);
                *v = points.len() as u32 - 1;
            }
        }
        let seamed = (points, list);
        let build = |locks, permissive| {
            let options = MeshletLodOptions {
                permissive,
                ..growing()
            };
            try_build_from(&gpu, &seamed, None, locks, options).unwrap()
        };
        let locks = vec![2; seamed.0.len()];
        let guarded = build(Some(&locks[..]), true);
        assert!(!guarded.sources.is_empty());
        assert!(guarded.hierarchy == build(None, false).hierarchy);
        assert!(guarded.hierarchy != build(None, true).hierarchy);

        // Keep attributes constant within each leaf but vary them between leaves. Copying
        // values from the wrong leaf would make the estimated error jump.
        let (cloud, _) = leaf_cloud();
        let values: Vec<_> = (0..cloud.0.len() as u32)
            .map(|v| [0, 1, 2].map(|k| (scramble(3 * (v / 16) + k) % 40) as f32))
            .collect();
        // Find the largest error per level among groups with a coarser replacement.
        let worst = |values| {
            let lod = try_build_from(&gpu, &cloud, values, None, growing()).unwrap();
            let mut levels = Vec::new();
            for group in lod.hierarchy.groups.iter().filter(|g| g.error < f32::MAX) {
                levels.resize(levels.len().max(group.level as usize + 1), 0f32);
                let level = &mut levels[group.level as usize];
                *level = level.max(group.error);
            }
            levels
        };
        // Compare shared levels because adding attributes can change the depth by one.
        let [plain, valued] = [worst(None), worst(Some(&values[..]))];
        println!("largest errors {plain:?}, with values {valued:?}");
        let shared = plain.len().min(valued.len());
        assert!(shared > 7 && plain.len().abs_diff(valued.len()) < 2);
        assert!((valued[shared - 1] / plain[shared - 1] - 1.).abs() < 0.1);
        // Check for a spike at any level, even if the final errors agree.
        let near = |(a, b): (&f32, &f32)| a.max(*b) < 2. * a.min(*b);
        assert!(plain.iter().zip(&valued).all(near));
    }

    // The sphere around a single needle leaves no room for longer ones.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn bounds_cover_a_needle_that_outgrows_the_original() {
        let mesh = shoot(1);
        let mut options = MeshletLodOptions {
            keep_area: 1.,
            growth_limit: f32::INFINITY,
            ..Default::default()
        };
        // Small meshlets allow steps that leave too few triangles for a round needle.
        options.meshlets.max_triangles = 8;
        options.meshlets.min_triangles = 8;
        let lod = try_build_with(&device(), &mesh, options).unwrap();
        let spread = |points: &[[f32; 4]]| {
            let far = points.iter().map(|&p| distance(p, points[0]));
            far.fold(0., f64::max)
        };
        let [before, after] = [&mesh.0, &lod.points].map(|points| spread(points));
        println!("grew from {before:.4} to {after:.4}");
        assert!(after > 1.001 * before);
        assert_growth_is_accounted_for(&lod);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn the_growth_limit_bounds_each_step() {
        let gpu = device();
        let mesh = shoot(150);
        let build = |gpu: &Gpu, growth_limit| {
            let options = MeshletLodOptions {
                growth_limit,
                ..growing()
            };
            try_build_with(gpu, &mesh, options).unwrap()
        };
        // No room to grow gives the same result as not asking.
        let none = build(&gpu, 0.);
        let not_asked = try_build(&gpu, &mesh).unwrap();
        assert!(none.sources.is_empty() && none.hierarchy == not_asked.hierarchy);

        let coarsest = |lod: &Lod| area(&lod.points, &lod.cut(|g| g.error.into(), 1e30));
        let [zero, little, more] = [&none, &build(&gpu, 0.05), &build(&gpu, 1.)].map(coarsest);
        println!("coarsest areas {zero:.3}, {little:.3}, {more:.3}");
        assert!(1.2 * zero < little && 1.2 * little < more);

        // Small buffers and another run give the same result, without any limit.
        let small = device_with(wgpu::Limits {
            max_storage_buffer_binding_size: 1 << 20,
            ..Default::default()
        });
        let [a, b, c] = [&gpu, &gpu, &small].map(|gpu| build(gpu, f32::INFINITY));
        for other in [b, c] {
            assert!(a.hierarchy == other.hierarchy);
            assert!(a.vertices == other.vertices && a.triangles == other.triangles);
            assert!(a.points == other.points && a.sources == other.sources);
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn growing_refuses_bad_options_and_uncopyable_buffers() {
        let gpu = device();
        let mesh = torus();
        for (keep_area, growth_limit) in [
            (-0.1, 1.),
            (1.1, 1.),
            (f32::NAN, 1.),
            (0.9, -1.),
            (0.9, f32::NAN),
        ] {
            let options = MeshletLodOptions {
                keep_area,
                growth_limit,
                ..Default::default()
            };
            let bad = try_build_with(&gpu, &mesh, options);
            let expected = SetupError::InvalidMeshletOptions;
            assert!(matches!(bad, Err(MeshletError::Setup(error)) if error == expected));
        }

        // Only the vertex data needs to be copied, and only when pieces may grow.
        let normals = smooth_normals(&mesh);
        let locks = vec![0u32; mesh.0.len()];
        let bytes: [&[u8]; 4] = [
            bytemuck::cast_slice(&mesh.1),
            bytemuck::cast_slice(&mesh.0),
            bytemuck::cast_slice(&normals),
            bytemuck::cast_slice(&locks),
        ];
        let copied = bytes.map(|bytes| upload(&gpu, bytes));
        let fixed = bytes.map(|contents| {
            gpu.0.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                usage: wgpu::BufferUsages::STORAGE,
                contents,
            })
        });
        let names = [
            None,
            Some("positions"),
            Some("vertex attributes"),
            Some("vertex locks"),
        ];
        for (at, resource) in names.into_iter().enumerate() {
            let pick = |k: usize| if k == at { &fixed[k] } else { &copied[k] };
            let build = |options| {
                let source = MeshletLodInput {
                    mesh: MeshletInput {
                        positions: pick(1),
                        indices: pick(0),
                    },
                    attributes: Some(VertexAttributes {
                        values: pick(2),
                        weights: &[0.5; 3],
                    }),
                    locks: Some(pick(3)),
                };
                let count = mesh.1.len() as u32;
                Runtime::new(&gpu.0).build_meshlet_lod(&gpu.1, source, count, options)
            };
            let expected = resource.map(|resource| SetupError::MissingCopyUsage { resource });
            let found = match build(growing()) {
                Err(MeshletError::Setup(error)) => Some(error),
                other => other.map(|_| None).unwrap(),
            };
            assert_eq!(found, expected);
            assert!(build(MeshletLodOptions::default()).is_ok());
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn hierarchies_refuse_bad_input_and_accept_none() {
        let gpu = device();
        let (points, mut list) = torus();
        let unused = Runtime::new(&gpu.0)
            .build_meshlet_lod(
                &gpu.1,
                MeshletInput {
                    positions: &upload(&gpu, &points),
                    indices: &upload(&gpu, &list),
                }
                .into(),
                0,
                MeshletLodOptions::default(),
            )
            .unwrap();
        assert_eq!(unused.hierarchy, MeshletHierarchy::default());

        let three = try_build(&gpu, &(points.clone(), list[..3].to_vec())).unwrap();
        assert_eq!(three.hierarchy.groups.len(), 1);
        assert_eq!(three.hierarchy.groups[0].status(), MeshletGroupStatus::Root);

        list[9000][1] = points.len() as u32;
        let bad = try_build(&gpu, &(points.clone(), list.clone()));
        assert!(matches!(bad, Err(MeshletError::BadInput)));
        list[9000][1] = 0;
        let mut points = points;
        let mut normals = vec![[0., 0., 1.]; points.len()];
        normals[77][2] = f32::NAN;
        let mesh = (points.clone(), list.clone());
        let options = MeshletLodOptions::default();
        let bad = try_build_from(&gpu, &mesh, Some(&normals), None, options);
        assert!(matches!(bad, Err(MeshletError::BadInput)));
        // Supply one fewer attribute value or lock than the vertex count requires.
        let short = try_build_from(&gpu, &mesh, Some(&normals[1..]), None, options);
        assert!(matches!(short, Err(MeshletError::Setup(_))));
        let locks = vec![0; points.len() - 1];
        let short = try_build_from(&gpu, &mesh, None, Some(&locks), options);
        assert!(matches!(short, Err(MeshletError::Setup(_))));

        points[77][2] = f32::NAN;
        let bad = try_build(&gpu, &(points, list));
        assert!(matches!(bad, Err(MeshletError::BadInput)));
    }
}
