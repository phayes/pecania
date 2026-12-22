//! Builds a level-of-detail hierarchy. Each level groups meshlets, simplifies every
//! group to about half its triangles, and builds new meshlets from the result.
use super::groups::{Level, Places};
use super::meshlets::{ChunkPass, chunk_words, cut_into_chunks};
use super::simplify::job_words;
use super::{
    DEFAULT_LANES, Input, Kernel, MeshletInput, Runtime, SetupError, SimplificationInput,
    VertexAttributes, input, storage, storage_limit,
};
use crate::workgroup::lod::{Draft, assemble, enclose, raise};
use crate::workgroup::{
    Meshlet, MeshletBounds, MeshletGroup, MeshletGroupStatus, MeshletHierarchy, MeshletLodOptions,
    MeshletReport, MeshletStatus, SimplificationJob, SimplificationReport, SimplificationStop,
    WeldBy, WeldReport, WeldStatus,
};
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;
use wgpu::util::DeviceExt;

// A group that keeps more of its triangles than this is stalled.
const MOST_KEPT: f64 = 0.85;
// The build ends when a whole level loses less than this share of its triangles. Each
// level tries the stalled groups again, so a lower share costs time. A higher one
// ends too soon where a small part can still be simplified.
const LEAST_REMOVED: f64 = 0.01;
// Halving a group usually takes fewer than ten rounds.
const ROUNDS: u32 = 24;
// The lengths of the first window of the levels, in turn. Groups cannot cross the
// borders between windows, so the borders must not stay in one place.
const LEADS: [u32; 4] = [512, 256, 384, 128];
const PIECES_PER_TILE: u32 = 64;
const NONE: u32 = u32::MAX;

/// Why a hierarchy could not be built.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum MeshletLodError {
    /// The buffers or options cannot be used, or the mesh is too large for the
    /// device.
    Setup(SetupError),
    /// An index is out of range, or a position or weighted attribute is not finite
    /// or exceeds 2³⁰ in magnitude.
    BadInput,
    /// The GPU did not finish its work, for example because the device was lost.
    Device(String),
}

impl fmt::Display for MeshletLodError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Setup(error) => error.fmt(f),
            Self::BadInput => f.write_str("the mesh has an invalid index, position or attribute"),
            Self::Device(reason) => write!(f, "the GPU did not finish: {reason}"),
        }
    }
}

impl std::error::Error for MeshletLodError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Setup(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SetupError> for MeshletLodError {
    fn from(error: SetupError) -> Self {
        Self::Setup(error)
    }
}

/// The mesh to build a hierarchy from, and what to preserve. The buffers must all be
/// different, need STORAGE usage and stay unchanged.
#[derive(Clone, Copy, Debug)]
pub struct MeshletLodInput<'a> {
    /// The vertices and triangles.
    pub mesh: MeshletInput<'a>,
    /// Values to preserve besides the shape, if any. Without normals here, coarse
    /// levels can look right in outline and still be shaded wrongly. A mesh that fits
    /// in one meshlet is not simplified, so its values are not checked.
    pub attributes: Option<VertexAttributes<'a>>,
    /// One u32 per vertex, if some must keep their place: 1 to never move the vertex,
    /// 2 to keep permissive edits from breaking the seams there, 3 for both, or 0. It
    /// also applies to other vertices at the same position. A locked vertex can still
    /// disappear with all its triangles, such as when a small loose piece collapses.
    pub locks: Option<&'a wgpu::Buffer>,
}

impl<'a> From<MeshletInput<'a>> for MeshletLodInput<'a> {
    /// Preserves only the shape.
    fn from(mesh: MeshletInput<'a>) -> Self {
        Self {
            mesh,
            attributes: None,
            locks: None,
        }
    }
}

/// A finished hierarchy, in CPU memory and in storage buffers with COPY_SRC usage.
#[derive(Debug)]
pub struct MeshletLod {
    /// The tables, and the rule for choosing what to draw.
    pub hierarchy: MeshletHierarchy,
    /// The same meshlets as in `hierarchy`. This and the next three buffers hold
    /// one unused row of zeros if their table is empty.
    pub meshlets: wgpu::Buffer,
    /// One [`MeshletBounds`] per meshlet.
    pub bounds: wgpu::Buffer,
    /// One [`MeshletGroup`] per group.
    pub groups: wgpu::Buffer,
    /// One [`MeshletNode`](crate::workgroup::MeshletNode) per node.
    pub nodes: wgpu::Buffer,
    /// The vertex lists of all meshlets. Each u32 is a vertex number in the mesh.
    pub vertices: wgpu::Buffer,
    /// One u32 per triangle, as [`Meshlet::first_triangle`] describes.
    pub triangles: wgpu::Buffer,
}

impl Runtime {
    /// Builds a hierarchy of meshlets, from the original triangles to a few coarse
    /// ones. Every level uses the original vertices. The first `triangles`
    /// triangles of the index list are used.
    ///
    /// Vertices at the same position stay together, so surfaces that touch there
    /// do not come apart.
    ///
    /// This submits work to `queue` many times and waits for the results, so call
    /// it where blocking is acceptable. It does not work in a browser. The queue
    /// must belong to the device of this runtime.
    pub fn build_meshlet_lod(
        &self,
        queue: &wgpu::Queue,
        source: MeshletLodInput<'_>,
        triangles: u32,
        options: MeshletLodOptions,
    ) -> Result<MeshletLod, MeshletLodError> {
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

        // Check all inputs before any work starts.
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
        let no_locks = storage(device, "vertex locks", 4);
        let mut build = Build {
            runtime: self,
            queue,
            positions: mesh.positions,
            attributes,
            locks: locks.unwrap_or(&no_locks),
            vertices,
            options,
            meshlets: Vec::new(),
            bounds: Vec::new(),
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

// A GPU list that grows as levels are added.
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

// One row of the shader's `Piece`.
type PieceRow = [u32; 6];

// A group of one level while it is being simplified.
struct Candidate {
    members: Vec<u32>,
    // Where its triangles are in the index list of the level.
    first: u32,
    triangles: u32,
    // Sum of the lengths of the vertex lists.
    entries: u32,
}

// What simplifying a group achieved, in triangles.
struct Attempt {
    before: u32,
    left: u32,
    error: f32,
}

impl Attempt {
    // Did enough triangles go to replace the group?
    fn small(&self) -> bool {
        f64::from(self.left) <= MOST_KEPT * f64::from(self.before)
    }

    fn share(&self) -> f32 {
        self.left as f32 / self.before as f32
    }
}

struct Build<'a> {
    runtime: &'a Runtime,
    queue: &'a wgpu::Queue,
    positions: &'a wgpu::Buffer,
    attributes: Option<VertexAttributes<'a>>,
    locks: &'a wgpu::Buffer,
    vertices: u32,
    options: MeshletLodOptions,
    // All meshlets so far. Their lists are in `lists` and `packed`.
    meshlets: Vec<Meshlet>,
    bounds: Vec<MeshletBounds>,
    // The groups that were simplified, then the last ones.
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

    fn run(&mut self, source: [Input<'_>; 2], triangles: u32) -> Result<(), MeshletLodError> {
        // Number the positions, and put the triangles in an order that keeps close
        // ones together.
        let weld = self
            .runtime
            .weld(self.positions, self.vertices, WeldBy::Position)?;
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
        let places = Places {
            numbers: weld.remap(),
            vertices: self.vertices,
            count: report.vertices,
        };
        match report.status {
            WeldStatus::Welded => {}
            WeldStatus::NonFinite => return Err(MeshletLodError::BadInput),
            status => return Err(MeshletLodError::Device(format!("{status:?}"))),
        }

        let mut chunks = Vec::new();
        cut_into_chunks(0, triangles, &mut chunks);
        let sources = vec![NONE; chunks.len()];
        let mut pending: Vec<u32> = self
            .add_meshlets(&arranged, &chunks, &sources)?
            .into_iter()
            .flatten()
            .collect();
        for level in 0.. {
            if pending.len() == 1 {
                self.end(vec![(pending, 1.)], level, MeshletGroupStatus::Root);
                break;
            }
            match self.add_level(&pending, level, &places)? {
                Some(next) => pending = next,
                None => break,
            }
        }
        Ok(())
    }

    // Makes the last groups.
    fn end(&mut self, groups: Vec<(Vec<u32>, f32)>, level: u32, status: MeshletGroupStatus) {
        for (members, kept) in groups {
            self.drafts.push(Draft {
                sphere: self.sphere_around(&members),
                error: f32::MAX,
                level,
                kept,
                status,
                members,
            });
        }
    }

    // Builds the meshlets of chunks of an index list, and returns their numbers per
    // chunk. `sources` holds the group that each chunk was made from.
    fn add_meshlets(
        &mut self,
        indices: &wgpu::Buffer,
        chunks: &[[u32; 2]],
        sources: &[u32],
    ) -> Result<Vec<Range<u32>>, MeshletLodError> {
        let options = self.options.meshlets;
        // One step has a workgroup per chunk, and another one per 64 meshlets.
        let weights = chunks.iter().map(|&[_, triangles]| {
            let bounds = size_of::<MeshletBounds>() as u64;
            let rows = u64::from(options.most_meshlets(triangles));
            Weight {
                bytes: (4 * chunk_words(triangles, &options)).max(bounds * rows),
                workgroups: rows.div_ceil(DEFAULT_LANES.into()).max(1),
            }
        });
        let positions = input("positions", self.positions);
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
    ) -> Result<(), MeshletLodError> {
        const BYTES: u64 = MeshletReport::BYTES as u64;
        let mut encoder = self.encoder();
        pass.encode(&mut encoder);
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
            MeshletStatus::BadInput => return Err(MeshletLodError::BadInput),
            MeshletStatus::Resource => return Err(unfinished()),
        }

        // The rows of each chunk follow those of the one before.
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

    // Simplifies the pending meshlets and returns those of the next level, or `None`
    // after the last one.
    fn add_level(
        &mut self,
        pending: &[u32],
        level: u32,
        places: &Places<'_>,
    ) -> Result<Option<Vec<u32>>, MeshletLodError> {
        let limit = storage_limit(&self.device().limits());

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

        // Lock the positions between groups, and collect the triangles of each.
        let tags = storage(self.device(), "vertex tags", 8 * u64::from(self.vertices));
        let lock =
            self.runtime
                .lock_groups(&pass, entries, places, self.locks, &tags, DEFAULT_LANES)?;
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

        // Try again where too much is left, now with permissive edits. The first
        // attempt overwrote the triangles, so collect them again.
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
        self.replace(candidates, &kept, level, &indices)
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

    // Splits a level into groups, ordered by their first meshlet. `roots` names one
    // meshlet of the same group for each.
    fn candidates(
        &self,
        pending: &[u32],
        roots: &[u32],
    ) -> Result<Vec<Candidate>, MeshletLodError> {
        let mut places = BTreeMap::new();
        let mut candidates: Vec<Candidate> = Vec::new();
        for (&m, &root) in pending.iter().zip(roots) {
            // Output that was never written names meshlet 0 everywhere. That group
            // would be too large, unless the level fits in one group.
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
    ) -> Result<Vec<Attempt>, MeshletLodError> {
        let jobs: Vec<_> = groups
            .iter()
            .map(|group| SimplificationJob {
                first_index: 3 * group.first,
                index_count: 3 * group.triangles,
                vertices: group.entries,
                goal: group.triangles / 2,
                max_error: f32::INFINITY,
                permissive,
            })
            .collect();
        let source = SimplificationInput {
            positions: self.positions,
            tags,
            indices,
            attributes: self.attributes,
        };
        let attributes = self.attributes.map_or(0, |a| a.weights.len() as u32);
        let weights = jobs.iter().map(|job| Weight {
            bytes: 4 * job_words(job, attributes).0,
            workgroups: 1,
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
                // The indices and positions are known to be good, but not the attributes.
                if report.stop == SimplificationStop::BadInput {
                    return Err(MeshletLodError::BadInput);
                }
                if !report.usable() {
                    return Err(unfinished());
                }
                // A group that would vanish stays as it is. A part of it would leave
                // a hole.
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

    // Builds meshlets from the groups that became small enough. The meshlets of
    // stalled groups stay for the next level, where they have other neighbors.
    fn replace(
        &mut self,
        groups: Vec<Candidate>,
        attempts: &[Attempt],
        level: u32,
        indices: &wgpu::Buffer,
    ) -> Result<Option<Vec<u32>>, MeshletLodError> {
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
        let (mut chunks, mut sources) = (Vec::new(), Vec::new());
        let mut replaced = vec![false; groups.len()];
        for ((group, attempt), replaced) in groups.iter().zip(attempts).zip(&mut replaced) {
            if !attempt.small() {
                continue;
            }
            *replaced = true;
            cut_into_chunks(group.first, attempt.left, &mut chunks);
            sources.resize(chunks.len(), self.drafts.len() as u32);
            let earlier = group.members.iter().map(|&m| self.error_of(m));
            self.drafts.push(Draft {
                sphere: self.sphere_around(&group.members),
                error: attempt.error.max(raise(earlier.fold(0., f32::max))),
                level,
                kept: attempt.share(),
                status: MeshletGroupStatus::Simplified,
                members: group.members.clone(),
            });
        }
        let mut added = self
            .add_meshlets(indices, &chunks, &sources)?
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
            next.extend(range);
            while let Some((range, _)) = added.next_if(|(_, other)| *other == source) {
                next.extend(range);
            }
        }
        Ok(Some(next))
    }

    // The error of the surface that a meshlet belongs to.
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

    fn submit(
        &self,
        encoder: wgpu::CommandEncoder,
    ) -> Result<wgpu::SubmissionIndex, MeshletLodError> {
        let submission = self.queue.submit([encoder.finish()]);
        submission.ok_or_else(|| MeshletLodError::Device("submission failed".into()))
    }

    // Submits the commands, waits, and returns the first bytes of each buffer.
    fn read<const N: usize>(
        &self,
        mut encoder: wgpu::CommandEncoder,
        buffers: [(&wgpu::Buffer, u64); N],
    ) -> Result<[Vec<u8>; N], MeshletLodError> {
        let copies = buffers.map(|(buffer, bytes)| {
            let copy = self.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("meshlet readback"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(buffer, 0, &copy, 0, bytes);
            copy
        });
        let submission = self.submit(encoder)?;
        let (sender, receiver) = std::sync::mpsc::channel();
        for copy in &copies {
            let sender = sender.clone();
            copy.map_async(wgpu::MapMode::Read, .., move |result| {
                _ = sender.send(result);
            });
        }
        // If another thread polls the device, it may run the callbacks a little
        // later. Without this sender, waiting for them cannot last forever.
        drop(sender);
        let failed = |error: &dyn fmt::Display| MeshletLodError::Device(error.to_string());
        self.device()
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|error| failed(&error))?;
        for _ in 0..N {
            let mapped = receiver.recv().map_err(|error| failed(&error))?;
            mapped.map_err(|error| failed(&error))?;
        }
        let mut contents = [const { Vec::new() }; N];
        for (bytes, copy) in contents.iter_mut().zip(&copies) {
            let range = copy.get_mapped_range(..).map_err(|error| failed(&error))?;
            bytes.extend_from_slice(&range);
        }
        Ok(contents)
    }

    fn finish(self) -> Result<MeshletLod, MeshletLodError> {
        let hierarchy = assemble(&self.meshlets, &self.bounds, &self.drafts);
        if let Err(fault) = hierarchy.validate() {
            return Err(MeshletLodError::Device(format!("bad output, {fault:?}")));
        }
        // Give back the room that was not needed.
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
        Ok(MeshletLod {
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

// The GPU left an output unwritten or inconsistent.
fn unfinished() -> MeshletLodError {
    MeshletLodError::Device("incomplete output".into())
}

// What one item adds to a pass.
#[derive(Clone, Copy)]
struct Weight {
    // Size in the largest buffer.
    bytes: u64,
    // At least the workgroups in each dispatch.
    workgroups: u64,
}

// Splits items into runs that a device can handle in one pass each. An item that is
// too heavy gets its own run.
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
    use super::super::testing::{Gpu, device, device_with, read, seamed_torus, torus, upload};
    use super::*;
    use std::collections::HashMap;

    type Mesh = (Vec<[f32; 4]>, Vec<[u32; 3]>);

    struct Lod {
        hierarchy: MeshletHierarchy,
        vertices: Vec<u32>,
        triangles: Vec<u32>,
    }

    fn try_build(gpu: &Gpu, mesh: &Mesh) -> Result<Lod, MeshletLodError> {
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
    ) -> Result<Lod, MeshletLodError> {
        try_build_from(gpu, mesh, None, None, options)
    }

    fn try_build_from(
        gpu: &Gpu,
        (points, list): &Mesh,
        normals: Option<&[[f32; 3]]>,
        locks: Option<&[u32]>,
        options: MeshletLodOptions,
    ) -> Result<Lod, MeshletLodError> {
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
        ];
        let [vertices, triangles, meshlets, bounds, groups, nodes] = read(gpu, encoder, buffers);
        assert_eq!(meshlets, bytemuck::cast_slice(&lod.hierarchy.meshlets));
        assert_eq!(bounds, bytemuck::cast_slice(&lod.hierarchy.bounds));
        assert_eq!(groups, bytemuck::cast_slice(&lod.hierarchy.groups));
        assert_eq!(nodes, bytemuck::cast_slice(&lod.hierarchy.nodes));
        assert_eq!(lod.hierarchy.validate(), Ok(()));
        Ok(Lod {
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

        // The meshlets to draw, where `seen` gives the visible error of a group.
        fn drawn(&self, seen: impl Fn(&MeshletGroup) -> f64, threshold: f64) -> Vec<&Meshlet> {
            let groups = &self.hierarchy.groups;
            let drawn = |meshlet: &&Meshlet| {
                let finer = groups.get(meshlet.source as usize).map_or(0., &seen);
                finer <= threshold && seen(&groups[meshlet.group as usize]) > threshold
            };
            self.hierarchy.meshlets.iter().filter(drawn).collect()
        }

        // The same for a camera, but found by walking down the tree.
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

    // Edges between positions that are used in only one direction, or more often in
    // one direction than in the other. A closed surface has none.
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

    // Checks cuts at the same error everywhere, just below and at each error that
    // occurs, and cuts for several cameras. All must be closed surfaces.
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

    // Two sides of one triangle in separate meshlets. Simplifying would remove both,
    // and leaving only one of them would open the surface.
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

    // The sides of the cube share positions but no vertices, and three seams meet at
    // each corner. Its sides must not come apart, with or without normals.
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

        // Protecting every vertex is the same as allowing no such edits.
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

    // Without permissive edits, no vertex in the loose half may move. Its groups wait
    // beside the others, level after level.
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
        assert!(last > 3 && waited > 100);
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

        // The build ends at once, and every group says why.
        assert!(lod.hierarchy.groups.len() > 1);
        for group in &lod.hierarchy.groups {
            assert_eq!(group.level, 0);
            assert_eq!(group.status(), MeshletGroupStatus::Stalled);
            assert!(group.kept > 0.85 && group.kept <= 1., "{}", group.kept);
        }
        // All of it is drawn, however large the allowed error.
        let coarsest = lod.cut(|group| group.error.into(), 1e30);
        assert!(sorted_faces(&mesh.0, &coarsest) == sorted_faces(&mesh.0, &mesh.1));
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
        assert!(matches!(bad, Err(MeshletLodError::BadInput)));
        list[9000][1] = 0;
        let mut points = points;
        let mut normals = vec![[0., 0., 1.]; points.len()];
        normals[77][2] = f32::NAN;
        let mesh = (points.clone(), list.clone());
        let options = MeshletLodOptions::default();
        let bad = try_build_from(&gpu, &mesh, Some(&normals), None, options);
        assert!(matches!(bad, Err(MeshletLodError::BadInput)));
        // One value or lock too few for the vertices.
        let short = try_build_from(&gpu, &mesh, Some(&normals[1..]), None, options);
        assert!(matches!(short, Err(MeshletLodError::Setup(_))));
        let locks = vec![0; points.len() - 1];
        let short = try_build_from(&gpu, &mesh, None, Some(&locks), options);
        assert!(matches!(short, Err(MeshletLodError::Setup(_))));

        points[77][2] = f32::NAN;
        let bad = try_build(&gpu, &(points, list));
        assert!(matches!(bad, Err(MeshletLodError::BadInput)));
    }
}
