//! Clean GPU triangle lists and look up faces by edge, connected piece or vertex.
use super::{
    DevicePass, Input, Kernel, ReportReadback, Runtime, SetupError, binding,
    device::{Record, grid, plan_limits, plan_words},
    input, require, storage, storage_limit,
};
use crate::workgroup::{CleanReport, CornerReport, EdgeReport, PieceReport, RepeatedFaces};
use nibe_gpu::plan::{CompactOptions, CompactPlan, Dispatch, SortKey, SortOptions, SortPlan};

/// A GPU triangle list. Each row holds three `u32` vertex indices. Each entry is a corner, so
/// corner `c` belongs to row `c / 3`.
#[derive(Clone, Copy, Debug)]
pub struct IndexList<'a> {
    /// Storage buffer with 12 bytes per row and a minimum of 12 bytes even for an empty list.
    /// Three `u32::MAX` indices mark an unused row.
    pub triangles: &'a wgpu::Buffer,
    /// Total rows to process, including unused rows.
    pub faces: u32,
    /// Vertex count. Every index in a used row must be less than `vertices`.
    pub vertices: u32,
}

impl<'a> IndexList<'a> {
    // Check both the triangle binding and the size of a work buffer with `words` words per row.
    pub(super) fn check(self, limits: &wgpu::Limits, words: u64) -> Result<Input<'a>, SetupError> {
        let faces = u64::from(self.faces.max(1));
        binding("triangles", self.triangles, 12 * faces, limits)?;
        require("index list work", 4 * words * faces, storage_limit(limits))?;
        Ok(input("triangles", self.triangles))
    }
}

impl Runtime {
    /// Prepares a cleaned copy without changing the input. A face collapses if it repeats a
    /// vertex index. `repeats` controls which duplicate faces to remove. Surviving faces keep
    /// their order and the order of their corners.
    ///
    /// Cleanup compares vertex indices. To join a seam where different indices share a position,
    /// [weld](Self::weld) first and pass [WeldPass::remap](super::WeldPass::remap). Supply one
    /// `u32` per vertex (at least one word). Each replacement must be below `vertices`. The
    /// output uses the replacement indices. Encode the weld before cleanup and check both
    /// reports.
    ///
    /// Pass the output directly to [Self::edge_ring] or [Self::vertex_corners] with the original
    /// `faces` and `vertices`. Trailing rows are unused, so no count readback is needed.
    pub fn clean_triangles(
        &self,
        list: IndexList<'_>,
        remap: Option<&wgpu::Buffer>,
        repeats: RepeatedFaces,
    ) -> Result<CleanPass, SetupError> {
        let device = &self.0.device;
        let limits = device.limits();
        let IndexList {
            faces, vertices, ..
        } = list;
        let triangles = list.check(&limits, 3)?;
        let unused = storage(device, "no remap", 4);
        let remap_input = match remap {
            Some(remap) => Input::bound("remap", remap, 4 * u64::from(vertices.max(1))),
            None => input("no remap", &unused),
        };

        let rows = u64::from(faces.max(1));
        let cleaned = storage(device, "clean triangles", 12 * rows);
        let source = storage(device, "clean face sources", 4 * rows);
        let reports = storage(device, "clean report", CleanReport::BYTES as u64);
        let lanes = self.0.lanes_up_to(256, &[Kernel::CleanTriangles]);
        let options = CompactOptions {
            limits: plan_limits(&limits, lanes),
            ..Default::default()
        };
        let plan = CompactPlan::new(faces, lanes, options).map_err(SetupError::Plan)?;

        // In CleanStep, the 12 compaction words precede the cleanup settings.
        let record = |action: u32, step: &Dispatch| {
            let mut words = [0u32; 16];
            words[..12].copy_from_slice(&plan_words(plan.parameters(), step));
            let remapped = u32::from(remap.is_some());
            words[12..].copy_from_slice(&[action, repeats as u32, vertices, remapped]);
            words
        };
        // Actions 0 through 5 follow CLEAN_BEGIN through CLEAN_FINISH. Only compaction uses the
        // full plan.
        let over = |items| grid(&limits, lanes, items);
        let last = plan.dispatches().last().expect("compaction has a dispatch");
        let mut steps = vec![
            (record(0, last), over(2 * faces.max(1))),
            (record(1, last), over(faces)),
            (record(2, last), over(faces)),
        ];
        let compact = plan.dispatches().iter();
        steps.extend(compact.map(|step| (record(3, step), step.workgroups)));
        steps.push((record(4, last), over(faces)));
        steps.push((record(5, last), [1; 3]));

        let scratch = |name, bytes| Input {
            name,
            buffer: None,
            bytes,
        };
        let pass = DevicePass::from_records(
            &self.0,
            Kernel::CleanTriangles,
            lanes,
            &steps,
            [
                triangles,
                remap_input,
                scratch("face table", 8 * rows),
                scratch("face owners", 4 * rows),
                input("clean triangles", &cleaned),
                input("clean face sources", &source),
                scratch("clean workspace", plan.workspace_bytes()),
                input("clean report", &reports),
            ],
        )?;
        Ok(CleanPass {
            device: device.clone(),
            pass,
            triangles: cleaned,
            source,
            reports,
        })
    }

    /// Prepares a ring linking all faces that use each edge. No cleanup is required. An edge can
    /// have any number of faces. Faces with a repeated index contribute no edges.
    ///
    /// Edges match by vertex index. To connect faces across a seam with separate indices at the
    /// same position, run [Self::clean_triangles] with a weld remap first.
    pub fn edge_ring(&self, list: IndexList<'_>) -> Result<EdgeRingPass, SetupError> {
        let device = &self.0.device;
        let limits = device.limits();
        let IndexList {
            faces, vertices, ..
        } = list;
        let triangles = list.check(&limits, 6)?;
        let rows = u64::from(faces.max(1));
        let ring = storage(device, "edge ring", 12 * rows);
        let reports = storage(device, "edge report", EdgeReport::BYTES as u64);
        let lanes = self.0.lanes_up_to(256, &[Kernel::EdgeRing]);

        // EdgeStep actions 0 through 3 clear the tables, insert corners, close rings and finish
        // the report.
        let step = |action| [action, faces, vertices, 0];
        let over = |items| grid(&limits, lanes, items);
        let steps = [
            (step(0), over(6 * faces.max(1))),
            (step(1), over(3 * faces)),
            (step(2), over(3 * faces)),
            (step(3), [1; 3]),
        ];
        let scratch = |name| Input {
            name,
            buffer: None,
            bytes: 24 * rows,
        };
        let pass = DevicePass::from_records(
            &self.0,
            Kernel::EdgeRing,
            lanes,
            &steps,
            [
                triangles,
                scratch("edge table"),
                scratch("edge tails"),
                input("edge ring", &ring),
                input("edge report", &reports),
            ],
        )?;
        Ok(EdgeRingPass {
            runtime: self.clone(),
            pass,
            triangles: list.triangles.clone(),
            faces,
            ring,
            reports,
        })
    }

    /// Prepares a list of corner indices for each vertex without requiring cleanup. Every
    /// occurrence counts, even if a triangle repeats a vertex. There is no limit on faces per
    /// vertex beyond buffer capacity.
    pub fn vertex_corners(&self, list: IndexList<'_>) -> Result<VertexCornersPass, SetupError> {
        let device = &self.0.device;
        let limits = device.limits();
        let IndexList {
            faces, vertices, ..
        } = list;
        let triangles = list.check(&limits, 3)?;
        let starts = 4 * (u64::from(vertices) + 1);
        require("vertex starts", starts, storage_limit(&limits))?;
        let rows = u64::from(faces.max(1));
        let corners = storage(device, "vertex corners", 12 * rows);
        let first = storage(device, "vertex starts", starts);
        let reports = storage(device, "corner report", CornerReport::BYTES as u64);
        let lanes = self.0.lanes_up_to(256, &[Kernel::VertexCorners]);

        // CornerStep actions 0 and 1 initialize and validate. Action 2 reads the sorted corners.
        let inputs = [
            triangles,
            input("vertex corners", &corners),
            input("vertex starts", &first),
            input("corner report", &reports),
        ];
        let run = |steps: &[Record<4>]| {
            DevicePass::from_records(&self.0, Kernel::VertexCorners, lanes, steps, inputs)
        };
        let step = |action| [action, faces, vertices, 0];
        let begin = (step(0), [1; 3]);
        let find = (step(2), grid(&limits, lanes, vertices + 1));
        let passes = if faces == 0 {
            vec![run(&[begin, find])?]
        } else {
            vec![
                run(&[begin, (step(1), grid(&limits, lanes, faces))])?,
                self.sort_corners(list, &corners)?,
                run(&[find])?,
            ]
        };
        Ok(VertexCornersPass {
            device: device.clone(),
            passes,
            first,
            corners,
            reports,
        })
    }

    /// Prepares a pass that writes corner indices to `order`, sorted by vertex index and then by
    /// corner index. Unused rows sort last.
    fn sort_corners(
        &self,
        list: IndexList<'_>,
        order: &wgpu::Buffer,
    ) -> Result<DevicePass, SetupError> {
        let limits = self.0.device.limits();
        let lanes = self.0.lanes_up_to(256, &[Kernel::SortIndices]);
        // With enough bits for `vertices`, the all-ones key sorts after every valid index.
        let column = SortKey {
            offset: 0,
            bits: (u32::BITS - list.vertices.leading_zeros()).max(1),
        };
        let options = SortOptions {
            keys: &[column],
            limits: plan_limits(&limits, lanes),
            ..Default::default()
        };
        let plan = SortPlan::new(3 * list.faces, lanes, options).map_err(SetupError::Plan)?;
        DevicePass::prepare(
            &self.0,
            Kernel::SortIndices,
            plan.lanes(),
            plan.parameters(),
            plan.dispatches(),
            [
                input("triangles", list.triangles),
                input("sorted corners", order),
                Input {
                    name: "sort workspace",
                    buffer: None,
                    bytes: plan.workspace_bytes(),
                },
            ],
        )
    }
}

/// Copies the surviving triangles and their input row numbers. Each run overwrites both buffers
/// and the report.
#[derive(Debug)]
#[must_use = "encode the pass before using the new list"]
pub struct CleanPass {
    device: wgpu::Device,
    pass: DevicePass,
    triangles: wgpu::Buffer,
    source: wgpu::Buffer,
    reports: wgpu::Buffer,
}

impl CleanPass {
    /// Records the cleanup commands in `encoder`.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }
    /// Returns three `u32` indices per input row. The first `kept` rows hold the result. All
    /// later indices are `u32::MAX`. An out-of-range vertex or a duplicate search failure leaves
    /// every row unused.
    pub fn triangles(&self) -> &wgpu::Buffer {
        &self.triangles
    }
    /// Returns one `u32` per row. `source[i]` identifies the original row of cleaned triangle
    /// `i`. Unused entries contain `u32::MAX`.
    pub fn source(&self) -> &wgpu::Buffer {
        &self.source
    }
    /// Returns one [CleanReport]. Use the outputs only if the status is `Ready`.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Prepares an asynchronous report copy. Record the copy after encoding this pass.
    pub fn prepare_readback(&self) -> Result<ReportReadback<CleanReport>, SetupError> {
        ReportReadback::for_rows(&self.device, &self.reports, 1)
    }
}

/// Builds a ring for each edge. Each run overwrites the ring and its report.
///
/// Corner `c` starts an edge on face `c / 3`. The edge ends at the next corner of that face,
/// wrapping from the third corner to the first.
#[derive(Debug)]
#[must_use = "encode the pass before using the ring"]
pub struct EdgeRingPass {
    runtime: Runtime,
    pass: DevicePass,
    triangles: wgpu::Buffer,
    faces: u32,
    ring: wgpu::Buffer,
    reports: wgpu::Buffer,
}

impl EdgeRingPass {
    /// Records the commands that build and count edge rings.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }
    /// Returns one `u32` per corner. Follow `ring[c]` to visit each face on the edge once and
    /// return to `c`. Border corners link to themselves, as do corners of collapsed faces and
    /// unused rows. With three or more faces on an edge, the order can change between runs. In
    /// WESL, `topology::edge_ring::edge_across` returns a neighbor only for two faces that
    /// traverse the edge in opposite directions.
    pub fn ring(&self) -> &wgpu::Buffer {
        &self.ring
    }
    /// Returns one [EdgeReport]. Use the outputs only if the status is `Ready`.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Prepares an asynchronous report copy. Record the copy after encoding this pass.
    pub fn prepare_readback(&self) -> Result<ReportReadback<EdgeReport>, SetupError> {
        ReportReadback::for_rows(&self.runtime.0.device, &self.reports, 1)
    }

    /// Prepares labels for groups of faces connected by shared edges. All faces on an edge
    /// connect regardless of winding. A shared vertex alone does not connect faces. Encode the
    /// labeling pass after the ring and before changing the triangles.
    pub fn components(&self) -> Result<FaceComponentsPass, SetupError> {
        let defaults = &self.runtime.0;
        let device = &defaults.device;
        let limits = device.limits();
        let faces = self.faces;
        let rows = u64::from(faces.max(1));
        let labels = storage(device, "piece labels", 4 * rows);
        let lowest = storage(device, "lowest faces", 4 * rows);
        let reports = storage(device, "piece report", PieceReport::BYTES as u64);
        let lanes = defaults.lanes_up_to(256, &[Kernel::FaceComponents]);
        let options = CompactOptions {
            limits: plan_limits(&limits, lanes),
            ..Default::default()
        };
        let plan = CompactPlan::new(faces, lanes, options).map_err(SetupError::Plan)?;

        // In PieceStep, the action and row count follow the 12 compaction words.
        let record = |action: u32, step: &Dispatch| {
            let mut words = [0u32; 16];
            words[..12].copy_from_slice(&plan_words(plan.parameters(), step));
            words[12..14].copy_from_slice(&[action, faces]);
            words
        };
        // Actions 0 through 5 follow PIECE_BEGIN through PIECE_FINISH. Repeat action 2 three
        // times to shorten even the longest parent chains.
        let over = |items| grid(&limits, lanes, items);
        let last = plan.dispatches().last().expect("compaction has a dispatch");
        let mut steps = vec![
            (record(0, last), over(faces + 1)),
            (record(1, last), over(3 * faces)),
        ];
        steps.extend([(record(2, last), over(faces)); 3]);
        steps.push((record(3, last), over(faces)));
        let compact = plan.dispatches().iter();
        steps.extend(compact.map(|step| (record(4, step), step.workgroups)));
        steps.push((record(5, last), over(faces)));

        let scratch = |name, bytes| Input {
            name,
            buffer: None,
            bytes,
        };
        let pass = DevicePass::from_records(
            defaults,
            Kernel::FaceComponents,
            lanes,
            &steps,
            [
                input("triangles", &self.triangles),
                input("edge ring", &self.ring),
                input("edge report", &self.reports),
                scratch("piece parents", 4 * (u64::from(faces) + 1)),
                input("piece labels", &labels),
                input("lowest faces", &lowest),
                scratch("piece workspace", plan.workspace_bytes()),
                input("piece report", &reports),
            ],
        )?;
        Ok(FaceComponentsPass {
            device: device.clone(),
            pass,
            labels,
            lowest,
            reports,
        })
    }
}

/// Assigns one number to each connected piece. Each run overwrites the labels, lowest face
/// indices and report.
#[derive(Debug)]
#[must_use = "encode the pass before using the labels"]
pub struct FaceComponentsPass {
    device: wgpu::Device,
    pass: DevicePass,
    labels: wgpu::Buffer,
    lowest: wgpu::Buffer,
    reports: wgpu::Buffer,
}

impl FaceComponentsPass {
    /// Records the labeling commands. Encode the edge ring first using the same triangles.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }
    /// Returns one `u32` per row. Unused rows get `u32::MAX`. Piece numbers start at zero in
    /// order of each piece's first input row, independent of ring order.
    pub fn labels(&self) -> &wgpu::Buffer {
        &self.labels
    }
    /// Returns a buffer with room for one `u32` per row. For piece `p`, `lowest[p]` is its
    /// smallest face index. Read only the first [PieceReport::pieces] entries.
    pub fn lowest(&self) -> &wgpu::Buffer {
        &self.lowest
    }
    /// Returns one [PieceReport]. Use the outputs only if the status is `Ready`.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Prepares an asynchronous report copy. Record the copy after encoding this pass.
    pub fn prepare_readback(&self) -> Result<ReportReadback<PieceReport>, SetupError> {
        ReportReadback::for_rows(&self.device, &self.reports, 1)
    }
}

/// Lists corners by vertex index. Each run replaces the offsets, corner lists and report.
///
/// For vertex `v`, read the slice `first[v]..first[v + 1]` of [Self::corners]. Corner indices
/// increase within each slice. Divide each index by three to get its face.
#[derive(Debug)]
#[must_use = "encode the pass before using the lists"]
pub struct VertexCornersPass {
    device: wgpu::Device,
    passes: Vec<DevicePass>,
    first: wgpu::Buffer,
    corners: wgpu::Buffer,
    reports: wgpu::Buffer,
}

impl VertexCornersPass {
    /// Records the commands that validate, sort and group corners.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.passes.iter().for_each(|pass| pass.encode(encoder));
    }
    /// Returns `vertices + 1` offsets of type `u32`. Equal consecutive offsets mean the vertex
    /// has no corners. The final offset counts all corners in used rows.
    pub fn first(&self) -> &wgpu::Buffer {
        &self.first
    }
    /// Returns three `u32` corner indices per input row, grouped by vertex. Entries starting at
    /// `first[vertices]` come from unused rows.
    pub fn corners(&self) -> &wgpu::Buffer {
        &self.corners
    }
    /// Returns one [CornerReport]. Use the outputs only if the status is `Ready`.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Prepares an asynchronous report copy. Record the copy after encoding this pass.
    pub fn prepare_readback(&self) -> Result<ReportReadback<CornerReport>, SetupError> {
        ReportReadback::for_rows(&self.device, &self.reports, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{
        Face, Gpu, NONE, UNUSED, bound, collapsed, device, device_with, encode_after_others, read,
        seamed_torus, tangle, torus, upload,
    };
    use super::*;
    use crate::workgroup::{IndexListStatus, WeldBy, WeldReport, WeldStatus};
    use std::collections::{BTreeMap, HashMap};

    fn words(bytes: &[u8]) -> Vec<u32> {
        bytemuck::pod_collect_to_vec(bytes)
    }

    /// Identifies each ring by its smallest corner index. Returns `None` for an invalid link or a
    /// walk that fails to close.
    fn edge_of_each_corner(ring: &[u32]) -> Option<Vec<u32>> {
        let mut edges = vec![NONE; ring.len()];
        for start in 0..ring.len() as u32 {
            let mut at = start;
            while *edges.get(at as usize)? == NONE {
                edges[at as usize] = start;
                at = ring[at as usize];
            }
            // A previously visited start skips the loop. A new walk must close at its own start.
            if at != start {
                return None;
            }
        }
        Some(edges)
    }

    /// Builds disconnected strips of up to `length` triangles. Store triangle `i` at `order(i)`.
    fn strips(faces: u32, length: u32, order: impl Fn(u32) -> u32) -> (Vec<Face>, u32) {
        let mut list = vec![UNUSED; faces as usize];
        for i in 0..faces {
            let first = i + 2 * (i / length);
            let turned = i % length % 2;
            list[order(i) as usize] = [first + turned, first + 1 - turned, first + 2];
        }
        (list, faces + 2 * faces.div_ceil(length))
    }

    #[derive(Debug, PartialEq)]
    struct Links {
        ring: Vec<u32>,
        /// Counts in EdgeReport order, from used faces through crowded edges.
        counts: [u32; 6],
        labels: Vec<u32>,
        lowest: Vec<u32>,
        first: Vec<u32>,
        corners: Vec<u32>,
    }

    /// Computes reference results on the CPU by grouping corners and walking connected faces.
    fn expected(list: &[Face], vertices: u32) -> Links {
        let mut edges: BTreeMap<[u32; 2], Vec<u32>> = BTreeMap::new();
        let mut around = vec![Vec::new(); vertices as usize];
        for (face, &v) in (0..).zip(list) {
            for k in 0..3 {
                if v == UNUSED {
                    continue;
                }
                let (a, b) = (v[k as usize], v[(k as usize + 1) % 3]);
                around[a as usize].push(3 * face + k);
                if !collapsed(v) {
                    let shared = edges.entry([a.min(b), a.max(b)]).or_default();
                    shared.push(3 * face + k);
                }
            }
        }

        // Close each group of corners into a ring and count the edge once by type.
        let live = list.iter().filter(|&&v| v != UNUSED).count() as u32;
        let mut counts = [live, edges.len() as u32, 0, 0, 0, 0];
        let mut ring: Vec<u32> = (0..3 * list.len() as u32).collect();
        for shared in edges.values() {
            for (i, &corner) in shared.iter().enumerate() {
                ring[corner as usize] = shared[(i + 1) % shared.len()];
            }
            let start = |corner: u32| list[corner as usize / 3][corner as usize % 3];
            let kind = match shared[..] {
                [_] => 2,
                [a, b] if start(a) != start(b) => 3,
                [_, _] => 4,
                _ => 5,
            };
            counts[kind] += 1;
        }

        // Visit faces in row order so the first face reached in each piece has its lowest index.
        let mut labels = vec![NONE; list.len()];
        let mut lowest = Vec::new();
        for face in 0..list.len() {
            if list[face] == UNUSED || labels[face] != NONE {
                continue;
            }
            let piece = lowest.len() as u32;
            lowest.push(face as u32);
            labels[face] = piece;
            let mut open = vec![face];
            while let Some(at) = open.pop() {
                for &corner in &ring[3 * at..3 * at + 3] {
                    let next = corner as usize / 3;
                    if labels[next] == NONE {
                        labels[next] = piece;
                        open.push(next);
                    }
                }
            }
        }

        let mut first = vec![0];
        for corners in &around {
            first.push(first.last().unwrap() + corners.len() as u32);
        }
        Links {
            ring,
            counts,
            labels,
            lowest,
            first,
            corners: around.concat(),
        }
    }

    type Reports = (EdgeReport, PieceReport, CornerReport);

    /// Runs all three passes in reused buffers and trims unused entries.
    fn link(gpu: &Gpu, list: &[Face], vertices: u32) -> (Reports, Links) {
        let runtime = Runtime::new(&gpu.0);
        let target = bound(gpu, list);
        let source = IndexList {
            triangles: &target,
            faces: list.len() as u32,
            vertices,
        };
        let ring = runtime.edge_ring(source).unwrap();
        let pieces = ring.components().unwrap();
        let around = runtime.vertex_corners(source).unwrap();
        let encoder = encode_after_others(gpu, list, &target, |encoder| {
            ring.encode(encoder);
            pieces.encode(encoder);
            around.encode(encoder);
        });

        let outputs = [
            ring.reports(),
            pieces.reports(),
            around.reports(),
            ring.ring(),
            pieces.labels(),
            pieces.lowest(),
            around.first(),
            around.corners(),
        ];
        let [edges, piece, corner, ring, labels, lowest, first, corners] =
            read(gpu, encoder, outputs);
        let edges = EdgeReport::from_bytes(&edges).unwrap();
        let piece = PieceReport::from_bytes(&piece).unwrap();
        let corner = CornerReport::from_bytes(&corner).unwrap();
        let cut = |bytes: &[u8], len: usize| words(bytes)[..len].to_vec();
        let links = Links {
            ring: cut(&ring, 3 * list.len()),
            counts: [
                edges.faces,
                edges.edges,
                edges.borders,
                edges.pairs,
                edges.flipped,
                edges.crowded,
            ],
            labels: cut(&labels, list.len()),
            lowest: cut(&lowest, piece.pieces as usize),
            first: words(&first),
            corners: cut(&corners, corner.corners as usize),
        };
        ((edges, piece, corner), links)
    }

    fn check_links(gpu: &Gpu, list: &[Face], vertices: u32, context: &str) -> Links {
        let (reports, links) = link(gpu, list, vertices);
        let statuses = [reports.0.status, reports.1.status, reports.2.status];
        assert_eq!(statuses, [IndexListStatus::Ready; 3], "{context}");
        let answer = expected(list, vertices);
        // Check fields separately to keep failure messages small.
        assert_eq!(links.counts, answer.counts, "{context}");
        // Compare ring membership because three or more faces can appear in any cyclic order.
        let edges = edge_of_each_corner(&links.ring).expect("every ring closes");
        assert!(
            Some(edges) == edge_of_each_corner(&answer.ring),
            "ring: {context}"
        );
        assert!(links.labels == answer.labels, "labels: {context}");
        assert!(links.lowest == answer.lowest, "lowest: {context}");
        assert!(links.first == answer.first, "first: {context}");
        assert!(links.corners == answer.corners, "corners: {context}");
        links
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn links_match_a_cpu_search() {
        let gpu = device();
        for (faces, vertices) in [
            (0, 0),
            (0, 9),
            (1, 3),
            (6, 1),
            (257, 7),
            (5_000, 40),
            (30_000, 30_000),
            (200_000, 65_537),
        ] {
            let list = tangle(faces, vertices.max(1));
            let context = format!("{faces} faces, {vertices} vertices");
            check_links(&gpu, &list, vertices, &context);
        }
    }

    // Force the dispatch to span several rows of workgroups. Check that indexing still works as
    // the maximum workgroup size drops from 256 lanes to 64.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn narrow_dispatches_match_a_cpu_search() {
        for (lanes, groups) in [(256, 8), (128, 16), (64, 32)] {
            let gpu = device_with(wgpu::Limits {
                max_compute_workgroups_per_dimension: groups,
                max_compute_invocations_per_workgroup: lanes,
                max_compute_workgroup_size_x: lanes,
                ..Default::default()
            });
            let list = tangle(2_500, 900);
            check_links(&gpu, &list, 900, &format!("{lanes} lanes"));
            for repeats in REPEATS {
                check_clean(&gpu, &list, 900, None, repeats);
            }
        }
    }

    // Changing the order of a long strip can change the search depth but must preserve
    // connectivity.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn long_strips_join_in_any_face_order() {
        let gpu = device();
        const FACES: u32 = 1 << 18;
        for length in [FACES, 1_000] {
            type Order = (&'static str, fn(u32) -> u32);
            let orders: [Order; 4] = [
                ("rising", |i| i),
                ("falling", |i| FACES - 1 - i),
                ("shuffled", |i| i.wrapping_mul(0x9e37_79b1) % FACES),
                ("halves", |i| i / 2 + i % 2 * (FACES / 2)),
            ];
            for (name, order) in orders {
                let (list, vertices) = strips(FACES, length, order);
                let context = format!("{name} strips of {length}");
                let links = check_links(&gpu, &list, vertices, &context);
                assert_eq!(links.lowest.len() as u32, FACES.div_ceil(length));
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn one_edge_and_one_vertex_can_have_every_face() {
        let gpu = device();
        // The triangles share edge 0–1 like pages along the spine of a book.
        let book: Vec<_> = (0..90_000).map(|i| [0, 1, i + 2]).collect();
        let links = check_links(&gpu, &book, 90_002, "book");
        assert_eq!(links.counts, [90_000, 180_001, 180_000, 0, 0, 1]);
        assert_eq!(links.lowest, [0]);

        // Sharing only the center vertex leaves each triangle in its own piece.
        let star: Vec<_> = (0..90_000).map(|i| [0, 2 * i + 1, 2 * i + 2]).collect();
        let links = check_links(&gpu, &star, 180_001, "star");
        assert_eq!(links.lowest.len(), 90_000);
        assert_eq!(links.first[1], 90_000);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn known_shapes_have_known_edges() {
        let gpu = device();
        let solid = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        let ((edges, ..), links) = link(&gpu, &solid, 4);
        assert_eq!(links.counts, [4, 6, 0, 6, 0, 0]);
        assert!(edges.is_closed());

        // Reversing one triangle makes all three edges disagree with their neighbors.
        let mut turned = solid;
        turned[2].swap(0, 1);
        let ((edges, ..), links) = link(&gpu, &turned, 4);
        assert_eq!(links.counts, [4, 6, 0, 3, 3, 0]);
        assert!(!edges.is_closed());
        assert_eq!(links.lowest, [0]);

        // These five triangles form a Möbius strip, so no choice of winding makes every pair
        // consistent.
        let strip: Vec<_> = (0..5).map(|i| [i, (i + 1) % 5, (i + 2) % 5]).collect();
        let (_, links) = link(&gpu, &strip, 5);
        assert_eq!(links.counts, [5, 10, 5, 0, 5, 0]);
    }

    // Shift the same mesh into different parts of a larger vertex array. Edges must still match
    // when many of them compete for nearby table slots.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_mesh_can_use_a_small_part_of_its_vertices() {
        let gpu = device();
        let (points, list) = torus();
        let used = points.len() as u32;
        for (first, vertices) in [(0, 6 * used), (3 * used, 4 * used), (70_000, 5_000_000)] {
            let moved: Vec<_> = list.iter().map(|v| v.map(|v| v + first)).collect();
            let links = check_links(&gpu, &moved, vertices, &format!("{used} of {vertices}"));
            assert_eq!(links.counts[1], links.counts[3]);
        }

        // Give each triangle its own vertices, then merge equal positions. The remapped triangles
        // use only the beginning of the original vertex range.
        let soup: Vec<_> = list
            .as_flattened()
            .iter()
            .map(|&v| points[v as usize])
            .collect();
        let vertices = soup.len() as u32;
        let rows: Vec<Face> = (0..vertices / 3)
            .map(|f| [3 * f, 3 * f + 1, 3 * f + 2])
            .collect();
        let runtime = Runtime::new(&gpu.0);
        let weld = runtime
            .weld(&upload(&gpu, &soup), vertices, WeldBy::Position)
            .unwrap();
        let source = IndexList {
            triangles: &upload(&gpu, &rows),
            faces: rows.len() as u32,
            vertices,
        };
        let clean = runtime
            .clean_triangles(source, Some(weld.remap()), RepeatedFaces::SameWinding)
            .unwrap();
        let triangles = clean.triangles();
        let ring = runtime
            .edge_ring(IndexList {
                triangles,
                ..source
            })
            .unwrap();
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        weld.encode(&mut encoder);
        clean.encode(&mut encoder);
        ring.encode(&mut encoder);
        let [report] = read(&gpu, encoder, [ring.reports()]);
        let report = EdgeReport::from_bytes(&report).unwrap();
        assert!(report.is_closed(), "{report:?}");
        assert_eq!(report.edges, vertices / 2);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn the_first_face_with_a_bad_vertex_is_reported() {
        let gpu = device();
        let mut list = tangle(20_000, 500);
        list[19_000] = [3, 500, 4];
        list[7_123] = [1, 2, NONE];
        let bad = IndexListStatus::VertexOutOfRange { face: 7_123 };
        let ((edges, pieces, corners), links) = link(&gpu, &list, 500);
        assert_eq!((edges.status, corners.status), (bad, bad));
        assert_eq!((links.counts, corners.corners), ([0; 6], 0));
        assert_eq!(pieces.status, IndexListStatus::InvalidInput);

        for repeats in REPEATS {
            let (report, cleaned, source) = clean(&gpu, &list, 500, None, repeats);
            assert_eq!((report.status, report.faces, report.kept), (bad, 0, 0));
            assert!(cleaned.iter().all(|&v| v == UNUSED));
            assert!(source.iter().all(|&row| row == NONE));
        }

        // Only remapped indices 2 and 5 are invalid. The first affected row is row 2.
        let list = [[0, 1, 3], [3, 4, 0], [4, 5, 0], [0, 1, 2]];
        let remap = [0, 1, 6, 3, 4, NONE];
        let (report, cleaned, _) = clean(&gpu, &list, 6, Some(&remap), RepeatedFaces::Keep);
        let bad = IndexListStatus::VertexOutOfRange { face: 2 };
        assert_eq!((report.status, report.kept), (bad, 0));
        assert_eq!(cleaned, [UNUSED; 4]);
    }

    const REPEATS: [RepeatedFaces; 3] = [
        RepeatedFaces::Keep,
        RepeatedFaces::SameWinding,
        RepeatedFaces::AnyWinding,
    ];

    fn clean(
        gpu: &Gpu,
        list: &[Face],
        vertices: u32,
        remap: Option<&[u32]>,
        repeats: RepeatedFaces,
    ) -> (CleanReport, Vec<Face>, Vec<u32>) {
        let target = bound(gpu, list);
        let source = IndexList {
            triangles: &target,
            faces: list.len() as u32,
            vertices,
        };
        let remap = remap.map(|remap| upload(gpu, remap));
        let pass = Runtime::new(&gpu.0)
            .clean_triangles(source, remap.as_ref(), repeats)
            .unwrap();
        let encoder = encode_after_others(gpu, list, &target, |encoder| pass.encode(encoder));
        let outputs = [pass.reports(), pass.triangles(), pass.source()];
        let [report, cleaned, source] = read(gpu, encoder, outputs);
        let mut cleaned: Vec<Face> = bytemuck::pod_collect_to_vec(&cleaned);
        cleaned.truncate(list.len());
        let mut source = words(&source);
        source.truncate(list.len());
        (CleanReport::from_bytes(&report).unwrap(), cleaned, source)
    }

    /// Checks the GPU result against a CPU scan in input order and returns the GPU report.
    fn check_clean(
        gpu: &Gpu,
        list: &[Face],
        vertices: u32,
        remap: Option<&[u32]>,
        repeats: RepeatedFaces,
    ) -> CleanReport {
        let mut seen = HashMap::new();
        let (mut kept, mut from) = (Vec::new(), Vec::new());
        let mut counts = [0; 3];
        for (row, &face) in (0..).zip(list) {
            if face == UNUSED {
                continue;
            }
            counts[0] += 1;
            let face = face.map(|v| remap.map_or(v, |remap| remap[v as usize]));
            if collapsed(face) {
                counts[1] += 1;
                continue;
            }
            // Try all rotations and, if winding is irrelevant, their reversals.
            let [a, b, c] = face;
            let turns = [[a, b, c], [b, c, a], [c, a, b]];
            let mirrored = [[a, c, b], [c, b, a], [b, a, c]];
            let repeat = match repeats {
                RepeatedFaces::Keep => false,
                RepeatedFaces::SameWinding => turns.iter().any(|v| seen.contains_key(v)),
                RepeatedFaces::AnyWinding => {
                    turns.iter().chain(&mirrored).any(|v| seen.contains_key(v))
                }
            };
            if repeat {
                counts[2] += 1;
                continue;
            }
            seen.insert(face, row);
            kept.push(face);
            from.push(row);
        }

        let (report, cleaned, source) = clean(gpu, list, vertices, remap, repeats);
        let context = format!("{} faces, {vertices} vertices, {repeats:?}", list.len());
        assert_eq!(report.status, IndexListStatus::Ready, "{context}");
        assert_eq!(
            [report.faces, report.collapsed, report.repeated],
            counts,
            "{context}"
        );
        assert_eq!(report.kept as usize, kept.len(), "{context}");
        kept.resize(list.len(), UNUSED);
        from.resize(list.len(), NONE);
        assert!(cleaned == kept, "triangles: {context}");
        assert!(source == from, "source: {context}");
        report
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn cleanup_matches_a_cpu_search() {
        let gpu = device();
        for (faces, vertices) in [
            (0, 0),
            (1, 3),
            (6, 1),
            (257, 7),
            (5_000, 12),
            (30_000, 30_000),
            (200_000, 65_537),
        ] {
            let list = tangle(faces, vertices.max(1));
            // Map the second half of the vertex indices onto the first half.
            let half = vertices.div_ceil(2).max(1);
            let remap: Vec<_> = (0..vertices.max(1)).map(|v| v % half).collect();
            for repeats in REPEATS {
                let plain = check_clean(&gpu, &list, vertices, None, repeats);
                let joined = check_clean(&gpu, &list, vertices, Some(&remap), repeats);
                if faces >= 5_000 {
                    assert!(plain.collapsed < joined.collapsed);
                    assert_eq!(repeats != RepeatedFaces::Keep, plain.repeated > 0);
                }
            }
        }
    }

    // Queue all passes without reading back results between welding and seam closure.
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_welded_seam_closes_without_a_readback() {
        let gpu = device();
        let (points, mut list) = seamed_torus();
        let faces = list.len() as u32;
        let edges = 3 * faces / 2;
        let vertices = points.len() as u32;
        let ((open, ..), _) = link(&gpu, &list, vertices);
        assert_eq!((open.status, open.borders), (IndexListStatus::Ready, 144));

        // Include a duplicate and a triangle whose two seam vertices become one after welding.
        let moved = torus().0.len() as u32;
        list.push(list[40]);
        list.push([0, moved, 1]);
        let rows = list.len() as u32;
        let runtime = Runtime::new(&gpu.0);
        let weld = runtime
            .weld(&upload(&gpu, &points), vertices, WeldBy::Position)
            .unwrap();
        let source = IndexList {
            triangles: &upload(&gpu, &list),
            faces: rows,
            vertices,
        };
        let clean = runtime
            .clean_triangles(source, Some(weld.remap()), RepeatedFaces::SameWinding)
            .unwrap();
        let ring = runtime
            .edge_ring(IndexList {
                triangles: clean.triangles(),
                ..source
            })
            .unwrap();
        let pieces = ring.components().unwrap();
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        weld.encode(&mut encoder);
        clean.encode(&mut encoder);
        ring.encode(&mut encoder);
        pieces.encode(&mut encoder);

        let outputs = [
            weld.reports(),
            clean.reports(),
            ring.reports(),
            pieces.reports(),
        ];
        let [welded, cleaned, linked, piece] = read(&gpu, encoder, outputs);
        let welded = WeldReport::from_bytes(&welded).unwrap();
        assert_eq!(
            (welded.status, welded.vertices),
            (WeldStatus::Welded, moved)
        );
        let cleaned = CleanReport::from_bytes(&cleaned).unwrap();
        assert_eq!((cleaned.collapsed, cleaned.repeated), (1, 1));
        let linked = EdgeReport::from_bytes(&linked).unwrap();
        assert_eq!((linked.faces, linked.edges), (faces, edges));
        assert!(linked.is_closed());
        assert_eq!(PieceReport::from_bytes(&piece).unwrap().pieces, 1);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn short_buffers_are_refused() {
        let gpu = device();
        let runtime = Runtime::new(&gpu.0);
        let source = IndexList {
            triangles: &upload(&gpu, &[[0u32, 1, 2]; 3]),
            faces: 4,
            vertices: 3,
        };
        assert!(runtime.edge_ring(source).is_err());
        assert!(runtime.vertex_corners(source).is_err());
        let clean = |list, remap: &[u32]| {
            let remap = upload(&gpu, remap);
            runtime.clean_triangles(list, Some(&remap), RepeatedFaces::Keep)
        };
        assert!(clean(source, &[0, 1, 2]).is_err());
        let fits = IndexList { faces: 3, ..source };
        assert!(clean(fits, &[0, 1]).is_err());
        assert!(clean(fits, &[0, 1, 2]).is_ok());
    }
}
