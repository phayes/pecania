//! Plan one indexed operation before allocating a reusable subdivision.
use super::super::{
    IndexedMesh, Input, ReportPass, SetupError, Stage, boolean::Output, input, params,
};
use super::{BooleanOptions, BooleanPolicy, BooleanTriangulation, Intersections, PairJob, storage};
use crate::workgroup::{BooleanOp, BooleanReport};

/// Indexed output and the donor triangles used by its origins. The
/// underlying mesh has the same readback, capture and validation methods
/// as a mesh built from a prepared pair. No classification is retained.
#[derive(Debug)]
#[must_use = "inspect the Boolean reports before consuming any output"]
pub struct BooleanResult {
    mesh: IndexedMesh,
    faces: wgpu::Buffer,
    single_dispatch: bool,
}

impl std::ops::Deref for BooleanResult {
    type Target = IndexedMesh;
    fn deref(&self) -> &Self::Target {
        &self.mesh
    }
}

impl BooleanResult {
    /// Source rows for attribute interpolation. Only read pieces referenced
    /// by live origins. Use the layout and source base in the mesh report.
    /// The reserved word is private scratch. It can retain selection bits
    /// on the direct path and must be ignored on every path.
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.faces
    }

    /// True if one workgroup per job produced the whole result in a
    /// single dispatch. Individual jobs may still have used the full split.
    pub fn is_single_dispatch(&self) -> bool {
        self.single_dispatch
    }

    /// Release donor rows after attribute transfer. The mesh keeps its
    /// geometry, origins, reports and any cleanup records.
    pub fn into_mesh(self) -> IndexedMesh {
        self.mesh
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Construction {
    #[cfg(feature = "workgroup-bench")]
    Cells,
    Boundary,
    Geometry,
}

impl Intersections {
    /// Record one operation per job, including the intersections.
    /// Supply the combined source face capacity and output face capacity
    /// separately. Setup errors leave the encoder unchanged.
    ///
    /// Ranked Fast with zero tolerance uses one dispatch where supported.
    /// Each workgroup can retry the complete Fast construction from the
    /// same cuts. No input or output solid checks are added. As with all
    /// Fast results, an indexed mesh can represent the wrong region.
    ///
    /// The fused path selects the retained boundary, including holes.
    /// Use spare rows above the combined source face count for oversized
    /// cuts. See [crate::workgroup::SplitLayout::boundary_face_capacity].
    /// Decode live origins with [crate::workgroup::BooleanOrigin] or WESL
    /// `piece_face` and `boolean::corner` to follow donor pages. Attribute
    /// transfer uses the parent triangle. Request `Checks::QUALITY` before
    /// projecting onto an output that may contain thin triangles.
    ///
    /// Verified, XOR, cleanup, lexicographic order and smaller device
    /// limits use the staged implementation. For repeated selections
    /// record [Self::encode_pair] instead.
    pub fn encode_one(
        self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
    ) -> Result<BooleanResult, SetupError> {
        self.into_workspace().encode_one(
            encoder,
            face_capacity,
            options,
            operation,
            output_capacity,
        )
    }

    /// Reference implementation for matched Fast benchmarks.
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_cells(
        self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
    ) -> Result<BooleanResult, SetupError> {
        self.into_workspace().construct_one(
            encoder,
            face_capacity,
            options,
            operation,
            output_capacity,
            Construction::Cells,
        )
    }

    /// Like [Self::encode_one], returning just the indexed mesh.
    /// Skip projection for donor weights on successful direct calls.
    /// If retriangulation cannot produce usable projection frames,
    /// accept thin triangles with the correct stored orientation. As in
    /// complete Fast, request `Checks::QUALITY` before projecting onto
    /// the result. Recovery and staged operations may compute weights.
    /// The same extra face capacity is available for sparse overflow.
    /// Use [Self::encode_one] if attributes will be transferred.
    pub fn encode_geometry(
        self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
    ) -> Result<IndexedMesh, SetupError> {
        self.into_workspace().encode_geometry(
            encoder,
            face_capacity,
            options,
            operation,
            output_capacity,
        )
    }

    // Keep the private route tag available to the corpus test. The rows
    // from this variant do not constitute an attribute donor buffer.
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_geometry(
        self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
    ) -> Result<(IndexedMesh, wgpu::Buffer, bool), SetupError> {
        let result = self.into_workspace().construct_one(
            encoder,
            face_capacity,
            options,
            operation,
            output_capacity,
            Construction::Geometry,
        )?;
        Ok((result.mesh, result.faces, result.single_dispatch))
    }

    /// Retain temporary storage for ordered Boolean operations on this job buffer.
    /// Every call reads the current jobs and recomputes the intersections.
    /// For several selections on the same cuts use [Self::encode_pair].
    pub fn into_workspace(self) -> BooleanWorkspace {
        BooleanWorkspace {
            plan: self,
            scratch: Default::default(),
        }
    }

    fn one_stage(&self, policy: BooleanPolicy, operation: BooleanOp) -> Option<Stage> {
        if policy.verify_contacts
            || policy.tolerance != 0.
            || policy.triangulation != BooleanTriangulation::Ranked
            || operation == BooleanOp::Xor
        {
            return None;
        }
        // The shader divides shared buffers by arrayLength(jobs).
        // A larger caller-owned allocation can describe a staged prefix.
        if self.jobs.size() != u64::from(self.count) * PairJob::BYTES as u64 {
            return None;
        }
        #[cfg(feature = "workgroup-bench")]
        if self.defaults.boolean_control.is_some()
            || self.defaults.effort_layout.is_some()
            || self.defaults.contact_experiment
            || self.defaults.indexed_experiment.is_some()
        {
            return None;
        }

        let device = &self.defaults.device;
        let limits = device.limits();
        let stage = if device.features().contains(wgpu::Features::SUBGROUP) {
            Stage::OneSubgroups
        } else {
            Stage::One
        };
        let bindings = stage.slots();
        (bindings <= u64::from(limits.max_storage_buffers_per_shader_stage)
            && bindings <= u64::from(limits.max_bindings_per_bind_group)
            && bindings <= u64::from(limits.max_non_sampler_bindings)
            && stage.fits(&limits, super::super::DEFAULT_LANES, 0))
        .then_some(stage)
    }
}

/// Reuse temporary GPU storage across ordered operations on the same prepared
/// input bindings and job buffer. Candidate capacity and job count are fixed.
/// Fused calls grow temporary tables as needed. Geometry-only calls also
/// reuse split rows while their byte size stays the same. Earlier results,
/// including donor faces, retain independent storage.
///
/// Submit on one queue in order. Keep jobs and capture epochs in sync.
/// Use encoder copies for updates between calls in one submission.
/// Intermediate face pairs and cuts are overwritten on every call.
#[derive(Debug)]
pub struct BooleanWorkspace {
    plan: Intersections,
    scratch: Scratch,
}

#[derive(Debug, Default)]
struct Scratch {
    geometry_rows: Option<wgpu::Buffer>,
    neighbors: Option<wgpu::Buffer>,
    regions: Option<wgpu::Buffer>,
    temp: Option<wgpu::Buffer>,
    membership: Option<wgpu::Buffer>,
    buckets: Option<wgpu::Buffer>,
}

// A table is smaller than the already checked split rows or output
// positions. Only their minimum lengths matter to the shader.
fn temporary<'a>(
    device: &wgpu::Device,
    slot: &'a mut Option<wgpu::Buffer>,
    name: &'static str,
    size: u64,
) -> Input<'a> {
    if slot.as_ref().is_some_and(|b| b.size() < size) {
        *slot = None;
    }
    input(
        name,
        slot.get_or_insert_with(|| storage(device, name, size)),
    )
}

impl BooleanWorkspace {
    /// As [Intersections::encode_one], with reusable temporary storage.
    pub fn encode_one(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
    ) -> Result<BooleanResult, SetupError> {
        self.construct_one(
            encoder,
            face_capacity,
            options,
            operation,
            output_capacity,
            Construction::Boundary,
        )
    }

    /// As [Intersections::encode_geometry], without retaining donor rows.
    pub fn encode_geometry(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
    ) -> Result<IndexedMesh, SetupError> {
        self.construct_one(
            encoder,
            face_capacity,
            options,
            operation,
            output_capacity,
            Construction::Geometry,
        )
        .map(BooleanResult::into_mesh)
    }

    fn construct_one(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
        operation: BooleanOp,
        output_capacity: u32,
        construction: Construction,
    ) -> Result<BooleanResult, SetupError> {
        let policy = options.policy()?;
        if let Some(stage) = self.plan.one_stage(policy, operation) {
            return self.fused(
                encoder,
                face_capacity,
                policy,
                operation,
                output_capacity,
                (stage, construction),
            );
        }

        // Finish all setup, including optional editing, before recording.
        let split = self.plan.corefine_with_options(face_capacity, options)?;
        let pair = split.classify()?;
        let output = pair.construct(operation, output_capacity)?;
        self.plan.encode(encoder);
        split.encode(encoder);
        pair.encode(encoder);
        Ok(BooleanResult {
            mesh: output.encode(encoder),
            faces: pair.faces,
            single_dispatch: false,
        })
    }

    fn fused(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        policy: BooleanPolicy,
        operation: BooleanOp,
        output_capacity: u32,
        (stage, construction): (Stage, Construction),
    ) -> Result<BooleanResult, SetupError> {
        let plan = &self.plan;
        let device = &plan.defaults.device;
        let count = plan.count;
        let layout = policy.layout;
        let rows = plan.face_slots(face_capacity, layout)?;
        let output = Output::new(device, count, operation, output_capacity)?;
        let config = [
            operation as u32,
            output.cap,
            plan.capacity,
            plan.visits,
            u32::from(construction == Construction::Boundary),
        ];
        let (kernel, words) = match construction {
            #[cfg(feature = "workgroup-bench")]
            Construction::Cells => (stage.cell_kernel(&plan.defaults, layout)?, &config[..4]),
            _ => (stage.split_kernel(&plan.defaults, layout)?, &config[..]),
        };
        let options = params(device, words);
        let table_bytes = rows * u64::from(layout.pieces()) * 4;
        let s = &mut self.scratch;
        // The kernel derives each job's face stride from this binding's
        // length. A larger previous allocation would change that stride.
        let bytes = rows * layout.face_bytes();
        let allocate = || storage(device, "split faces", bytes);
        let faces = if construction == Construction::Geometry {
            if s.geometry_rows.as_ref().is_some_and(|b| b.size() != bytes) {
                s.geometry_rows = None;
            }
            s.geometry_rows.get_or_insert_with(allocate).clone()
        } else {
            allocate()
        };
        let pass: ReportPass<BooleanReport> = kernel.bind_rows(
            count,
            u64::from(count),
            [
                input("pair jobs", &plan.jobs),
                input("descriptors", &plan.descriptors),
                input("triangles", &plan.triangles),
                input("features", &plan.features),
                input("BVH nodes", &plan.nodes),
                input("solid reports", &plan.solid_reports),
                input("face pairs", &plan.pairs),
                input("triangle cuts", &plan.cuts),
                input("split faces", &faces),
                temporary(
                    device,
                    &mut s.neighbors,
                    "piece neighbors",
                    rows * layout.link_bytes(),
                ),
                temporary(device, &mut s.regions, "piece regions", table_bytes),
                temporary(device, &mut s.temp, "contraction scratch", table_bytes),
                temporary(device, &mut s.membership, "piece membership", table_bytes),
                input("source pieces", &output.origins),
                temporary(
                    device,
                    &mut s.buckets,
                    "corner buckets",
                    16 * output.slots(),
                ),
                input("points", &output.points),
                input("indices", &output.triangles),
                input("counts", &output.sizes),
                input("Boolean operation and limits", &options),
            ],
            None,
            None,
        )?;
        pass.encode(encoder);
        Ok(BooleanResult {
            mesh: output.finish(
                &plan.defaults,
                policy,
                options,
                pass.reports().clone(),
                None,
            ),
            faces,
            single_dispatch: true,
        })
    }
}
