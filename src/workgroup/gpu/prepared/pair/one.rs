//! Plan one indexed operation before allocating a reusable subdivision.
use super::super::{
    IndexedMesh, Input, ReportPass, SetupError, Stage, boolean::Output, input, params,
};
use super::{BooleanOptions, BooleanPolicy, BooleanTriangulation, Intersections, PairJob};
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
        let policy = options.policy()?;
        if let Some(stage) = self.one_stage(policy, operation) {
            return self.fused(
                encoder,
                face_capacity,
                policy,
                operation,
                output_capacity,
                stage,
            );
        }

        // Finish all setup, including optional editing, before recording.
        let split = self.corefine_with_options(face_capacity, options)?;
        let pair = split.classify()?;
        let output = pair.construct(operation, output_capacity)?;
        self.encode(encoder);
        split.encode(encoder);
        pair.encode(encoder);
        Ok(BooleanResult {
            mesh: output.encode(encoder),
            faces: pair.faces,
            single_dispatch: false,
        })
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
        if self.jobs.size() != u64::from(self.exact.len()) * PairJob::BYTES as u64 {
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

    fn fused(
        self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        policy: BooleanPolicy,
        operation: BooleanOp,
        output_capacity: u32,
        stage: Stage,
    ) -> Result<BooleanResult, SetupError> {
        let device = &self.defaults.device;
        let count = self.exact.len();
        let layout = policy.layout;
        let (rows, faces) = self.allocate_faces(face_capacity, layout)?;
        let output = Output::new(device, count, operation, output_capacity)?;
        let options = params(
            device,
            &[operation as u32, output.cap, self.capacity, self.visits],
        );
        let words = rows * u64::from(layout.pieces()) * 4;
        let temporary = |name, bytes| Input {
            name,
            buffer: None,
            bytes,
        };
        let pass: ReportPass<BooleanReport> =
            stage.split_kernel(&self.defaults, layout)?.bind_rows(
                count,
                u64::from(count),
                [
                    input("pair jobs", &self.jobs),
                    input("descriptors", &self.descriptors),
                    input("triangles", &self.triangles),
                    input("features", &self.features),
                    input("BVH nodes", &self.nodes),
                    input("solid reports", &self.solid_reports),
                    input("face pairs", &self.pairs),
                    input("triangle cuts", &self.cuts),
                    input("split faces", &faces),
                    temporary("piece neighbors", rows * layout.link_bytes()),
                    temporary("piece regions", words),
                    temporary("contraction scratch", words),
                    temporary("piece membership", words),
                    input("source pieces", &output.origins),
                    temporary("corner buckets", 16 * output.slots()),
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
                &self.defaults,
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
