use super::{
    BatchLayout, BuildReport, GpuBatch, Input, Operation, ReportKernel, ReportPass, SetupError,
    bytes, require,
};

/// Inputs and destination for triangle construction. Bind distinct whole
/// storage buffers. Provide space for the layout's full capacities.
#[derive(Debug, Clone, Copy)]
pub struct TriangleBuffers<'a> {
    /// Packed topology with initialized header and empty descriptors.
    pub mesh: &'a wgpu::Buffer,
    /// Atomic scratch, sized as for flips.
    pub claims: &'a wgpu::Buffer,
    /// Ordinary scratch, sized as for flips.
    pub edits: &'a wgpu::Buffer,
    /// [vertex count, triangle count] as two u32s per mesh in dispatch order.
    pub counts: &'a wgpu::Buffer,
    /// Three consecutive u32 indices per triangle at each face base.
    /// Use local vertex IDs. Supply one dummy word if all capacities are zero.
    pub triangles: &'a wgpu::Buffer,
}

/// Build a batch of small meshes from GPU-resident indexed triangles.
/// Each workgroup owns one empty destination. Grouping scans incident
/// corners, so very high valence can be expensive. The pass does no
/// readback. Consume [BuildReport] before relying on a successful build.
#[derive(Debug)]
pub struct TriangleBuilder(ReportKernel);

/// Reusable bindings for GPU construction. Successful nonempty meshes
/// will report [crate::workgroup::BuildFailure::Occupied] on the next execution.
pub type BuildPass = ReportPass<BuildReport>;

impl TriangleBuilder {
    /// Linked `pecania::kernels::build` shader with entry point `build`.
    /// Requires at least one ordinary scratch word per lane.
    pub const WGSL: &'static str = include_str!(concat!(env!("OUT_DIR"), "/flat_build.wgsl"));

    /// Prepare a pipeline for this device and workgroup size.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Result<Self, SetupError> {
        ReportKernel::new(device, Operation::Build, lanes).map(Self)
    }

    /// Bind an empty [GpuBatch] and application count and index buffers.
    pub fn for_batch(
        &self,
        batch: &GpuBatch,
        counts: &wgpu::Buffer,
        triangles: &wgpu::Buffer,
    ) -> Result<BuildPass, SetupError> {
        self.prepare(
            batch.layout(),
            TriangleBuffers {
                mesh: batch.mesh(),
                claims: batch.claims(),
                edits: batch.edits(),
                counts,
                triangles,
            },
        )
    }

    /// Use validated, disjoint application buffers and allocate output once.
    pub fn prepare(
        &self,
        layout: &BatchLayout,
        inputs: TriangleBuffers<'_>,
    ) -> Result<BuildPass, SetupError> {
        self.bind(layout, inputs, None)
    }

    /// Like [Self::prepare], targeting caller-owned report storage.
    pub fn prepare_into(
        &self,
        layout: &BatchLayout,
        inputs: TriangleBuffers<'_>,
        reports: &wgpu::Buffer,
    ) -> Result<BuildPass, SetupError> {
        self.bind(layout, inputs, Some(reports))
    }

    fn bind(
        &self,
        layout: &BatchLayout,
        inputs: TriangleBuffers<'_>,
        output: Option<&wgpu::Buffer>,
    ) -> Result<BuildPass, SetupError> {
        let sizes = layout.sizes();
        let corners = u64::from(sizes.rows.faces) * 3;
        require("corner words", corners, u64::from(u32::MAX))?;
        self.0.bind_reports(
            layout,
            [
                Input::bound("mesh", inputs.mesh, bytes(sizes.mesh_words)),
                Input::bound("claims", inputs.claims, bytes(sizes.claim_words)),
                Input::bound("edits", inputs.edits, bytes(sizes.edit_words)),
                Input::bound(
                    "input counts",
                    inputs.counts,
                    8 * layout.meshes().len().max(1) as u64,
                ),
                Input::bound("triangle indices", inputs.triangles, 4 * corners.max(1)),
            ],
            output,
        )
    }
}
