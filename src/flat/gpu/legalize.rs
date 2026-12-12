use super::{
    BatchLayout, GpuBatch, LegalizationReport, Operation, ReportKernel, ReportPass, SetupError,
    bytes, require, storage, storage_limit,
};

/// Whole storage buffers for one projected edit pass. Buffers must be
/// distinct. Use the same checked layout and device throughout the pass.
#[derive(Clone, Copy, Debug)]
pub struct GridBuffers<'a> {
    /// Packed topology with writable relation rows and revision words.
    pub mesh: &'a wgpu::Buffer,
    /// Atomic scratch of at least the layout's claim size.
    pub claims: &'a wgpu::Buffer,
    /// Ordinary scratch of at least the layout's edit size.
    pub edits: &'a wgpu::Buffer,
    /// One projected [i32; 2] per vertex of capacity, at each vertex base.
    pub points: &'a wgpu::Buffer,
    /// One u32 per edge of capacity at each edge base. Any nonzero value
    /// protects that edge. None creates a zero-filled table during setup.
    pub protected_edges: Option<&'a wgpu::Buffer>,
}

/// Legalize unprotected diagonals in a consistently wound planar triangulation.
///
/// The pass checks connectivity, both coordinate spans and projected winding
/// before editing each mesh. Supply a planar embedding without overlapping
/// faces, coincident vertices or crossing edges. Each coordinate span must
/// be at most i32::MAX. Cocircular pairs prefer the diagonal containing the
/// lexicographically first point. Topology changes advance the revision once
/// per changed mesh, wrapping at u32::MAX. Invalidate caches before wrap.
///
/// Read totals from [LegalizationReport]. The claims and edit buffers
/// are temporary. Their contents after this operation are unspecified.
///
/// This operation preserves vertex rows and protected edges. It does not
/// transfer attributes on changed edges, faces or corners. Use the WESL
/// batch functions for application-defined policies and attribute transfer.
#[derive(Debug)]
pub struct GridLegalizer(ReportKernel);

/// A reusable edit dispatch with one [LegalizationReport] per mesh.
pub type LegalizationPass = ReportPass<LegalizationReport>;

impl GridLegalizer {
    /// Linked `mopmesh::kernels::legalize` shader. Entry `legalize`.
    /// Override 1000 sets the pass limit and defaults to 16.
    pub const WGSL: &'static str = include_str!(concat!(env!("OUT_DIR"), "/flat_legalize.wgsl"));

    /// Limit the number of passes that change a mesh in one dispatch.
    /// Zero inspects the topology and counts requests without editing.
    /// A final scan reports any remaining work even at the limit.
    pub fn new(device: &wgpu::Device, lanes: u32, pass_limit: u32) -> Result<Self, SetupError> {
        ReportKernel::new(device, Operation::Legalize(pass_limit), lanes).map(Self)
    }

    /// Use uploaded topology and caller-owned grid coordinates and flags.
    pub fn for_batch(
        &self,
        batch: &GpuBatch,
        points: &wgpu::Buffer,
        protected_edges: Option<&wgpu::Buffer>,
    ) -> Result<LegalizationPass, SetupError> {
        self.prepare(
            batch.layout(),
            GridBuffers {
                mesh: batch.mesh(),
                claims: batch.claims(),
                edits: batch.edits(),
                points,
                protected_edges,
            },
        )
    }

    /// Bind caller storage. Check disjointness with [BatchLayout::from_words]
    /// and keep the layout fixed. Validation runs inside the kernel before
    /// any edits on the mesh. The claim and edit buffers are reused.
    pub fn prepare(
        &self,
        layout: &BatchLayout,
        inputs: GridBuffers<'_>,
    ) -> Result<LegalizationPass, SetupError> {
        self.bind(layout, inputs, None)
    }

    /// Like [Self::prepare], with caller-owned output storage.
    pub fn prepare_into(
        &self,
        layout: &BatchLayout,
        inputs: GridBuffers<'_>,
        reports: &wgpu::Buffer,
    ) -> Result<LegalizationPass, SetupError> {
        self.bind(layout, inputs, Some(reports))
    }

    fn bind(
        &self,
        layout: &BatchLayout,
        inputs: GridBuffers<'_>,
        reports: Option<&wgpu::Buffer>,
    ) -> Result<LegalizationPass, SetupError> {
        let sizes = layout.sizes();
        let edge_bytes = bytes(sizes.rows.edges);
        let device = &self.0.device;
        require(
            "protected edges",
            edge_bytes,
            storage_limit(&device.limits()),
        )?;
        let unlocked;
        let flags = if let Some(buffer) = inputs.protected_edges {
            buffer
        } else {
            unlocked = storage(device, "unprotected edges", edge_bytes);
            &unlocked
        };
        self.0.bind_reports(
            layout,
            &[
                ("mesh", inputs.mesh, bytes(sizes.mesh_words)),
                ("claims", inputs.claims, bytes(sizes.claim_words)),
                ("edits", inputs.edits, bytes(sizes.edit_words)),
                (
                    "points",
                    inputs.points,
                    8 * u64::from(sizes.rows.vertices.max(1)),
                ),
                ("protected edges", flags, edge_bytes),
            ],
            reports,
        )
    }
}
