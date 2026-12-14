use super::{
    BatchLayout, DEFAULT_LANES, GpuBatch, Input, LegalizationReport, Operation, ReportKernel,
    ReportPass, SetupError, bytes,
};

/// Pipeline settings for [GridLegalizer]. Defaults to [DEFAULT_LANES]
/// lanes and up to 16 passes that change the mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GridConfig {
    /// Invocations per mesh.
    pub lanes: u32,
    /// Maximum number of passes that change a mesh in one call.
    pub pass_limit: u32,
}

impl Default for GridConfig {
    fn default() -> Self {
        Self {
            lanes: DEFAULT_LANES,
            pass_limit: 16,
        }
    }
}

impl GridConfig {
    /// Choose a linear workgroup size. Checked during pipeline creation.
    #[must_use]
    pub fn lanes(self, lanes: u32) -> Self {
        Self { lanes, ..self }
    }

    /// Zero inspects only. A final scan counts requests even at the limit.
    #[must_use]
    pub fn pass_limit(self, pass_limit: u32) -> Self {
        Self { pass_limit, ..self }
    }
}

/// Application-owned projection and constraints for [GpuBatch::legalize].
/// Use whole, distinct storage buffers from the batch's device.
/// Bind at least one point and, if supplied, one flag even for an empty batch.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct GridAttributes<'a> {
    /// One projected `[i32; 2]` per vertex of capacity, at each vertex base.
    pub points: &'a wgpu::Buffer,
    /// One u32 per edge of capacity, at each edge base. Any nonzero value
    /// protects that edge. None creates a zero-filled table during setup.
    pub protected_edges: Option<&'a wgpu::Buffer>,
}

impl<'a> GridAttributes<'a> {
    /// Start with no protected edges.
    pub fn new(points: &'a wgpu::Buffer) -> Self {
        Self {
            points,
            protected_edges: None,
        }
    }

    /// Preserve edges marked by the caller.
    #[must_use]
    pub fn protected_edges(self, flags: &'a wgpu::Buffer) -> Self {
        Self {
            protected_edges: Some(flags),
            ..self
        }
    }
}

impl<'a> From<&'a wgpu::Buffer> for GridAttributes<'a> {
    fn from(points: &'a wgpu::Buffer) -> Self {
        Self::new(points)
    }
}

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
    /// Projection and optional protected edges.
    pub attributes: GridAttributes<'a>,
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

    /// Prepare one reusable pipeline for the given workgroup size and budget.
    pub fn new(device: &wgpu::Device, config: GridConfig) -> Result<Self, SetupError> {
        ReportKernel::new(device, Operation::Legalize(config.pass_limit), config.lanes).map(Self)
    }

    /// Use the batch topology and caller-owned grid coordinates and flags.
    pub fn for_batch<'a>(
        &self,
        batch: &GpuBatch,
        attributes: impl Into<GridAttributes<'a>>,
    ) -> Result<LegalizationPass, SetupError> {
        self.prepare(
            batch.layout(),
            GridBuffers {
                mesh: batch.mesh(),
                claims: batch.claims(),
                edits: batch.edits(),
                attributes: attributes.into(),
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
        self.0.bind_reports(
            layout,
            [
                Input::bound("mesh", inputs.mesh, bytes(sizes.mesh_words)),
                Input::bound("claims", inputs.claims, bytes(sizes.claim_words)),
                Input::bound("edits", inputs.edits, bytes(sizes.edit_words)),
                Input::bound(
                    "points",
                    inputs.attributes.points,
                    8 * u64::from(sizes.rows.vertices.max(1)),
                ),
                Input {
                    name: "protected edges",
                    buffer: inputs.attributes.protected_edges,
                    bytes: bytes(sizes.rows.edges),
                },
            ],
            reports,
        )
    }
}
