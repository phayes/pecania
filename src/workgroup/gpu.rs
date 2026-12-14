//! Workgroup storage and prepared compute passes (feature `workgroup-gpu`).
//!
//! Upload with [`Batch::upload`]. [`GpuBatch::summarize`], [`GpuBatch::validate`]
//! and [`GpuBatch::legalize`] prepare operations with reusable default pipelines.
//! To share temporary buffers across ordered batches, use [`BatchScratch`].
//! For your own storage, pass buffers directly to [`Validator::prepare`].
//! Keep the layout fixed while the GPU owns the topology. Only live counts,
//! revisions, and relation rows may change. Supply all resources from the
//! same device. The caller records, submits and consumes results.
//! Keep buffers usable and unmapped during GPU use. Only consume the
//! [`ReportPass::output_bytes`] prefix after execution. An empty pass
//! leaves existing output untouched. Use COPY_SRC for readback copies.
//! Wgpu reports device mismatches, resource exhaustion and backend errors
//! through its usual error handling. [SetupError] covers preflight checks.
//!
//! ```no_run
//! use mopmesh::workgroup::Batch;
//! use mopmesh::wgpu;
//! fn record(device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder,
//!           batch: &Batch) -> Result<wgpu::Buffer, mopmesh::workgroup::gpu::SetupError> {
//!     let buffers = batch.upload(device)?;
//!     let pass = buffers.validate()?;
//!     pass.encode(encoder);
//!     Ok(pass.reports().clone())
//! }
//! ```
mod analysis;
mod boundary;
mod components;
mod curvature;
pub use analysis::{Analysis, AnalysisPass};
pub use boundary::BoundaryPass;
pub use components::{ComponentPass, RegionPass};
pub use curvature::CurvaturePass;
mod build;
mod defaults;
pub use build::{BuildPass, TriangleBuffers, TriangleBuilder};
use defaults::Defaults;
pub use defaults::{DEFAULT_LANES, Runtime};
mod faces;
pub use faces::{FacePass, FaceQuery};
#[cfg(feature = "workgroup-bench")]
#[doc(hidden)]
pub mod benchmark;
mod growth;
mod legalize;
mod prepared;
pub use prepared::{
    BlendPass, ClosedFields, ClosingPass, ComposedFields, OverlapPass, PackedSolids, Preparation,
    PreparedStorage, PreparedSurface, SampledFields,
};
pub use prepared::{
    BooleanAttributes, BooleanCleanup, BooleanEdits, BooleanOptions, BooleanPass, BooleanPolicy,
    BooleanResult, BooleanSource, BooleanTriangulation, BooleanWorkspace, CheckedMesh,
    CleanupReport, FieldOutput, FieldPass, Imported, IndexedMesh, IndexedPreparation,
    Intersections, PreparedGeometry, PreparedPair, PreparedSolid, Refinement, SeamPair, SeamReport,
    SeamStatus, SolidPreparation,
};
mod readback;
mod relax;
mod remesh;
mod simplify;
pub use remesh::{Remeshing, RemeshingPass};
use simplify::Stage;
pub use simplify::{Simplification, SimplificationPass};
mod smooth;
mod surface;
pub use growth::{AttributeCopy, Growth, GrowthError};
pub use legalize::{GridAttributes, GridBuffers, GridConfig, GridLegalizer, LegalizationPass};
pub use readback::{GpuReport, ReadbackError, ReportReadback};
pub use relax::{Relaxation, RelaxationPass};
pub use smooth::{NormalsPass, PositionPass, Positions, Smoothing};
pub use surface::{Projection, ProjectionPass, ReferenceSurface};

use super::{
    AnalysisReport, Batch, BatchLayout, BoundaryReport, BuildReport, ComponentReport, Counts,
    CurvatureReport, FaceReport, InspectionReport, LayoutError, LegalizationReport,
    ProjectionReport, RelaxationReport, RemeshingReport, SimplificationReport, SummaryReport,
    SurfaceReport, ValidationReport, VertexReport,
};
use std::fmt;
use std::sync::Arc;
use wgpu::util::DeviceExt;
use workgroup::config::WorkgroupConfig;

/// A resource or launch configuration the device cannot use.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SetupError {
    /// A benchmark runtime uses a different face layout for this stage.
    #[cfg(feature = "workgroup-bench")]
    IncompatibleBenchmarkLayout,
    /// Requested mesh capacities do not fit the packed layout.
    Layout(LayoutError),
    /// A byte length, workgroup dimension or dispatch count exceeds a device limit.
    Limit {
        resource: &'static str,
        needed: u64,
        limit: u64,
    },
    /// A supplied binding has insufficient room for this layout.
    TooShort {
        resource: &'static str,
        needed: u64,
        available: u64,
    },
    /// A buffer is missing the STORAGE usage.
    NotStorage {
        resource: &'static str,
    },
    /// A relocation or readback buffer lacks the required copy usage.
    MissingCopyUsage {
        resource: &'static str,
    },
    /// Bindings must consist of whole u32 words.
    PartialWord {
        resource: &'static str,
        bytes: u64,
    },
    /// Two roles that must not alias refer to the same buffer.
    AliasedBuffers,
    /// A compute workgroup must contain at least one lane.
    ZeroLanes,
    /// A position field belongs to a different topology allocation.
    WrongBatch,
    /// This query requires both an index and original corner identities.
    MissingPreparedCapabilities,
    /// A reference surface needs one source mesh per working mesh, in the same order.
    SurfaceCount {
        expected: usize,
        supplied: usize,
    },
    /// The smoothing factor must be finite and in [0, 1].
    InvalidFactor,
    /// A relaxation tolerance must be finite and nonnegative.
    InvalidTolerance,
    InvalidEffort,
    /// A simplification weight must be finite and within the shader's range.
    InvalidScalarWeight,
    /// A remeshing length must be in [2⁻³⁰, 2³⁰].
    InvalidTargetLength,
    /// A sampled distance threshold must be positive, finite and normal.
    InvalidDistance,
    /// A batch requires exactly one target per mesh.
    TargetCount {
        expected: usize,
        supplied: usize,
    },
    /// A crease threshold must be finite and between 0 and 180 degrees.
    InvalidAngle,
    /// A publication range is reversed or extends beyond the batch.
    InvalidMeshRange,
    /// No further unique position field IDs can be issued.
    FieldIdsExhausted,
}

impl fmt::Display for SetupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(feature = "workgroup-bench")]
            Self::IncompatibleBenchmarkLayout => {
                f.write_str("stage unavailable with the benchmark face layout")
            }
            Self::Layout(error) => error.fmt(f),
            Self::Limit {
                resource,
                needed,
                limit,
            } => write!(f, "{resource} requires {needed}, device limit is {limit}"),
            Self::TooShort {
                resource,
                needed,
                available,
            } => write!(
                f,
                "{resource} needs {needed} bytes, binding has {available}"
            ),
            Self::NotStorage { resource } => write!(f, "{resource} needs STORAGE usage"),
            Self::MissingCopyUsage { resource } => write!(f, "{resource} needs copy usage"),
            Self::PartialWord { resource, bytes } => {
                write!(f, "{resource} has {bytes} bytes, expected whole u32 words")
            }
            Self::AliasedBuffers => f.write_str("incompatible roles must use distinct buffers"),
            Self::InvalidMeshRange => f.write_str("invalid mesh range"),
            Self::SurfaceCount { expected, supplied } => {
                write!(f, "expected {expected} reference meshes, got {supplied}")
            }
            Self::MissingPreparedCapabilities => {
                f.write_str("prepare with features and an index before checking contacts")
            }
            Self::WrongBatch => f.write_str("position field belongs to another batch"),
            Self::InvalidScalarWeight => f.write_str("scalar weight must be in [0, 1048576]"),
            Self::InvalidTargetLength => f.write_str("target length must be in [2^-30, 2^30]"),
            Self::InvalidDistance => f.write_str("sampled distance must be a positive normal f32"),
            Self::TargetCount { expected, supplied } => {
                write!(f, "expected {expected} mesh targets, got {supplied}")
            }
            Self::InvalidAngle => f.write_str("crease angle must be in [0, 180] degrees"),
            Self::InvalidEffort => write!(f, "Boolean effort must be in [0, 1]"),
            Self::InvalidTolerance => {
                f.write_str("relaxation tolerance must be finite and nonnegative")
            }
            Self::InvalidFactor => f.write_str("smoothing factor must be in [0, 1]"),
            Self::FieldIdsExhausted => f.write_str("position field IDs exhausted"),
            Self::ZeroLanes => f.write_str("workgroup size must be positive"),
        }
    }
}
impl std::error::Error for SetupError {}

fn require(resource: &'static str, needed: u64, limit: u64) -> Result<(), SetupError> {
    if needed > limit {
        Err(SetupError::Limit {
            resource,
            needed,
            limit,
        })
    } else {
        Ok(())
    }
}

fn storage_limit(limits: &wgpu::Limits) -> u64 {
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        .min(u64::from(u32::MAX) * 4)
}

fn bytes(words: u32) -> u64 {
    u64::from(words.max(1)) * 4
}

fn groups(layout: &BatchLayout, limits: &wgpu::Limits) -> Result<u32, SetupError> {
    let n = layout.meshes().len() as u64;
    require(
        "mesh workgroups",
        n,
        u64::from(limits.max_compute_workgroups_per_dimension),
    )?;
    Ok(n as u32)
}

fn binding(
    resource: &'static str,
    buffer: &wgpu::Buffer,
    needed: u64,
    limits: &wgpu::Limits,
) -> Result<(), SetupError> {
    if !buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
        return Err(SetupError::NotStorage { resource });
    }
    if buffer.size() < needed {
        return Err(SetupError::TooShort {
            resource,
            needed,
            available: buffer.size(),
        });
    }
    if !buffer.size().is_multiple_of(4) {
        return Err(SetupError::PartialWord {
            resource,
            bytes: buffer.size(),
        });
    }
    require(resource, buffer.size(), storage_limit(limits))
}

fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Reusable claim and edit buffers for batches on one device.
///
/// Clones share pipeline and buffer handles. Every batch uploaded here
/// has independent topology but **shares both
/// scratch buffers**. Use one queue. Order the dispatches, any consumers
/// of their results and any copies before the next writer. Between command
/// buffers, submission order is what matters. Recording a copy alone cannot
/// protect it from an earlier submission. After the copy executes, readback
/// from the separate destination can wait until later.
///
/// Reuse does not clear scratch. Custom kernels must initialize the words
/// they read. Rust borrows do not enforce GPU ordering or detect overwritten
/// results. Give concurrent users separate workspaces. A batch retains both
/// buffer handles after this object is dropped. Do not destroy those buffers
/// through a different handle while the batches still need them. Growth
/// allocates fresh scratch for the new batch.
///
/// ```no_run
/// use mopmesh::{workgroup::{Batch, gpu::{BatchScratch, SetupError, Validator}}, wgpu};
/// fn record(device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder,
///           a: &Batch, b: &Batch) -> Result<[wgpu::Buffer; 2], SetupError> {
///     let scratch = BatchScratch::new(device, &[a.layout(), b.layout()])?;
///     let a = scratch.upload(a)?;
///     let b = scratch.upload(b)?;
///     let validator = Validator::new(device, 64)?;
///     let left = validator.for_batch(&a)?;
///     let right = validator.for_batch(&b)?;
///     left.encode(encoder);
///     right.encode(encoder);
///     Ok([left.reports().clone(), right.reports().clone()])
/// }
/// ```
#[derive(Clone, Debug)]
pub struct BatchScratch {
    defaults: Arc<Defaults>,
    claims: wgpu::Buffer,
    edits: wgpu::Buffer,
}

impl BatchScratch {
    /// Allocate the maximum claim and edit lengths independently. Any
    /// later layout fitting both buffers is allowed. No automatic growth.
    /// Empty inputs reserve one dummy word per binding.
    pub fn new(device: &wgpu::Device, layouts: &[&BatchLayout]) -> Result<Self, SetupError> {
        Runtime::new(device).scratch(layouts)
    }

    fn requirements(
        layouts: &[&BatchLayout],
        limits: &wgpu::Limits,
    ) -> Result<(u32, u32), SetupError> {
        let (mut claims, mut edits) = (0, 0);
        for layout in layouts {
            GpuBatch::check_limits(layout, limits)?;
            claims = claims.max(layout.sizes().claim_words);
            edits = edits.max(layout.sizes().edit_words);
        }
        Ok((claims, edits))
    }

    fn allocate(defaults: Arc<Defaults>, claims: u32, edits: u32) -> Self {
        Self {
            claims: storage(&defaults.device, "flat claims", bytes(claims)),
            edits: storage(&defaults.device, "flat edits", bytes(edits)),
            defaults,
        }
    }

    /// Check device limits and both scratch bindings before packing or
    /// allocating the batch. [SetupError::TooShort] reports byte lengths.
    pub fn check_capacity(&self, layout: &BatchLayout) -> Result<(), SetupError> {
        let limits = self.defaults.device.limits();
        GpuBatch::check_limits(layout, &limits)?;
        let sizes = layout.sizes();
        binding("claims", &self.claims, bytes(sizes.claim_words), &limits)?;
        binding("edits", &self.edits, bytes(sizes.edit_words), &limits)
    }

    fn attach(&self, layout: BatchLayout, mesh: wgpu::Buffer) -> GpuBatch {
        GpuBatch {
            layout,
            mesh,
            scratch: self.clone(),
        }
    }

    /// Upload a separate topology, sharing this workspace with earlier batches.
    /// Insufficient scratch returns [SetupError::TooShort] before upload.
    pub fn upload(&self, batch: &Batch) -> Result<GpuBatch, SetupError> {
        self.check_capacity(batch.layout())?;
        Ok(self.upload_checked(batch))
    }

    fn upload_checked(&self, batch: &Batch) -> GpuBatch {
        let mesh = self
            .defaults
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("flat mesh"),
                contents: bytemuck::cast_slice(batch.words()),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
        self.attach(batch.layout().clone(), mesh)
    }

    /// Like [GpuBatch::allocate_empty] with shared scratch. Supply an
    /// encoder from the same device. A setup error records no commands.
    pub fn allocate_empty(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        capacities: &[Counts],
    ) -> Result<GpuBatch, SetupError> {
        let layout = BatchLayout::empty(capacities).map_err(SetupError::Layout)?;
        self.check_capacity(&layout)?;
        Ok(self.initialize(encoder, layout))
    }

    fn initialize(&self, encoder: &mut wgpu::CommandEncoder, layout: BatchLayout) -> GpuBatch {
        let (batch, prefix) = self.with_prefix(layout);
        encoder.copy_buffer_to_buffer(&prefix, 0, batch.mesh(), 0, prefix.size());
        batch
    }

    fn with_prefix(&self, layout: BatchLayout) -> (GpuBatch, wgpu::Buffer) {
        let mut words = vec![0; layout.descriptor_at(layout.meshes().len())];
        layout.write_prefix(&mut words);
        let prefix = self
            .defaults
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("flat header and descriptors"),
                usage: wgpu::BufferUsages::COPY_SRC,
                contents: bytemuck::cast_slice(&words),
            });
        let mesh = storage(
            &self.defaults.device,
            "flat mesh",
            bytes(layout.sizes().mesh_words),
        );
        (self.attach(layout, mesh), prefix)
    }
}

/// Uploaded topology and reusable scratch for the library flip functions.
/// Buffers have STORAGE, COPY_SRC and COPY_DST usage. Positions and other
/// application attributes belong to the caller. The default constructors
/// give each batch private scratch. Use [BatchScratch] for sequential reuse.
///
/// Default operations keep the device and lazily create one pipeline per
/// operation. Batches sharing scratch and batches grown from them reuse
/// those pipelines. Use [Runtime] to share the defaults across independent
/// uploads with private scratch. Alternatively, use explicit
/// [Summarizer], [Validator] and [GridLegalizer] pipelines to share them
/// across unrelated uploads or select different settings.
#[derive(Debug)]
pub struct GpuBatch {
    layout: BatchLayout,
    mesh: wgpu::Buffer,
    scratch: BatchScratch,
}

impl GpuBatch {
    /// Allocate storage for GPU construction. Record only the header and
    /// descriptors in this encoder. Every mesh starts empty at revision
    /// zero. Run [TriangleBuilder] after this command. No submission or
    /// host copy of the full topology is needed.
    pub fn allocate_empty(
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        capacities: &[Counts],
    ) -> Result<Self, SetupError> {
        Runtime::new(device).allocate_empty(encoder, capacities)
    }

    // Growth already preflighted the layout. Never alias the old scratch.
    fn with_prefix(&self, layout: BatchLayout) -> (Self, wgpu::Buffer) {
        let sizes = layout.sizes();
        BatchScratch::allocate(
            self.scratch.defaults.clone(),
            sizes.claim_words,
            sizes.edit_words,
        )
        .with_prefix(layout)
    }

    /// Check topology and flip storage plus the one-dimensional dispatch
    /// limit before packing or uploading. Check attribute sizes separately.
    pub fn check_limits(layout: &BatchLayout, limits: &wgpu::Limits) -> Result<(), SetupError> {
        groups(layout, limits)?;
        let sizes = layout.sizes();
        let limit = storage_limit(limits);
        require("mesh bytes", bytes(sizes.mesh_words), limit)?;
        require("claim bytes", bytes(sizes.claim_words), limit)?;
        require("edit bytes", bytes(sizes.edit_words), limit)
    }

    /// Upload validated words and reserve private scratch. No queue is required.
    pub fn upload(device: &wgpu::Device, batch: &Batch) -> Result<Self, SetupError> {
        batch.upload(device)
    }
    /// Initial descriptors. GPU edits can change the live counts.
    pub fn layout(&self) -> &BatchLayout {
        &self.layout
    }
    /// The packed topology.
    pub fn mesh(&self) -> &wgpu::Buffer {
        &self.mesh
    }
    // Topology queries with one output and one equal-sized temporary
    // per vertex. Neither buffer aliases the shared edit scratch.
    fn vertex_query<R: GpuReport>(
        &self,
        op: Operation,
        cache: &defaults::Pipeline<ReportKernel>,
        name: &'static str,
        stride: usize,
    ) -> Result<(ReportPass<R>, wgpu::Buffer), SetupError> {
        debug_assert_eq!(op.report_words() * 4, R::BYTES);
        let device = &self.scratch.defaults.device;
        let limit = storage_limit(&device.limits());
        let size = u64::from(self.layout.sizes().rows.vertices.max(1)) * stride as u64;
        require(name, size, limit)?;
        require(
            "report bytes",
            self.layout.meshes().len().max(1) as u64 * R::BYTES as u64,
            limit,
        )?;
        let kernel = cache
            .get_or_init(|| ReportKernel::new(device, op, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
        let output = storage(device, name, size);
        let pass = kernel.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound(name, &output, size),
                Input {
                    name: "vertex query scratch",
                    buffer: None,
                    bytes: size,
                },
            ],
            None,
        )?;
        Ok((pass, output))
    }

    /// Atomic scratch shared by sequential validation and edit passes.
    pub fn claims(&self) -> &wgpu::Buffer {
        &self.scratch.claims
    }
    /// Flip candidates, results and statuses.
    pub fn edits(&self) -> &wgpu::Buffer {
        &self.scratch.edits
    }
}

#[derive(Debug, Clone, Copy)]
enum Operation {
    Faces,
    FaceJobs,
    Boundaries,
    Components,
    Regions,
    Curvature,
    Publish,
    Analyze,
    Frozen,
    Smooth,
    CaptureSurface,
    ProjectVertices,
    PublishProjection,
    RelaxStart,
    RelaxStep,
    RelaxFinish,
    Normals,
    Build,
    Validate(super::ValidationRules),
    Inspect(super::ValidationRules),
    Summarize,
    Legalize(u32),
    Simplify(Stage),
    Remesh(remesh::Stage),
    Prepared(prepared::Stage),
}

impl Operation {
    fn entry(self) -> &'static str {
        match self {
            Self::Prepared(stage) => stage.entry(),
            Self::Remesh(stage) => stage.entry(),
            Self::Simplify(stage) => stage.entry(),
            Self::Publish => "publish",
            Self::Boundaries => "boundaries",
            Self::Components => "components",
            Self::Regions => "regions",
            Self::Curvature => "curvature",
            Self::Analyze => "analyze",
            Self::Frozen => "relax_frozen",
            Self::Smooth => "relax",
            Self::CaptureSurface => "capture",
            Self::ProjectVertices => "project",
            Self::PublishProjection => "publish",
            Self::RelaxStart => "start",
            Self::RelaxStep => "advance",
            Self::RelaxFinish => "finish",
            Self::Normals => "normals",
            Self::Faces => "by_mesh",
            Self::FaceJobs => "by_job",
            Self::Validate(_) => "validate",
            Self::Inspect(_) => "inspect",
            Self::Build => "build",
            Self::Summarize => "summarize",
            Self::Legalize(_) => "legalize",
        }
    }
    fn source(self) -> &'static str {
        match self {
            Self::Prepared(stage) => stage.source(),
            Self::Remesh(stage) => stage.source(),
            Self::Simplify(stage) => stage.source(),
            Self::Curvature => include_str!(concat!(env!("OUT_DIR"), "/flat_curvature.wgsl")),
            Self::Regions => include_str!(concat!(env!("OUT_DIR"), "/flat_regions.wgsl")),
            Self::Components => include_str!(concat!(env!("OUT_DIR"), "/flat_components.wgsl")),
            Self::Boundaries => include_str!(concat!(env!("OUT_DIR"), "/flat_boundaries.wgsl")),
            Self::Publish => include_str!(concat!(env!("OUT_DIR"), "/flat_positions.wgsl")),
            Self::Analyze => include_str!(concat!(env!("OUT_DIR"), "/flat_analysis.wgsl")),
            Self::Frozen => include_str!(concat!(env!("OUT_DIR"), "/flat_frozen.wgsl")),
            Self::CaptureSurface => {
                include_str!(concat!(env!("OUT_DIR"), "/flat_surface_capture.wgsl"))
            }
            Self::ProjectVertices => {
                include_str!(concat!(env!("OUT_DIR"), "/flat_surface_project.wgsl"))
            }
            Self::PublishProjection => {
                include_str!(concat!(env!("OUT_DIR"), "/flat_surface_publish.wgsl"))
            }
            Self::RelaxStart => include_str!(concat!(env!("OUT_DIR"), "/flat_relax_start.wgsl")),
            Self::RelaxStep => include_str!(concat!(env!("OUT_DIR"), "/flat_relax_step.wgsl")),
            Self::RelaxFinish => include_str!(concat!(env!("OUT_DIR"), "/flat_relax_finish.wgsl")),
            Self::Smooth => include_str!(concat!(env!("OUT_DIR"), "/flat_smooth.wgsl")),
            Self::Normals => include_str!(concat!(env!("OUT_DIR"), "/flat_normals.wgsl")),
            Self::Faces | Self::FaceJobs => FaceQuery::WGSL,
            Self::Validate(_) => Validator::WGSL,
            Self::Inspect(_) => include_str!(concat!(env!("OUT_DIR"), "/flat_inspection.wgsl")),
            Self::Build => TriangleBuilder::WGSL,
            Self::Summarize => Summarizer::WGSL,
            Self::Legalize(_) => GridLegalizer::WGSL,
        }
    }
    fn slots(self) -> u64 {
        match self {
            Self::Prepared(stage) => stage.slots(),
            Self::Faces | Self::Publish | Self::Boundaries | Self::Components => 4,
            Self::FaceJobs | Self::RelaxFinish | Self::Regions => 5,
            Self::Simplify(Stage::One) | Self::CaptureSurface => 6,
            Self::Simplify(Stage::Prepare | Stage::Batch | Stage::Finish) => 7,
            Self::Simplify(Stage::Start) => 8,
            Self::Remesh(stage) => stage.slots(),
            Self::Validate(_) => 3,
            Self::Smooth | Self::Inspect(_) | Self::PublishProjection => 7,
            Self::Analyze
            | Self::Frozen
            | Self::RelaxStart
            | Self::Curvature
            | Self::ProjectVertices => 8,
            Self::Summarize => 2,
            Self::Build | Self::Legalize(_) | Self::Normals | Self::RelaxStep => 6,
        }
    }
    fn report_words(self) -> usize {
        match self {
            Self::Prepared(prepared::Stage::Nearest) => super::QueryHit::BYTES / 4,
            Self::Prepared(prepared::Stage::Raycast) => super::RayHit::BYTES / 4,
            Self::Prepared(prepared::Stage::Overlaps) => super::BoxReport::BYTES / 4,
            Self::Prepared(prepared::Stage::Contacts) => super::ContactReport::BYTES / 4,
            Self::Prepared(prepared::Stage::Solid | prepared::Stage::XorChecks) => {
                super::SolidReport::BYTES / 4
            }
            Self::Prepared(prepared::Stage::Distance) => super::DistanceHit::BYTES / 4,
            Self::Prepared(prepared::Stage::Candidates) => super::PairReport::BYTES / 4,
            Self::Prepared(prepared::Stage::Cuts) => super::PairReport::BYTES / 4,
            Self::Prepared(prepared::Stage::Corefine) => super::RefinementReport::BYTES / 4,
            Self::Prepared(prepared::Stage::Match | prepared::Stage::Zip) => 16,
            Self::Prepared(prepared::Stage::Verify | prepared::Stage::Resolve) => {
                super::RefinementReport::BYTES / 4
            }
            Self::Prepared(prepared::Stage::Classify) => super::ClassificationReport::BYTES / 4,
            Self::Prepared(
                prepared::Stage::Select | prepared::Stage::One | prepared::Stage::OneSubgroups,
            ) => super::BooleanReport::BYTES / 4,
            Self::Prepared(prepared::Stage::Cleanup) => CleanupReport::BYTES / 4,
            Self::Prepared(prepared::Stage::Index | prepared::Stage::Repack) => {
                super::BooleanReport::BYTES / 4
            }
            Self::Prepared(prepared::Stage::Certify) => super::BooleanReport::BYTES / 4,
            Self::Prepared(prepared::Stage::PublishIndexed) => super::VertexReport::BYTES / 4,
            Self::Prepared(prepared::Stage::MeshChecks) => super::MeshCheckReport::BYTES / 4,
            Self::Prepared(prepared::Stage::Extract) => super::FieldReport::BYTES / 4,
            Self::Prepared(prepared::Stage::CheckField) => super::FieldReport::BYTES / 4,
            Self::Prepared(prepared::Stage::Compose) => super::BlendReport::BYTES / 4,
            Self::Prepared(prepared::Stage::Close) => super::ClosingReport::BYTES / 4,
            Self::Prepared(_) => super::PreparedReport::BYTES / 4,
            Self::CaptureSurface => SurfaceReport::WORDS,
            Self::ProjectVertices => ProjectionReport::WORDS,
            Self::PublishProjection => VertexReport::WORDS,
            Self::Simplify(Stage::Finish) => SimplificationReport::WORDS,
            Self::Simplify(_) => simplify::JOB_WORDS,
            Self::Remesh(stage) => stage.words(),
            Self::Analyze => AnalysisReport::WORDS,
            Self::Boundaries => BoundaryReport::WORDS,
            Self::Components => ComponentReport::WORDS,
            Self::Regions => super::RegionReport::BYTES / 4,
            Self::Curvature => CurvatureReport::WORDS,
            Self::RelaxStart | Self::RelaxStep => RelaxationReport::WORDS,
            Self::Publish | Self::Smooth | Self::Normals | Self::Frozen | Self::RelaxFinish => {
                VertexReport::WORDS
            }
            Self::Faces | Self::FaceJobs => FaceReport::WORDS,
            Self::Validate(_) => ValidationReport::WORDS,
            Self::Inspect(_) => InspectionReport::WORDS,
            Self::Build => BuildReport::WORDS,
            Self::Summarize => SummaryReport::WORDS,
            Self::Legalize(_) => LegalizationReport::WORDS,
        }
    }
    fn workgroup_bytes(self, lanes: u32) -> u64 {
        // Round every variable to 16 bytes, including any broadcast slot.
        match self {
            Self::Faces | Self::FaceJobs | Self::Publish | Self::RelaxStart | Self::RelaxFinish => {
                0
            }
            Self::Remesh(stage) => stage.workgroup_bytes(lanes),
            Self::Prepared(
                prepared::Stage::Gather
                | prepared::Stage::Classify
                | prepared::Stage::Match
                | prepared::Stage::Zip,
            ) => 48 + (4 * u64::from(lanes)).next_multiple_of(16),
            Self::Prepared(prepared::Stage::MeshChecks) => 80,
            Self::Prepared(stage @ (prepared::Stage::One | prepared::Stage::OneSubgroups)) => {
                // Routing, the cut bitmap and the compact neighbor index share one arena.
                let subgroup = if matches!(stage, prepared::Stage::OneSubgroups) {
                    48
                } else {
                    0
                };
                4096 + 32 + 256 + 32 + 48 + subgroup + (4 * u64::from(lanes)).next_multiple_of(16)
            }
            Self::Prepared(prepared::Stage::Corefine) => {
                // 1024 candidate block masks in addition to the reductions.
                4096 + 32 + (4 * u64::from(lanes)).next_multiple_of(16)
            }
            Self::Prepared(
                prepared::Stage::Contacts
                | prepared::Stage::Solid
                | prepared::Stage::Candidates
                | prepared::Stage::Cuts
                | prepared::Stage::Verify
                | prepared::Stage::Select
                | prepared::Stage::Cleanup
                | prepared::Stage::Repack
                | prepared::Stage::Index
                | prepared::Stage::Extract
                | prepared::Stage::Compose
                | prepared::Stage::Close,
            ) => 32 + (4 * u64::from(lanes)).next_multiple_of(16),
            Self::Prepared(_) => 0,
            Self::Simplify(Stage::Prepare | Stage::Finish) | Self::PublishProjection => 0,
            Self::Simplify(_)
            | Self::Boundaries
            | Self::Components
            | Self::Regions
            | Self::RelaxStep => 16 + 32 + (4 * u64::from(lanes)).next_multiple_of(16),
            Self::Smooth
            | Self::Normals
            | Self::Analyze
            | Self::Frozen
            | Self::CaptureSurface
            | Self::ProjectVertices => 32 + (4 * u64::from(lanes)).next_multiple_of(16),
            Self::Build => 16 + 32 + 16 + (4 * u64::from(lanes)).next_multiple_of(16),
            Self::Curvature => 32 + (8 * u64::from(lanes)).next_multiple_of(16),
            Self::Inspect(_) => Self::Summarize.workgroup_bytes(lanes) + 96,
            Self::Validate(_) => 16 + 96,  // 21 atomic words
            Self::Legalize(_) => 16 + 176, // broadcast + one GridState (21 + 15 + 6 atomic words)
            Self::Summarize => 16 + 32 + (8 * u64::from(lanes)).next_multiple_of(16), // arena + two scratch words/lane
        }
    }
    fn config(self, lanes: u32) -> WorkgroupConfig {
        let config = WorkgroupConfig::linear(lanes);
        match self {
            Self::Prepared(prepared::Stage::One | prepared::Stage::OneSubgroups) => config
                .with_scratch_words(lanes)
                .with_atomic_scratch_words(1024),
            Self::Prepared(
                prepared::Stage::Gather
                | prepared::Stage::Classify
                | prepared::Stage::Contacts
                | prepared::Stage::Solid
                | prepared::Stage::Candidates
                | prepared::Stage::Cuts
                | prepared::Stage::Corefine
                | prepared::Stage::Verify
                | prepared::Stage::Select
                | prepared::Stage::Match
                | prepared::Stage::Zip
                | prepared::Stage::Cleanup
                | prepared::Stage::Repack
                | prepared::Stage::Index
                | prepared::Stage::Extract
                | prepared::Stage::Compose
                | prepared::Stage::Close,
            ) => config.with_scratch_words(lanes),
            Self::Prepared(_) => config,
            Self::Remesh(stage) => {
                if stage.scratch() {
                    config.with_scratch_words(lanes)
                } else {
                    config
                }
            }
            Self::Simplify(Stage::Prepare | Stage::Finish)
            | Self::Faces
            | Self::FaceJobs
            | Self::Publish
            | Self::RelaxStart
            | Self::RelaxFinish
            | Self::PublishProjection
            | Self::Validate(_)
            | Self::Legalize(_) => config,
            Self::Simplify(_)
            | Self::Build
            | Self::Boundaries
            | Self::Components
            | Self::Regions
            | Self::RelaxStep
            | Self::CaptureSurface
            | Self::ProjectVertices
            | Self::Smooth
            | Self::Normals
            | Self::Analyze
            | Self::Frozen => config.with_scratch_words(lanes),
            Self::Summarize | Self::Inspect(_) | Self::Curvature => {
                config.with_scratch_words(2 * lanes)
            }
        }
    }
}

// None reserves an implicit zero buffer. Validate all supplied buffers,
// including caller-owned reports, before allocating any missing inputs.
#[derive(Clone, Copy)]
struct Input<'a> {
    name: &'static str,
    buffer: Option<&'a wgpu::Buffer>,
    bytes: u64,
}

impl<'a> Input<'a> {
    fn bound(name: &'static str, buffer: &'a wgpu::Buffer, bytes: u64) -> Self {
        Self {
            name,
            buffer: Some(buffer),
            bytes,
        }
    }

    fn materialize(self, device: &wgpu::Device) -> std::borrow::Cow<'a, wgpu::Buffer> {
        use std::borrow::Cow;
        match self.buffer {
            Some(buffer) => Cow::Borrowed(buffer),
            None => Cow::Owned(storage(device, self.name, self.bytes)),
        }
    }
}

#[derive(Debug)]
struct ReportKernel {
    op: Operation,
    device: wgpu::Device,
    pipeline: wgpu::ComputePipeline,
}

impl ReportKernel {
    fn new(device: &wgpu::Device, op: Operation, lanes: u32) -> Result<Self, SetupError> {
        Self::specialized(device, op, lanes, op.source(), &[])
    }
    fn specialized(
        device: &wgpu::Device,
        op: Operation,
        lanes: u32,
        source: &str,
        overrides: &[(&str, f64)],
    ) -> Result<Self, SetupError> {
        Self::with_layout(
            device,
            op,
            lanes,
            source,
            overrides,
            op.slots(),
            op.workgroup_bytes(lanes),
        )
    }

    fn check_limits(
        limits: &wgpu::Limits,
        lanes: u32,
        bindings: u64,
        shared_bytes: u64,
    ) -> Result<(), SetupError> {
        if lanes == 0 {
            return Err(SetupError::ZeroLanes);
        }
        require(
            "workgroup lanes",
            u64::from(lanes),
            u64::from(
                limits
                    .max_compute_invocations_per_workgroup
                    .min(limits.max_compute_workgroup_size_x),
            ),
        )?;
        require(
            "workgroup bytes",
            shared_bytes,
            u64::from(limits.max_compute_workgroup_storage_size),
        )?;
        require(
            "storage bindings",
            bindings,
            u64::from(limits.max_storage_buffers_per_shader_stage),
        )?;
        require("bind groups", 1, u64::from(limits.max_bind_groups))?;
        require(
            "bindings per group",
            bindings,
            u64::from(limits.max_bindings_per_bind_group),
        )?;
        require(
            "non-sampler bindings",
            bindings,
            u64::from(limits.max_non_sampler_bindings),
        )
    }

    // The opt-in experiments can have extra storage bindings or a
    // shared prefix table even though their report layout is unchanged.
    fn with_layout(
        device: &wgpu::Device,
        op: Operation,
        lanes: u32,
        source: &str,
        overrides: &[(&str, f64)],
        bindings: u64,
        shared_bytes: u64,
    ) -> Result<Self, SetupError> {
        Self::check_limits(&device.limits(), lanes, bindings, shared_bytes)?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(op.entry()),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let names = op
            .config(lanes)
            .pipeline_constants(&wesl::mangler::EscapeMangler)
            .expect("nonzero linear workgroup size already checked");
        let mut constants: Vec<_> = names.iter().map(|(n, v)| (n.as_str(), *v)).collect();
        constants.extend_from_slice(overrides);
        if let Operation::Legalize(limit) = op {
            constants.push(("1000", f64::from(limit)));
        }
        if let Operation::Validate(rules) | Operation::Inspect(rules) = op {
            constants.push(("1001", f64::from(u32::from(rules.pillow_allowed))));
        }
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(op.entry()),
            layout: None,
            module: &module,
            entry_point: Some(op.entry()),
            compilation_options: crate::geometry_pipeline_options(&constants),
            cache: None,
        });
        Ok(Self {
            op,
            device: device.clone(),
            pipeline,
        })
    }

    fn bind<R>(
        &self,
        layout: &BatchLayout,
        mesh: &wgpu::Buffer,
        claims: Option<&wgpu::Buffer>,
        output: Option<&wgpu::Buffer>,
    ) -> Result<ReportPass<R>, SetupError> {
        let mesh_input = Input::bound("mesh", mesh, bytes(layout.sizes().mesh_words));
        if let Some(claims) = claims {
            let words = layout.validation_claim_words();
            self.bind_reports(
                layout,
                [mesh_input, Input::bound("claims", claims, bytes(words))],
                output,
            )
        } else {
            self.bind_reports(layout, [mesh_input], output)
        }
    }

    fn bind_reports<R, const N: usize>(
        &self,
        layout: &BatchLayout,
        inputs: [Input<'_>; N],
        output: Option<&wgpu::Buffer>,
    ) -> Result<ReportPass<R>, SetupError> {
        self.bind_scheduled(layout, inputs, output, None)
    }

    fn bind_scheduled<R, const N: usize>(
        &self,
        layout: &BatchLayout,
        inputs: [Input<'_>; N],
        output: Option<&wgpu::Buffer>,
        jobs: Option<&[[u32; 3]]>,
    ) -> Result<ReportPass<R>, SetupError> {
        let count = groups(layout, &self.device.limits())?;
        self.bind_rows(
            count,
            jobs.map_or(count as u64, |j| j.len() as u64),
            inputs,
            output,
            jobs,
        )
    }

    fn bind_rows<R, const N: usize>(
        &self,
        count: u32,
        workgroups: u64,
        inputs: [Input<'_>; N],
        output: Option<&wgpu::Buffer>,
        jobs: Option<&[[u32; 3]]>,
    ) -> Result<ReportPass<R>, SetupError> {
        let limits = self.device.limits();
        for (i, input) in inputs.iter().enumerate() {
            if let Some(buffer) = input.buffer {
                if output == Some(buffer) || inputs[..i].iter().any(|b| b.buffer == Some(buffer)) {
                    return Err(SetupError::AliasedBuffers);
                }
                binding(input.name, buffer, input.bytes, &limits)?;
            } else {
                require(input.name, input.bytes, storage_limit(&limits))?;
            }
        }
        let size = u64::from(count.max(1)) * self.op.report_words() as u64 * 4;
        require("report bytes", size, storage_limit(&limits))?;
        if let Some(buffer) = output {
            binding("reports", buffer, size, &limits)?;
        }
        require(
            "dispatch groups",
            workgroups,
            u64::from(limits.max_compute_workgroups_per_dimension),
        )?;
        if let Some(jobs) = jobs {
            require(
                "schedule bytes",
                size_of_val(jobs) as u64,
                storage_limit(&limits),
            )?;
        }
        let buffers = inputs.map(|input| input.materialize(&self.device));
        let reports = output
            .cloned()
            .unwrap_or_else(|| storage(&self.device, "flat reports", size));
        let schedule = jobs.map(|jobs| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("face jobs"),
                    contents: bytemuck::cast_slice(jobs),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        });
        let entries: Vec<_> = buffers
            .iter()
            .map(|buffer| buffer.as_ref())
            .chain([&reports])
            .chain(schedule.as_ref())
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(self.op.entry()),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(ReportPass {
            device: self.device.clone(),
            pipeline: self.pipeline.clone(),
            bindings,
            reports,
            count,
            workgroups: workgroups as u32,
            label: self.op.entry(),
            output_bytes: u64::from(count) * self.op.report_words() as u64 * 4,
            marker: std::marker::PhantomData,
        })
    }
}

/// A validation pipeline, reusable across batches on one device.
#[derive(Debug)]
pub struct Validator(ReportKernel);

impl Validator {
    /// Ready-linked, read-only `mopmesh::kernels::validate` with entry point `validate`.
    /// Supply workgroup pipeline constants if creating the pipeline yourself.
    pub const WGSL: &'static str = include_str!(concat!(env!("OUT_DIR"), "/flat_validate.wgsl"));

    /// Create a linear pipeline with one workgroup per mesh.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Result<Self, SetupError> {
        Self::with_rules(device, lanes, super::ValidationRules::default())
    }

    /// Specialize the optional checks on the same workgroup pipeline.
    /// Override 1001 controls whether opposite-winding pairs are allowed.
    pub fn with_rules(
        device: &wgpu::Device,
        lanes: u32,
        rules: super::ValidationRules,
    ) -> Result<Self, SetupError> {
        ReportKernel::new(device, Operation::Validate(rules), lanes).map(Self)
    }

    /// Validate the current topology in an uploaded batch, reusing its claims.
    pub fn for_batch(&self, batch: &GpuBatch) -> Result<ValidationPass, SetupError> {
        self.prepare(batch.layout(), batch.mesh(), batch.claims())
    }

    /// Bind caller storage and allocate report slots once. The topology may
    /// be unverified. Check the descriptor table, disjointness and ranges
    /// with [BatchLayout::from_words] before dispatch and again if a writer
    /// can change the layout. Claims need one word per vertex of capacity
    /// at each claim base. They need no initialization. Descriptors must
    /// still reserve disjoint flip claim and edit ranges. Bind only
    /// [BatchLayout::validation_claim_words] claims and no edit buffer.
    pub fn prepare(
        &self,
        layout: &BatchLayout,
        mesh: &wgpu::Buffer,
        claims: &wgpu::Buffer,
    ) -> Result<ValidationPass, SetupError> {
        self.0.bind(layout, mesh, Some(claims), None)
    }

    /// Like [Self::prepare], with caller-owned output for one [ValidationReport]
    /// per mesh. Bind three different whole storage buffers.
    pub fn prepare_into(
        &self,
        layout: &BatchLayout,
        mesh: &wgpu::Buffer,
        claims: &wgpu::Buffer,
        reports: &wgpu::Buffer,
    ) -> Result<ValidationPass, SetupError> {
        self.0.bind(layout, mesh, Some(claims), Some(reports))
    }
}

/// Read live counts, isolated vertices, boundary edges and revision.
/// Assumes validated topology. An accepted descriptor alone cannot
/// establish connectivity. Use [Validator] for unverified inputs.
#[derive(Debug)]
pub struct Summarizer(ReportKernel);

impl Summarizer {
    /// Ready-linked `mopmesh::kernels::summary` with entry point `summarize`.
    /// Supply workgroup pipeline constants if creating the pipeline yourself.
    pub const WGSL: &'static str = include_str!(concat!(env!("OUT_DIR"), "/flat_summary.wgsl"));

    /// Create a read-only pipeline. Reserves two Nibe scratch words per lane.
    pub fn new(device: &wgpu::Device, lanes: u32) -> Result<Self, SetupError> {
        ReportKernel::new(device, Operation::Summarize, lanes).map(Self)
    }

    /// Allocate one summary slot per mesh and bind an uploaded batch.
    pub fn for_batch(&self, batch: &GpuBatch) -> Result<SummaryPass, SetupError> {
        self.prepare(batch.layout(), batch.mesh())
    }

    /// Bind a validated mesh matching this layout and allocate summary slots once.
    pub fn prepare(
        &self,
        layout: &BatchLayout,
        mesh: &wgpu::Buffer,
    ) -> Result<SummaryPass, SetupError> {
        self.0.bind(layout, mesh, None, None)
    }

    /// Like [Self::prepare], with output space for one [SummaryReport] per
    /// mesh. The input and output must be different whole storage buffers.
    pub fn prepare_into(
        &self,
        layout: &BatchLayout,
        mesh: &wgpu::Buffer,
        reports: &wgpu::Buffer,
    ) -> Result<SummaryPass, SetupError> {
        self.0.bind(layout, mesh, None, Some(reports))
    }
}

/// Prepared topology validation, with one [ValidationReport] per mesh.
pub type ValidationPass = ReportPass<ValidationReport>;
/// Prepared validation and surface measurements for each mesh.
pub type InspectionPass = ReportPass<InspectionReport>;
/// Prepared read-only summary, with one [SummaryReport] per mesh.
pub type SummaryPass = ReportPass<SummaryReport>;

/// Bound resources for a reusable dispatch producing reports of type R.
/// Bind [Self::reports] on the GPU or use [Self::prepare_readback] for a CPU copy.
#[must_use = "call encode on the prepared pass to record the GPU operation"]
#[derive(Debug)]
pub struct ReportPass<R> {
    device: wgpu::Device,
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    reports: wgpu::Buffer,
    count: u32,
    workgroups: u32,
    label: &'static str,
    output_bytes: u64,
    marker: std::marker::PhantomData<fn() -> R>,
}

impl<R> ReportPass<R> {
    #[cfg(all(test, feature = "patch-gpu"))]
    pub(crate) fn workgroups(&self) -> u32 {
        self.workgroups
    }

    /// Record without allocating buffers, submitting or reading results.
    /// An empty batch records no commands.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.count == 0 {
            return;
        }
        #[cfg(feature = "workgroup-bench")]
        if matches!(self.label, "prepared_verify" | "prepared_classify") {
            assert_eq!(self.workgroups, self.count);
        }
        #[cfg(any(test, feature = "workgroup-bench"))]
        let mut pass = crate::compute::begin_pass(encoder, self.label);
        #[cfg(not(any(test, feature = "workgroup-bench")))]
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(self.label),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.dispatch_workgroups(self.workgroups, 1, 1);
    }

    /// Whole output binding. The first [Self::len] slots are overwritten
    /// on each execution. An empty batch needs room for one dummy slot.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Size of the written prefix in bytes. Excludes a dummy slot or
    /// leftover output from a larger batch.
    pub fn output_bytes(&self) -> u64 {
        self.output_bytes
    }
    /// Number of reports written by a dispatch.
    pub fn len(&self) -> u32 {
        self.count
    }
    /// Whether this pass records no commands.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

#[test]
fn workgroup_limits_match_specialized_linked_shaders() {
    let wide = [prepared::Stage::One, prepared::Stage::OneSubgroups]
        .map(|stage| (Operation::Prepared(stage), stage.wide_one_source()));
    #[cfg(feature = "workgroup-bench")]
    let reference = [prepared::Stage::One, prepared::Stage::OneSubgroups]
        .into_iter()
        .flat_map(|stage| {
            use crate::workgroup::SplitLayout::{Compact, Wide};
            [Compact, Wide]
                .map(move |layout| (Operation::Prepared(stage), stage.cell_source(layout)))
        });
    #[cfg(not(feature = "workgroup-bench"))]
    let reference = std::iter::empty();
    let operations = [
        Operation::Validate(Default::default()),
        Operation::Inspect(Default::default()),
        Operation::Summarize,
        Operation::Legalize(16),
        Operation::Build,
        Operation::Faces,
        Operation::FaceJobs,
        Operation::Publish,
        Operation::Boundaries,
        Operation::Components,
        Operation::Regions,
        Operation::Curvature,
        Operation::Smooth,
        Operation::Normals,
        Operation::Analyze,
        Operation::Frozen,
        Operation::CaptureSurface,
        Operation::Prepared(prepared::Stage::Begin),
        Operation::Prepared(prepared::Stage::Gather),
        Operation::Prepared(prepared::Stage::Plan),
        Operation::Prepared(prepared::Stage::Fit),
        Operation::Prepared(prepared::Stage::Nearest),
        Operation::Prepared(prepared::Stage::Raycast),
        Operation::Prepared(prepared::Stage::Overlaps),
        Operation::Prepared(prepared::Stage::Contacts),
        Operation::Prepared(prepared::Stage::Rebase),
        Operation::Prepared(prepared::Stage::Close),
        Operation::Prepared(prepared::Stage::Compose),
        Operation::Prepared(prepared::Stage::CheckField),
        Operation::Prepared(prepared::Stage::Extract),
        Operation::Prepared(prepared::Stage::Certify),
        Operation::Prepared(prepared::Stage::PublishIndexed),
        Operation::Prepared(prepared::Stage::XorCaptures),
        Operation::Prepared(prepared::Stage::XorChecks),
        Operation::Prepared(prepared::Stage::MeshChecks),
        Operation::Prepared(prepared::Stage::One),
        Operation::Prepared(prepared::Stage::OneSubgroups),
        Operation::Prepared(prepared::Stage::Index),
        Operation::Prepared(prepared::Stage::Select),
        Operation::Prepared(prepared::Stage::Classify),
        Operation::Prepared(prepared::Stage::Verify),
        Operation::Prepared(prepared::Stage::Corefine),
        Operation::Prepared(prepared::Stage::Cuts),
        Operation::Prepared(prepared::Stage::Candidates),
        Operation::Prepared(prepared::Stage::Distance),
        Operation::Prepared(prepared::Stage::Solid),
        Operation::ProjectVertices,
        Operation::PublishProjection,
        Operation::RelaxStart,
        Operation::RelaxStep,
        Operation::RelaxFinish,
        Operation::Simplify(Stage::Prepare),
        Operation::Simplify(Stage::Start),
        Operation::Simplify(Stage::One),
        Operation::Simplify(Stage::Batch),
        Operation::Simplify(Stage::Finish),
        Operation::Remesh(remesh::Stage::Start),
        Operation::Remesh(remesh::Stage::Seed),
        Operation::Remesh(remesh::Stage::Tags),
        Operation::Remesh(remesh::Stage::Prepare),
        Operation::Remesh(remesh::Stage::Choose),
        Operation::Remesh(remesh::Stage::Edit),
        Operation::Remesh(remesh::Stage::Begin),
        Operation::Remesh(remesh::Stage::Relax),
        Operation::Remesh(remesh::Stage::Assess),
        Operation::Remesh(remesh::Stage::Decide),
        Operation::Remesh(remesh::Stage::Save),
        Operation::Remesh(remesh::Stage::Finish),
    ];
    for (op, source) in operations
        .into_iter()
        .map(|op| (op, op.source()))
        .chain(wide)
        .chain(reference)
    {
        let module = naga::front::wgsl::parse_str(source).unwrap();
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            match op {
                Operation::Prepared(prepared::Stage::OneSubgroups) => {
                    naga::valid::Capabilities::SUBGROUP
                }
                _ => naga::valid::Capabilities::empty(),
            },
        )
        .validate(&module)
        .unwrap();
        for lanes in [1, 3, 64, 128, 256] {
            let constants = op
                .config(lanes)
                .pipeline_constants(&wesl::mangler::EscapeMangler)
                .unwrap()
                .into_iter()
                .collect();
            let (specialized, _) = naga::back::pipeline_constants::process_overrides(
                &module,
                &info,
                Some((naga::ShaderStage::Compute, op.entry())),
                &constants,
            )
            .unwrap();
            let report_slot = match op {
                Operation::FaceJobs => {
                    // Three scalar words. A vec3u would silently change
                    // the array stride to 16 bytes.
                    let job = specialized
                        .global_variables
                        .iter()
                        .find(|(_, v)| v.binding.as_ref().is_some_and(|b| b.binding == 4))
                        .unwrap()
                        .1;
                    let naga::TypeInner::Array { stride, .. } = specialized.types[job.ty].inner
                    else {
                        panic!("expected job array")
                    };
                    assert_eq!(stride as usize, size_of::<[u32; 3]>());
                    3
                }
                _ => op.slots() - 1,
            };
            let output = specialized
                .global_variables
                .iter()
                .find(|(_, v)| {
                    v.binding
                        .as_ref()
                        .is_some_and(|b| u64::from(b.binding) == report_slot)
                })
                .unwrap()
                .1;
            let naga::TypeInner::Array { stride, .. } = specialized.types[output.ty].inner else {
                panic!("expected report array")
            };
            assert_eq!(stride as usize, op.report_words() * 4);
            if let Operation::Simplify(stage) = op {
                let expected: &[(u32, u64)] = match stage {
                    Stage::Prepare => &[(5, 24)],
                    Stage::Start => &[
                        (3, crate::workgroup::SimplificationFace::BYTES as u64),
                        (4, simplify::VERTEX_BYTES),
                        (6, 16),
                    ],
                    _ => &[],
                };
                for &(binding, bytes) in expected {
                    let (_, v) = specialized
                        .global_variables
                        .iter()
                        .find(|(_, v)| v.binding.as_ref().is_some_and(|b| b.binding == binding))
                        .unwrap();
                    let naga::TypeInner::Array { stride, .. } = specialized.types[v.ty].inner
                    else {
                        panic!("expected storage array")
                    };
                    assert_eq!(u64::from(stride), bytes, "{stage:?} binding {binding}");
                }
            }
            let mut layouts = naga::proc::Layouter::default();
            layouts.update(specialized.to_ctx()).unwrap();
            let bytes: u64 = specialized
                .global_variables
                .iter()
                .filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup)
                .map(|(_, v)| u64::from(layouts[v.ty].size.next_multiple_of(16)))
                .sum();
            assert_eq!(bytes, op.workgroup_bytes(lanes), "{op:?} at {lanes} lanes");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_checks_every_layout_and_takes_independent_maxima() {
        let mut limits = wgpu::Limits::default();
        let vertices = BatchLayout::empty(&[Counts {
            vertices: 64,
            ..Default::default()
        }])
        .unwrap();
        let edges = BatchLayout::empty(&[Counts {
            vertices: 4,
            edges: 5,
            faces: 2,
        }])
        .unwrap();
        assert_eq!(BatchScratch::requirements(&[], &limits), Ok((0, 0)));
        assert_eq!(bytes(0), 4);
        for layouts in [[&vertices, &edges], [&edges, &vertices]] {
            assert_eq!(BatchScratch::requirements(&layouts, &limits), Ok((66, 46)));
        }
        limits.max_buffer_size = bytes(vertices.sizes().mesh_words) - 1;
        assert!(GpuBatch::check_limits(&edges, &limits).is_ok());
        assert!(BatchScratch::requirements(&[&edges, &vertices], &limits).is_err());
    }
}
