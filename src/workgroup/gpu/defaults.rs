//! Device-scoped pipelines. Bindings belong to each pass. Position reports follow their field.
use super::{
    Batch, BatchLayout, BatchScratch, Counts, GpuBatch, GridAttributes, GridConfig, GridLegalizer,
    LegalizationPass, SetupError, Summarizer, SummaryPass, ValidationPass, Validator,
};
use std::sync::{Arc, OnceLock};

/// Default linear workgroup size for mesh operations. Publication uses one
/// lane. Self-contact, solid orientation and Boolean split verification
/// can specialize to 128 or 256 lanes.
pub const DEFAULT_LANES: u32 = 64;

// Only immutable device-limit checks can fail here. Attribute and output
// binding errors belong to the individual pass and must never be cached.
pub(super) type Pipeline<T> = OnceLock<Result<T, SetupError>>;

#[derive(Debug)]
pub(super) struct Defaults {
    pub(super) device: wgpu::Device,
    validation: Pipeline<Validator>,
    pub(super) simplicial: Pipeline<Validator>,
    pub(super) remesh: [Pipeline<super::ReportKernel>; super::remesh::STAGE_COUNT],
    pub(super) simplify: [Pipeline<super::ReportKernel>; 5],
    summary: Pipeline<Summarizer>,
    legalization: Pipeline<GridLegalizer>,
    pub(super) fields: std::sync::Mutex<Vec<std::sync::Weak<wgpu::Buffer>>>,
    pub(super) publish: Pipeline<super::ReportKernel>,
    pub(super) boundaries: Pipeline<super::ReportKernel>,
    pub(super) components: Pipeline<super::ReportKernel>,
    pub(super) regions: Pipeline<super::ReportKernel>,
    pub(super) triangles: Pipeline<super::TriangleBuilder>,
    pub(super) curvature: Pipeline<super::ReportKernel>,
    inspection: [Pipeline<super::ReportKernel>; 2],
    pub(super) analyze: Pipeline<super::ReportKernel>,
    pub(super) frozen: Pipeline<super::ReportKernel>,
    pub(super) smooth: Pipeline<super::ReportKernel>,
    pub(super) normals: Pipeline<super::ReportKernel>,
    pub(super) capture_surface: Pipeline<super::ReportKernel>,
    #[cfg(feature = "workgroup-bench")]
    pub(super) contact_experiment: bool,
    #[cfg(feature = "workgroup-bench")]
    pub(super) effort_layout: Option<crate::workgroup::SplitLayout>,
    #[cfg(feature = "workgroup-bench")]
    pub(super) boolean_control: Option<(crate::workgroup::SplitLayout, bool)>,
    pub(super) reuse_verifier: Option<[[Pipeline<super::ReportKernel>; 2]; 2]>,
    #[cfg(feature = "workgroup-bench")]
    pub(super) indexed_experiment: Option<(u32, super::ReportKernel)>,
    #[cfg(feature = "workgroup-bench")]
    pub(super) fixed_validation: bool,
    // Additional lazy 64/128 specializations of Contacts and Solid.
    pub(super) narrow_validation: [[Pipeline<super::ReportKernel>; 2]; 2],
    pub(super) adaptive_verifier: Option<[Pipeline<super::ReportKernel>; 2]>,
    pub(super) split_variants: super::prepared::SplitKernels,
    pub(super) prepared: [Pipeline<super::ReportKernel>; super::prepared::STAGE_COUNT],
    pub(super) project_vertices: Pipeline<super::ReportKernel>,
    pub(super) publish_projection: Pipeline<super::ReportKernel>,
    pub(super) relax_start: Pipeline<super::ReportKernel>,
    pub(super) relax_step: Pipeline<super::ReportKernel>,
    pub(super) relax_finish: Pipeline<super::ReportKernel>,
}

/// Shared default pipelines for batches on one device.
///
/// Use this when uploading multiple batches. Clones and batches created
/// from this runtime share the same lazy pipelines. Each upload has
/// private topology and scratch unless you opt into [Self::scratch].
/// There is no global cache and this handle does not own a queue.
///
/// Backend errors follow wgpu's error handling. If pipeline creation
/// fails inside a device error scope, discard the affected runtime
/// and its batches, or use a new explicit pipeline after recovery.
///
/// ```no_run
/// use mopmesh::{wgpu, workgroup::{Batch, gpu::{Runtime, SetupError}}};
/// fn record(device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder,
///           batches: &[Batch]) -> Result<Vec<wgpu::Buffer>, SetupError> {
///     let runtime = Runtime::new(device);
///     let mut reports = Vec::new();
///     for batch in batches {
///         let pass = runtime.upload(batch)?.summarize()?;
///         pass.encode(encoder);
///         reports.push(pass.reports().clone());
///     }
///     Ok(reports)
/// }
/// ```
#[derive(Clone, Debug)]
pub struct Runtime(pub(super) Arc<Defaults>);

impl Runtime {
    /// Retain the device. No GPU allocations or compilation until first use.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::configured(device, false)
    }

    /// Opt into adaptive fragment verification for prepared Booleans.
    /// The GPU can use both source BVHs on large, spatially ordered
    /// inputs. It keeps the ordinary admission rules and may scan
    /// instead. The extra cost probe can slow down scattered meshes.
    pub fn with_adaptive_verification(device: &wgpu::Device) -> Self {
        Self::configured(device, true)
    }

    /// Scan the subdivision, reusing same-operand contact results only
    /// for triangles proved identical to their immutable certified source.
    /// All links, cross-operand and changed pairs still get checked. This
    /// variant uses eight storage bindings and 512 extra workgroup bytes.
    /// It can cost more on small or extensively changed meshes.
    pub fn with_contact_reuse(device: &wgpu::Device) -> Self {
        let mut rt = Self::new(device);
        Arc::get_mut(&mut rt.0).expect("new runtime").reuse_verifier = Some(Default::default());
        rt
    }

    fn configured(device: &wgpu::Device, adaptive: bool) -> Self {
        Self(Arc::new(Defaults {
            adaptive_verifier: adaptive.then(Default::default),
            split_variants: Default::default(),
            device: device.clone(),
            validation: OnceLock::new(),
            simplicial: OnceLock::new(),
            remesh: Default::default(),
            simplify: Default::default(),
            summary: OnceLock::new(),
            legalization: OnceLock::new(),
            fields: Default::default(),
            publish: OnceLock::new(),
            boundaries: OnceLock::new(),
            components: OnceLock::new(),
            regions: OnceLock::new(),
            triangles: OnceLock::new(),
            curvature: OnceLock::new(),
            inspection: Default::default(),
            analyze: OnceLock::new(),
            frozen: OnceLock::new(),
            smooth: OnceLock::new(),
            normals: OnceLock::new(),
            capture_surface: OnceLock::new(),
            #[cfg(feature = "workgroup-bench")]
            contact_experiment: false,
            #[cfg(feature = "workgroup-bench")]
            effort_layout: None,
            #[cfg(feature = "workgroup-bench")]
            boolean_control: None,
            reuse_verifier: None,
            #[cfg(feature = "workgroup-bench")]
            indexed_experiment: None,
            #[cfg(feature = "workgroup-bench")]
            fixed_validation: false,
            narrow_validation: Default::default(),
            prepared: std::array::from_fn(|_| Default::default()),
            project_vertices: OnceLock::new(),
            publish_projection: OnceLock::new(),
            relax_start: OnceLock::new(),
            relax_step: OnceLock::new(),
            relax_finish: OnceLock::new(),
        }))
    }

    /// Upload validated topology with private scratch and shared pipelines.
    pub fn upload(&self, batch: &Batch) -> Result<GpuBatch, SetupError> {
        Ok(self.scratch(&[batch.layout()])?.upload_checked(batch))
    }

    /// Like [GpuBatch::allocate_empty] with shared pipelines and private scratch.
    pub fn allocate_empty(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        capacities: &[Counts],
    ) -> Result<GpuBatch, SetupError> {
        let layout = BatchLayout::empty(capacities).map_err(SetupError::Layout)?;
        Ok(self.scratch(&[&layout])?.initialize(encoder, layout))
    }

    /// Reserve shared scratch for batches that will run in order.
    pub fn scratch(&self, layouts: &[&BatchLayout]) -> Result<BatchScratch, SetupError> {
        let (claims, edits) = BatchScratch::requirements(layouts, &self.0.device.limits())?;
        Ok(BatchScratch::allocate(self.0.clone(), claims, edits))
    }
}

impl Batch {
    /// Upload this validated batch with private scratch. Requires
    /// `workgroup-gpu`. No pipeline is built until an operation needs it.
    /// For multiple uploads, [Runtime::upload] also reuses the pipelines.
    /// Use [BatchScratch::upload] for ordered batches sharing scratch.
    pub fn upload(&self, device: &wgpu::Device) -> Result<GpuBatch, SetupError> {
        Runtime::new(device).upload(self)
    }
}

impl GpuBatch {
    /// Prepare a topology check using the default [crate::workgroup::ValidationRules].
    /// Each call allocates fresh reports. Encode the pass to run it.
    /// Order uses of shared [BatchScratch] on a single queue.
    pub fn validate(&self) -> Result<ValidationPass, SetupError> {
        let defaults = &self.scratch.defaults;
        defaults
            .validation
            .get_or_init(|| Validator::new(&defaults.device, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?
            .for_batch(self)
    }

    /// Validate each mesh and count surface components, boundary loops
    /// and handles on the same snapshot. See [Self::inspect_topology_with_rules].
    pub fn inspect_topology(&self) -> Result<super::InspectionPass, SetupError> {
        self.inspect_topology_with_rules(Default::default())
    }

    /// Inspect untrusted connectivity in a checked, disjoint allocation.
    /// Validation stops a bad mesh before measurements. Choose
    /// [crate::workgroup::ValidationRules::simplicial] to reject closed
    /// two-face components. Geometry and self-intersections are outside this check.
    ///
    /// Uses shared claims in queue order, plus 24 private bytes per vertex
    /// slot and one [crate::workgroup::InspectionReport] per mesh. For
    /// connectivity alone use [Self::validate]. To reuse measurements
    /// on validated input see [crate::workgroup::SurfaceTopology::from_reports].
    pub fn inspect_topology_with_rules(
        &self,
        rules: crate::workgroup::ValidationRules,
    ) -> Result<super::InspectionPass, SetupError> {
        use super::{Input, Operation, ReportKernel, bytes};
        let defaults = &self.scratch.defaults;
        // Keep the cache key exhaustive when more validation rules arrive.
        let crate::workgroup::ValidationRules { pillow_allowed } = rules;
        let kernel = defaults.inspection[usize::from(pillow_allowed)]
            .get_or_init(|| {
                ReportKernel::new(&defaults.device, Operation::Inspect(rules), DEFAULT_LANES)
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let size = bytes(self.layout.sizes().rows.vertices);
        let scratch = |name, bytes| Input {
            name,
            buffer: None,
            bytes,
        };
        kernel.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound(
                    "claims",
                    self.claims(),
                    bytes(self.layout.validation_claim_words()),
                ),
                scratch("inspection links", size * 2),
                scratch("temporary links", size * 2),
                scratch("inspection labels", size),
                scratch("temporary labels", size),
            ],
            None,
        )
    }

    /// Prepare a live topology summary of each validated mesh.
    /// Each call allocates fresh reports. Encode the pass to run it.
    pub fn summarize(&self) -> Result<SummaryPass, SetupError> {
        let defaults = &self.scratch.defaults;
        defaults
            .summary
            .get_or_init(|| Summarizer::new(&defaults.device, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?
            .for_batch(self)
    }

    /// Prepare [GridLegalizer] with [GridConfig::default]. Pass a buffer
    /// of integer grid points or [GridAttributes] with protected edges.
    /// Supply a planar embedding. This topology-only operation cannot
    /// transfer edge, face or corner attributes.
    ///
    /// Each call allocates fresh reports and, when omitted, a zero-filled
    /// flag table. Encode the pass to run it. Reuse the prepared pass to
    /// avoid allocations and consume its results before overwriting them.
    /// Order uses of shared [BatchScratch] on a single queue.
    pub fn legalize<'a>(
        &self,
        attributes: impl Into<GridAttributes<'a>>,
    ) -> Result<LegalizationPass, SetupError> {
        let defaults = &self.scratch.defaults;
        defaults
            .legalization
            .get_or_init(|| GridLegalizer::new(&defaults.device, GridConfig::default()))
            .as_ref()
            .map_err(Clone::clone)?
            .for_batch(self, attributes)
    }
}
