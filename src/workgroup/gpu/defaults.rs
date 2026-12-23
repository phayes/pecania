//! Device-scoped pipelines. Bindings belong to each pass. Position reports follow their field.
use super::{
    BatchLayout, BatchScratch, Counts, GpuBatch, GridAttributes, GridConfig, GridLegalizer, Kernel,
    LegalizationPass, Pipeline, SetupError, Summarizer, SummaryPass, ValidationPass, Validator,
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock},
};

/// Default number of lanes (GPU threads) per workgroup. Publication uses one lane.
/// On supported devices, index construction, self-contact checks, solid orientation,
/// Boolean split verification, simplification and meshlet construction can use
/// 128 or 256 lanes.
pub const DEFAULT_LANES: u32 = 64;

type PipelineCell = Arc<OnceLock<Result<Pipeline, SetupError>>>;

#[derive(Debug)]
pub(super) struct Defaults {
    pub(super) device: wgpu::Device,
    pub(super) fields: Mutex<Vec<std::sync::Weak<wgpu::Buffer>>>,
    pub(super) reuse_verifier: bool,
    pub(super) adaptive_verifier: bool,
    pipelines: Mutex<HashMap<(Kernel, u32), PipelineCell>>,
}

impl Defaults {
    // Release the map lock before compiling. Only immutable pipeline setup
    // belongs in this cache. Bindings are validated on every pass.
    pub(super) fn pipeline(&self, op: Kernel, lanes: u32) -> Result<Pipeline, SetupError> {
        let cell = self
            .pipelines
            .lock()
            .unwrap()
            .entry((op, lanes))
            .or_default()
            .clone();
        cell.get_or_init(|| Pipeline::new(&self.device, op, lanes))
            .clone()
    }
    /// Tries 256 lanes, then 128. Returns the first size at or below `wanted`
    /// that fits the device limits for every kernel. Falls back to
    /// [`DEFAULT_LANES`] without checking that size.
    pub(super) fn lanes_up_to(&self, wanted: u32, kernels: &[Kernel]) -> u32 {
        let limits = self.device.limits();
        let supported = |lanes: u32| {
            lanes <= wanted
                && kernels
                    .iter()
                    .all(|&kernel| Pipeline::check_limits(kernel, &limits, lanes).is_ok())
        };
        [256, 128]
            .into_iter()
            .find(|&lanes| supported(lanes))
            .unwrap_or(DEFAULT_LANES)
    }
    pub(super) fn builder(&self) -> Result<super::TriangleBuilder, SetupError> {
        self.pipeline(Kernel::Build, DEFAULT_LANES)
            .map(super::TriangleBuilder)
    }
    pub(super) fn validator(
        &self,
        rules: crate::workgroup::ValidationRules,
    ) -> Result<Validator, SetupError> {
        self.pipeline(Kernel::Validate(rules.pillow_allowed), DEFAULT_LANES)
            .map(Validator)
    }
}

/// Shared default pipelines for batches on one device.
///
/// Use this when allocating multiple batches. Clones and batches created
/// from this runtime share the same lazy pipelines. Each allocation has
/// private topology and scratch unless you opt into [Self::scratch].
/// There is no global cache and this handle does not own a queue.
///
/// Backend errors follow wgpu's error handling. If pipeline creation
/// fails inside a device error scope, discard the affected runtime
/// and its batches, or use a new explicit pipeline after recovery.
#[derive(Clone, Debug)]
pub struct Runtime(pub(super) Arc<Defaults>);

impl Runtime {
    /// Retain the device. No GPU allocations or compilation until first use.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::configured(device, false)
    }

    /// Let the GPU choose how to verify triangle fragments in prepared Booleans.
    /// For large inputs it can search both meshes' trees or scan all faces.
    /// The same input limits apply. Sampling the trees can add overhead when
    /// many triangle boxes overlap.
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
        Arc::get_mut(&mut rt.0).expect("new runtime").reuse_verifier = true;
        rt
    }

    fn configured(device: &wgpu::Device, adaptive: bool) -> Self {
        Self(Arc::new(Defaults {
            adaptive_verifier: adaptive,
            reuse_verifier: false,
            device: device.clone(),
            pipelines: Default::default(),
            fields: Default::default(),
        }))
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

impl GpuBatch {
    /// Prepare a topology check using the default [crate::workgroup::ValidationRules].
    /// Each call allocates fresh reports. Encode the pass to run it.
    /// Order uses of shared [BatchScratch] on a single queue.
    pub fn validate(&self) -> Result<ValidationPass, SetupError> {
        let defaults = &self.scratch.defaults;
        defaults.validator(Default::default())?.for_batch(self)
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
        use super::{Input, bytes};
        let defaults = &self.scratch.defaults;
        let kernel = defaults.pipeline(Kernel::Inspect(rules.pillow_allowed), DEFAULT_LANES)?;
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
        Summarizer(defaults.pipeline(Kernel::Summarize, DEFAULT_LANES)?).for_batch(self)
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
        let config = GridConfig::default();
        GridLegalizer(defaults.pipeline(Kernel::Legalize(config.pass_limit), config.lanes)?)
            .for_batch(self, attributes)
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn wide_workgroups_respect_the_device_limits() {
    let kernels = [Kernel::SimplifyStart, Kernel::SimplifyAdvance];
    let lanes = |limits| {
        let runtime = Runtime::new(&super::testing::device_with(limits).0);
        [256, 128, 64].map(|wanted| runtime.0.lanes_up_to(wanted, &kernels))
    };
    assert_eq!(lanes(wgpu::Limits::default()), [256, 128, 64]);
    let narrow = wgpu::Limits {
        max_compute_invocations_per_workgroup: 128,
        ..Default::default()
    };
    assert_eq!(lanes(narrow), [128, 128, 64]);
    let short = wgpu::Limits {
        max_compute_workgroup_size_x: 100,
        ..Default::default()
    };
    assert_eq!(lanes(short), [64; 3]);
    // SimplifyStart uses four 4-byte words per lane. Space for 200 lanes rules
    // out 256 but allows 128.
    let small = wgpu::Limits {
        max_compute_workgroup_storage_size: 4 * 4 * 200,
        ..Default::default()
    };
    assert_eq!(lanes(small), [128, 128, 64]);
}
