//! Immutable snapshot, optional source identities and a Nibe index.
mod boolean;
mod indexed;
use super::{Imported, IndexedMesh, input};
pub use indexed::IndexedPreparation;
mod cleanup;
pub use cleanup::{BooleanAttributes, BooleanCleanup, BooleanEdits, CleanupReport};
mod compose;
pub use compose::{BlendPass, ClosedFields, ClosingPass, ComposedFields, SampledFields};
mod field;
mod large_index;
pub use boolean::{BooleanPass, BooleanSource, CheckedMesh, SolidPreparation};
pub use field::{FieldOutput, FieldPass};
use large_index::{LargeMesh, TreeBuffers, build_large_indexes};
mod solid;
use super::{
    BatchLayout, DEFAULT_LANES, Defaults, DevicePass, GpuBatch, Input, Kernel as Stage, Pipeline,
    Positions, ReferenceSurface, ReportPass, ReportReadback, SetupError, params, require, storage,
    storage_limit,
};
use crate::workgroup::{
    BoxJob, BoxReport, ContactReport, PointJob, PreparedReport, QueryHit, RayHit, RayJob,
};
pub use pair::{
    BooleanOptions, BooleanPolicy, BooleanResult, BooleanTriangulation, BooleanWorkspace,
    Intersections, PackedSolids, PreparedPair, Refinement, SeamPair, SeamReport, SeamStatus,
};
pub use solid::{PreparedGeometry, PreparedSolid};
use std::sync::Arc;

use crate::workgroup::SplitLayout;
mod pair;

impl Stage {
    // Keep the ordinary width when the optional link index would not fit.
    fn has_link_index(self, limits: &wgpu::Limits) -> bool {
        self == Self::Verify && Self::VerifyIncident.fits(limits, self.lanes(limits))
    }

    fn link_kernel(self, defaults: &Defaults, layout: SplitLayout) -> Result<Pipeline, SetupError> {
        let limits = defaults.device.limits();
        let stage = match self {
            Self::Verify if self.has_link_index(&limits) => Self::VerifyIncident,
            Self::Verify => Self::VerifyLinked,
            Self::Classify => Self::ClassifyLinked,
            _ => unreachable!(),
        };
        defaults.pipeline(stage.for_layout(layout), self.lanes(&limits))
    }

    fn split_for_jobs(
        self,
        defaults: &Defaults,
        layout: SplitLayout,
        jobs: u32,
        capacity: u32,
        triangulation: BooleanTriangulation,
    ) -> Result<Pipeline, SetupError> {
        let limits = defaults.device.limits();
        let stage = if triangulation == BooleanTriangulation::Ranked {
            Self::CorefineRanked
        } else {
            Self::CorefineDeferred
        };
        let width = if self.single_width(&limits, jobs, capacity) {
            256
        } else {
            self.deferred_lanes(&limits)
        };
        defaults.pipeline(stage.for_layout(layout), width)
    }

    fn single_width(self, limits: &wgpu::Limits, jobs: u32, capacity: u32) -> bool {
        jobs == 1 && capacity > 128 && self.fits(limits, 256)
    }

    fn deferred_kernel(
        self,
        defaults: &Defaults,
        layout: SplitLayout,
    ) -> Result<Pipeline, SetupError> {
        let limits = defaults.device.limits();
        let stage = match self {
            Self::Verify if self.has_link_index(&limits) => Self::VerifySweep,
            Self::Verify => Self::VerifyDeferred,
            Self::Classify => Self::ClassifyDeferred,
            _ => unreachable!(),
        };
        defaults.pipeline(stage.for_layout(layout), self.deferred_lanes(&limits))
    }

    fn for_layout(self, layout: SplitLayout) -> Self {
        if layout == SplitLayout::Compact {
            return self;
        }
        match self {
            Self::One => Self::OneWide,
            Self::OneSubgroups => Self::OneWideSubgroups,
            Self::Corefine => Self::CorefineWide,
            Self::CorefineRanked => Self::CorefineRankedWide,
            Self::CorefineDeferred => Self::CorefineDeferredWide,
            Self::Verify => Self::VerifyWide,
            Self::VerifyIndexed => Self::VerifyIndexedWide,
            Self::VerifyReuse => Self::VerifyReuseWide,
            Self::VerifyReuseDeferred => Self::VerifyReuseDeferredWide,
            Self::VerifyLinked => Self::VerifyLinkedWide,
            Self::VerifyIncident => Self::VerifyIncidentWide,
            Self::VerifySweep => Self::VerifySweepWide,
            Self::VerifyDeferred => Self::VerifyDeferredWide,
            Self::Classify => Self::ClassifyWide,
            Self::ClassifyLinked => Self::ClassifyLinkedWide,
            Self::ClassifyDeferred => Self::ClassifyDeferredWide,
            Self::Select => Self::SelectWide,
            Self::Index => Self::IndexWide,
            Self::Cleanup => Self::CleanupWide,
            _ => unreachable!("only split consumers vary with layout"),
        }
    }

    fn split_kernel(
        self,
        defaults: &Defaults,
        layout: SplitLayout,
    ) -> Result<Pipeline, SetupError> {
        defaults.pipeline(
            self.for_layout(layout),
            self.lanes(&defaults.device.limits()),
        )
    }

    // Only the deferred splitter uses an active-face bitmap. A second
    // wave at 128 lanes improves large batches without the small-mesh
    // cost of 256 lanes. Keep the retry pair on its original schedule.
    fn deferred_lanes(self, limits: &wgpu::Limits) -> u32 {
        if matches!(self, Self::Corefine) && self.fits(limits, 128) {
            return 128;
        }
        self.lanes(limits)
    }

    fn fits(self, limits: &wgpu::Limits, width: u32) -> bool {
        width <= limits.max_compute_workgroup_size_x
            && width <= limits.max_compute_invocations_per_workgroup
            && self.workgroup_bytes(width) <= u64::from(limits.max_compute_workgroup_storage_size)
    }

    fn lanes(self, limits: &wgpu::Limits) -> u32 {
        if matches!(
            self,
            Self::Contacts
                | Self::Solid
                | Self::Verify
                | Self::VerifyReuse
                | Self::VerifyReuseDeferred
                | Self::MeshChecks
                | Self::Candidates
                | Self::One
                | Self::OneSubgroups
                | Self::Cuts
                | Self::Classify
                | Self::Index
                | Self::Gather
                | Self::Sort
                | Self::Plan
                | Self::Fit
        ) {
            for width in [256, 128] {
                if self.fits(limits, width) {
                    return width;
                }
            }
        }
        // Pipeline validates the minimum width and scratch as well.
        DEFAULT_LANES
    }

    pub(super) fn validation_kernel(
        self,
        defaults: &Defaults,
        preferred: u32,
    ) -> Result<Pipeline, SetupError> {
        defaults.pipeline(self, preferred.min(self.lanes(&defaults.device.limits())))
    }

    fn kernel(self, defaults: &Defaults) -> Result<Pipeline, SetupError> {
        defaults.pipeline(self, self.lanes(&defaults.device.limits()))
    }
}

// A single width serves every mesh in this dispatch. On M1 Max, the
// seventh concurrent mesh made 128 lanes faster than 256 even for
// large surfaces. See docs/boolean_validation.md for the crossover.
pub(super) fn validation_width(max_faces: u32, meshes: usize) -> u32 {
    let ceiling = if meshes > 6 { 128 } else { 256 };
    max_faces.clamp(DEFAULT_LANES, ceiling).next_power_of_two()
}

#[test]
fn only_deferred_split_uses_wider_queue() {
    let stage = Stage::Corefine;
    let mut limits = wgpu::Limits::default();
    assert_eq!(stage.lanes(&limits), DEFAULT_LANES);
    assert_eq!(stage.deferred_lanes(&limits), 128);
    assert!(!stage.single_width(&limits, 1, 128));
    assert!(stage.single_width(&limits, 1, 129));
    assert!(!stage.single_width(&limits, 2, 2150));
    limits.max_compute_invocations_per_workgroup = 128;
    assert!(!stage.single_width(&limits, 1, 2150));
    limits.max_compute_invocations_per_workgroup = 256;
    limits.max_compute_workgroup_storage_size = stage.workgroup_bytes(256) as u32 - 1;
    assert!(!stage.single_width(&limits, 1, 2150));
    limits.max_compute_workgroup_storage_size = stage.workgroup_bytes(128) as u32 - 1;
    assert_eq!(stage.deferred_lanes(&limits), DEFAULT_LANES);
}

#[test]
fn link_index_fits_without_narrowing_the_group() {
    let mut limits = wgpu::Limits::default();
    let stage = Stage::Verify;
    let op = stage;
    for width in [256, 128, 64] {
        limits.max_compute_workgroup_size_x = width;
        limits.max_compute_workgroup_storage_size = (op.workgroup_bytes(width) + 8192) as u32;
        assert!(stage.has_link_index(&limits));
        assert!(!Stage::Classify.has_link_index(&limits));
        limits.max_compute_workgroup_storage_size -= 1;
        assert!(!stage.has_link_index(&limits));
        assert_eq!(stage.lanes(&limits), width);
    }
}

#[test]
fn validation_width_respects_device_limits() {
    for stage in [
        Stage::Contacts,
        Stage::Solid,
        Stage::Verify,
        Stage::Candidates,
        Stage::Cuts,
        Stage::Classify,
        Stage::Index,
        Stage::Gather,
        Stage::Sort,
        Stage::Fit,
    ] {
        let mut limits = wgpu::Limits::default();
        assert_eq!(stage.lanes(&limits), 256);
        limits.max_compute_workgroup_size_x = 255;
        assert_eq!(stage.lanes(&limits), 128);
        limits.max_compute_invocations_per_workgroup = 127;
        assert_eq!(stage.lanes(&limits), 64);
        let mut limits = wgpu::Limits::default();
        for width in [256, 128] {
            limits.max_compute_workgroup_storage_size = stage.workgroup_bytes(width) as u32;
            assert_eq!(stage.lanes(&limits), width);
            limits.max_compute_workgroup_storage_size -= 1;
            assert_eq!(stage.lanes(&limits), width / 2);
        }
    }
    assert_eq!(Stage::Select.lanes(&wgpu::Limits::default()), 64);
    let mut limits = wgpu::Limits {
        max_compute_workgroup_storage_size: Stage::Verify.workgroup_bytes(256) as u32 + 511,
        ..Default::default()
    };
    assert_eq!(Stage::VerifyReuse.lanes(&limits), 128);
    limits.max_compute_workgroup_storage_size += 1;
    assert_eq!(Stage::VerifyReuse.lanes(&limits), 256);
}

#[test]
fn validation_width_accounts_for_mesh_count_and_capacity() {
    let faces = [0, 64, 65, 128, 129, u32::MAX];
    assert_eq!(validation_width(0, 0), 64);
    assert_eq!(
        faces.map(|n| validation_width(n, 6)),
        [64, 64, 128, 128, 256, 256]
    );
    assert_eq!(
        faces.map(|n| validation_width(n, 7)),
        [64, 64, 128, 128, 128, 128]
    );
}

/// Minimum number of reserved triangles for sharing one mesh across workgroups.
const LARGE_FACES: u32 = 8192;
/// A mesh must also reserve at least one eighth of the batch's triangle slots, rounded down.
const LARGE_SHARE: u32 = 8;

/// Capabilities to prepare. Plain captures support point queries by scan.
#[derive(Clone, Copy, Debug)]
pub struct Preparation {
    face_limit: u32,
    features: bool,
    indexed: bool,
    refit: bool,
}

/// Bytes in each binding, including a dummy row where necessary.
/// Excludes input buffers and per-query storage. The reusable pass
/// retains build scratch for recapture.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparedStorage {
    pub triangles: u64,
    pub captures: u64,
    pub descriptors: u64,
    pub features: u64,
    pub items: u64,
    pub sorted_items: u64,
    pub branches: u64,
    pub nodes: u64,
    pub reservations: u64,
}

fn node_count(leaves: u32) -> u32 {
    leaves - u32::from(leaves >= 2)
}

impl Preparation {
    /// Refuse meshes with more live faces than this, before reading corners.
    pub fn new(face_limit: u32) -> Self {
        Self {
            face_limit,
            features: false,
            indexed: false,
            refit: false,
        }
    }

    /// Retain vertex and packed directed edge IDs in original face order.
    #[must_use]
    pub fn with_features(mut self) -> Self {
        self.features = true;
        self
    }

    /// Build a search tree that groups nearby triangles so queries can skip
    /// distant regions. The mesh keeps its original face IDs.
    #[must_use]
    pub fn with_index(mut self) -> Self {
        self.indexed = true;
        self
    }

    /// Build an index and reuse its branch plan on later captures
    /// when topology and the usable face sequence still match.
    /// Otherwise rebuild automatically, independently per mesh.
    #[must_use]
    pub fn with_refit(mut self) -> Self {
        self.indexed = true;
        self.refit = true;
        self
    }

    fn capacity(self, faces: u32) -> u32 {
        if self.indexed {
            faces.min(self.face_limit)
        } else {
            0
        }
    }

    /// Plan storage before allocation. Index subranges are consecutive
    /// even if the captured topology has gaps between face ranges.
    pub fn storage(self, layout: &BatchLayout) -> PreparedStorage {
        let count = layout.meshes().len().max(1) as u64;
        let slots = u64::from(layout.sizes().rows.faces.max(1));
        let mut leaves = 0u64;
        let mut nodes = 0u64;
        for mesh in layout.meshes() {
            let n = self.capacity(mesh.face_capacity);
            if n != 0 {
                nodes = leaves + u64::from(node_count(n));
                leaves += u64::from(n);
            }
        }
        PreparedStorage {
            triangles: slots * 64,
            captures: count * super::SurfaceReport::BYTES as u64,
            descriptors: count * PreparedReport::BYTES as u64,
            features: if self.features { slots * 32 } else { 32 },
            items: leaves.max(1) * 32,
            sorted_items: if self.indexed { leaves.max(1) * 32 } else { 0 },
            branches: if self.indexed { nodes.max(1) * 16 } else { 0 },
            nodes: nodes.max(1) * 64,
            reservations: count * 12,
        }
    }
}

/// A batch of captures owned by this handle. Keep descriptor, feature,
/// triangle and node buffers read-only outside the capture sequence.
/// Record all uses on one queue. Slots start at epoch one after the
/// first execution. Re-encoding replaces all slots, including failures.
#[derive(Debug)]
#[must_use = "encode the prepared surface before recording queries"]
pub struct PreparedSurface {
    defaults: Arc<Defaults>,
    capture: ReferenceSurface,
    validation_lanes: u32,
    begin: ReportPass<PreparedReport>,
    gather: ReportPass<PreparedReport>,
    build: Vec<BuildPass>,
    features: Option<wgpu::Buffer>,
    nodes: wgpu::Buffer,
}

/// One stage of building or updating the search trees in a batch.
#[derive(Debug)]
enum BuildPass {
    /// Give each mesh one workgroup. Skip completed trees.
    EveryMesh(ReportPass<PreparedReport>),
    /// Split each selected mesh across several workgroups in separate dispatches.
    OneMesh(DevicePass),
}

impl GpuBatch {
    /// Prepare a reusable GPU capture of validated topology and
    /// published positions. Same numeric limits as [Self::capture_surface].
    pub fn prepare_surface(
        &self,
        source: &Positions,
        options: Preparation,
    ) -> Result<PreparedSurface, SetupError> {
        self.prepare_surface_with(source, options, LARGE_FACES)
    }

    // Prepare a surface with a configurable minimum capacity for splitting a tree build.
    fn prepare_surface_with(
        &self,
        source: &Positions,
        options: Preparation,
        large_faces: u32,
    ) -> Result<PreparedSurface, SetupError> {
        source.check(self)?;
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let layout = self.layout();
        let sizes = options.storage(layout);
        let limit = storage_limit(&device.limits());
        for (label, size) in [
            ("prepared descriptors", sizes.descriptors),
            ("prepared features", sizes.features),
            ("BVH items", sizes.items),
            ("sorted BVH items", sizes.sorted_items),
            ("BVH branches", sizes.branches),
            ("BVH nodes", sizes.nodes),
            ("prepared reservations", sizes.reservations),
        ] {
            require(label, size, limit)?;
        }
        let capture = self.capture_surface(source, options.face_limit)?;
        let begin = Stage::Begin
            .kernel(defaults)?
            .bind_reports(layout, [], None)?;
        let out = Some(begin.reports());
        let mut ranges = Vec::with_capacity(layout.meshes().len().max(1));
        let mut offset = 0;
        let mut max_faces = 0;
        for mesh in layout.meshes() {
            let capacity = options.capacity(mesh.face_capacity);
            max_faces = max_faces.max(capacity);
            ranges.push([
                offset,
                capacity,
                (2 * u32::from(options.features))
                    | (4 * u32::from(options.indexed))
                    | (8 * u32::from(options.refit)),
            ]);
            // Disjoint face capacities together fit the layout's row count.
            offset += capacity;
        }
        if ranges.is_empty() {
            ranges.push([0; 3]);
        }
        // Meshes of similar size can run side by side. Use extra dispatches only
        // when one mesh accounts for a substantial share of the batch.
        let large: Vec<_> = (0..)
            .zip(&ranges)
            .map(|(mesh, &[first, capacity, _])| LargeMesh {
                mesh,
                first,
                capacity,
            })
            .filter(|m| m.capacity >= large_faces && m.capacity >= offset / LARGE_SHARE)
            .collect();
        let ranges = params(device, ranges.as_flattened());
        let features = storage(device, "prepared features", sizes.features);
        let items = storage(device, "BVH items", sizes.items);
        let nodes = storage(device, "BVH nodes", sizes.nodes);
        let width = validation_width(max_faces, layout.meshes().len());
        let gather = Stage::Gather
            .validation_kernel(defaults, width)?
            .bind_reports(
                layout,
                [
                    self.topology(),
                    input("capture reports", capture.reports()),
                    input("reference triangles", capture.triangles()),
                    input("reservations", &ranges),
                    input("features", &features),
                    input("BVH items", &items),
                ],
                out,
            )?;
        let mut build = Vec::new();
        if options.indexed {
            let sorted = storage(device, "sorted BVH items", sizes.sorted_items);
            let branches = storage(device, "BVH branches", sizes.branches);
            let items = input("BVH items", &items);
            let sorted = input("sorted BVH items", &sorted);
            let plan = input("BVH branches", &branches);
            let nodes = input("BVH nodes", &nodes);

            // Finish the large trees first so the batch passes can skip them.
            if !large.is_empty() {
                let buffers = TreeBuffers {
                    items,
                    sorted,
                    branches: plan,
                    nodes,
                    descriptors: input("prepared descriptors", begin.reports()),
                };
                let passes = build_large_indexes(defaults, &large, buffers)?;
                build.extend(passes.map(BuildPass::OneMesh));
            }

            // Each remaining mesh can reuse its node rows for sorting until Fit writes the boxes.
            if large.is_empty() || large.len() < layout.meshes().len() {
                let (sort, divide, fit) = (Stage::Sort, Stage::Plan, Stage::Fit);
                build.extend(
                    [
                        sort.validation_kernel(defaults, width)?.bind_reports(
                            layout,
                            [items, nodes, sorted],
                            out,
                        )?,
                        divide.validation_kernel(defaults, width)?.bind_reports(
                            layout,
                            [sorted, plan],
                            out,
                        )?,
                        fit.validation_kernel(defaults, width)?.bind_reports(
                            layout,
                            [sorted, plan, nodes],
                            out,
                        )?,
                    ]
                    .map(BuildPass::EveryMesh),
                );
            }
        }
        Ok(PreparedSurface {
            defaults: defaults.clone(),
            capture,
            validation_lanes: width,
            begin,
            gather,
            build,
            features: options.features.then_some(features),
            nodes,
        })
    }
}

impl PreparedSurface {
    /// Invalidate, capture, gather optional features and build the requested index.
    /// Use only the query passes for repeated queries on a fixed snapshot.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.begin.encode(encoder);
        self.capture.encode(encoder);
        self.gather.encode(encoder);
        for stage in &self.build {
            match stage {
                BuildPass::EveryMesh(pass) => pass.encode(encoder),
                BuildPass::OneMesh(pass) => pass.encode(encoder),
            }
        }
    }

    /// WESL PreparedDesc array, one row per mesh. Check epoch and status first.
    pub fn descriptors(&self) -> &wgpu::Buffer {
        self.begin.reports()
    }
    /// WESL SourceTriangle rows, addressed by the original face base.
    pub fn triangles(&self) -> &wgpu::Buffer {
        self.capture.triangles()
    }
    /// WESL FaceFeatures rows, addressed like triangles when requested.
    pub fn features(&self) -> Option<&wgpu::Buffer> {
        self.features.as_ref()
    }
    /// Nibe BvhNode rows. A dummy binding for scan-only captures.
    pub fn nodes(&self) -> &wgpu::Buffer {
        &self.nodes
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<PreparedReport>, SetupError> {
        self.begin.prepare_readback()
    }

    /// Check the latest capture for unexpected triangle contacts.
    /// Requires both features and an index. This covers geometry only.
    /// Also inspect topology and check orientation before treating a mesh as solid.
    /// Allows 8,192 triangle tests and 262,144 node visits per lane.
    /// Large meshes can exceed this even without self-intersections.
    pub fn self_contacts(&self) -> Result<ReportPass<ContactReport>, SetupError> {
        self.self_contacts_with_budget(8192, 262144)
    }

    /// Limit triangle tests and node visits per lane across all its
    /// source faces. The batch and device determine the number of lanes
    /// (64, 128 or 256). Exhaustion discards counts for the whole mesh.
    pub fn self_contacts_with_budget(
        &self,
        tests: u32,
        visits: u32,
    ) -> Result<ReportPass<ContactReport>, SetupError> {
        let features = self
            .features()
            .filter(|_| !self.build.is_empty())
            .ok_or(SetupError::MissingPreparedCapabilities)?;
        let budget = params(&self.defaults.device, &[tests, visits]);
        let count = self.begin.len();
        Stage::Contacts
            .validation_kernel(&self.defaults, self.validation_lanes)?
            .bind_rows(
                count,
                u64::from(count),
                [
                    input("descriptors", self.descriptors()),
                    input("triangles", self.triangles()),
                    input("features", features),
                    input("BVH nodes", self.nodes()),
                    input("contact budget", &budget),
                ],
                None,
                None,
            )
    }

    /// One [PointJob] per input row. Use the index if requested at
    /// preparation time. Bind a dummy job even for a zero-length pass.
    /// Consume hits before the next capture or reuse of the hit buffer.
    pub fn nearest(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<QueryHit>, SetupError> {
        self.query(Stage::Nearest, jobs, count, !self.build.is_empty())
    }

    /// Compare with a full scan of the same snapshot.
    pub fn nearest_scan(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<QueryHit>, SetupError> {
        self.query(Stage::Nearest, jobs, count, false)
    }

    /// Closest two-sided hit for each [RayJob]. Uses the index when present.
    pub fn raycast(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<RayHit>, SetupError> {
        self.query(Stage::Raycast, jobs, count, !self.build.is_empty())
    }

    /// Run the same picking tests in original face order without a tree.
    pub fn raycast_scan(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<RayHit>, SetupError> {
        self.query(Stage::Raycast, jobs, count, false)
    }

    fn query<R: 'static>(
        &self,
        stage: Stage,
        jobs: &wgpu::Buffer,
        count: u32,
        indexed: bool,
    ) -> Result<ReportPass<R>, SetupError> {
        // Give small nearest-point batches one job per lane. For larger batches,
        // lanes share extra jobs so early finishers can pick up another point.
        let shared = (count / 32_768).clamp(1, 4);
        let (name, stride, per_lane) = match stage {
            Stage::Nearest => ("point jobs", PointJob::BYTES, shared),
            Stage::Raycast => ("ray jobs", RayJob::BYTES, 1),
            _ => unreachable!(),
        };
        let per_group = per_lane * DEFAULT_LANES;
        let param = params(
            &self.defaults.device,
            &[u32::from(indexed), count, per_group],
        );
        stage.kernel(&self.defaults)?.bind_rows(
            count,
            u64::from(count.div_ceil(per_group)),
            [
                input("descriptors", self.descriptors()),
                input("triangles", self.triangles()),
                input("BVH nodes", self.nodes()),
                Input::bound(name, jobs, u64::from(count.max(1)) * stride as u64),
                input("query parameters", &param),
            ],
            None,
            None,
        )
    }

    /// Find usable triangle boxes overlapping each [BoxJob], including
    /// touching boxes. Use capacity zero to obtain required counts.
    pub fn overlaps(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        capacity: u32,
    ) -> Result<OverlapPass, SetupError> {
        let device = &self.defaults.device;
        let limits = device.limits();
        let groups = u64::from(count.div_ceil(DEFAULT_LANES));
        let rows = u64::from(count) * u64::from(capacity);
        let bytes = u64::from(count.max(1)) * BoxJob::BYTES as u64;
        super::binding("box jobs", jobs, bytes, &limits)?;
        require(
            "dispatch groups",
            groups,
            u64::from(limits.max_compute_workgroups_per_dimension),
        )?;
        require("box output IDs", rows, storage_limit(&limits) / 4)?;
        require(
            "report bytes",
            u64::from(count.max(1)) * BoxReport::BYTES as u64,
            storage_limit(&limits),
        )?;
        let kernel = Stage::Overlaps.kernel(&self.defaults)?;
        let param = params(
            device,
            &[u32::from(!self.build.is_empty()), count, capacity],
        );
        let faces = storage(device, "box output IDs", rows.max(1) * 4);
        let pass = kernel.bind_rows(
            count,
            groups,
            [
                input("descriptors", self.descriptors()),
                input("triangles", self.triangles()),
                input("BVH nodes", self.nodes()),
                Input::bound("box jobs", jobs, bytes),
                input("query parameters", &param),
                input("box output IDs", &faces),
            ],
            None,
            None,
        )?;
        Ok(OverlapPass { pass, faces })
    }
}

/// Reusable box queries with bounded output. Read the report before
/// consuming face IDs. Rerecord after increasing capacity to retry.
#[derive(Debug)]
#[must_use = "encode the query before reading reports or face IDs"]
pub struct OverlapPass {
    pass: ReportPass<BoxReport>,
    faces: wgpu::Buffer,
}

impl OverlapPass {
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<BoxReport>, SetupError> {
        self.pass.prepare_readback()
    }
    /// Local u32 face IDs. For a successful hit read count entries
    /// at job index times capacity. No order is guaranteed.
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.faces
    }
}
