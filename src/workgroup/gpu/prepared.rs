//! Immutable snapshot, optional source identities and a Nibe index.
use super::{
    BatchLayout, DEFAULT_LANES, Defaults, GpuBatch, Input, Operation, Positions, ReferenceSurface,
    ReportKernel, ReportPass, ReportReadback, SetupError, require, smooth::params, storage,
    storage_limit,
};
use crate::workgroup::{PointJob, PreparedReport, QueryHit};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub(super) enum Stage {
    Begin,
    Gather,
    Plan,
    Fit,
    Nearest,
}
pub(super) const STAGE_COUNT: usize = Stage::Nearest as usize + 1;

impl Stage {
    pub(super) fn entry(self) -> &'static str {
        match self {
            Self::Begin => "prepared_begin",
            Self::Gather => "prepared_gather",
            Self::Plan => "prepared_plan",
            Self::Fit => "prepared_fit",
            Self::Nearest => "prepared_nearest",
        }
    }
    pub(super) fn source(self) -> &'static str {
        match self {
            Self::Begin => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_begin.wgsl")),
            Self::Gather => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_gather.wgsl")),
            Self::Plan => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_plan.wgsl")),
            Self::Fit => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_fit.wgsl")),
            Self::Nearest => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_nearest.wgsl")),
        }
    }
    pub(super) fn slots(self) -> u64 {
        match self {
            Self::Begin => 1,
            Self::Gather => 7,
            Self::Plan => 3,
            Self::Fit => 5,
            Self::Nearest => 6,
        }
    }
    fn kernel(self, defaults: &Defaults) -> Result<&ReportKernel, SetupError> {
        defaults.prepared[self as usize]
            .get_or_init(|| {
                ReportKernel::new(&defaults.device, Operation::Prepared(self), DEFAULT_LANES)
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// Capabilities to prepare. Plain captures support point queries by scan.
#[derive(Clone, Copy, Debug)]
pub struct Preparation {
    face_limit: u32,
    features: bool,
    indexed: bool,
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
    pub branches: u64,
    pub nodes: u64,
    pub reservations: u64,
    pub levels: u32,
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
        }
    }

    /// Retain vertex and packed directed edge IDs in original face order.
    #[must_use]
    pub fn with_features(mut self) -> Self {
        self.features = true;
        self
    }

    /// Build an equal-key hierarchy in original face order.
    #[must_use]
    pub fn with_index(mut self) -> Self {
        self.indexed = true;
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
        let mut levels = 0;
        for mesh in layout.meshes() {
            let n = self.capacity(mesh.face_capacity);
            if n != 0 {
                levels = levels.max(n.max(2).ilog2() + u32::from(!n.is_power_of_two()));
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
            branches: if self.indexed { nodes.max(1) * 16 } else { 0 },
            nodes: nodes.max(1) * 64,
            reservations: count * 12,
            levels,
        }
    }
}

fn input<'a>(name: &'static str, buffer: &'a wgpu::Buffer) -> Input<'a> {
    Input::bound(name, buffer, buffer.size())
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
    begin: ReportPass<PreparedReport>,
    gather: ReportPass<PreparedReport>,
    build: Vec<ReportPass<PreparedReport>>,
    features: Option<wgpu::Buffer>,
    nodes: wgpu::Buffer,
}

impl GpuBatch {
    /// Prepare a reusable GPU capture of validated topology and
    /// published positions. Same numeric limits as [Self::capture_surface].
    pub fn prepare_surface(
        &self,
        source: &Positions,
        options: Preparation,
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
        for mesh in layout.meshes() {
            let capacity = options.capacity(mesh.face_capacity);
            ranges.push([
                offset,
                capacity,
                (2 * u32::from(options.features)) | (4 * u32::from(options.indexed)),
            ]);
            // Disjoint face capacities together fit the layout's row count.
            offset += capacity;
        }
        if ranges.is_empty() {
            ranges.push([0; 3]);
        }
        let ranges = params(device, ranges.as_flattened());
        let features = storage(device, "prepared features", sizes.features);
        let items = storage(device, "BVH items", sizes.items);
        let nodes = storage(device, "BVH nodes", sizes.nodes);
        let gather = Stage::Gather.kernel(defaults)?.bind_reports(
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
            let branches = storage(device, "BVH branches", sizes.branches);
            let items = input("BVH items", &items);
            let plan = input("BVH branches", &branches);
            build.push(
                Stage::Plan
                    .kernel(defaults)?
                    .bind_reports(layout, [items, plan], out)?,
            );
            for level in 0..sizes.levels {
                let param = params(device, &[level]);
                build.push(Stage::Fit.kernel(defaults)?.bind_reports(
                    layout,
                    [
                        items,
                        plan,
                        input("BVH nodes", &nodes),
                        input("refit level", &param),
                    ],
                    out,
                )?);
            }
        }
        Ok(PreparedSurface {
            defaults: defaults.clone(),
            capture,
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
            stage.encode(encoder);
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

    /// One [PointJob] per input row. Use the index if requested at
    /// preparation time. Bind a dummy job even for a zero-length pass.
    /// Consume hits before the next capture or reuse of the hit buffer.
    pub fn nearest(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<QueryHit>, SetupError> {
        self.query(jobs, count, !self.build.is_empty())
    }

    /// Compare with a full scan of the same snapshot.
    pub fn nearest_scan(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<QueryHit>, SetupError> {
        self.query(jobs, count, false)
    }

    fn query(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        indexed: bool,
    ) -> Result<ReportPass<QueryHit>, SetupError> {
        let param = params(&self.defaults.device, &[u32::from(indexed), count]);
        Stage::Nearest.kernel(&self.defaults)?.bind_rows(
            count,
            u64::from(count.div_ceil(DEFAULT_LANES)),
            [
                input("descriptors", self.descriptors()),
                input("triangles", self.triangles()),
                input("BVH nodes", self.nodes()),
                Input::bound(
                    "point jobs",
                    jobs,
                    u64::from(count.max(1)) * PointJob::BYTES as u64,
                ),
                input("query parameters", &param),
            ],
            None,
            None,
        )
    }
}
