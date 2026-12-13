//! Keep a fixed projection target across changes to the working topology.
use super::{
    DEFAULT_LANES, GpuBatch, Input, Operation, Positions, ProjectionReport, ReportKernel,
    ReportPass, ReportReadback, SetupError, SurfaceReport, VertexReport, binding, bytes, require,
    smooth::params, storage, storage_limit,
};
use crate::workgroup::ProjectedVertex;
use std::sync::Arc;

/// Prepared capture of the original triangles. Record it once before
/// the first change. Project onto the same snapshot as often as needed.
/// Encoding it again replaces the reference for all associated passes.
#[derive(Debug)]
#[must_use = "call encode before projecting onto this reference"]
pub struct ReferenceSurface {
    capture: ReportPass<SurfaceReport>,
    triangles: wgpu::Buffer,
    _source: Arc<wgpu::Buffer>,
}

impl ReferenceSurface {
    pub(super) fn check_count(&self, expected: usize) -> Result<(), SetupError> {
        let supplied = self.capture.len() as usize;
        if supplied != expected {
            return Err(SetupError::SurfaceCount { expected, supplied });
        }
        Ok(())
    }

    /// Capture the current published source. One dispatch. An unavailable
    /// or oversized source invalidates the snapshot for that mesh.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.capture.encode(encoder);
    }

    /// Read-only WESL SourceTriangle rows, 64 bytes per original face
    /// slot. Use the range in each [SurfaceReport].
    pub fn triangles(&self) -> &wgpu::Buffer {
        &self.triangles
    }

    /// One [SurfaceReport] per mesh, in capture order.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.capture.reports()
    }

    /// Prepare an optional copy of the capture results. For a nonempty
    /// batch a copy executed before the first capture decodes as
    /// [super::ReadbackError::InvalidReport].
    pub fn prepare_readback(&self) -> Result<ReportReadback<SurfaceReport>, SetupError> {
        self.capture.prepare_readback()
    }
}

/// Which surface to project onto, and which working vertices to keep fixed.
#[derive(Debug, Clone, Copy)]
pub struct Projection<'a> {
    original: &'a ReferenceSurface,
    pins: Option<&'a wgpu::Buffer>,
}

impl<'a> Projection<'a> {
    /// Project all vertices, including isolated and boundary vertices.
    pub fn onto(original: &'a ReferenceSurface) -> Self {
        Self {
            original,
            pins: None,
        }
    }

    /// Keep a vertex in place for each nonzero u32 flag. Supply one
    /// flag per working vertex slot, including padding. Rebuild the
    /// mask after edits that move or add vertex rows.
    pub fn lock(mut self, pins: &'a wgpu::Buffer) -> Self {
        self.pins = Some(pins);
        self
    }
}

/// A reusable projection onto a previously captured surface.
#[derive(Debug)]
#[must_use = "call encode to stage and publish the projected positions"]
pub struct ProjectionPass {
    stage: ReportPass<ProjectionReport>,
    publish: ReportPass<VertexReport>,
    hits: wgpu::Buffer,
    _source: Arc<wgpu::Buffer>,
    destination: Arc<wgpu::Buffer>,
}

impl ProjectionPass {
    /// Stage then publish on the same encoder. No intervening readback.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.stage.encode(encoder);
        self.publish.encode(encoder);
    }

    /// The destination position field's values. Its live reports remain
    /// on the [Positions] passed to [GpuBatch::project].
    pub fn values(&self) -> &wgpu::Buffer {
        &self.destination
    }

    /// One [ProjectedVertex] per working vertex slot. Only read live
    /// rows covered by a current successful [ProjectionReport].
    pub fn hits(&self) -> &wgpu::Buffer {
        &self.hits
    }

    /// One [ProjectionReport] per mesh, overwritten on each execution.
    /// Consume these slots after both dispatches in [Self::encode].
    pub fn reports(&self) -> &wgpu::Buffer {
        self.stage.reports()
    }

    /// Prepare an optional copy of the projection results.
    pub fn prepare_readback(&self) -> Result<ReportReadback<ProjectionReport>, SetupError> {
        self.stage.prepare_readback()
    }
}

impl GpuBatch {
    /// Prepare to snapshot the original positions and face order. Validated
    /// topology and a published [Positions] field are required at execution.
    /// Each mesh has a hard limit on faces, including degenerate triangles.
    /// An over-limit mesh refuses capture before reading any corners.
    ///
    /// Reserves 64 bytes per face slot. The limit bounds work, independently
    /// of the original capacity. Keep coordinates finite, centered and
    /// within ±2³⁰. Zero-area faces are skipped. Nonzero faces below the
    /// supported altitude or outside the scale range refuse the mesh.
    pub fn capture_surface(
        &self,
        source: &Positions,
        face_limit: u32,
    ) -> Result<ReferenceSurface, SetupError> {
        source.check(self)?;
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let size = u64::from(self.layout.sizes().rows.faces.max(1)) * 64;
        let max = storage_limit(&device.limits());
        require("reference triangles", size, max)?;
        require(
            "report bytes",
            self.layout.meshes().len().max(1) as u64 * SurfaceReport::BYTES as u64,
            max,
        )?;
        let kernel = defaults
            .capture_surface
            .get_or_init(|| ReportKernel::new(device, Operation::CaptureSurface, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
        let limit = params(device, &[face_limit]);
        let triangles = storage(device, "reference triangles", size);
        let capture = kernel.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound("original positions", source.values(), self.vertex_bytes()),
                Input::bound(
                    "position reports",
                    source.reports(),
                    source.reports().size(),
                ),
                Input::bound("reference limit", &limit, 4),
                Input::bound("reference triangles", &triangles, size),
            ],
            None,
        )?;
        Ok(ReferenceSurface {
            capture,
            triangles,
            _source: source.values.clone(),
        })
    }

    /// Project free vertices onto a fixed reference. Supply distinct source
    /// and destination fields on this batch, with the same number and order
    /// of meshes as the capture. Counts and capacities may differ.
    ///
    /// Each free vertex scans all original faces of its mesh. The fourth
    /// component is preserved. On failure no position rows for that mesh
    /// are copied and its destination report becomes invalid. This pass
    /// does not check for face reversals or crossings between sheets.
    ///
    /// Record [ReferenceSurface::encode] before the first projection.
    /// To keep that reference fixed, encode only the [ProjectionPass] on
    /// subsequent iterations.
    pub fn project(
        &self,
        source: &Positions,
        destination: &Positions,
        plan: Projection<'_>,
    ) -> Result<ProjectionPass, SetupError> {
        source.check(self)?;
        destination.check(self)?;
        let original = plan.original;
        let expected = self.layout.meshes().len();
        original.check_count(expected)?;
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let limits = device.limits();
        let pins = Input {
            name: "projection pins",
            buffer: plan.pins,
            bytes: bytes(self.layout.sizes().rows.vertices),
        };
        // The two dispatches have different binding sets. Reject aliases
        // across them as well as within each individual dispatch.
        let inputs = [
            self.mesh(),
            source.values(),
            source.reports(),
            original.triangles(),
            original.reports(),
        ];
        if inputs.contains(&destination.values()) || inputs.contains(&destination.reports()) {
            return Err(SetupError::AliasedBuffers);
        }
        if let Some(flags) = pins.buffer {
            if inputs.contains(&flags)
                || flags == destination.values()
                || flags == destination.reports()
            {
                return Err(SetupError::AliasedBuffers);
            }
            binding(pins.name, flags, pins.bytes, &limits)?;
        }
        let max = storage_limit(&limits);
        let size =
            u64::from(self.layout.sizes().rows.vertices.max(1)) * ProjectedVertex::BYTES as u64;
        require("projection hits", size, max)?;
        require(
            "report bytes",
            expected.max(1) as u64 * ProjectionReport::BYTES as u64,
            max,
        )?;
        let stage = defaults
            .project_vertices
            .get_or_init(|| ReportKernel::new(device, Operation::ProjectVertices, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
        let publish = defaults
            .publish_projection
            .get_or_init(|| ReportKernel::new(device, Operation::PublishProjection, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
        let hits = storage(device, "projection hits", size);
        let values = Input::bound("input positions", source.values(), self.vertex_bytes());
        let versions = Input::bound(
            "position reports",
            source.reports(),
            source.reports().size(),
        );
        let candidates = Input::bound("projection hits", &hits, size);
        let stage = stage.bind_reports(
            self.layout(),
            [
                self.topology(),
                values,
                versions,
                Input::bound(
                    "reference triangles",
                    original.triangles(),
                    original.triangles().size(),
                ),
                Input::bound(
                    "surface reports",
                    original.reports(),
                    original.reports().size(),
                ),
                pins,
                candidates,
            ],
            None,
        )?;
        let progress = stage.reports();
        let publish = publish.bind_reports(
            self.layout(),
            [
                self.topology(),
                values,
                versions,
                candidates,
                Input::bound("projection progress", progress, progress.size()),
                Input::bound("destination", destination.values(), self.vertex_bytes()),
            ],
            Some(destination.reports()),
        )?;
        Ok(ProjectionPass {
            stage,
            publish,
            hits,
            _source: source.values.clone(),
            destination: destination.values.clone(),
        })
    }
}
