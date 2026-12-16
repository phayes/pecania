//! Independent checks over the indexed buffers, before connectivity exists.
use super::{DEFAULT_LANES, Input, Kernel, ReportPass, SetupError, input, params, require};
use crate::workgroup::{
    BooleanReport, Checks, MeshCheckReport,
    gpu::{Runtime, binding},
};

/// An immutable batch of indexed triangles. Counts and indices are local
/// to each slot. Unchecked geometry can have defects. Inspect the producer
/// reports before consuming any slot.
#[derive(Debug)]
pub struct IndexedMesh<S = Imported> {
    pub(super) defaults: std::sync::Arc<super::Defaults>,
    pub(super) count: u32,
    pub(super) cap: u32,
    pub(super) points: wgpu::Buffer,
    pub(super) triangles: wgpu::Buffer,
    pub(super) sizes: wgpu::Buffer,
    pub(super) generation: u32,
    pub(super) source: S,
}

impl<S> IndexedMesh<S> {
    /// Number of output slots. Inspect the producer reports for live counts.
    pub fn len(&self) -> u32 {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    pub fn capacity(&self) -> u32 {
        self.cap
    }
    /// Four f32s per vertex. The vertex stride for Boolean results is
    /// three times the face capacity. Raw imports use the supplied stride.
    pub fn positions(&self) -> &wgpu::Buffer {
        &self.points
    }
    /// Three local u32 indices per face. Slot i starts at capacity * i faces.
    pub fn triangles(&self) -> &wgpu::Buffer {
        &self.triangles
    }
}

/// Indexed buffers supplied directly by the caller. Each slot has fixed
/// capacities. A vec2u per slot holds the current vertex and face counts.
#[derive(Debug)]
pub struct Imported {
    pub(super) vertices: u32,
}

impl Runtime {
    /// Borrow GPU-resident indexed meshes, including open and non-manifold
    /// surfaces. Positions are vec4f, indices are packed triples of u32.
    /// Both counts and indices are local to the slot. The buffers must
    /// remain immutable through all uses of this handle and its reports.
    pub fn indexed_mesh(
        &self,
        positions: &wgpu::Buffer,
        indices: &wgpu::Buffer,
        counts: &wgpu::Buffer,
        slots: u32,
        vertex_capacity: u32,
        face_capacity: u32,
    ) -> Result<IndexedMesh<Imported>, SetupError> {
        let limits = self.0.device.limits();
        require("positive vertex stride", 1, vertex_capacity.into())?;
        require("positive face stride", 1, face_capacity.into())?;
        let vertices = vertex_capacity;
        let cap = face_capacity;
        let n = u64::from(slots.max(1));
        require("indexed vertex stride", vertices.into(), 196608)?;
        require("indexed face stride", cap.into(), 65536)?;
        require(
            "indexed slots",
            slots.into(),
            limits.max_compute_workgroups_per_dimension.into(),
        )?;
        binding("counts", counts, 8 * n, &limits)?;
        binding("indices", indices, 12 * n * u64::from(cap), &limits)?;
        binding(
            "positions",
            positions,
            16 * n * u64::from(vertices),
            &limits,
        )?;
        Ok(IndexedMesh {
            defaults: self.0.clone(),
            count: slots,
            cap,
            points: positions.clone(),
            triangles: indices.clone(),
            sizes: counts.clone(),
            generation: generation(),
            source: Imported { vertices },
        })
    }
}

pub(super) fn generation() -> u32 {
    use std::sync::atomic::{AtomicU32, Ordering};
    // An opaque correlation tag, never a proof of identity or validity.
    static NEXT: AtomicU32 = AtomicU32::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl IndexedMesh<Imported> {
    /// Scratch bytes for corner lists across all slots, excluding reports.
    pub fn validation_scratch_bytes(&self, checks: Checks) -> u64 {
        self.list_bytes(checks, self.source.vertices)
    }
    pub fn validate(&self, checks: Checks) -> Result<ReportPass<MeshCheckReport>, SetupError> {
        self.diagnose(checks, self.source.vertices, None)
    }
}

impl<S> IndexedMesh<S> {
    /// Diagnostic correlation tag. Reports are tied to the original allocation.
    pub fn generation(&self) -> u32 {
        self.generation
    }
    pub(super) fn list_bytes(&self, checks: Checks, vertices: u32) -> u64 {
        let topology = checks
            .intersects(Checks::MANIFOLD | Checks::CLOSED | Checks::WINDING | Checks::ORIENTATION);
        if topology {
            4 * u64::from(self.count.max(1)) * u64::from(vertices + 3 * self.cap)
        } else {
            4
        }
    }
    pub(super) fn diagnose(
        &self,
        checks: Checks,
        vertices: u32,
        reports: Option<&wgpu::Buffer>,
    ) -> Result<ReportPass<MeshCheckReport>, SetupError> {
        let options = params(
            &self.defaults.device,
            &[
                checks.bits(),
                vertices,
                self.cap,
                u32::from(reports.is_some()),
                self.generation,
            ],
        );
        let bytes = self.list_bytes(checks, vertices);
        self.defaults
            .pipeline(Kernel::MeshChecks, DEFAULT_LANES)?
            .bind_rows(
                self.count,
                self.count.into(),
                [
                    input("mesh sizes", &self.sizes),
                    input("positions", &self.points),
                    input("indices", &self.triangles),
                    Input {
                        name: "construction reports",
                        buffer: reports,
                        bytes: BooleanReport::BYTES as u64
                            * u64::from(if reports.is_some() {
                                self.count.max(1)
                            } else {
                                1
                            }),
                    },
                    input("requested checks", &options),
                    Input {
                        name: "corner lists",
                        buffer: None,
                        bytes,
                    },
                ],
                None,
                None,
            )
    }
}
