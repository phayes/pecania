//! Independent checks over the indexed buffers, before connectivity exists.
use super::{IndexedMesh, Input, ReportPass, SetupError, Stage, input, params, require};
use crate::workgroup::{
    Checks, MeshCheckReport,
    gpu::{Runtime, binding},
};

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

impl IndexedMesh {
    /// Scratch bytes for corner lists across all slots, excluding reports.
    pub fn validation_scratch_bytes(&self, checks: Checks) -> u64 {
        self.list_bytes(checks, 3 * self.cap)
    }
    /// Inspect this result without changing it or granting a certificate.
    /// Refused Boolean jobs (including either half of an incomplete XOR)
    /// report Unresolved for every requested check.
    pub fn validate(&self, checks: Checks) -> Result<ReportPass<MeshCheckReport>, SetupError> {
        self.diagnose(checks, 3 * self.cap, Some(&self.source.indexed))
    }
}

impl<S> IndexedMesh<S> {
    /// Diagnostic correlation tag. Reports are tied to the original allocation.
    pub fn generation(&self) -> u32 {
        self.generation
    }
    fn list_bytes(&self, checks: Checks, vertices: u32) -> u64 {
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
        Stage::MeshChecks.kernel(&self.defaults)?.bind_rows(
            self.count,
            self.count.into(),
            [
                input("mesh sizes", &self.sizes),
                input("positions", &self.points),
                input("indices", &self.triangles),
                Input {
                    name: "construction reports",
                    buffer: reports,
                    bytes: 64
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
