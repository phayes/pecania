//! Repack a live GPU batch between dispatches. No CPU snapshot of the
//! current counts, relation rows or caller attributes is needed.
use super::{GpuBatch, SetupError, binding, bytes, storage};
use crate::ElementKind;
use crate::flat::{Counts, LayoutError, MeshDesc};
use std::fmt;
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

/// Move a caller-owned array to a distinct storage buffer. The byte stride
/// covers a whole vertex, edge or face including any padding. For three
/// `vec2<f32>` corners per face, use `kind: ElementKind::Face, row_bytes: 24`.
/// Both arrays start at byte zero, indexed by the corresponding mesh base.
#[derive(Clone, Copy, Debug)]
pub struct AttributeCopy<'a> {
    pub kind: ElementKind,
    /// Positive multiple of four bytes.
    pub row_bytes: u32,
    /// Whole storage array with COPY_SRC usage.
    pub source: &'a Buffer,
    /// Whole storage array with COPY_DST usage. New rows are left untouched.
    pub destination: &'a Buffer,
}

/// A failed growth preflight does not record GPU commands.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GrowthError {
    Layout(LayoutError),
    Storage(SetupError),
    InvalidStride { binding: usize, row_bytes: u32 },
    Attribute { binding: usize, error: SetupError },
}

impl fmt::Display for GrowthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layout(e) => e.fmt(f),
            Self::Storage(e) => e.fmt(f),
            Self::InvalidStride { binding, row_bytes } => write!(
                f,
                "attribute {binding} needs a positive multiple of four bytes per row, got {row_bytes}"
            ),
            Self::Attribute { binding, error } => {
                write!(f, "attribute {binding} failed preflight ({error})")
            }
        }
    }
}
impl std::error::Error for GrowthError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Layout(e) => Some(e),
            Self::Storage(e) | Self::Attribute { error: e, .. } => Some(e),
            Self::InvalidStride { .. } => None,
        }
    }
}

fn rows(sizes: Counts, kind: ElementKind) -> u32 {
    match kind {
        ElementKind::Vertex => sizes.vertices,
        ElementKind::Edge => sizes.edges,
        ElementKind::Face => sizes.faces,
    }
}

fn range(d: &MeshDesc, kind: ElementKind) -> (u32, u32) {
    match kind {
        ElementKind::Vertex => (d.vertex_base, d.vertex_capacity),
        ElementKind::Edge => (d.edge_base, d.edge_capacity),
        ElementKind::Face => (d.face_base, d.face_capacity),
    }
}

impl AttributeCopy<'_> {
    fn check(&self, old: Counts, new: Counts, limits: &wgpu::Limits) -> Result<(), SetupError> {
        for (name, array, sizes, usage) in [
            ("source", self.source, old, Usage::COPY_SRC),
            ("destination", self.destination, new, Usage::COPY_DST),
        ] {
            let needed = u64::from(rows(sizes, self.kind)) * u64::from(self.row_bytes);
            binding(name, array, needed.max(4), limits)?;
            if !array.usage().contains(usage) {
                return Err(SetupError::MissingCopyUsage { resource: name });
            }
        }
        Ok(())
    }
}

/// Single-use recording prepared by [GpuBatch::prepare_growth].
#[must_use = "encode the relocation before using the larger batch"]
#[derive(Debug)]
pub struct Growth<'a> {
    source: &'a GpuBatch,
    destination: GpuBatch,
    prefix: Buffer,
    attributes: Vec<AttributeCopy<'a>>,
}

impl GpuBatch {
    /// Prepare a larger allocation for the same mesh IDs and local element
    /// IDs. Use [`BatchLayout::grow_to`](crate::flat::BatchLayout::grow_to)
    /// to size caller-owned arrays first. Supply one copy per array to
    /// preserve. Each destination must be distinct from all other buffers.
    /// This checks whole wgpu buffer identities. If importing native handles,
    /// ensure distinct buffers have disjoint backing memory. Keep all inputs
    /// and outputs unmapped and usable during GPU execution.
    ///
    /// Checks all sizes, usages and aliases before allocating GPU storage.
    /// Old and new buffers must coexist on the same device. Keep the checked
    /// layout fixed and finish all old writers before the recorded copies.
    /// Growth assumes valid topology, and does not repair untrusted rows.
    ///
    /// ```no_run
    /// use mopmesh::{ElementKind, flat::{Counts, gpu::{AttributeCopy, GpuBatch, GrowthError}}, wgpu};
    /// fn grow(device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder,
    ///         gpu: &GpuBatch, capacities: &[Counts], positions: &wgpu::Buffer,
    ///         larger: &wgpu::Buffer) -> Result<GpuBatch, GrowthError> {
    ///     let copies = [AttributeCopy {
    ///         kind: ElementKind::Vertex,
    ///         row_bytes: 8, // one vec2i per vertex
    ///         source: positions,
    ///         destination: larger,
    ///     }];
    ///     let growth = gpu.prepare_growth(device, capacities, &copies)?;
    ///     Ok(growth.encode(encoder))
    /// }
    /// ```
    pub fn prepare_growth<'a>(
        &'a self,
        device: &wgpu::Device,
        capacities: &[Counts],
        attributes: &[AttributeCopy<'a>],
    ) -> Result<Growth<'a>, GrowthError> {
        let layout = self
            .layout
            .grow_to(capacities)
            .map_err(GrowthError::Layout)?;
        let limits = device.limits();
        Self::check_limits(&layout, &limits).map_err(GrowthError::Storage)?;
        let sizes = layout.sizes();
        let owned = [self.mesh(), self.claims(), self.edits()];
        for (i, a) in attributes.iter().enumerate() {
            if a.row_bytes == 0 || !a.row_bytes.is_multiple_of(4) {
                return Err(GrowthError::InvalidStride {
                    binding: i,
                    row_bytes: a.row_bytes,
                });
            }
            let issue = |error| GrowthError::Attribute { binding: i, error };
            if owned.contains(&a.source)
                || owned.contains(&a.destination)
                || attributes.iter().any(|b| b.source == a.destination)
                || attributes[..i]
                    .iter()
                    .any(|b| b.destination == a.destination)
            {
                return Err(issue(SetupError::AliasedBuffers));
            }
            a.check(self.layout.sizes().rows, sizes.rows, &limits)
                .map_err(issue)?;
        }
        let mut words = vec![0; layout.descriptor_at(layout.meshes().len())];
        layout.write_prefix(&mut words);
        let prefix = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flat growth header and descriptors"),
            usage: Usage::COPY_SRC,
            contents: bytemuck::cast_slice(&words),
        });
        Ok(Growth {
            source: self,
            destination: GpuBatch {
                layout,
                mesh: storage(device, "flat mesh", bytes(sizes.mesh_words)),
                claims: storage(device, "flat claims", bytes(sizes.claim_words)),
                edits: storage(device, "flat edits", bytes(sizes.edit_words)),
            },
            prefix,
            attributes: attributes.to_vec(),
        })
    }
}

impl Growth<'_> {
    /// Record full old capacity copies, including spare rows. Live counts and
    /// revisions come from GPU storage at execution time. The larger batch
    /// has fresh scratch. Initialize new rows before publishing them. Rebind
    /// all passes and invalidate cached absolute addresses after growth.
    /// The caller owns ordering, submission and all application buffers.
    pub fn encode(self, encoder: &mut wgpu::CommandEncoder) -> GpuBatch {
        let src = self.source;
        let dst = self.destination;
        encoder.copy_buffer_to_buffer(&self.prefix, 0, dst.mesh(), 0, self.prefix.size());
        for (m, (a, b)) in src
            .layout
            .meshes()
            .iter()
            .zip(dst.layout.meshes())
            .enumerate()
        {
            let from = src.layout.descriptor_at(m) as u32;
            let to = dst.layout.descriptor_at(m) as u32;
            // Layout v2 descriptors carry three counts at word 3 and the
            // caller's revision at word 12. Preserve only these live fields.
            for (old, new, words) in [
                (from + 3, to + 3, 3),
                (from + 12, to + 12, 1),
                (a.ev, b.ev, 2 * a.edge_capacity),
                (a.fe, b.fe, 3 * a.face_capacity),
                (a.ef, b.ef, 2 * a.edge_capacity),
                (a.ve, b.ve, a.vertex_capacity),
            ] {
                if words != 0 {
                    encoder.copy_buffer_to_buffer(
                        src.mesh(),
                        u64::from(old) * 4,
                        dst.mesh(),
                        u64::from(new) * 4,
                        u64::from(words) * 4,
                    );
                }
            }
            for attr in &self.attributes {
                let (old, n) = range(a, attr.kind);
                if n != 0 {
                    let stride = u64::from(attr.row_bytes);
                    let (new, _) = range(b, attr.kind);
                    encoder.copy_buffer_to_buffer(
                        attr.source,
                        u64::from(old) * stride,
                        attr.destination,
                        u64::from(new) * stride,
                        u64::from(n) * stride,
                    );
                }
            }
        }
        dst
    }
}
