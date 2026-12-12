//! Repack a live GPU batch between dispatches. No CPU snapshot of the
//! current counts, relation rows or caller attributes is needed.
use super::{GpuBatch, SetupError, binding};
use crate::ElementKind;
use crate::workgroup::{BatchLayout, Counts, LayoutError};
use std::fmt;
use wgpu::{Buffer, BufferUsages as Usage};

/// Move a caller-owned array to a distinct storage buffer. The byte stride
/// covers a whole vertex, edge or face including any padding. For three
/// `vec2<f32>` corners per face, use `kind: ElementKind::Face, row_bytes: 24`.
/// Both arrays start at byte zero, indexed by the corresponding mesh base.
/// Even an empty domain needs one complete dummy row in both buffers.
#[derive(Clone, Copy, Debug)]
pub struct AttributeCopy<'a> {
    pub kind: ElementKind,
    /// Positive multiple of four bytes.
    pub row_bytes: u32,
    /// Whole storage array with COPY_SRC usage. Normally covers the old
    /// capacity. See [GpuBatch::prepare_growth_with_prefixes] for exceptions.
    pub source: &'a Buffer,
    /// Whole storage array with COPY_DST usage. Growth leaves new and
    /// previously unbacked rows untouched.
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

// A lower bound for shortened bindings. GPU edits may have increased
// the counts since setup. The caller must also cover those live rows.
fn initial_rows(layout: &BatchLayout, kind: ElementKind) -> u32 {
    layout
        .meshes()
        .iter()
        .map(|d| {
            let count = match kind {
                ElementKind::Vertex => d.vertex_count,
                ElementKind::Edge => d.edge_count,
                ElementKind::Face => d.face_count,
            };
            if count == 0 {
                0
            } else {
                d.attribute_range(kind).0 + count
            }
        })
        .max()
        .unwrap_or(0)
}

impl AttributeCopy<'_> {
    fn check(&self, old_rows: u32, new: Counts, limits: &wgpu::Limits) -> Result<(), SetupError> {
        for (name, array, count, usage) in [
            ("source", self.source, old_rows, Usage::COPY_SRC),
            (
                "destination",
                self.destination,
                rows(new, self.kind),
                Usage::COPY_DST,
            ),
        ] {
            let needed = u64::from(count.max(1)) * u64::from(self.row_bytes);
            binding(name, array, needed, limits)?;
            if !array.usage().contains(usage) {
                return Err(SetupError::MissingCopyUsage { resource: name });
            }
        }
        Ok(())
    }
}

/// Single-use recording prepared by [GpuBatch::prepare_growth] or
/// [GpuBatch::prepare_growth_with_prefixes].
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
    /// IDs. Use [`BatchLayout::grow_to`](crate::workgroup::BatchLayout::grow_to)
    /// to size caller-owned arrays first. Supply one copy per array to
    /// preserve. Each source must cover the entire old allocation, including
    /// spare rows. Each destination must be distinct from all other buffers.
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
    /// use mopmesh::{ElementKind, workgroup::{Counts, gpu::{AttributeCopy, GpuBatch, GrowthError}}, wgpu};
    /// fn grow(encoder: &mut wgpu::CommandEncoder,
    ///         gpu: &GpuBatch, capacities: &[Counts], positions: &wgpu::Buffer,
    ///         larger: &wgpu::Buffer) -> Result<GpuBatch, GrowthError> {
    ///     let copies = [AttributeCopy {
    ///         kind: ElementKind::Vertex,
    ///         row_bytes: 8, // one vec2i per vertex
    ///         source: positions,
    ///         destination: larger,
    ///     }];
    ///     let growth = gpu.prepare_growth(capacities, &copies)?;
    ///     Ok(growth.encode(encoder))
    /// }
    /// ```
    pub fn prepare_growth<'a>(
        &'a self,
        capacities: &[Counts],
        attributes: &[AttributeCopy<'a>],
    ) -> Result<Growth<'a>, GrowthError> {
        self.prepare_growth_with_prefixes(capacities, attributes, &[])
    }

    /// Like [Self::prepare_growth], allowing selected source arrays to end
    /// inside spare capacity. `full` retains the ordinary capacity check.
    /// For each array in `prefixes`, copy all complete source rows inside
    /// each mesh's allocation. Leave absent rows and gaps untouched.
    /// All destinations must cover the entire new layout. Error indices
    /// count the full copies first and then the prefix copies.
    ///
    /// **Every live attribute must already exist.** Preflight requires at
    /// least one complete source row and coverage of all initial live rows.
    /// The host cannot see later GPU counts. GPU-built meshes start with
    /// zero host counts. Growing again retains the original host counts.
    /// Use this only when every writer
    /// respected the actual array length (e.g. WESL `growth_bindings`).
    /// Missing live inputs require repair before relocation. A larger buffer
    /// can hide a missing value and cannot reconstruct it.
    ///
    /// Lengths come from whole buffers at offset zero. Bind these same
    /// ranges during editing. Trailing words that do not complete a row
    /// are ignored. Both buffer sizes must be multiples of four bytes.
    /// The same device, ordering and non-aliasing rules apply to both lists.
    pub fn prepare_growth_with_prefixes<'a>(
        &'a self,
        capacities: &[Counts],
        full: &[AttributeCopy<'a>],
        prefixes: &[AttributeCopy<'a>],
    ) -> Result<Growth<'a>, GrowthError> {
        let layout = self
            .layout
            .grow_to(capacities)
            .map_err(GrowthError::Layout)?;
        let limits = self.scratch.defaults.device.limits();
        Self::check_limits(&layout, &limits).map_err(GrowthError::Storage)?;
        let owned = [self.mesh(), self.claims(), self.edits()];
        let attributes: Vec<_> = full.iter().chain(prefixes).copied().collect();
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
            let required = if i < full.len() {
                rows(self.layout.sizes().rows, a.kind)
            } else {
                initial_rows(&self.layout, a.kind)
            };
            a.check(required, layout.sizes().rows, &limits)
                .map_err(issue)?;
        }
        let (destination, prefix) = self.with_prefix(layout);
        Ok(Growth {
            source: self,
            destination,
            prefix,
            attributes,
        })
    }
}

impl Growth<'_> {
    /// Copy the old topology and supplied attribute rows, including backed
    /// spare rows. Only explicitly selected prefixes can be short. Live counts and
    /// revisions come from GPU storage at execution time. The larger batch
    /// has fresh scratch. Initialize new and previously unbacked rows
    /// before publishing them. Rebind
    /// all passes and invalidate cached absolute addresses after growth.
    /// Attach relocated position buffers to this new batch and publish
    /// their initialized rows. Old field reports belong to the old batch.
    /// The caller owns ordering, submission and all application buffers.
    pub fn encode(self, encoder: &mut wgpu::CommandEncoder) -> GpuBatch {
        let src = self.source;
        let dst = self.destination;
        encoder.copy_buffer_to_buffer(&self.prefix, 0, dst.mesh(), 0, self.prefix.size());
        let meshes = src.layout.meshes().iter().zip(dst.layout.meshes());
        for (m, (a, b)) in meshes.clone().enumerate() {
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
        }
        for attr in &self.attributes {
            let stride = u64::from(attr.row_bytes);
            let backed = attr.source.size() / stride;
            for (a, b) in meshes.clone() {
                let (old, capacity) = a.attribute_range(attr.kind);
                let n = u64::from(capacity).min(backed.saturating_sub(u64::from(old)));
                if n != 0 {
                    let (new, _) = b.attribute_range(attr.kind);
                    encoder.copy_buffer_to_buffer(
                        attr.source,
                        u64::from(old) * stride,
                        attr.destination,
                        u64::from(new) * stride,
                        n * stride,
                    );
                }
            }
        }
        dst
    }
}
