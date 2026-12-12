//! Size a single recovery attempt from the immutable upload. A readback
//! can narrow the allocation. Only the GPU decides what to reissue.
use super::*;
use mopmesh::workgroup::{BufferSizes, LayoutError, gpu::SetupError};

#[cfg(test)]
mod tests;

/// Extra element rows on a patch numbered relative to its surface.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PatchGrowth {
    pub surface: u32,
    pub patch: u32,
    pub additional: Counts,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RetryError {
    WrongLength,
    InvalidReport(usize),
    Storage(SetupError),
}

impl std::fmt::Display for RetryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WrongLength => f.write_str("expected one split report per request"),
            Self::InvalidReport(i) => write!(f, "invalid split report at position {i}"),
            Self::Storage(e) => e.fmt(f),
        }
    }
}
impl std::error::Error for RetryError {}

// Mirrors SPLIT_INTERIOR. The GPU tests require all three exact minima
// and exercise growth from zero spare rows to this budget.
const INTERIOR: Counts = Counts {
    vertices: 1,
    edges: 3,
    faces: 2,
};

pub(super) struct Footprint {
    request: SplitRequest,
    changes: Vec<(usize, PatchGrowth)>,
}

pub(super) fn footprints(
    original: &Snapshot,
    references: &[Reference],
    requests: &[SplitRequest],
) -> Vec<Footprint> {
    let mut offset = 0;
    let starts: Vec<_> = references
        .iter()
        .map(|r| {
            let start = offset;
            offset += r.patches;
            start
        })
        .collect();
    let meshes = original.topology.layout().meshes();
    requests
        .iter()
        .map(|&request| {
            let surface = request.surface as usize;
            let r = &references[surface];
            let mut changes = Vec::new();
            if request.revision == r.revision
                && r.revision < INVALID - 1
                && let Some(edge) = r.elements[EDGE].get(request.edge as usize)
            {
                for patch in 0..r.patches {
                    if edge.copies & (1 << patch) == 0 {
                        continue;
                    }
                    let index = starts[surface] + patch;
                    let d = meshes[index];
                    // A supported interior split appends the same rows on
                    // every replica. Spare slots can differ in all three domains.
                    let additional = Counts {
                        vertices: INTERIOR
                            .vertices
                            .saturating_sub(d.vertex_capacity - d.vertex_count),
                        edges: INTERIOR
                            .edges
                            .saturating_sub(d.edge_capacity - d.edge_count),
                        faces: INTERIOR
                            .faces
                            .saturating_sub(d.face_capacity - d.face_count),
                    };
                    if additional != Counts::default() {
                        changes.push((
                            index,
                            PatchGrowth {
                                surface: request.surface,
                                patch: patch as u32,
                                additional,
                            },
                        ));
                    }
                }
            }
            Footprint { request, changes }
        })
        .collect()
}

#[must_use = "encode a planned retry after its first attempt"]
pub struct RetryPlan<'a> {
    first: &'a Splits,
    additional: Vec<PatchGrowth>,
    capacities: Vec<Counts>,
    sizes: BufferSizes,
}

impl Splits {
    /// Before submission, reserve for all requested edges at the current revision.
    /// This upper bound may include unsupported or superseded requests.
    pub fn reserve_retry(&self) -> Result<Option<RetryPlan<'_>>, RetryError> {
        self.grow_for(self.footprints.iter())
    }

    /// Narrow the reservation to surfaces reporting replayable shortages.
    /// Supply unmodified first reports in order. A hidden shortage can
    /// suppress a whole surface. Use reserve_retry if readback is suspect.
    /// None means no retry was requested. The physical dummy row for an
    /// empty operation may be included or omitted.
    pub fn retry_plan(&self, words: &[u32]) -> Result<Option<RetryPlan<'_>>, RetryError> {
        let (rows, tail) = words.as_chunks::<{ SplitReport::WORDS }>();
        if self.footprints.is_empty() && words == [0; SplitReport::WORDS] {
            return Ok(None);
        }
        if !tail.is_empty() || rows.len() != self.footprints.len() {
            return Err(RetryError::WrongLength);
        }
        let mut revisions = BTreeMap::new();
        let mut eligible = BTreeSet::new();
        for (i, (f, row)) in self.footprints.iter().zip(rows).enumerate() {
            let report =
                SplitReport::for_request(f.request, row).ok_or(RetryError::InvalidReport(i))?;
            let surface = f.request.surface;
            if let Some(previous) = revisions.insert(surface, report.revision)
                && previous != report.revision
            {
                return Err(RetryError::InvalidReport(i));
            }
            if report.can_retry() {
                if f.changes.is_empty() {
                    return Err(RetryError::InvalidReport(i));
                }
                eligible.insert(surface);
            }
        }
        // The GPU reissues all shortages on an unchanged surface. A
        // misreported sibling must never leave it partially funded.
        self.grow_for(
            self.footprints
                .iter()
                .filter(|f| eligible.contains(&f.request.surface)),
        )
    }

    fn grow_for<'a>(
        &self,
        requests: impl IntoIterator<Item = &'a Footprint>,
    ) -> Result<Option<RetryPlan<'_>>, RetryError> {
        // At most one winner per patch. Every contender needs exactly
        // the same deficit on that patch, so reserve it only once.
        let changes: BTreeMap<_, _> = requests
            .into_iter()
            .flat_map(|f| f.changes.iter().copied())
            .collect();
        if changes.is_empty() {
            return Ok(None);
        }
        let mut capacities: Vec<_> = self
            .round
            .input
            .gpu
            .layout()
            .meshes()
            .iter()
            .map(|d| Counts {
                vertices: d.vertex_capacity,
                edges: d.edge_capacity,
                faces: d.face_capacity,
            })
            .collect();
        let add = |n: u32, more: u32| {
            n.checked_add(more)
                .ok_or(RetryError::Storage(SetupError::Layout(
                    LayoutError::TooLarge,
                )))
        };
        for (&i, change) in &changes {
            let c = &mut capacities[i];
            c.vertices = add(c.vertices, change.additional.vertices)?;
            c.edges = add(c.edges, change.additional.edges)?;
            c.faces = add(c.faces, change.additional.faces)?;
        }
        let layout = self
            .round
            .input
            .gpu
            .layout()
            .grow_to(&capacities)
            .map_err(|e| RetryError::Storage(SetupError::Layout(e)))?;
        let limits = self.device.limits();
        GpuBatch::check_limits(&layout, &limits).map_err(RetryError::Storage)?;
        let sizes = layout.sizes();
        let needed = growth::row_bytes(sizes.rows);
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if needed > limit {
            return Err(RetryError::Storage(SetupError::Limit {
                resource: "expanded patch rows",
                needed,
                limit,
            }));
        }
        Ok(Some(RetryPlan {
            first: self,
            additional: changes.into_values().collect(),
            capacities,
            sizes,
        }))
    }
}

impl RetryPlan<'_> {
    /// Added capacity by surface and patch. Relocation still allocates
    /// a full destination, including all unchanged patches.
    pub fn additional(&self) -> &[PatchGrowth] {
        &self.additional
    }

    /// Full destination topology, workgroup scratch and element counts.
    /// Trial storage and verification tables are separate allocations.
    pub fn destination(&self) -> BufferSizes {
        self.sizes
    }

    /// Record once after the original operation, before reusing it.
    /// No submission or CPU decision is required between the two.
    /// Returns the second reports in original order. Skipped requests
    /// have zero rows. This experiment supports one retry only.
    pub fn encode(self, encoder: &mut wgpu::CommandEncoder) -> wgpu::Buffer {
        self.record(encoder).1
    }

    /// As encode, also resolve newly published midpoints on the GPU.
    pub fn encode_with_midpoints(self, encoder: &mut wgpu::CommandEncoder) -> RetriedSplits {
        let (growth, reports) = self.record(encoder);
        let (read, vertices) = self.first.lookup(&growth.next, &reports);
        read.encode(encoder, self.first.count);
        RetriedSplits { reports, vertices }
    }

    fn record(&self, encoder: &mut wgpu::CommandEncoder) -> (growth::Growth, wgpu::Buffer) {
        let first = self.first;
        let growth = growth::Growth::prepare(
            &first.device,
            encoder,
            &first.program,
            &first.round,
            &self.capacities,
        );
        let next = &growth.next;
        let (project, reports) = Splits::projection(
            &first.device,
            &first.program,
            next,
            &first.order,
            first.count,
        );
        growth.relocate(encoder);
        next.encode(encoder);
        project.encode(encoder, first.count);
        (growth, reports)
    }
}

/// Both arrays have the original request order and length. Skipped
/// requests have zero rows. Their first reports describe the earlier
/// attempt, whose revision a sibling retry may have since advanced.
/// This is the last attempt even if a shortage persists.
#[must_use]
pub struct RetriedSplits {
    reports: wgpu::Buffer,
    vertices: wgpu::Buffer,
}

impl RetriedSplits {
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }

    pub fn vertices(&self) -> &wgpu::Buffer {
        &self.vertices
    }
}
