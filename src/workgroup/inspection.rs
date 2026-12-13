//! Surface invariants of a validated, oriented triangle mesh.
use super::{
    BoundaryReport, ComponentReport, Counts, MeshDesc, SummaryReport, TopologySummary,
    ValidationReport, report::decode_words,
};

/// Mesh-wide counts for the surface formed by triangles. Disconnected
/// surfaces contribute separately. Isolated vertices appear in the
/// summary, but do not contribute to Euler characteristic or genus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceTopology {
    summary: TopologySummary,
    components: u32,
    boundary_loops: u32,
}

impl SurfaceTopology {
    /// Live counts and revision, including isolated vertices.
    pub fn summary(self) -> TopologySummary {
        self.summary
    }

    /// Number of connected surfaces containing triangles.
    pub fn components(self) -> u32 {
        self.components
    }

    /// Total number of boundary cycles across all surfaces.
    pub fn boundary_loops(self) -> u32 {
        self.boundary_loops
    }

    /// Sum of the genera of all connected surfaces. A disk and a
    /// sphere each contribute zero. A torus contributes one.
    pub fn total_genus(self) -> u32 {
        (self.twice_genus() / 2) as u32
    }

    fn twice_genus(self) -> i64 {
        2 * i64::from(self.components)
            - i64::from(self.boundary_loops)
            - self.summary.euler_characteristic()
    }

    /// Compare to the current descriptor for the same mesh and allocation.
    /// Topology changes must publish a new revision.
    pub fn matches(self, d: &MeshDesc) -> bool {
        let counts = self.summary.counts;
        self.summary.revision == d.revision
            && counts.vertices == d.vertex_count
            && counts.edges == d.edge_count
            && counts.faces == d.face_count
    }

    /// Combine measurements made on the same validated mesh and allocation.
    /// Check success, matching revisions, counts and arithmetic invariants.
    /// The reports do not identify the source buffer or mesh slot.
    pub fn from_reports(
        summary: SummaryReport,
        boundaries: BoundaryReport,
        components: ComponentReport,
    ) -> Option<Self> {
        let SummaryReport::Ready(summary) = summary else {
            return None;
        };
        let BoundaryReport::Ready {
            revision,
            vertices,
            boundary_vertices,
            loops,
        } = boundaries
        else {
            return None;
        };
        let ComponentReport::Ready {
            revision: r,
            vertices: v,
            components,
            ..
        } = components
        else {
            return None;
        };
        if r != revision
            || r != summary.revision
            || v != vertices
            || v != summary.counts.vertices
            || boundary_vertices != summary.boundary_edges
        {
            return None;
        }
        Self::checked(
            summary,
            components.checked_sub(summary.isolated_vertices)?,
            loops,
        )
    }

    pub(super) fn checked(
        summary: TopologySummary,
        components: u32,
        boundary_loops: u32,
    ) -> Option<Self> {
        let Counts {
            vertices,
            edges,
            faces,
        } = summary.counts;
        let used = vertices.checked_sub(summary.isolated_vertices)?;
        let border = summary.boundary_edges;
        let topology = Self {
            summary,
            components,
            boundary_loops,
        };
        let twice = topology.twice_genus();
        // Check that even a single-mesh allocation could contain the
        // reported live rows. An unordered vertex pair has at most one edge.
        let words = (super::HEADER_WORDS + super::DESC_WORDS) as u64
            + super::layout::mesh_relation_words(vertices, edges, faces);
        let pairs = u64::from(used) * u64::from(used.saturating_sub(1)) / 2;
        // Each edge has two incident triangles except at the boundary.
        // Every surface component contains at least one triangle.
        (words <= u64::from(u32::MAX)
            && u64::from(edges) <= pairs
            && 2 * u64::from(edges) == 3 * u64::from(faces) + u64::from(border)
            && (components == 0) == (used == 0)
            && (components == 0) == (faces == 0)
            && components <= used / 3
            && components <= faces
            && used <= edges
            && border <= used
            && (boundary_loops == 0) == (border == 0)
            && boundary_loops <= border / 3
            && twice >= 0
            && twice % 2 == 0
            && twice / 2 <= i64::from(u32::MAX))
        .then_some(topology)
    }
}

/// First operation that could not complete after successful validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InspectionStage {
    Summary,
    Boundaries,
    Components,
}

/// Result of inspecting one mesh. Only a successful validation and
/// complete measurements produce surface counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum InspectionReport {
    /// Validation and all measurements succeeded on the same snapshot.
    Ready {
        topology: SurfaceTopology,
        validation: ValidationReport,
    },
    /// Check the status and first fault for layout, claim or topology errors.
    Rejected(ValidationReport),
    /// A short binding (zero missing words) or a workgroup scratch shortfall.
    Incomplete {
        validation: ValidationReport,
        stage: InspectionStage,
        missing_words: u32,
    },
}

impl InspectionReport {
    /// One validation report followed by ten scalar words.
    pub const WORDS: usize = ValidationReport::WORDS + 10;
    /// Byte size of one shader output slot.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Validation always runs first, even when a later measurement fails.
    pub fn validation(&self) -> &ValidationReport {
        match self {
            Self::Ready { validation, .. }
            | Self::Incomplete { validation, .. }
            | Self::Rejected(validation) => validation,
        }
    }

    /// Complete measurements only. Check freshness before reuse.
    pub fn topology(&self) -> Option<SurfaceTopology> {
        match *self {
            Self::Ready { topology, .. } => Some(topology),
            _ => None,
        }
    }

    /// Decode one exact little-endian report.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Reject unwritten slots, contradictory outcomes and malformed counts.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        let (check, tail) = words.split_at_checked(ValidationReport::WORDS)?;
        let validation = ValidationReport::from_words(check)?;
        match *tail {
            [
                1,
                0,
                revision,
                used,
                isolated_vertices,
                edges,
                faces,
                boundary_edges,
                components,
                loops,
            ] if validation.valid() => {
                let summary = TopologySummary {
                    revision,
                    counts: Counts {
                        vertices: used.checked_add(isolated_vertices)?,
                        edges,
                        faces,
                    },
                    isolated_vertices,
                    boundary_edges,
                };
                let topology = SurfaceTopology::checked(summary, components, loops)?;
                Some(Self::Ready {
                    topology,
                    validation,
                })
            }
            [2, 0, 0, 0, 0, 0, 0, 0, 0, 0] if !validation.valid() => {
                Some(Self::Rejected(validation))
            }
            [status, missing_words, 0, 0, 0, 0, 0, 0, 0, 0] if validation.valid() => {
                // Summary runs first with the largest scratch demand.
                // Subsequent queries can only refuse a storage binding.
                let stage = match (status, missing_words) {
                    (3, 1..) => InspectionStage::Summary,
                    (4, 0) => InspectionStage::Boundaries,
                    (5, 0) => InspectionStage::Components,
                    _ => return None,
                };
                Some(Self::Incomplete {
                    validation,
                    stage,
                    missing_words,
                })
            }
            _ => None,
        }
    }
}
