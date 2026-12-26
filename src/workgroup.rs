//! Host bindings for GPU-resident batches of triangle meshes.
//!
//! Plan capacities with [BatchLayout::empty]. Allocate with
//! [gpu::Runtime::allocate_empty] and record [gpu::TriangleBuilder].
//! Only a successful [BuildReport] authorizes use of the new topology.
//! For caller-provided buffers check the layout and attribute ranges
//! before running [gpu::Validator]. The application owns its attributes.
mod access;
mod analysis;
mod area_samples;
mod boolean;
mod checks;
pub use checks::{CheckResult, Checks, MeshCheckReport};
mod boundary;
mod build;
mod classification;
mod closing;
mod components;
pub use closing::{ClosingJob, ClosingReport, ClosingStatus};
mod codec;
pub use codec::DecodeStatus;
mod compose;
pub use compose::{BlendJob, BlendReport, BlendStatus, FieldSource, SampleFailure};
mod corefine;
mod curvature;
mod distance;
mod faces;
mod field;
mod weld;
pub use field::{Extractor, FieldJob, FieldReport, FieldStatus, SampleGrid};
pub use weld::{WeldBy, WeldReport, WeldStatus};
mod flip;
mod index_list;
pub use index_list::{
    CleanReport, CornerReport, EdgeReport, IndexListStatus, OrientReport, PieceReport,
    RepeatedFaces,
};
pub(crate) mod inspection;
mod lod;
mod meshlets;
mod pair;
mod positions;
mod prepared;
mod relax;
mod remeshing;
mod self_contact;
mod simplify;
mod solid;
mod spatial;
mod surface;
mod vertex_field;
pub use crate::meshlets::{
    EncodedMeshlet, HierarchyFault, Meshlet, MeshletBounds, MeshletGroup, MeshletGroupStatus,
    MeshletHierarchy, MeshletNode,
};
pub use access::{AccessError, CornerValues, ElementValues};
pub use analysis::{AnalysisReport, FaceQuality, VertexFeatures};
pub use area_samples::{
    SurfaceAreaReport, SurfaceAreaStatus, SurfaceDistanceReport, SurfaceSample,
};
pub use boolean::{
    BooleanCorner, BooleanForm, BooleanOp, BooleanOrigin, BooleanReport, BooleanStatus,
};
pub use boundary::{BoundaryLink, BoundaryReport};
pub use classification::{ClassificationReport, ClassificationStatus, Side};
pub use components::{ComponentReport, RegionReport};
pub use corefine::{RefinementFault, RefinementReport, RefinementStatus, SplitLayout, SplitPolicy};
pub use curvature::{CotangentWeight, CurvatureReport, VertexCurvature};
pub use distance::{DistanceHit, DistanceJob, Region};
pub use faces::{FaceGeometry, FaceReport};
pub use flip::{FlipProgress, FlipReport};
pub use inspection::{InspectionReport, InspectionStage, SurfaceTopology};
pub use lod::MeshletLodOptions;
pub use meshlets::{MeshletOptions, MeshletReport, MeshletStatus};
pub use pair::{PairJob, PairReport, PairStatus};
pub use positions::{PositionStamp, VertexReport};
pub use prepared::{PointJob, PreparedReport, QueryHit, QueryStatus};
pub use relax::{RelaxationReport, RelaxationStop};
pub use remeshing::{RemeshingQuality, RemeshingReport, RemeshingStop};
pub use self_contact::{ContactReport, ContactStatus};
pub use simplify::{SimplificationJob, SimplificationReport, SimplificationStop};
pub use solid::{SolidReport, SolidStatus};
pub use spatial::{BoxJob, BoxReport, PointWinding, RayHit, RayJob};
pub use surface::{ProjectedVertex, ProjectionReport, ProjectionStatus, SurfaceReport};
pub use vertex_field::{VertexFieldReport, VertexFieldStatus};
pub mod gpu;
pub(crate) mod layout;
pub use build::{BuildFailure, BuildReport};
mod legalize;
pub(crate) mod packed;
pub use legalize::{GridError, Legalization, LegalizationReport};
mod report;
mod summary;
pub use report::{ValidationReport, ValidationStatus};
pub use summary::{SummaryReport, TopologySummary};

pub use layout::{
    DESC_WORDS, HEADER_WORDS, INVALID, LayoutError, MAX_EDGE_CAPACITY, MESH_LAYOUT_VERSION,
    MESH_MAGIC, MeshDesc, check_layout,
};
use layout::{flip_claim_words, flip_edit_words, mesh_relation_words};
pub use packed::{AttributeBinding, FaultKind, ValidationRules};

/// Row counts by element kind. A face has three corners.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub vertices: u32,
    pub edges: u32,
    pub faces: u32,
}

/// Required storage for the whole batch. All word counts are in u32s.
/// Scratch fields give the required lengths for the flip functions.
/// A zero-sized GPU binding needs a dummy element if bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferSizes {
    /// Length including header, descriptors, and any imported padding.
    pub mesh_words: u32,
    /// Atomic claim storage, also sufficient for validation.
    pub claim_words: u32,
    /// Candidates, statuses and results for flips.
    pub edit_words: u32,
    /// Minimum lengths of per-element arrays, including spare rows.
    pub rows: Counts,
}

/// Initial descriptors and required storage. Bases and capacities stay
/// fixed across edits. Read current counts and revisions from the GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchLayout {
    table_base: u32,
    // Attribute arrays can keep the layout across GPU submissions.
    meshes: std::sync::Arc<[MeshDesc]>,
    sizes: BufferSizes,
}

impl BatchLayout {
    /// Plan empty destinations without allocating any relation storage.
    /// Each mesh starts with zero live rows and the specified capacities.
    pub fn empty(capacities: &[Counts]) -> Result<Self, LayoutError> {
        let count = fit(capacities.len() as u64)?;
        let mut next = HEADER_WORDS as u64 + DESC_WORDS as u64 * u64::from(count);
        fit(next)?;
        let mut descs = Vec::with_capacity(capacities.len());
        let (mut claims, mut edits) = (0u64, 0u64);
        let mut bases = Counts::default();
        for &Counts {
            vertices,
            edges,
            faces,
        } in capacities
        {
            let ec = u64::from(edges);
            let fc = u64::from(faces);
            let d = MeshDesc {
                ev: fit(next)?,
                fe: fit(next + 2 * ec)?,
                ef: fit(next + 2 * ec + 3 * fc)?,
                ve: fit(next + 4 * ec + 3 * fc)?,
                vertex_capacity: vertices,
                edge_capacity: edges,
                face_capacity: faces,
                vertex_base: bases.vertices,
                edge_base: bases.edges,
                face_base: bases.faces,
                claim_base: fit(claims)?,
                edit_base: fit(edits)?,
                ..MeshDesc::default()
            };
            next += mesh_relation_words(vertices, edges, faces);
            claims += flip_claim_words(vertices);
            edits += flip_edit_words(edges);
            fit(next)?;
            fit(claims)?;
            fit(edits)?;
            // All attribute rows are bounded by the checked relation length.
            bases.vertices += vertices;
            bases.edges += edges;
            bases.faces += faces;
            descs.push(d);
        }
        Ok(Self::checked(descs, fit(next)?, HEADER_WORDS as u32))
    }

    // The allocator or layout validator has proved all endpoints fit in u32.
    fn checked(meshes: Vec<MeshDesc>, mesh_words: u32, table_base: u32) -> Self {
        let mut sizes = BufferSizes {
            mesh_words,
            claim_words: 0,
            edit_words: 0,
            rows: Counts::default(),
        };
        for d in &meshes {
            let used_end =
                |base: u32, capacity: u32| if capacity == 0 { 0 } else { base + capacity };
            sizes.rows.vertices = sizes
                .rows
                .vertices
                .max(used_end(d.vertex_base, d.vertex_capacity));
            sizes.rows.edges = sizes.rows.edges.max(used_end(d.edge_base, d.edge_capacity));
            sizes.rows.faces = sizes.rows.faces.max(used_end(d.face_base, d.face_capacity));
            sizes.claim_words = sizes
                .claim_words
                .max(d.claim_base + flip_claim_words(d.vertex_capacity) as u32);
            sizes.edit_words = sizes
                .edit_words
                .max(d.edit_base + flip_edit_words(d.edge_capacity) as u32);
        }
        Self {
            table_base,
            meshes: meshes.into(),
            sizes,
        }
    }

    /// Check only the layout of a packed topology, including disjoint
    /// relation, scratch and attribute ranges. Use this when the GPU will
    /// validate the relation rows.
    pub fn from_words(words: &[u32]) -> Result<Self, LayoutError> {
        let bound_words = fit(words.len() as u64)?;
        let meshes = check_layout(words, u32::MAX, u32::MAX)?;
        Ok(Self::checked(meshes, bound_words, words[4]))
    }

    /// Plan a new compact layout with one absolute capacity per mesh.
    /// Every capacity must cover its old allocation, including spare rows.
    /// Padding and bases can change. Counts and revisions in this snapshot
    /// still describe the original allocation. The GPU owns their live values.
    /// This method only plans storage and does not move data.
    pub fn grow_to(&self, capacities: &[Counts]) -> Result<Self, LayoutError> {
        use crate::ElementKind;
        if capacities.len() != self.meshes.len() {
            return Err(LayoutError::MeshCount {
                expected: self.meshes.len(),
                actual: capacities.len(),
            });
        }
        for (mesh, (old, &cap)) in self.meshes.iter().zip(capacities).enumerate() {
            for (kind, required, requested) in [
                (ElementKind::Vertex, old.vertex_capacity, cap.vertices),
                (ElementKind::Edge, old.edge_capacity, cap.edges),
                (ElementKind::Face, old.face_capacity, cap.faces),
            ] {
                if requested < required {
                    return Err(LayoutError::Shrink { mesh, kind });
                }
            }
        }
        let mut layout = Self::empty(capacities)?;
        let descriptors = std::sync::Arc::make_mut(&mut layout.meshes);
        for (old, new) in self.meshes.iter().zip(descriptors) {
            new.vertex_count = old.vertex_count;
            new.edge_count = old.edge_count;
            new.face_count = old.face_count;
            new.revision = old.revision;
        }
        Ok(layout)
    }

    fn descriptor_at(&self, mesh: usize) -> usize {
        self.table_base as usize + mesh * DESC_WORDS
    }

    // Only the header and descriptors are initialized on the host.
    fn write_prefix(&self, words: &mut [u32]) {
        words[..HEADER_WORDS].copy_from_slice(&[
            MESH_MAGIC,
            MESH_LAYOUT_VERSION,
            self.sizes.mesh_words,
            self.meshes.len() as u32,
            self.table_base,
            DESC_WORDS as u32,
            0,
            0,
        ]);
        for (m, d) in self.meshes.iter().enumerate() {
            let at = self.descriptor_at(m);
            words[at..at + DESC_WORDS].copy_from_slice(&d.words());
        }
    }

    /// Initial descriptors, in mesh ID order.
    pub fn meshes(&self) -> &[MeshDesc] {
        &self.meshes
    }

    /// Capacity requirements in words and attribute rows.
    pub fn sizes(&self) -> BufferSizes {
        self.sizes
    }

    /// Claim words for GPU validation alone, assuming any live count up
    /// to capacity. Includes gaps and the base of a zero-capacity mesh.
    /// Bind at least one word even if this returns zero. For editing or
    /// construction use [BufferSizes::claim_words] from [Self::sizes].
    pub fn validation_claim_words(&self) -> u32 {
        // Layout checks already proved that the larger flip ranges fit.
        self.meshes
            .iter()
            .map(|m| m.claim_base + m.vertex_capacity)
            .max()
            .unwrap_or(0)
    }

    /// Check application arrays against every mesh's full capacity,
    /// accounting for the stride of corner arrays.
    pub fn check_attributes(&self, bindings: &[AttributeBinding]) -> Result<(), LayoutError> {
        packed::check_attributes(&self.meshes, bindings)
    }
}

fn fit(x: u64) -> Result<u32, LayoutError> {
    u32::try_from(x).map_err(|_| LayoutError::TooLarge)
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MeshCount { expected, actual } => {
                write!(f, "expected {expected} capacity requests, got {actual}")
            }
            Self::Shrink { mesh, kind } => {
                write!(f, "growth would shrink {kind:?} capacity for mesh {mesh}")
            }
            Self::TooLarge => f.write_str("packed mesh or scratch exceeds u32 address space"),
            Self::BadHeader { reason } => write!(f, "invalid topology header ({reason})"),
            Self::BadDescriptor { mesh, reason } => {
                write!(f, "invalid descriptor for mesh {mesh} ({reason})")
            }
            Self::AttributeRange { mesh, binding } => {
                write!(f, "attribute array {binding} is too short for mesh {mesh}")
            }
            Self::ZeroStride { binding } => write!(f, "attribute array {binding} has zero stride"),
            Self::Overlap {
                buffer,
                first,
                second,
            } => write!(
                f,
                "overlapping {buffer} ranges in meshes {first} and {second}"
            ),
        }
    }
}
impl std::error::Error for LayoutError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ElementKind;

    #[test]
    fn layout_round_trip_preserves_live_metadata_and_rejects_overlaps() {
        let cap = Counts {
            vertices: 33,
            edges: 5,
            faces: 2,
        };
        let layout = BatchLayout::empty(&[cap, cap]).unwrap();
        let mut words = vec![INVALID; layout.sizes().mesh_words as usize];
        layout.write_prefix(&mut words);
        assert_eq!(BatchLayout::from_words(&words).unwrap(), layout);
        let second = HEADER_WORDS + DESC_WORDS;
        assert_eq!(layout.meshes()[1].claim_base, 35);
        assert_eq!(layout.meshes()[1].edit_base, 46);
        words[second + 3..second + 6].copy_from_slice(&[4, 5, 2]);
        words[second + 12] = 91;
        let original = BatchLayout::from_words(&words).unwrap();
        let larger = Counts {
            vertices: 42,
            faces: 6,
            ..cap
        };
        let grown = original.grow_to(&[larger, cap]).unwrap();
        let new = grown.meshes()[1];
        assert_eq!(
            (
                new.vertex_base,
                new.face_base,
                new.vertex_count,
                new.revision
            ),
            (42, 6, 4, 91)
        );
        let mut corners = original.corner_values(0).unwrap();
        corners.set_face(1, 1, [3, 4, 5]).unwrap();
        assert_eq!(&corners.as_slice()[9..], &[3, 4, 5]);
        assert!(corners.as_slice_for(&grown).is_err());
        assert!(original.corner_row(1, 1, 3).is_err());
        for slot in [0, 9, 10, 11, 13, 14] {
            let mut bad = words.clone();
            bad[second + slot] = words[HEADER_WORDS + slot];
            assert!(
                matches!(
                    BatchLayout::from_words(&bad),
                    Err(LayoutError::Overlap { .. })
                ),
                "{slot}"
            );
        }
    }

    #[test]
    fn planning_rejects_shrink_and_overflow_before_allocating_buffers() {
        let cap = Counts {
            vertices: 33,
            edges: 5,
            faces: 2,
        };
        let layout = BatchLayout::empty(&[cap]).unwrap();
        assert!(matches!(
            layout.grow_to(&[]),
            Err(LayoutError::MeshCount { .. })
        ));
        assert_eq!(
            layout.grow_to(&[Counts { edges: 4, ..cap }]),
            Err(LayoutError::Shrink {
                mesh: 0,
                kind: ElementKind::Edge
            })
        );
        // Mesh fits but its claims or edit words do not.
        for big in [
            Counts {
                vertices: u32::MAX - 100,
                ..cap
            },
            Counts {
                edges: u32::MAX / 5,
                ..cap
            },
            Counts {
                faces: u32::MAX,
                ..cap
            },
        ] {
            assert_eq!(layout.grow_to(&[big]), Err(LayoutError::TooLarge));
        }
        let binding = AttributeBinding {
            kind: ElementKind::Face,
            len: 6,
            stride: 3,
        };
        layout.check_attributes(&[binding]).unwrap();
        assert!(
            layout
                .check_attributes(&[AttributeBinding { len: 5, ..binding }])
                .is_err()
        );
        assert!(
            layout
                .check_attributes(&[AttributeBinding {
                    stride: 0,
                    ..binding
                }])
                .is_err()
        );
    }
}
