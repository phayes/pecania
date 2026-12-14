//! Indexed triangle batches for the one-workgroup-per-mesh shaders.
//!
//! Plan storage before allocating it, or use [`Batch::build`] directly.
//! Vertex IDs are local to each mesh. The caller owns all attributes.
//! With the default `workgroup-gpu` feature, call `batch.upload(&device)`
//! for one batch or use `gpu::Runtime` to share pipelines across uploads.
//!
//! ```
//! use mopmesh::workgroup::{Batch, Counts, MeshInput};
//! let triangle = [[0, 1, 2]];
//! let plan = Batch::plan(&[
//!     MeshInput::new(3, &triangle).with_spare(Counts { vertices: 1, edges: 3, faces: 2 }),
//!     MeshInput::new(4, &triangle), // includes an isolated vertex
//! ])?;
//! let sizes = plan.layout().sizes();
//! let mut positions = plan.layout().vertex_values([0.0f32; 3])?;
//! positions.set(1, 0, [1., 2., 3.])?;
//! let batch = plan.build()?;
//! assert_eq!(positions.as_slice()[4], [1., 2., 3.]);
//! assert_eq!(batch.mesh(1)?.edge_between(1, 0)?, 0);
//! assert_eq!(batch.words().len(), sizes.mesh_words as usize);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`check_layout`] proves disjointness and scratch sizes for raw buffers.
//! [`validate_packed`] additionally checks supplied attributes and topology.
//! Use [`Batch::from_words`] to import and retain validated topology.
//! Validation covers connectivity. Geometry and application constraints
//! remain with the caller. Opposite-winding pairs of faces are permitted
//! by default. Use [`ValidationRules::simplicial`] to reject them.
mod access;
mod analysis;
mod boolean;
mod checks;
pub use checks::{CheckResult, Checks, MeshCheckReport};
mod boundary;
mod build;
mod classification;
mod closing;
mod components;
pub use closing::{ClosingJob, ClosingReport, ClosingStatus};
mod compose;
pub use compose::{BlendJob, BlendReport, BlendStatus, FieldSource, SampleFailure};
mod constraints;
mod corefine;
mod curvature;
mod distance;
mod faces;
mod field;
pub use field::{Extractor, FieldJob, FieldReport, FieldStatus, SampleGrid};
mod flip;
#[cfg(all(test, feature = "workgroup-gpu"))]
pub(crate) mod harness;
mod inspection;
mod pair;
mod prepared;
mod relax;
mod remeshing;
mod self_contact;
mod simplify;
mod smooth;
mod solid;
mod spatial;
mod surface;
pub use access::{AccessError, CornerValues, ElementValues, MeshView};
pub use analysis::{AnalysisReport, FaceQuality, VertexFeatures};
pub use boolean::{
    BooleanCorner, BooleanForm, BooleanOp, BooleanOrigin, BooleanReport, BooleanStatus,
};
pub use boundary::{BoundaryLink, BoundaryReport};
pub use classification::{ClassificationReport, ClassificationStatus, Side};
pub use components::{ComponentReport, Components, RegionReport};
pub use constraints::Constraints;
pub use corefine::{RefinementFault, RefinementReport, RefinementStatus, SplitLayout, SplitPolicy};
pub use curvature::{CotangentWeight, CurvatureReport, VertexCurvature};
pub use distance::{DistanceHit, DistanceJob, Region};
pub use faces::{FaceGeometry, FaceReport};
pub use flip::{FlipProgress, FlipReport};
pub use inspection::{InspectionReport, InspectionStage, SurfaceTopology};
pub use pair::{PairJob, PairReport, PairStatus};
pub use prepared::{PointJob, PreparedReport, QueryHit, QueryStatus};
pub use relax::{RelaxationReport, RelaxationStop};
pub use remeshing::{RemeshingQuality, RemeshingReport, RemeshingStop};
pub use self_contact::{ContactReport, ContactStatus};
pub use simplify::{SimplificationFace, SimplificationReport, SimplificationStop};
pub use smooth::{PositionStamp, VertexReport};
pub use solid::{SolidReport, SolidStatus};
pub use spatial::{BoxJob, BoxReport, RayHit, RayJob};
pub use surface::{ProjectedVertex, ProjectionReport, ProjectionStatus, SurfaceReport};
#[cfg(feature = "workgroup-gpu")]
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
use layout::{
    check_surface, flip_claim_words, flip_edit_words, mesh_relation_words, write_relations,
};
pub use packed::{AttributeBinding, FaultKind, ValidationError, ValidationRules, validate_packed};

/// Row counts by element kind. A face has three corners.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub vertices: u32,
    pub edges: u32,
    pub faces: u32,
}

/// One indexed mesh with consistently wound triangles, indexed relative
/// to this mesh. Every vertex ID below `vertex_count` is live, including
/// vertices used by no triangle. Spare rows are in addition to live rows.
#[derive(Clone, Copy, Debug)]
pub struct MeshInput<'a> {
    /// Number of live vertices, independent of the position format.
    pub vertex_count: u32,
    /// Face corners in winding order, using local vertex IDs.
    pub triangles: &'a [[u32; 3]],
    /// Additional capacity for future edits.
    pub spare: Counts,
}

impl<'a> MeshInput<'a> {
    /// A mesh without spare capacity.
    pub fn new(vertex_count: u32, triangles: &'a [[u32; 3]]) -> Self {
        Self {
            vertex_count,
            triangles,
            spare: Counts::default(),
        }
    }
    /// Reserve additional vertex, edge and face rows.
    #[must_use]
    pub fn with_spare(mut self, spare: Counts) -> Self {
        self.spare = spare;
        self
    }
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
    // Attribute arrays can keep the layout after the plan is consumed.
    meshes: std::sync::Arc<[MeshDesc]>,
    sizes: BufferSizes,
}

impl BatchLayout {
    /// Plan empty destinations without allocating any relation storage.
    /// Each mesh starts with zero live rows and the specified capacities.
    pub fn empty(capacities: &[Counts]) -> Result<Self, LayoutError> {
        let inputs: Vec<_> = capacities
            .iter()
            .map(|&c| MeshInput::new(0, &[]).with_spare(c))
            .collect();
        Ok(BatchPlan::new(&inputs)?.layout)
    }

    // The packer or layout validator has proved all endpoints fit in u32.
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
    /// validate the relation rows. Use [Batch::from_words] for CPU validation.
    pub fn from_words(words: &[u32]) -> Result<Self, LayoutError> {
        let bound_words = fit(words.len() as u64)?;
        let meshes = check_layout(words, u32::MAX, u32::MAX)?;
        Ok(Self::checked(meshes, bound_words, words[4]))
    }

    /// Plan a new compact layout with one absolute capacity per mesh.
    /// Every capacity must cover its old allocation, including spare rows.
    /// Padding and bases can change. Counts and revisions in this snapshot
    /// still describe the original upload. The GPU owns their live values.
    /// This method only plans storage and does not move data.
    pub fn grow_to(&self, capacities: &[Counts]) -> Result<Self, LayoutError> {
        use crate::ElementKind;
        if capacities.len() != self.meshes.len() {
            return Err(LayoutError::MeshCount {
                expected: self.meshes.len(),
                actual: capacities.len(),
            });
        }
        let mut inputs = Vec::with_capacity(capacities.len());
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
            // Plan with no live rows so we need no topology or readback.
            inputs.push(MeshInput::new(0, &[]).with_spare(cap));
        }
        let mut layout = BatchPlan::new(&inputs)?.layout;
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

    // Shared by CPU packing and the compact prefix of a GPU relocation.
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

/// A validated packing plan. Borrows only triangle input. Planning needs
/// temporary connectivity proportional to the faces in one mesh and
/// descriptors for the batch. It allocates no storage for spare rows.
#[derive(Debug)]
pub struct BatchPlan<'a> {
    layout: BatchLayout,
    triangles: Vec<&'a [[u32; 3]]>,
}

fn fit(x: u64) -> Result<u32, LayoutError> {
    u32::try_from(x).map_err(|_| LayoutError::TooLarge)
}

impl<'a> BatchPlan<'a> {
    /// Validate indexed triangles and compute exact buffer lengths.
    pub fn new(inputs: &[MeshInput<'a>]) -> Result<Self, LayoutError> {
        let count = fit(inputs.len() as u64)?;
        let mut next = HEADER_WORDS as u64 + DESC_WORDS as u64 * u64::from(count);
        fit(next)?;
        let mut descs = Vec::with_capacity(inputs.len());
        let (mut claims, mut edits) = (0u64, 0u64);
        let mut bases = Counts::default();
        for (mesh, input) in inputs.iter().enumerate() {
            let vertex_count = input.vertex_count;
            let face_count = fit(input.triangles.len() as u64)?;
            let plus = |n: u32, spare: u32| n.checked_add(spare).ok_or(LayoutError::TooLarge);
            let vertex_capacity = plus(vertex_count, input.spare.vertices)?;
            let face_capacity = plus(face_count, input.spare.faces)?;
            let vc = u64::from(vertex_capacity);
            let fc = u64::from(face_capacity);
            // Feasibility before scanning the input, even if it is enormous.
            fit(next + vc + 3 * fc)?;
            if let Some(face) = input
                .triangles
                .iter()
                .position(|t| t.iter().any(|&v| v >= vertex_count))
            {
                return Err(LayoutError::VertexOutOfRange { mesh, face });
            }
            let surface = check_surface(vertex_count as usize, input.triangles)
                .map_err(|reason| LayoutError::NotManifold { mesh, reason })?;
            let edge_count = fit(surface.edges as u64)?;
            let edge_capacity = plus(edge_count, input.spare.edges)?;
            let ec = u64::from(edge_capacity);
            let d = MeshDesc {
                ev: fit(next)?,
                fe: fit(next + 2 * ec)?,
                ef: fit(next + 2 * ec + 3 * fc)?,
                ve: fit(next + 4 * ec + 3 * fc)?,
                vertex_count,
                edge_count,
                face_count,
                vertex_capacity,
                edge_capacity,
                face_capacity,
                vertex_base: bases.vertices,
                edge_base: bases.edges,
                face_base: bases.faces,
                revision: 0,
                claim_base: fit(claims)?,
                edit_base: fit(edits)?,
            };
            next += mesh_relation_words(vertex_capacity, edge_capacity, face_capacity);
            claims += flip_claim_words(vertex_capacity);
            edits += flip_edit_words(edge_capacity);
            fit(next)?;
            fit(claims)?;
            fit(edits)?;
            // Each row consumes at least one word of the checked total.
            bases.vertices += vertex_capacity;
            bases.edges += edge_capacity;
            bases.faces += face_capacity;
            descs.push(d);
        }
        Ok(Self {
            layout: BatchLayout::checked(descs, fit(next)?, HEADER_WORDS as u32),
            triangles: inputs.iter().map(|m| m.triangles).collect(),
        })
    }

    /// Inspect the layout before allocating storage.
    pub fn layout(&self) -> &BatchLayout {
        &self.layout
    }

    /// Materialize the plan, leaving every spare relation word INVALID.
    /// Edges receive IDs in first appearance order along face boundaries.
    pub fn build(self) -> Result<Batch, LayoutError> {
        let sizes = self.layout.sizes();
        let mut words = Vec::new();
        words
            .try_reserve_exact(sizes.mesh_words as usize)
            .map_err(|_| LayoutError::Allocation)?;
        words.resize(sizes.mesh_words as usize, INVALID);
        self.layout.write_prefix(&mut words);
        for (d, triangles) in self.layout.meshes.iter().zip(self.triangles) {
            write_relations(&mut words, d, triangles)?;
        }
        Ok(Batch {
            words,
            layout: self.layout,
        })
    }
}

/// Immutable, validated CPU topology for a batch of independent meshes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    words: Vec<u32>,
    layout: BatchLayout,
}

impl Batch {
    /// Validate input and inspect capacities before allocating packed topology.
    /// The plan borrows triangle data until [BatchPlan::build].
    pub fn plan<'a>(inputs: &[MeshInput<'a>]) -> Result<BatchPlan<'a>, LayoutError> {
        BatchPlan::new(inputs)
    }

    /// Plan and pack indexed input in one call.
    pub fn build(inputs: &[MeshInput<'_>]) -> Result<Self, LayoutError> {
        Self::plan(inputs)?.build()
    }
    /// Validate and adopt a packed topology. Allows gaps and trailing
    /// padding. Inspect the returned layout before binding caller arrays.
    pub fn from_words(words: Vec<u32>) -> Result<Self, ValidationError> {
        let bound_words = fit(words.len() as u64).map_err(ValidationError::Layout)?;
        let meshes = validate_packed(&words, u32::MAX, u32::MAX, &[])?;
        let layout = BatchLayout::checked(meshes, bound_words, words[4]);
        Ok(Self { words, layout })
    }
    /// Descriptors and sizes for these words.
    pub fn layout(&self) -> &BatchLayout {
        &self.layout
    }
    /// Packed storage, ready to upload as a u32 array.
    pub fn words(&self) -> &[u32] {
        &self.words
    }
    /// Take ownership of the underlying storage.
    pub fn into_words(self) -> Vec<u32> {
        self.words
    }
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::VertexOutOfRange { mesh, face } => write!(
                f,
                "mesh {mesh} face {face} references an out-of-range vertex"
            ),
            Self::NotManifold { mesh, reason } => {
                write!(f, "mesh {mesh} is not an oriented manifold ({reason})")
            }
            Self::MeshCount { expected, actual } => {
                write!(f, "expected {expected} capacity requests, got {actual}")
            }
            Self::Shrink { mesh, kind } => {
                write!(f, "growth would shrink {kind:?} capacity for mesh {mesh}")
            }
            Self::TooLarge => f.write_str("packed mesh or scratch exceeds u32 address space"),
            Self::Allocation => f.write_str("cannot allocate packed topology"),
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

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Layout(err) => err.fmt(f),
            Self::Topology {
                mesh,
                kind,
                element,
            } => write!(f, "mesh {mesh} failed {kind:?} at row {element}"),
        }
    }
}
impl std::error::Error for ValidationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Layout(e) => Some(e),
            Self::Topology { .. } => None,
        }
    }
}
