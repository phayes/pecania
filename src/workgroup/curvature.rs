//! Cotangent weights and discrete curvature for one position snapshot.
use super::{PositionStamp, VertexReport, report::decode_words};

/// A signed weight on an undirected edge.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CotangentWeight {
    /// Half the cotangent of the opposite angle in the single incident face.
    Boundary(f32),
    /// Half the sum of the two opposite cotangents. The result can be negative.
    Interior(f32),
    /// At least one incident triangle failed the geometric checks.
    Undefined,
}

impl CotangentWeight {
    /// One f32 and one u32 per edge slot.
    pub const BYTES: usize = 8;

    /// Decode an exact little-endian row of a current measurement.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [bits, kind] = decode_words::<2>(bytes)?;
        let w = f32::from_bits(bits);
        match kind {
            1 if w.is_finite() => Some(Self::Boundary(w)),
            2 if w.is_finite() => Some(Self::Interior(w)),
            3 if bits == 0 => Some(Self::Undefined),
            _ => None,
        }
    }
}

/// Curvature estimates at one vertex. Areas are barycentric. Angles
/// are in radians. Only interior vertices have pointwise estimates.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum VertexCurvature {
    /// Mean curvature normal points outward on a convex sphere.
    /// Gaussian curvature is the angle defect divided by area.
    Interior {
        mean_normal: [f32; 3],
        area: f32,
        angle_defect: f32,
        gaussian: f32,
        valence: u32,
    },
    /// Integrated intrinsic turn, π minus the sum of incident angles.
    Boundary { area: f32, turn: f32, valence: u32 },
    /// No incident triangles.
    Isolated,
    /// An incident triangle failed the geometric checks.
    Undefined { valence: u32 },
}

impl VertexCurvature {
    /// One row of eight scalar words per vertex.
    pub const BYTES: usize = 32;

    /// Decode an exact little-endian row of a current measurement.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [x, y, z, a, d, k, kind, valence] = decode_words::<8>(bytes)?;
        let values = [x, y, z, a, d, k].map(f32::from_bits);
        if !values.iter().all(|v| v.is_finite()) {
            return None;
        }
        let [x, y, z, area, angle_defect, gaussian] = values;
        let mean_normal = [x, y, z];
        match kind {
            1 if area > 0.0 && valence >= 2 => Some(Self::Interior {
                mean_normal,
                area,
                angle_defect,
                gaussian,
                valence,
            }),
            2 if area > 0.0 && valence >= 2 && mean_normal == [0.0; 3] && gaussian == 0.0 => {
                Some(Self::Boundary {
                    area,
                    turn: angle_defect,
                    valence,
                })
            }
            3 if valence == 0 && values == [0.0; 6] => Some(Self::Isolated),
            4 if valence >= 2 && values == [0.0; 6] => Some(Self::Undefined { valence }),
            _ => None,
        }
    }
}

/// Measurements are valid only for their source position stamp and
/// topology. A geometric singularity affects its own incident rows.
/// A failed fan walk invalidates the entire mesh's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CurvatureReport {
    /// All rows are available, including explicit undefined results.
    Ready {
        source: PositionStamp,
        edges: u32,
        faces: u32,
        undefined_edges: u32,
        undefined_vertices: u32,
    },
    /// A descriptor or binding range was invalid.
    Refused,
    /// Source positions are unpublished or out of date.
    Stale,
    /// A walk or relation failed. Discard all rows for this mesh.
    Incomplete { failed: u32 },
    /// An ordinary workgroup scratch allocation failed.
    InsufficientScratch,
}

fn possible_counts(
    vertices: u32,
    edges: u32,
    faces: u32,
    bad_edges: u32,
    bad_vertices: u32,
) -> bool {
    let words = (super::HEADER_WORDS + super::DESC_WORDS) as u64
        + super::layout::mesh_relation_words(vertices, edges, faces);
    let pairs = |n: u32| u64::from(n) * u64::from(n.saturating_sub(1)) / 2;
    let sides = 3 * u64::from(faces);
    let e = u64::from(edges);
    // Each edge has one or two faces. Every rejected triangle marks
    // all three edges, so each marked vertex has at least two marked
    // neighbors. Both the full graph and this subgraph have unique edges.
    words <= u64::from(u32::MAX)
        && e <= pairs(vertices)
        && e <= sides
        && sides <= 2 * e
        && bad_edges <= edges
        && bad_vertices <= vertices
        && (bad_vertices == 0 || bad_vertices >= 3)
        && bad_vertices <= bad_edges
        && u64::from(bad_edges) <= pairs(bad_vertices)
}

impl CurvatureReport {
    /// Scalar words in each report.
    pub const WORDS: usize = 10;
    /// Bytes in each report.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Compare live reports on the same mesh. Check the descriptor
    /// separately after topology edits.
    pub fn matches(self, positions: VertexReport) -> bool {
        matches!((self,positions),
            (Self::Ready{source,..}, VertexReport::Positions(stamp)) if source == stamp)
    }

    /// Decode an exact little-endian report.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Decode one slot, rejecting malformed or unwritten results.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        let &[
            _,
            revision,
            vertices,
            id,
            generation,
            _,
            edges,
            faces,
            undefined_edges,
            undefined_vertices,
        ] = words
        else {
            return None;
        };
        match VertexReport::from_words(&words[..VertexReport::WORDS])? {
            VertexReport::Positions(source)
                if possible_counts(vertices, edges, faces, undefined_edges, undefined_vertices) =>
            {
                Some(Self::Ready {
                    source,
                    edges,
                    faces,
                    undefined_edges,
                    undefined_vertices,
                })
            }
            _ if [
                revision,
                vertices,
                id,
                generation,
                edges,
                faces,
                undefined_edges,
                undefined_vertices,
            ] != [0; 8] =>
            {
                None
            }
            VertexReport::Refused => Some(Self::Refused),
            VertexReport::Stale => Some(Self::Stale),
            VertexReport::Incomplete { failed } => Some(Self::Incomplete { failed }),
            VertexReport::InsufficientScratch => Some(Self::InsufficientScratch),
            _ => None,
        }
    }
}
