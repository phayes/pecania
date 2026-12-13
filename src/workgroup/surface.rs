//! Decoders for captured surfaces and complete projection results.
use super::{INVALID, VertexReport, report::decode_words};

/// Outcome of preparing a reference or projecting a mesh. Use the associated
/// [VertexReport] for version, scratch and row failure details.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProjectionStatus {
    /// At least one usable source triangle, or all required points projected.
    Hit,
    /// No usable source face. Projection fails only if a free vertex needs one.
    Empty,
    /// An invalid triangle or position prevented a complete result.
    BadInput,
    /// Too many original faces. No triangle prefix was sampled.
    Limit,
    /// A required binding, version, snapshot or scratch allocation was unavailable.
    Resource,
}

impl ProjectionStatus {
    fn decode(word: u32) -> Option<Self> {
        Some(match word {
            1 => Self::Hit,
            2 => Self::Empty,
            3 => Self::BadInput,
            4 => Self::Limit,
            5 => Self::Resource,
            _ => return None,
        })
    }
}

/// A snapshot of one original mesh. Only a successful capture authorizes
/// subsequent projections. An empty capture allows a fully pinned target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceReport {
    pub status: ProjectionStatus,
    /// First row in the captured triangle buffer, independent of working layout.
    pub face_base: u32,
    /// Original face count, including degenerate rows.
    pub faces: u32,
    /// Maximum original face count allowed by the caller.
    pub limit: u32,
    /// Non-degenerate triangles prepared during the scan.
    pub usable: u32,
    /// Original positions at capture time or the reason capture failed.
    /// An incomplete capture counts failed faces.
    pub source: VertexReport,
}

impl SurfaceReport {
    pub const WORDS: usize = 5 + VertexReport::WORDS;
    pub const BYTES: usize = 4 * Self::WORDS;

    /// Decode one complete little-endian report.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Unwritten or inconsistent slots return None.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        use ProjectionStatus as Status;
        use VertexReport as V;
        let &[kind, face_base, faces, limit, usable, ref rest @ ..] = words else {
            return None;
        };
        let source = V::from_words(rest)?;
        let status = Status::decode(kind)?;
        if usable > faces || (status != Status::Resource && face_base.checked_add(faces).is_none())
        {
            return None;
        }
        match (status, source) {
            (Status::Hit, V::Positions(_)) if usable > 0 && faces <= limit => {}
            (Status::Empty, V::Positions(_)) if usable == 0 && faces <= limit => {}
            (Status::Limit, V::Refused) if faces > limit && usable == 0 => {}
            (Status::BadInput, V::Incomplete { failed })
                if faces <= limit && failed <= faces - usable => {}
            (Status::Resource, V::Refused | V::Stale | V::InsufficientScratch) if usable == 0 => {}
            _ => return None,
        }
        Some(Self {
            status,
            face_base,
            faces,
            limit,
            usable,
            source,
        })
    }
}

/// One mesh after publication. Consume the hit rows only when [Self::matches]
/// succeeds against the current capture and destination for this mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectionReport {
    pub status: ProjectionStatus,
    /// Number of faces in the reference, including degenerate rows.
    pub faces: u32,
    /// Bound applied during capture.
    pub limit: u32,
    /// Free vertices published. Zero for a refusal or a fully pinned mesh.
    pub projected: u32,
    /// Maximum squared distance over published free vertices, or zero.
    pub max_distance_squared: f32,
    surface_id: u32,
    surface_generation: u32,
    /// The destination publication or the reason it failed.
    pub positions: VertexReport,
}

impl ProjectionReport {
    pub const WORDS: usize = 7 + VertexReport::WORDS;
    pub const BYTES: usize = 4 * Self::WORDS;

    /// Compare live slots in the same mesh order. Check the working topology
    /// revision separately after edits. Recapturing a different source version
    /// invalidates face IDs and weights even if the output has not moved.
    pub fn matches(self, original: SurfaceReport, destination: VertexReport) -> bool {
        let VertexReport::Positions(source) = original.source else {
            return false;
        };
        self.status == ProjectionStatus::Hit
            && (original.status == ProjectionStatus::Hit
                || (original.status == ProjectionStatus::Empty && self.projected == 0))
            && self.surface_id == source.id
            && self.surface_generation == source.generation
            && self.faces == original.faces
            && self.limit == original.limit
            && self.positions == destination
    }

    /// Decode one complete little-endian report.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Unwritten, pending or inconsistent slots return None.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        use ProjectionStatus as Status;
        use VertexReport as V;
        let &[
            kind,
            faces,
            limit,
            projected,
            bits,
            surface_id,
            surface_generation,
            ref rest @ ..,
        ] = words
        else {
            return None;
        };
        let status = Status::decode(kind)?;
        let positions = V::from_words(rest)?;
        let max_distance_squared = f32::from_bits(bits);
        if status == Status::Hit {
            let V::Positions(p) = positions else {
                return None;
            };
            if surface_id == 0
                || surface_generation == 0
                || faces > limit
                || projected > p.vertices
                || (projected > 0 && faces == 0)
                || !max_distance_squared.is_finite()
                || max_distance_squared < 0.
                || (projected == 0 && bits != 0)
            {
                return None;
            }
        } else {
            if surface_id != 0 || surface_generation != 0 || projected != 0 || bits != 0 {
                return None;
            }
            match (status, positions) {
                (Status::Limit, V::Refused) if faces > limit => {}
                // Missing or uninitialized destination slots force a
                // refusal while retaining the earlier staging reason.
                (Status::Empty, V::Refused) if faces <= limit && rest[3] == 0 => {}
                (Status::Empty, V::Incomplete { .. }) if faces <= limit => {}
                (Status::BadInput, V::Refused | V::Incomplete { .. }) if faces <= limit => {}
                (
                    Status::Resource,
                    V::Refused | V::Stale | V::InsufficientScratch | V::Exhausted,
                ) => {}
                _ => return None,
            }
        }
        Some(Self {
            status,
            faces,
            limit,
            projected,
            max_distance_squared,
            surface_id,
            surface_generation,
            positions,
        })
    }
}

/// A live working vertex after successful projection. Face IDs and weights
/// refer to the original mesh in its captured face and corner order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProjectedVertex {
    Hit {
        point: [f32; 3],
        distance_squared: f32,
        face: u32,
        barycentric: [f32; 3],
    },
    /// The input point was retained without a surface lookup.
    Pinned { point: [f32; 3] },
}

impl ProjectedVertex {
    /// Storage-array stride including trailing padding.
    pub const BYTES: usize = 48;

    /// Decode one little-endian row after checking its mesh report.
    /// Unwritten and failed queries return None.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [x, y, z, d, a, b, c, face, status, _, _, _] = decode_words::<12>(bytes)?;
        let point = [x, y, z].map(f32::from_bits);
        if !point.iter().all(|v| v.is_finite()) {
            return None;
        }
        let distance_squared = f32::from_bits(d);
        let barycentric = [a, b, c].map(f32::from_bits);
        match status {
            1 if face != INVALID
                && distance_squared.is_finite()
                && distance_squared >= 0.
                && barycentric.iter().all(|v| (0.0..=1.0).contains(v))
                && (barycentric.iter().sum::<f32>() - 1.).abs() < 1e-5 =>
            {
                Some(Self::Hit {
                    point,
                    distance_squared,
                    face,
                    barycentric,
                })
            }
            6 if face == INVALID && [a, b, c, d] == [0; 4] => Some(Self::Pinned { point }),
            _ => None,
        }
    }
}

#[test]
fn match_both_versions_and_reject_pending_or_inconsistent_slots() {
    let captured = [1, 2, 5, 6, 4, 1, 0, 3, 11, 2, 0];
    let s = SurfaceReport::from_words(&captured).unwrap();
    let words = [1, 5, 6, 2, 0, 11, 2, 1, 3, 7, 14, 5, 0];
    let p = ProjectionReport::from_words(&words).unwrap();
    assert!(p.matches(s, p.positions));
    let empty = SurfaceReport::from_words(&[2, 2, 5, 6, 0, 1, 0, 3, 11, 2, 0]).unwrap();
    assert!(!p.matches(empty, p.positions));
    let mut fresh = captured;
    fresh[9] += 1;
    assert!(!p.matches(SurfaceReport::from_words(&fresh).unwrap(), p.positions));
    assert!(!p.matches(s, s.source));
    for (i, v) in [
        (0, 0),
        (0, 2),
        (1, u32::MAX),
        (2, 7),
        (4, 6),
        (5, 0),
        (8, 0),
        (9, 0),
    ] {
        let mut bad = captured;
        bad[i] = v;
        assert_eq!(SurfaceReport::from_words(&bad), None);
    }
    for (i, v) in [
        (0, 0),
        (0, 0x8000_0001),
        (0, 3),
        (1, 0),
        (1, 7),
        (3, 8),
        (4, f32::NAN.to_bits()),
        (4, (-1f32).to_bits()),
        (5, 0),
        (6, 0),
        (7, 2),
    ] {
        let mut bad = words;
        bad[i] = v;
        assert_eq!(ProjectionReport::from_words(&bad), None);
    }
    assert_eq!(ProjectedVertex::from_bytes(&[0; 48]), None);
    assert_eq!(ProjectedVertex::from_bytes(&[0; 47]), None);
}

#[test]
fn decode_hits_and_pins_without_consuming_storage_padding() {
    let mut words = [0u32; 12];
    let decode = |row: [u32; 12]| {
        let bytes: Vec<u8> = row.into_iter().flat_map(u32::to_le_bytes).collect();
        ProjectedVertex::from_bytes(&bytes)
    };
    words[0] = 1f32.to_bits();
    words[7] = INVALID;
    words[8] = 6;
    words[9..].fill(u32::MAX);
    assert_eq!(
        decode(words),
        Some(ProjectedVertex::Pinned {
            point: [1., 0., 0.]
        })
    );
    words[4] = 1f32.to_bits();
    assert_eq!(decode(words), None);
    words[8] = 1;
    assert_eq!(decode(words), None);
    words[7] = 3;
    assert_eq!(
        decode(words),
        Some(ProjectedVertex::Hit {
            face: 3,
            point: [1., 0., 0.],
            distance_squared: 0.,
            barycentric: [1., 0., 0.]
        })
    );
    for (k, bits) in [
        (0, f32::NAN.to_bits()),
        (3, f32::INFINITY.to_bits()),
        (4, 0),
        (5, (-0.1f32).to_bits()),
    ] {
        let mut bad = words;
        bad[k] = bits;
        assert_eq!(decode(bad), None);
    }
}
