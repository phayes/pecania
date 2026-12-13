use super::VertexReport;

pub(super) const MAX_SAMPLES: u32 = 65_536;

/// Material and UVs for one triangle, in the same order as its corners.
/// The simplifier retains the tag of each surviving face.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SimplificationFace {
    /// Finite texture coordinates. A discontinuity at either end
    /// protects both endpoints of the edge.
    pub uv: [[f32; 2]; 3],
    /// Distinct material IDs protect their shared edge.
    pub material: u32,
    /// Application tag, typically the original mesh-local face ID.
    pub original: u32,
}

impl SimplificationFace {
    /// Storage stride of a WESL `simplify::Face`.
    pub const BYTES: usize = 32;

    /// Pack the face for upload in one array of eight words per slot.
    pub fn to_words(self) -> [u32; 8] {
        let [[a, b], [c, d], [e, f]] = self.uv;
        [
            a.to_bits(),
            b.to_bits(),
            c.to_bits(),
            d.to_bits(),
            e.to_bits(),
            f.to_bits(),
            self.material,
            self.original,
        ]
    }

    /// Decode one exact little-endian row, rejecting nonfinite UVs.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<8>(bytes)?)
    }

    /// Decode a row of eight words in shader order.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        let &[a, b, c, d, e, f, material, original] = words else {
            return None;
        };
        let coords = [a, b, c, d, e, f].map(f32::from_bits);
        let [a, b, c, d, e, f] = coords;
        coords.iter().all(|x| x.is_finite()).then_some(Self {
            uv: [[a, b], [c, d], [e, f]],
            material,
            original,
        })
    }
}

/// Why one mesh stopped simplifying. The first three outcomes have
/// usable geometry. Discard all output rows for a failed mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SimplificationStop {
    /// The live face count is at or below the target.
    Reached,
    /// No allowed contraction remained.
    Constrained,
    /// Used the edit allowance before meeting the target.
    Budget,
    /// Invalid connectivity, geometry or attributes.
    BadInput,
    /// The live counts exceed the bounds or a workspace is too small.
    Resource,
    /// Source positions are unpublished or stale, or the current rows
    /// have moved outside their original bindings.
    Stale,
    /// The output revision or position generation is exhausted.
    Exhausted,
}

/// One terminal result for a mesh in a simplification pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimplificationReport {
    /// Reason for stopping.
    pub stop: SimplificationStop,
    /// Face count when work stopped. Diagnostic only on failure.
    pub faces: u32,
    /// Accepted contractions, including prior rounds on a later failure.
    pub edits: u32,
    /// Output position stamp or reason the output cannot be consumed.
    pub positions: VertexReport,
}

impl SimplificationReport {
    /// Words per mesh in the final report buffer.
    pub const WORDS: usize = 3 + VertexReport::WORDS;
    /// Size of one report slot.
    pub const BYTES: usize = Self::WORDS * 4;

    /// True for a completed result, including a constraint or budget stop.
    pub fn usable(self) -> bool {
        matches!(
            self.stop,
            SimplificationStop::Reached
                | SimplificationStop::Constrained
                | SimplificationStop::Budget
        )
    }

    /// Compare with the latest position slot for this output mesh.
    /// Also check the live topology revision after external edits.
    pub fn matches(self, positions: VertexReport) -> bool {
        self.usable()
            && matches!(positions, VertexReport::Positions(_))
            && self.positions == positions
    }

    /// Decode an exact little-endian slot.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Unwritten slots and inconsistent stop and publication codes return None.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        let &[reason, faces, edits, ref tail @ ..] = words else {
            return None;
        };
        let positions = VertexReport::from_words(tail)?;
        if let VertexReport::Positions(stamp) = positions {
            let edits = u64::from(edits);
            if u64::from(faces) + 2 * edits > u64::from(MAX_SAMPLES / 3)
                || u64::from(stamp.vertices) + edits > u64::from(MAX_SAMPLES)
            {
                return None;
            }
        }
        use SimplificationStop as Stop;
        let stop = match (reason, positions) {
            (2, VertexReport::Positions(_)) => Stop::Reached,
            (3, VertexReport::Positions(_)) => Stop::Constrained,
            (4, VertexReport::Positions(_)) => Stop::Budget,
            (5, VertexReport::Refused) => Stop::BadInput,
            (6, VertexReport::Refused) => Stop::Resource,
            (7, VertexReport::Stale) => Stop::Stale,
            (8, VertexReport::Refused | VertexReport::Exhausted) => Stop::Exhausted,
            _ => return None,
        };
        Some(Self {
            stop,
            faces,
            edits,
            positions,
        })
    }
}

#[test]
fn terminal_reports_require_a_matching_publication() {
    let mut slot = [2, 50, 3, 1, 8, 27, 9, 5, 0];
    for reason in 0..=9 {
        slot[0] = reason;
        let result = SimplificationReport::from_words(&slot);
        assert_eq!(result.is_some(), (2..=4).contains(&reason));
        if let Some(r) = result {
            assert!(r.matches(r.positions));
            assert_eq!((r.faces, r.edits), (50, 3));
        }
    }
    for (reason, status) in [(5, 3), (6, 3), (7, 4), (8, 3), (8, 7)] {
        let slot = [reason, 50, 3, status, 0, 0, 9, u32::MAX, 0];
        let r = SimplificationReport::from_words(&slot).unwrap();
        assert!(!r.usable() && !r.matches(r.positions));
    }
    for (faces, edits, vertices) in [(21_844, 1, 4), (8, 2, 65_535), (4, u32::MAX, 6)] {
        let bad = [2, faces, edits, 1, 8, vertices, 9, 5, 0];
        assert_eq!(SimplificationReport::from_words(&bad), None);
    }
    assert_eq!(SimplificationReport::from_bytes(&[0; 36]), None);
    assert_eq!(SimplificationReport::from_bytes(&[0; 32]), None);
}

#[test]
fn matching_face_row_order_and_tags() {
    let mut face = SimplificationFace {
        uv: [[0., 1.], [2., 3.], [4., 5.]],
        material: 12,
        original: 41,
    };
    let bytes = |value: SimplificationFace| {
        value
            .to_words()
            .map(u32::to_le_bytes)
            .as_flattened()
            .to_vec()
    };
    assert_eq!(SimplificationFace::from_bytes(&bytes(face)), Some(face));
    face.uv[0][0] = f32::NAN;
    assert_eq!(SimplificationFace::from_bytes(&bytes(face)), None);
}
