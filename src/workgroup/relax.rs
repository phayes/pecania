use super::VertexReport;

/// Why a single mesh stopped. Residuals measure the maximum absolute
/// coordinate difference to a free vertex's target before damping. With
/// tangential smoothing, only motion in the current tangent plane counts.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum RelaxationStop {
    /// Completed the requested number of steps. No tolerance was tested.
    Fixed,
    /// The final snapshot meets the requested tolerance.
    Converged { residual: f32 },
    /// Still above tolerance on the last permitted snapshot.
    Budget { residual: f32 },
    /// Above tolerance but the next step would leave every vertex unchanged.
    Stalled { residual: f32 },
    /// Discard this mesh's destination rows. See [RelaxationReport::positions].
    Failed,
}

/// The last execution of a bounded relaxation on one mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelaxationReport {
    /// Number of accepted steps. Each completed Taubin pair counts as two.
    /// A final residual check does not count.
    pub steps: u32,
    /// Convergence, another stopping condition or a failure.
    pub stop: RelaxationStop,
    /// The destination's publication or the cause of failure.
    pub positions: VertexReport,
}

impl RelaxationReport {
    /// Number of scalar words per mesh.
    pub const WORDS: usize = 3 + VertexReport::WORDS;
    /// Bytes in a progress slot.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Compare with the current destination for the same mesh. Also
    /// check topology separately after edits.
    pub fn matches(self, positions: VertexReport) -> bool {
        matches!(positions, VertexReport::Positions(_)) && self.positions == positions
    }

    /// Decode an exact little-endian slot.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// In-flight, malformed and unwritten slots return None.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        let &[reason, steps, bits, ref tail @ ..] = words else {
            return None;
        };
        let positions = VertexReport::from_words(tail)?;
        let residual = f32::from_bits(bits);
        if !residual.is_finite() || residual < 0.0 {
            return None;
        }
        use RelaxationStop as Stop;
        let stop = match positions {
            VertexReport::Positions(_) => match reason {
                1 if bits == 0 => Stop::Fixed,
                2 => Stop::Converged { residual },
                3 if residual > 0.0 => Stop::Budget { residual },
                4 if residual > 0.0 => Stop::Stalled { residual },
                _ => return None,
            },
            VertexReport::Normals(_) | VertexReport::Unpublished => return None,
            _ if reason == 5 && bits == 0 => Stop::Failed,
            _ => return None,
        };
        Some(Self {
            steps,
            stop,
            positions,
        })
    }
}

#[test]
fn only_finished_snapshots_have_a_residual() {
    let slot = [2, 3, 0.5f32.to_bits(), 1, 0, 5, 11, 1, 0];
    let r = RelaxationReport::from_words(&slot).unwrap();
    assert!(r.matches(r.positions));
    assert_eq!(r.steps, 3);
    assert_eq!(r.stop, RelaxationStop::Converged { residual: 0.5 });
    for (i, word) in [
        (0, 0),
        (0, 2 | (1 << 31)),
        (0, 1),
        (0, 5),
        (0, 6),
        (2, f32::NAN.to_bits()),
        (2, f32::INFINITY.to_bits()),
        (2, (-0.1f32).to_bits()),
        (3, 2),
        (7, 0),
    ] {
        let mut bad = slot;
        bad[i] = word;
        assert_eq!(RelaxationReport::from_words(&bad), None);
    }
    assert_eq!(RelaxationReport::from_bytes(&[0; 35]), None);
    assert_eq!(
        RelaxationReport::from_words(&[4, 3, 0, 1, 0, 5, 11, 1, 0]),
        None
    );
    let failed = RelaxationReport::from_words(&[5, 0, 0, 3, 0, 0, 11, 0, 0]).unwrap();
    assert!(!failed.matches(failed.positions));
}
