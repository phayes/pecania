/// Reason for refusing a projected edit before the first flip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GridError {
    /// A bad descriptor or missing topology or scratch storage.
    Layout,
    /// Insufficient points or edge flags.
    Bindings,
    /// Connectivity failed validation. Use the validator for details.
    Topology,
    /// A coordinate span across live vertices exceeds i32::MAX.
    Span,
    /// A projected triangle has zero area.
    Degenerate,
    /// Projected faces do not all have the same winding.
    Winding,
}

/// Progress on one mesh, including every pass that committed changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Legalization {
    /// Current topology revision. Advances once per call with any flips.
    pub revision: u32,
    /// Number of passes that changed the mesh.
    pub passes: u32,
    /// Number of flips committed across those passes, clamped to u32::MAX.
    pub flips: u32,
    /// True only when more than u32::MAX flips committed.
    pub saturated: bool,
    /// Number of unprotected requests in a scan of the final topology.
    pub remaining: u32,
}

/// One result of the WESL collective `pecania::edit::legalize::legalize_mesh`
/// or its packaged entry point `pecania::kernels::edit::legalize`. Local legality
/// assumes a planar embedding. The caller must rule out overlaps and intersections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LegalizationReport {
    /// No eligible unprotected edge needs a flip.
    Converged(Legalization),
    /// A subsequent pass can try the remaining requests. With a zero
    /// budget this means the scan found work and no edit was attempted.
    BudgetExhausted(Legalization),
    /// Requests remain but the last selection made no progress. Check the embedding
    /// before retrying. Earlier successful passes remain committed.
    Blocked(Legalization),
    /// No topology writes or revision change for this mesh.
    Refused(GridError),
}

impl LegalizationReport {
    /// Number of u32 words per slot.
    pub const WORDS: usize = 6;
    /// Number of bytes per slot.
    pub const BYTES: usize = Self::WORDS * 4;

    /// Decode one complete little-endian slot directly from mapped bytes.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Decode one slot written by the matching shader. Unknown, unwritten
    /// or inconsistent records return None. Check freshness separately.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        let [status, revision, passes, flips, saturated, remaining] = *words else {
            return None;
        };
        if let [code, 0, 0, 0, 0, 0] = *words {
            let refusal = match code {
                4 => Some(GridError::Layout),
                5 => Some(GridError::Bindings),
                6 => Some(GridError::Topology),
                7 => Some(GridError::Span),
                8 => Some(GridError::Degenerate),
                9 => Some(GridError::Winding),
                _ => None,
            };
            if let Some(reason) = refusal {
                return Some(Self::Refused(reason));
            }
        }
        if saturated > 1
            || (saturated == 1 && flips != u32::MAX)
            || flips < passes
            || (passes == 0 && flips != 0)
        {
            return None;
        }
        let info = Legalization {
            revision,
            passes,
            flips,
            saturated: saturated == 1,
            remaining,
        };
        match (status, remaining) {
            (1, 0) => Some(Self::Converged(info)),
            (2, 1..) => Some(Self::BudgetExhausted(info)),
            (3, 1..) => Some(Self::Blocked(info)),
            _ => None,
        }
    }
}
