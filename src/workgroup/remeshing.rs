use super::{Counts, VertexReport};

/// Reason an individual mesh stopped. Check [RemeshingReport::usable]
/// before reading the output, including when zero rounds were accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RemeshingStop {
    /// Reached the round budget.
    Budget,
    /// No edits and only negligible displacement at the full step.
    Stationary,
    /// A split needed more storage. See [RemeshingReport::required_capacity].
    NeedCapacity,
    /// Could not safely relax and project a trial.
    Unsafe,
    /// The trial exceeded the requested sampled distance.
    Deviation,
    /// The original or candidate exceeded the sampling face limit.
    SampleLimit,
    /// Invalid connectivity, geometry or request.
    BadInput,
    /// Missing, unusable or degenerate reference surface.
    BadReference,
    /// Stale or unpublished positions, topology or trial.
    Stale,
    /// Invalid allocation, insufficient scratch or unfinished run.
    Resource,
    /// Exhausted revisions, position generations or stable IDs.
    Exhausted,
}

/// Measurements of the published surface, including protected edges.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RemeshingQuality {
    /// Edges shorter than two thirds of the target.
    pub short_edges: u32,
    /// Edges longer than four thirds of the target.
    pub long_edges: u32,
    /// Number of those short or long edges marked as protected.
    pub protected_violations: u32,
    /// Shortest edge length.
    pub min_length: f32,
    /// Arithmetic mean over the live edges.
    pub mean_length: f32,
    /// Longest edge length.
    pub max_length: f32,
    /// Worst triangle quality, 4√3 times area over sum of squared sides.
    pub min_quality: f32,
}

/// The last published snapshot of one mesh. No counter or measurement
/// includes a rejected trial. A usable zero-round result is the input
/// with derived constraints and a fresh output stamp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RemeshingReport {
    /// Why this mesh stopped.
    pub stop: RemeshingStop,
    /// Live output counts. Diagnostic only on failure.
    pub counts: Counts,
    /// Accepted rounds, including the stationary round.
    pub rounds: u32,
    /// Total accepted splits.
    pub splits: u32,
    /// Total accepted collapses.
    pub collapses: u32,
    /// Total accepted flips.
    pub flips: u32,
    /// Maximum displacement during the last accepted motion step.
    pub max_motion: f32,
    /// Largest sampled output-to-reference distance in the last accepted
    /// round. Zero if sampling was disabled or no round was accepted.
    pub to_original: f32,
    /// Largest sampled reference-to-output distance, with the same convention.
    pub from_original: f32,
    /// Measurements of the last accepted mesh. Zeroed on failure.
    pub geometry: RemeshingQuality,
    /// Output position stamp or reason for refusal.
    pub positions: VertexReport,
}

impl RemeshingReport {
    /// How many 32-bit words one WESL `remeshing::run::RemeshingReport` occupies.
    pub const WORDS: usize = 18 + VertexReport::WORDS;
    /// Bytes per mesh.
    pub const BYTES: usize = 4 * Self::WORDS;

    /// Whether the output is available, including a rollback.
    pub fn usable(self) -> bool {
        matches!(self.positions, VertexReport::Positions(_))
    }

    /// Compare against the current position slot for this mesh. Also
    /// check the live topology revision after external edits.
    pub fn matches(self, positions: VertexReport) -> bool {
        self.usable() && self.positions == positions
    }

    /// Minimum total capacities for the refused split. Take the maximum
    /// with the current capacities, independently for each element kind.
    pub fn required_capacity(self) -> Option<Counts> {
        if self.stop != RemeshingStop::NeedCapacity {
            return None;
        }
        Some(Counts {
            vertices: self.counts.vertices.checked_add(1)?,
            edges: self.counts.edges.checked_add(3)?,
            faces: self.counts.faces.checked_add(2)?,
        })
    }

    /// Decode an exact little-endian slot.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_words(&super::report::decode_words::<{ Self::WORDS }>(bytes)?)
    }

    /// Reject unwritten slots, inconsistent stops and impossible progress.
    pub fn from_words(words: &[u32]) -> Option<Self> {
        use RemeshingStop as Stop;
        let &[
            status,
            vertices,
            edges,
            faces,
            rounds,
            splits,
            collapses,
            flips,
            motion,
            forward,
            reverse,
            short_edges,
            long_edges,
            protected_violations,
            low,
            mean,
            high,
            quality,
            ref tail @ ..,
        ] = words
        else {
            return None;
        };
        let positions = VertexReport::from_words(tail)?;
        let stop = match (status, positions) {
            (5, VertexReport::Positions(_)) => Stop::Budget,
            (6, VertexReport::Positions(_)) if rounds > 0 => Stop::Stationary,
            (7, VertexReport::Positions(_)) => Stop::NeedCapacity,
            (8, VertexReport::Positions(_)) => Stop::Unsafe,
            (9, VertexReport::Positions(_)) => Stop::Deviation,
            (10, VertexReport::Positions(_)) => Stop::SampleLimit,
            (11, VertexReport::Refused) => Stop::BadInput,
            (12, VertexReport::Refused) => Stop::BadReference,
            (13, VertexReport::Stale) => Stop::Stale,
            (14, VertexReport::Refused) => Stop::Resource,
            (15, VertexReport::Refused | VertexReport::Exhausted) => Stop::Exhausted,
            _ => return None,
        };
        if let VertexReport::Positions(stamp) = positions
            && (stamp.vertices != vertices
                || stamp.revision == 0
                || vertices < 3
                || edges < 3
                || faces == 0)
        {
            return None;
        }
        let [max_motion, to_original, from_original] =
            [motion, forward, reverse].map(f32::from_bits);
        if rounds > u32::from(u16::MAX)
            || splits.max(collapses).max(flips) > rounds - u32::from(stop == Stop::Stationary)
            || [max_motion, to_original, from_original]
                .iter()
                .any(|&x| !x.is_finite() || x < 0. || (rounds == 0 && x != 0.))
        {
            return None;
        }
        let [min_length, mean_length, max_length, min_quality] =
            [low, mean, high, quality].map(f32::from_bits);
        let geometry = RemeshingQuality {
            short_edges,
            long_edges,
            protected_violations,
            min_length,
            mean_length,
            max_length,
            min_quality,
        };
        if matches!(positions, VertexReport::Positions(_)) {
            let violations = short_edges.checked_add(long_edges)?;
            if violations > edges
                || protected_violations > violations
                || !(0. < min_length
                    && min_length <= mean_length
                    && mean_length <= max_length
                    && max_length.is_finite()
                    && 0. < min_quality
                    && min_quality <= 1.)
            {
                return None;
            }
        } else if rounds != 0 || geometry != RemeshingQuality::default() {
            return None;
        }
        let report = Self {
            stop,
            counts: Counts {
                vertices,
                edges,
                faces,
            },
            rounds,
            splits,
            collapses,
            flips,
            max_motion,
            to_original,
            from_original,
            geometry,
            positions,
        };
        if stop == Stop::NeedCapacity {
            report.required_capacity()?;
        }
        Some(report)
    }
}
