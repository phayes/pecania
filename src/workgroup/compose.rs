//! Evaluating two negative-inside fields at common nodes.
use super::{BooleanOp, Extractor, FieldJob, Region, SampleGrid, report::decode_words};

/// Both sampled operands address the same read-only binding and may
/// have different offsets and strides. A solid is queried at each node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldSource {
    Sphere { center: [f32; 3], radius: f32 },
    Samples(SampleGrid),
    Solid { mesh: u32, epoch: u32 },
}
impl FieldSource {
    fn pack(self, words: &mut [u32]) {
        match self {
            Self::Sphere { center, radius } => {
                words[0] = 1;
                words[4..7].copy_from_slice(&center.map(f32::to_bits));
                words[7] = radius.to_bits();
            }
            Self::Samples(g) => {
                words[0] = 2;
                words[8..24].copy_from_slice(&FieldJob::new(g, Extractor::default()).words(0, 0));
            }
            Self::Solid { mesh, epoch } => words[..3].copy_from_slice(&[3, mesh, epoch]),
        }
    }
}

/// Composition uses the domain's origin, size, step, positive padding
/// and generation. The result is densely packed with isovalue zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendJob {
    pub domain: SampleGrid,
    pub a: FieldSource,
    pub b: FieldSource,
    pub operation: BooleanOp,
    pub width: f32,
    /// Per-point budget for each prepared operand.
    pub tests: u32,
    pub visits: u32,
}
impl BlendJob {
    pub const BYTES: usize = 272;
    /// Hard operation, with default sign-query budgets.
    pub fn new(domain: SampleGrid, a: FieldSource, b: FieldSource, operation: BooleanOp) -> Self {
        Self {
            domain,
            a,
            b,
            operation,
            width: 0.,
            tests: 8192,
            visits: 262144,
        }
    }
    #[must_use]
    pub fn smooth(mut self, width: f32) -> Self {
        self.width = width;
        self
    }
    /// Describe one output slot for a raw WESL consumer. Use a common
    /// stride of at least the largest number of nodes in the batch.
    pub fn output_grid(self, slot: u32, stride: u32) -> SampleGrid {
        let d = self.domain;
        SampleGrid {
            offset: slot.saturating_mul(stride),
            padding: d.padding,
            generation: d.generation,
            ..SampleGrid::dense(d.size, d.origin, d.step)
        }
    }
    pub fn words(self, slot: u32, stride: u32) -> [u32; 68] {
        let g = self.output_grid(slot, stride);
        let mut w = [0; 68];
        w[..16].copy_from_slice(&FieldJob::new(g, Extractor::default()).words(0, stride));
        self.a.pack(&mut w[16..40]);
        self.b.pack(&mut w[40..64]);
        w[64..].copy_from_slice(&[
            self.operation as u32,
            self.width.to_bits(),
            self.tests,
            self.visits,
        ]);
        w
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BlendStatus {
    Ready = 1,
    Domain = 2,
    BadSource = 3,
    BadWidth = 4,
    Contact = 5,
    NoValue = 6,
    Clipped = 7,
    Resource = 8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFailure {
    Distance(Region),
    Input,
    Coordinate,
    Range,
    Clipped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlendReport {
    pub status: BlendStatus,
    pub generation: u32,
    pub samples: u32,
    pub queries: u32,
    pub first: Option<u32>,
    pub second_operand: bool,
    pub failure: Option<SampleFailure>,
    pub inside: u32,
    pub zeros: u32,
}
impl BlendReport {
    pub const BYTES: usize = 32;
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        use BlendStatus::*;
        use SampleFailure::Distance;
        let [
            code,
            generation,
            samples,
            queries,
            first,
            why,
            inside,
            zeros,
        ] = decode_words(bytes)?;
        let status = match code {
            1 => Ready,
            2 => Domain,
            3 => BadSource,
            4 => BadWidth,
            5 => Contact,
            6 => NoValue,
            7 => Clipped,
            8 => Resource,
            _ => return None,
        };
        let failure = match why & 15 {
            0 => None,
            4 => Some(Distance(Region::Unresolved)),
            5 => Some(Distance(Region::Stale)),
            6 => Some(Distance(Region::NotSolid)),
            7 => Some(Distance(Region::BadPoint)),
            8 => Some(Distance(Region::Resource)),
            9 => Some(Distance(Region::Budget)),
            10 => Some(SampleFailure::Input),
            11 => Some(SampleFailure::Coordinate),
            12 => Some(SampleFailure::Range),
            13 => Some(SampleFailure::Clipped),
            _ => return None,
        };
        let first = (first != u32::MAX).then_some(first);
        if samples > SampleGrid::MAX_SAMPLES
            || queries > 2 * samples
            || inside > samples
            || zeros > samples - inside
            || why > 26
            || why == 16
            || first.is_some_and(|i| i >= samples)
            || matches!(status, NoValue | Clipped) != first.is_some()
            || failure.is_some() != first.is_some()
            || (why == 13) != (status == Clipped)
            || (status == Ready
                && (samples < 27 || generation == 0 || !queries.is_multiple_of(samples)))
        {
            return None;
        }
        Some(Self {
            status,
            generation,
            samples,
            queries,
            first,
            second_operand: why >= 16,
            failure,
            inside,
            zeros,
        })
    }
}
