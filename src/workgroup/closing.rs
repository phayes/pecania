//! Discrete spherical closing of a sampled solid.
use super::{Extractor, FieldJob, SampleGrid, report::decode_words};

/// The radius is measured in local coordinates, up to 16 grid steps.
/// The discrete ball contains exactly the node offsets within this radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosingJob {
    pub grid: SampleGrid,
    pub radius: f32,
}
impl ClosingJob {
    pub const BYTES: usize = FieldJob::BYTES;
    pub fn new(grid: SampleGrid, radius: f32) -> Self {
        Self { grid, radius }
    }

    /// Squared lattice distance threshold. Keep even a point exactly
    /// on the ball and avoid rounding adjacent f32 radii onto it.
    pub fn threshold(self) -> Option<u32> {
        let h = self.grid.step;
        let r = self.radius;
        if !(h > 0. && h.is_normal() && r >= 0. && (r == 0. || r.is_normal()) && r <= 16. * h) {
            return None;
        }
        if r < h {
            return Some(0);
        }
        // The exponent difference is 0..4. Both squares fit in 56 bits.
        let bits = |x: f32| u64::from((x.to_bits() & 0x7fffff) | 0x800000);
        let num = bits(r) << ((r.to_bits() >> 23) - (h.to_bits() >> 23));
        Some(((num * num) / bits(h).pow(2)) as u32)
    }
    /// The last two Grid words hold the threshold and common output
    /// stride. Pass the same stride for every job in a dispatch.
    pub fn words(self, stride: u32) -> [u32; 16] {
        FieldJob::new(self.grid, Extractor::default())
            .words(self.threshold().unwrap_or(u32::MAX), stride)
    }
    /// Raw WESL only. Match the dispatched slot and stride in [Self::words]
    /// exactly. Runtime callers should use the returned field grids.
    pub fn output_grid(self, slot: u32, stride: u32) -> SampleGrid {
        let g = self.grid;
        SampleGrid {
            offset: slot.saturating_mul(stride),
            padding: g.padding,
            generation: g.generation,
            isovalue: if self.threshold() == Some(0) {
                g.isovalue
            } else {
                0.
            },
            ..SampleGrid::dense(g.size, g.origin, g.step)
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosingStatus {
    Ready = 1,
    InvalidGrid = 2,
    BadRadius = 3,
    BadSample = 4,
    Clipped = 5,
    Resource = 6,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClosingReport {
    pub status: ClosingStatus,
    pub generation: u32,
    pub samples: u32,
    pub first: Option<u32>,
}
impl ClosingReport {
    pub const BYTES: usize = 16;
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        use ClosingStatus::*;
        let [code, generation, samples, first] = decode_words(bytes)?;
        let status = match code {
            1 => Ready,
            2 => InvalidGrid,
            3 => BadRadius,
            4 => BadSample,
            5 => Clipped,
            6 => Resource,
            _ => return None,
        };
        let first = (first != u32::MAX).then_some(first);
        if samples > SampleGrid::MAX_SAMPLES
            || first.is_some_and(|i| i >= samples)
            || (matches!(status, Ready | BadRadius | Resource) && first.is_some())
            || (matches!(status, BadSample | Clipped) && first.is_none())
            || (status == Ready && (samples < 27 || generation == 0))
        {
            return None;
        }
        Some(Self {
            status,
            generation,
            samples,
            first,
        })
    }
}

#[test]
fn discrete_ball_threshold() {
    let d = |h, r| ClosingJob::new(SampleGrid::dense([5; 3], [0.; 3], h), r).threshold();
    assert_eq!(d(0.125, 0.), Some(0));
    assert_eq!(d(0.125, 0.625_f32.next_down()), Some(24));
    assert_eq!(d(0.125, 0.625), Some(25));
    assert_eq!(d(0.125, 2.), Some(256));
    assert_eq!(d(0.1, 0.5), Some(24));
    assert_eq!(d(0.125, 2.0_f32.next_up()), None);
    assert_eq!(d(0.125, -0.125), None);
    assert_eq!(d(0.125, f32::NAN), None);
    assert_eq!(d(0.0, 1.), None);
}
