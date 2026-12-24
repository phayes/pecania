//! Read GPU results for triangle areas, sampled points and distances between surfaces.
use super::{INVALID, QueryStatus, report::decode_words};

/// Tells you whether the sampler can draw points and what prevented it if it failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SurfaceAreaStatus {
    /// The sampler can draw points from the area table.
    Ready,
    /// The triangle, position or area table buffer is too small for the supplied counts.
    InvalidInput,
    /// `face` identifies the first triangle with an index outside the vertex list.
    VertexOutOfRange { face: u32 },
    /// `face` identifies the first triangle with a coordinate that is NaN or outside ±2³⁰.
    PositionOutOfRange { face: u32 },
    /// No triangle has enough area to sample.
    Empty,
    /// The workgroup had too little scratch memory to build the table.
    Scratch,
}

/// Gives the total area and status after [measuring the triangles](super::gpu::SurfaceSamplerPass).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceAreaReport {
    pub status: SurfaceAreaStatus,
    /// Sum of triangle areas, counting each copy of a duplicate. This is zero unless the status is
    /// [`Ready`](SurfaceAreaStatus::Ready).
    pub area: f32,
}

impl SurfaceAreaReport {
    pub const BYTES: usize = 16;

    /// Reads one 16-byte little-endian report. Returns `None` for a wrong length, an unwritten
    /// report, an unknown status or fields that disagree with the status.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [code, face, area, 0] = decode_words(bytes)? else {
            return None;
        };
        let area = f32::from_bits(area);
        let status = match (code, face) {
            (1, INVALID) => SurfaceAreaStatus::Ready,
            (2, INVALID) => SurfaceAreaStatus::InvalidInput,
            (3 | 4, INVALID) => return None,
            (3, face) => SurfaceAreaStatus::VertexOutOfRange { face },
            (4, face) => SurfaceAreaStatus::PositionOutOfRange { face },
            (5, INVALID) => SurfaceAreaStatus::Empty,
            (6, INVALID) => SurfaceAreaStatus::Scratch,
            _ => return None,
        };
        let consistent = match status {
            SurfaceAreaStatus::Ready => area > 0. && area.is_finite(),
            _ => area == 0.,
        };
        consistent.then_some(Self { status, area })
    }
}

/// A point drawn on a triangle and its location relative to the three corners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSample {
    pub point: [f32; 3],
    /// Zero-based row of the triangle that supplied this point.
    pub face: u32,
    /// One weight per corner, in triangle order. To find a texture coordinate at this point,
    /// multiply each corner's coordinate by its weight and add the results. The weights sum to one
    /// within rounding error.
    pub barycentric: [f32; 3],
}

impl SurfaceSample {
    pub const BYTES: usize = 32;

    /// Reads one 32-byte little-endian sample. Returns `None` for a wrong length, an unwritten row
    /// or a point the sampler could not place. Check the [area report](SurfaceAreaReport) for the
    /// cause.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [x, y, z, face, u, v, w, _] = decode_words(bytes)?;
        let sample = Self {
            point: [x, y, z].map(f32::from_bits),
            face,
            barycentric: [u, v, w].map(f32::from_bits),
        };
        // Face zero is valid, but a zero-filled row lacks the weights that sum to one.
        (face != INVALID && sample.barycentric != [0.; 3]).then_some(sample)
    }
}

/// Summarizes one direction of a mesh comparison. Each sample contributes its distance to the
/// nearest point on the target mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurfaceDistanceReport {
    /// The search found a nearest point for every sample.
    Measured {
        /// Sum of the distances divided by the number of samples.
        mean: f32,
        /// Root mean square distance. Squaring the distances before averaging and taking the square
        /// root gives large gaps more influence.
        rms: f32,
        /// Greatest distance found. A larger gap may lie between samples.
        largest: f32,
        /// Index of the farthest sample. Ties go to the lowest index.
        farthest: u32,
    },
    /// The GPU could not complete the measurement. For [`Resource`](QueryStatus::Resource), check
    /// the [area report](SurfaceAreaReport) first. The sampler may have had no usable surface.
    Failed {
        status: QueryStatus,
        /// Index of the first failed search, or `None` if the failure applies to the whole pass.
        sample: Option<u32>,
    },
}

impl SurfaceDistanceReport {
    pub const BYTES: usize = 32;

    /// Reads one 32-byte little-endian report. Returns `None` for a wrong length, an unwritten
    /// report, an unknown status or fields that disagree with the status.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let [status, sample, mean, rms, largest, 0, 0, 0] = decode_words(bytes)? else {
            return None;
        };
        let status = QueryStatus::decode(status)?;
        if status != QueryStatus::Hit {
            return ([mean, rms, largest] == [0; 3]).then_some(Self::Failed {
                status,
                sample: (sample != INVALID).then_some(sample),
            });
        }
        let [mean, rms, largest] = [mean, rms, largest].map(f32::from_bits);
        let valid = [mean, rms, largest]
            .iter()
            .all(|value| value.is_finite() && *value >= 0.);
        (valid && sample != INVALID).then_some(Self::Measured {
            mean,
            rms,
            largest,
            farthest: sample,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: u32 = INVALID;

    fn bytes<const N: usize>(words: [u32; N]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    #[test]
    fn area_reports_decode_or_are_refused() {
        use SurfaceAreaStatus::*;
        let decode = |words: [u32; 4]| {
            SurfaceAreaReport::from_bytes(&bytes(words)).map(|report| (report.status, report.area))
        };
        let two = 2f32.to_bits();
        assert_eq!(decode([1, NONE, two, 0]), Some((Ready, 2.)));
        assert_eq!(decode([2, NONE, 0, 0]), Some((InvalidInput, 0.)));
        assert_eq!(
            decode([3, 0, 0, 0]),
            Some((VertexOutOfRange { face: 0 }, 0.))
        );
        assert_eq!(
            decode([4, 9, 0, 0]),
            Some((PositionOutOfRange { face: 9 }, 0.))
        );
        assert_eq!(decode([5, NONE, 0, 0]), Some((Empty, 0.)));
        assert_eq!(decode([6, NONE, 0, 0]), Some((Scratch, 0.)));

        // Check blank reports, missing or unexpected face indices, zero area on success, nonzero
        // area on failure and nonzero padding.
        for words in [
            [0; 4],
            [3, NONE, 0, 0],
            [1, 4, two, 0],
            [1, NONE, 0, 0],
            [5, NONE, two, 0],
            [1, NONE, two, 1],
        ] {
            assert_eq!(decode(words), None);
        }
    }

    #[test]
    fn distance_reports_decode_or_are_refused() {
        let decode = |words| SurfaceDistanceReport::from_bytes(&bytes(words));
        let [one, two, three] = [1f32, 2., 3.].map(f32::to_bits);
        let measured = SurfaceDistanceReport::Measured {
            mean: 1.,
            rms: 2.,
            largest: 3.,
            farthest: 7,
        };
        assert_eq!(decode([1, 7, one, two, three, 0, 0, 0]), Some(measured));
        let failed = |status, sample| Some(SurfaceDistanceReport::Failed { status, sample });
        assert_eq!(
            decode([6, 4, 0, 0, 0, 0, 0, 0]),
            failed(QueryStatus::Stale, Some(4))
        );
        assert_eq!(
            decode([5, NONE, 0, 0, 0, 0, 0, 0]),
            failed(QueryStatus::Resource, None)
        );

        let bad = f32::NAN.to_bits();
        for words in [
            [0; 8],
            [1, NONE, one, two, three, 0, 0, 0],
            [1, 7, bad, two, three, 0, 0, 0],
            [6, 4, one, 0, 0, 0, 0, 0],
            [1, 7, one, two, three, 1, 0, 0],
        ] {
            assert_eq!(decode(words), None);
        }
    }

    #[test]
    fn samples_without_a_face_are_refused() {
        let [half, quarter] = [0.5f32, 0.25].map(f32::to_bits);
        let sample = SurfaceSample::from_bytes(&bytes([half, 0, 0, 3, half, quarter, quarter, 0]));
        let expected = SurfaceSample {
            point: [0.5, 0., 0.],
            face: 3,
            barycentric: [0.5, 0.25, 0.25],
        };
        assert_eq!(sample, Some(expected));
        // Both a failed draw and an untouched row must decode to `None`.
        for words in [[0, 0, 0, NONE, 0, 0, 0, 0], [0; 8]] {
            assert_eq!(SurfaceSample::from_bytes(&bytes(words)), None);
        }
    }
}
