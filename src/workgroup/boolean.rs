//! Results of selecting, stitching and checking a direct mesh Boolean.
use super::{PairJob, report::decode_words};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BooleanOp {
    Union = 1,
    Intersection = 2,
    /// A minus B.
    Difference = 3,
    /// B minus A.
    ReverseDifference = 4,
    /// Symmetric difference. Reserves two output slots per job.
    Xor = 5,
}
impl BooleanOp {
    pub const fn slots(self) -> u32 {
        if matches!(self, Self::Xor) { 2 } else { 1 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanForm {
    /// One regularized result. XOR leaves its second slot empty.
    Joined,
    /// A minus B and B minus A in separate slots.
    Split,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BooleanStatus {
    Selected,
    Indexed,
    Valid,
    NoPair,
    Stale,
    Capacity,
    Resource,
    WorkLimit,
    NonManifold,
    NotSolid,
    PeerFailed,
    StitchMismatch,
}

/// A job-relative packed source piece from a live Boolean output.
/// Always decode the logical face separately from the physical page.
/// The input mesh for faces at or above `report.source_faces[0]` is B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BooleanOrigin(pub u32);

/// One interpolated corner of a selected piece in output winding order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BooleanCorner {
    pub position: [f32; 3],
    /// Construction key on operands A and B.
    pub key: [u32; 2],
    /// Barycentric coordinates on the original input triangle.
    pub weights: [f32; 3],
}

impl BooleanOrigin {
    pub const fn source_face(self) -> u32 {
        (self.0 >> 6) & 0x1ffff
    }

    /// Zero for an ordinary source row, otherwise a one-based donor page.
    pub const fn page(self) -> u32 {
        (self.0 >> 23) & 255
    }

    pub const fn local_piece(self) -> u32 {
        self.0 & 63
    }

    pub const fn reversed(self) -> bool {
        self.0 >> 31 != 0
    }

    /// Follow an origin into the donor rows for **one job**. Pass exactly
    /// the face capacity worth of u32 words starting at `report.source_base`
    /// rows, including any spare rows. Only use live origins from the
    /// matching result, before cleanup. Returns None for a missing row,
    /// invalid reference or incomplete piece. Geometry-only calls do not
    /// provide donors.
    pub fn corners(self, layout: super::SplitLayout, rows: &[u32]) -> Option<[BooleanCorner; 3]> {
        let stride = layout.face_bytes() as usize / 4;
        let at = layout.corners() as usize * 8;
        let row = |i: usize| rows.get(i.checked_mul(stride)?..)?.get(..stride);
        let face = self.source_face() as usize;
        let mut source = row(face)?;
        let piece = self.local_piece() as usize;
        let page = self.page() as usize;
        if page != 0 {
            // Keep this lookup in sync with boundary_pages::page_row.
            let per = (layout.corners() as usize - 3) / 3;
            let offset = source[at] as usize;
            if source[stride - 2] != 0x53504c31
                || offset == 0
                || piece >= per
                || (page - 1) * per + piece >= source[stride - 3] as usize
            {
                return None;
            }
            source = row(face.checked_add(offset)?.checked_add(page - 1)?)?;
        }
        let vertices = source[stride - 4] as usize;
        let count = source[stride - 3] as usize;
        if source[stride - 2] != 1
            || count > layout.pieces() as usize
            || piece >= count
            || vertices > layout.corners() as usize
        {
            return None;
        }
        let corner = |k: usize| {
            let index = source[at + 4 * piece + k] as usize;
            if index >= vertices {
                return None;
            }
            let v = &source[8 * index..];
            Some(BooleanCorner {
                position: [0, 1, 2].map(|j| f32::from_bits(v[j])),
                key: [v[3], v[7]],
                weights: [4, 5, 6].map(|j| f32::from_bits(v[j])),
            })
        };
        let mut tri = [corner(0)?, corner(1)?, corner(2)?];
        if self.reversed() {
            tri.swap(1, 2);
        }
        Some(tri)
    }
}

#[test]
fn ordinary_and_paged_donors_use_the_same_parent_and_winding() {
    use super::SplitLayout::{Compact, Wide};
    let last = BooleanOrigin(0xffff_ffff);
    assert_eq!(
        (last.source_face(), last.page(), last.local_piece()),
        (131071, 255, 63)
    );
    for layout in [Compact, Wide] {
        let stride = layout.face_bytes() as usize / 4;
        let at = 8 * layout.corners() as usize;
        let mut rows = vec![0; 4 * stride];
        let out = &mut rows[stride..2 * stride];
        out[stride - 4..stride - 1].copy_from_slice(&[3, 1, 1]);
        out[at..at + 3].copy_from_slice(&[0, 1, 2]);
        for k in 0..3 {
            out[8 * k + 3] = k as u32;
            out[8 * k + 4 + k] = 1f32.to_bits();
        }
        let origin = BooleanOrigin((1 << 6) | (1 << 31));
        let expected = origin.corners(layout, &rows).unwrap();
        assert_eq!(expected.map(|v| v.key[0]), [0, 2, 1]);
        rows.copy_within(stride..2 * stride, 3 * stride);
        rows[2 * stride - 2] = 0x53504c31;
        rows[2 * stride - 3] = 1 + (layout.corners() - 3) / 3;
        rows[stride + at] = 1;
        let paged = BooleanOrigin(origin.0 | (2 << 23));
        assert_eq!(paged.source_face(), origin.source_face());
        assert_eq!(paged.corners(layout, &rows), Some(expected));
        assert_eq!(paged.corners(layout, &rows[..3 * stride]), None);
        assert_eq!(BooleanOrigin(paged.0 | 1).corners(layout, &rows), None);
        assert_eq!(origin.corners(layout, &rows), None);
        rows[stride + at] = u32::MAX;
        assert_eq!(paged.corners(layout, &rows), None);
    }
}

/// A single output slot. Only Valid authorizes using a checked mesh.
/// Indexed marks complete geometry without a solid certificate.
/// Never use one half of a failed XOR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BooleanReport {
    pub job: PairJob,
    pub operation: BooleanOp,
    pub status: BooleanStatus,
    pub capacity: u32,
    /// Required selected triangle count, also on Capacity.
    pub faces: u32,
    pub vertices: u32,
    /// First FaceSplit of the pair in the original refinement allocation.
    pub source_base: u32,
    pub source_faces: [u32; 2],
    /// WESL builder and solid status, zero if skipped.
    pub build: u32,
    pub solid: u32,
    pub epoch: u32,
    pub form: Option<BooleanForm>,
}

impl BooleanReport {
    pub const BYTES: usize = 64;
    /// Given exactly the contiguous reports for one construction job, can all
    /// its slots be displayed? Does not authorize solid or topology queries.
    pub fn mesh_ready(rows: &[Self]) -> bool {
        let Some(first) = rows.first() else {
            return false;
        };
        rows.len() == first.operation.slots() as usize
            && first.form.is_some()
            && rows.iter().all(|r| {
                r.status == BooleanStatus::Indexed
                    && r.epoch == 0
                    && r.build == 0
                    && r.solid == 0
                    && r.job == first.job
                    && r.form == first.form
                    && r.operation == first.operation
                    && r.capacity == first.capacity
                    && r.source_base == first.source_base
                    && r.source_faces == first.source_faces
                    && r.faces <= r.capacity
                    && (r.faces == 0) == (r.vertices == 0)
            })
    }

    /// Decode using the default compact split layout.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        Self::from_bytes_with_layout(bytes, super::SplitLayout::Compact)
    }

    /// Raw buffer consumers must supply the layout used by the GPU pass.
    pub fn from_bytes_with_layout(bytes: &[u8], layout: super::SplitLayout) -> Option<Self> {
        let [
            a,
            b,
            ea,
            eb,
            op,
            s,
            capacity,
            faces,
            vertices,
            source_base,
            na,
            nb,
            build,
            solid,
            epoch,
            mode,
        ] = decode_words::<16>(bytes)?;
        use BooleanStatus::*;
        let operation = match op {
            1 => BooleanOp::Union,
            2 => BooleanOp::Intersection,
            3 => BooleanOp::Difference,
            4 => BooleanOp::ReverseDifference,
            5 => BooleanOp::Xor,
            _ => return None,
        };
        let status = match s {
            1 => Selected,
            2 => Indexed,
            3 => Valid,
            4 => NoPair,
            5 => Stale,
            6 => Capacity,
            7 => Resource,
            8 => WorkLimit,
            9 => NonManifold,
            10 => NotSolid,
            11 => PeerFailed,
            12 => StitchMismatch,
            _ => return None,
        };
        let form = match mode {
            0 => None,
            1 => Some(BooleanForm::Joined),
            2 if operation == BooleanOp::Xor => Some(BooleanForm::Split),
            _ => return None,
        };
        source_base.checked_add(na)?.checked_add(nb)?;
        if na > 65536
            || nb > 65536
            || capacity == 0
            || faces > (na + nb) * layout.pieces()
            || vertices > faces * 3
            || (epoch != 0) != (status == Valid)
            || build > 10
            || solid > 11
            || (status == PeerFailed && operation != BooleanOp::Xor)
        {
            return None;
        }
        if matches!(
            status,
            Selected
                | Indexed
                | Valid
                | Capacity
                | NonManifold
                | NotSolid
                | PeerFailed
                | StitchMismatch
        ) && (form.is_none() || ea == 0 || eb == 0 || (faces > capacity) != (status == Capacity))
        {
            return None;
        }
        if status == Valid
            && (build != 1
                || solid != if faces == 0 { 5 } else { 1 }
                || (faces == 0) != (vertices == 0)
                || (faces != 0 && (faces < 4 || !faces.is_multiple_of(2) || vertices < 4)))
        {
            return None;
        }
        Some(Self {
            job: PairJob::new(a, b, ea, eb),
            operation,
            status,
            capacity,
            faces,
            vertices,
            source_base,
            source_faces: [na, nb],
            build,
            solid,
            epoch,
            form,
        })
    }
}
