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

/// A single output slot. Only Valid authorizes reading a mesh or
/// its attributes. Never use one half of a failed XOR.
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
