//! Prepared surface descriptors and query rows shared with WESL.
use super::{
    INVALID, MeshDesc, ProjectedVertex, ProjectionStatus, SurfaceReport, VertexReport,
    report::decode_words,
};

/// State of a prepared slot or a spatial query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum QueryStatus {
    /// Nonempty capture or a successful hit.
    Hit,
    /// No usable triangle or no point in range.
    Empty,
    BadInput,
    /// Capture exceeded the caller's face limit.
    Limit,
    /// Missing storage, unavailable capture or incomplete build.
    Resource,
    /// Mismatched capture epoch.
    Stale,
    /// No further epochs can be issued. Replace the allocation.
    Exhausted,
    /// More candidates than the output range can hold.
    Capacity,
}

impl QueryStatus {
    pub(super) fn decode(word: u32) -> Option<Self> {
        Some(match word {
            1 => Self::Hit,
            2 => Self::Empty,
            3 => Self::BadInput,
            4 => Self::Limit,
            5 => Self::Resource,
            6 => Self::Stale,
            7 => Self::Exhausted,
            8 => Self::Capacity,
            _ => return None,
        })
    }
}

/// One WESL PreparedDesc. The epoch belongs to one mesh in one
/// allocation. A recapture advances it even on failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedReport {
    pub status: QueryStatus,
    pub epoch: u32,
    /// Absent on epoch exhaustion or if a required capture row was missing.
    pub capture: Option<SurfaceReport>,
    /// Offset and leaf count in the node binding, when indexed.
    pub tree: Option<(u32, u32)>,
    pub has_features: bool,
    /// The branch plan was reused and all boxes recomputed.
    pub refitted: bool,
}

impl PreparedReport {
    pub const BYTES: usize = 64;

    /// Compare the latest reports for one mesh in one allocation.
    /// This checks whether the captured source is still current.
    /// Check the capture epoch separately for retained query results.
    pub fn matches(self, mesh: &MeshDesc, positions: VertexReport) -> bool {
        let (Some(capture), VertexReport::Positions(p)) = (self.capture, positions) else {
            return false;
        };
        matches!(self.status, QueryStatus::Hit | QueryStatus::Empty)
            && self.epoch != 0
            && capture.face_base == mesh.face_base
            && capture.faces == mesh.face_count
            && p.revision == mesh.revision
            && p.vertices == mesh.vertex_count
            && positions == capture.source
    }

    /// Decode a completed slot. Refuse uninitialized or pending rows.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let words = decode_words::<16>(bytes)?;
        let [offset, leaves, epoch, ready, state] = words[11..].try_into().ok()?;
        let status = QueryStatus::decode(state)?;
        if epoch == 0
            || ready & !15 != 0
            || (ready & 8 != 0 && (ready & 4 == 0 || status != QueryStatus::Hit || epoch == 1))
        {
            return None;
        }
        let capture = if words[..13].iter().all(|&w| w == 0) {
            if ready != 0
                || !(status == QueryStatus::Resource
                    || (status == QueryStatus::Exhausted && epoch == INVALID))
            {
                return None;
            }
            None
        } else {
            let r = SurfaceReport::from_words(&words[..11])?;
            match (status, r.status) {
                (QueryStatus::Hit, ProjectionStatus::Hit)
                | (QueryStatus::Empty, ProjectionStatus::Empty)
                    if ready & 1 != 0 =>
                {
                    if ready & 4 != 0 {
                        if leaves != r.usable
                            || (leaves > 0 && offset.checked_add(leaves).is_none())
                        {
                            return None;
                        }
                    } else if leaves != 0 || offset != 0 {
                        return None;
                    }
                }
                (QueryStatus::BadInput, ProjectionStatus::BadInput)
                | (QueryStatus::Limit, ProjectionStatus::Limit)
                | (QueryStatus::Resource, _)
                    if ready == 0 => {}
                _ => return None,
            }
            Some(r)
        };
        Some(Self {
            status,
            epoch,
            capture,
            tree: (ready & 4 != 0).then_some((offset, leaves)),
            has_features: ready & 2 != 0,
            refitted: ready & 8 != 0,
        })
    }
}

/// One nearest-point request in the captured coordinate frame.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct PointJob {
    pub point: [f32; 3],
    pub mesh: u32,
    /// Inclusive squared distance. Use f32::MAX for an unrestricted query.
    pub max_distance_squared: f32,
    pub epoch: u32,
    padding: [u32; 2],
}

impl PointJob {
    pub const BYTES: usize = 32;

    /// Search every usable triangle within the mesh.
    pub fn new(mesh: u32, epoch: u32, point: [f32; 3]) -> Self {
        Self {
            point,
            mesh,
            max_distance_squared: f32::MAX,
            epoch,
            padding: [0; 2],
        }
    }

    /// Pack in WESL array order, with explicit trailing padding.
    pub fn words(self) -> [u32; 8] {
        let [x, y, z] = self.point.map(f32::to_bits);
        [
            x,
            y,
            z,
            self.mesh,
            self.max_distance_squared.to_bits(),
            self.epoch,
            0,
            0,
        ]
    }
}

/// A point result. Only [QueryStatus::Hit] supplies a face and weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryHit {
    pub status: QueryStatus,
    /// Epoch observed during the query, zero for an unallocated slot.
    pub epoch: u32,
    pub point: [f32; 3],
    pub distance_squared: f32,
    pub face: u32,
    pub barycentric: [f32; 3],
    /// Number of usable triangles tested.
    pub tested: u32,
    /// Number of BVH node visits, including returns to a parent.
    pub visits: u32,
}

impl QueryHit {
    pub const BYTES: usize = 48;

    /// Set bit i for each participating source corner. A vertex has
    /// one bit, an edge two and a face interior three. Zero for misses.
    pub fn feature_mask(&self) -> u32 {
        self.barycentric
            .iter()
            .enumerate()
            .fold(0, |bits, (i, &w)| bits | (u32::from(w > 0.) << i))
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let w = decode_words::<12>(bytes)?;
        let status = QueryStatus::decode(w[8])?;
        if status == QueryStatus::Capacity {
            return None;
        }
        let [epoch, tested, visits] = w[9..].try_into().ok()?;
        let (point, distance_squared, face, barycentric) = if status == QueryStatus::Hit {
            let ProjectedVertex::Hit {
                point,
                distance_squared,
                face,
                barycentric,
            } = ProjectedVertex::from_bytes(bytes)?
            else {
                return None;
            };
            if epoch == 0 || tested == 0 {
                return None;
            }
            (point, distance_squared, face, barycentric)
        } else {
            if w[7] != INVALID
                || w[..7].iter().any(|&v| v != 0)
                || (epoch == 0 && !matches!(status, QueryStatus::Resource | QueryStatus::Stale))
            {
                return None;
            }
            ([0.; 3], 0., INVALID, [0.; 3])
        };
        Some(Self {
            status,
            epoch,
            point,
            distance_squared,
            face,
            barycentric,
            tested,
            visits,
        })
    }
}
