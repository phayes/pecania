//! Experimental result boundary for the trusted junction fixture. Only
//! the adapter knows how a request becomes a bid or how storage is chosen.
use super::*;

mod lookup;
mod retry;
pub use lookup::{Midpoint, WithMidpoints};
pub use retry::{PatchGrowth, RetriedSplits, RetryError, RetryPlan};
#[cfg(test)]
mod tests;

/// A global edge in a particular batch, surface and revision. Pick a fresh
/// tag if two attempts could otherwise name the same request.
#[derive(Clone, Copy, Debug, Eq, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct SplitRequest {
    pub surface: u32,
    pub edge: u32,
    pub revision: u32,
    pub tag: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Outcome {
    /// Both new IDs belong to the visible revision of the request's surface.
    Applied {
        midpoint: u32,
        other_half: u32,
    },
    Contended,
    NeedsCapacity,
    Stale,
    Unsupported,
    /// Surface-wide failure takes precedence over individual plan status.
    /// The input remains readable. No request on this surface can retry.
    SurfaceRolledBack,
    InvalidSurface,
    RevisionExhausted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SplitReport {
    pub request: SplitRequest,
    pub revision: Option<u32>,
    pub outcome: Outcome,
}

impl SplitReport {
    pub const WORDS: usize = 8;

    /// Only the same input can replay an offer after growth.
    pub fn can_retry(&self) -> bool {
        self.outcome == Outcome::NeedsCapacity && self.revision == Some(self.request.revision)
    }

    /// Decode one complete slot after execution. A matching tag does
    /// not replace command ordering or connect unrelated uploads.
    pub fn for_request(q: SplitRequest, words: &[u32]) -> Option<Self> {
        use Outcome::*;
        let &[
            surface,
            edge,
            revision,
            tag,
            status,
            visible,
            midpoint,
            other_half,
        ] = words
        else {
            return None;
        };
        if [surface, edge, revision].contains(&INVALID)
            || [surface, edge, revision, tag] != [q.surface, q.edge, q.revision, q.tag]
        {
            return None;
        }
        let same = visible == revision;
        let advanced = visible == revision + 1;
        let outcome = if status == 1 {
            // This fixture appends to dense ID ranges. An interior
            // diamond already has at least four vertices and five edges.
            // The GPU producer also checks the actual allocation.
            if !advanced
                || visible == INVALID
                || midpoint < 4
                || midpoint == INVALID
                || other_half < 5
                || other_half == INVALID
                || other_half <= edge
            {
                return None;
            }
            Applied {
                midpoint,
                other_half,
            }
        } else {
            if midpoint != INVALID || other_half != INVALID || (status == 7) != (visible == INVALID)
            {
                return None;
            }
            match status {
                2 if advanced => Contended,
                3 if (same || advanced) && revision < INVALID - 1 => NeedsCapacity,
                4 => Stale,
                5 if (same || advanced) && revision < INVALID - 1 => Unsupported,
                6 => SurfaceRolledBack,
                7 => InvalidSurface,
                8 if same && visible == INVALID - 1 => RevisionExhausted,
                _ => return None,
            }
        };
        Some(Self {
            request: q,
            revision: (visible != INVALID).then_some(visible),
            outcome,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum RequestError {
    BadRequest(usize),
    Duplicate(usize),
    TooMany(usize),
}

// Keep the fixed scheduler behind the projection. Equal priorities
// suffice for this experiment. Caller order determines tie order.
fn plan(surfaces: usize, requests: &[SplitRequest]) -> Result<(Vec<Jobs>, Vec<u32>), RequestError> {
    let mut jobs = vec![[[INVALID; 4]; 3]; surfaces];
    let mut order = Vec::with_capacity(requests.len());
    for (i, &q) in requests.iter().enumerate() {
        let Some(group) = jobs.get_mut(q.surface as usize) else {
            return Err(RequestError::BadRequest(i));
        };
        if q.edge == INVALID || q.revision == INVALID {
            return Err(RequestError::BadRequest(i));
        }
        let job = [q.edge, q.revision, 0, q.tag];
        if group.contains(&job) {
            return Err(RequestError::Duplicate(i));
        }
        let slot = group
            .iter()
            .position(|r| r[0] == INVALID)
            .ok_or(RequestError::TooMany(i))?;
        group[slot] = job;
        order.push(q.surface * group.len() as u32 + slot as u32);
    }
    Ok((jobs, order))
}

/// One prepared operation on a fixed, immutable input. The fixture
/// establishes layout and device limits. Keep consumers ordered before
/// any reuse of the same report buffer.
pub struct Splits {
    round: Round,
    device: wgpu::Device,
    program: Program,
    project: support::Pass,
    reports: wgpu::Buffer,
    count: u32,
    order: wgpu::Buffer,
    footprints: Vec<retry::Footprint>,
}

impl Splits {
    pub(crate) fn prepare(
        device: &wgpu::Device,
        original: &Snapshot,
        references: &[Reference],
        requests: &[SplitRequest],
        lanes: u32,
    ) -> Result<Self, RequestError> {
        let (jobs, order) = plan(references.len(), requests)?;
        let program = Program::new(device, lanes);
        let input = Input::upload(device, original, references, &jobs);
        let round = Round::bind(device, input, &program);
        let count = order.len() as u32;
        let order = storage(
            device,
            "request order",
            if order.is_empty() { &[0] } else { &order },
        );
        let (project, reports) = Self::projection(device, &program, &round, &order, count);
        Ok(Self {
            round,
            device: device.clone(),
            program,
            project,
            reports,
            count,
            order,
            footprints: retry::footprints(original, references, requests),
        })
    }

    fn projection(
        device: &wgpu::Device,
        program: &Program,
        round: &Round,
        order: &wgpu::Buffer,
        count: u32,
    ) -> (support::Pass, wgpu::Buffer) {
        let reports = buffer(
            device,
            "split results",
            u64::from(count.max(1)) * SplitReport::WORDS as u64 * 4,
        );
        let project = Kernel::new(device, &program.module, "report_splits", None).bind(&[
            (2, &round.input.before.surfaces),
            (4, &round.input.before.reports),
            (5, &round.input.jobs),
            (7, &round.plans),
            (10, &round.after.reports),
            (11, &round.decisions),
            (20, order),
            (21, &reports),
        ]);
        (project, reports)
    }

    fn start(&self, encoder: &mut wgpu::CommandEncoder) {
        // Invalidate the public results *before* reusing any storage.
        // A suppressed final projection must never replay a winner.
        encoder.clear_buffer(&self.reports, 0, None);
        self.round.start(encoder);
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.start(encoder);
        self.round.finish(encoder);
        if self.count != 0 {
            self.project.encode(encoder, self.count);
        }
    }

    /// One SplitReport per request in the original order. An empty
    /// request list has a physical dummy row and no logical reports.
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
}

/// Explicitly fixture-only construction. One surface has two junctions
/// with three patches each. Coordinates are even integers in [0,24] × [0,12].
pub struct Junctions {
    surface: Surface,
    snapshot: Snapshot,
    reference: Reference,
}

impl Junctions {
    pub fn paired() -> Self {
        Self::build(false)
    }

    /// The same two junctions, packed with no spare rows.
    pub fn paired_compact() -> Self {
        Self::build(true)
    }

    fn build(compact: bool) -> Self {
        let surface = Surface::grid(3, 2, 0);
        let snapshot = Snapshot::pack(std::slice::from_ref(&surface), |_, _, p| {
            if compact {
                p.spare = Counts::default();
            }
        });
        let reference = Reference::new(&surface);
        Self {
            surface,
            snapshot,
            reference,
        }
    }

    /// Look up a global edge by the two endpoints in the input grid.
    pub fn request(&self, a: [u16; 2], b: [u16; 2], tag: u32) -> Option<SplitRequest> {
        let vertex = |[x, y]: [u16; 2]| {
            let xy = u32::from(x) | (u32::from(y) << 16);
            self.surface
                .xy
                .iter()
                .position(|&p| p == xy)
                .map(|i| i as u32)
        };
        let edge = self
            .surface
            .ids
            .get(&surface::edge(vertex(a)?, vertex(b)?))?;
        Some(SplitRequest {
            surface: 0,
            edge: *edge,
            revision: self.reference.revision,
            tag,
        })
    }

    pub fn prepare(
        &self,
        device: &wgpu::Device,
        requests: &[SplitRequest],
    ) -> Result<Splits, RequestError> {
        Splits::prepare(
            device,
            &self.snapshot,
            std::slice::from_ref(&self.reference),
            requests,
            64,
        )
    }
}
