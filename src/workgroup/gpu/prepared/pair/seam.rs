//! Try correspondence before constructing cuts. The candidate list is
//! private to this attempt. Exact fallback reuses it in the same encoder.
use super::super::{BooleanAttributes, BooleanCleanup};
use super::{
    Intersections, PreparedPair, Refinement, ReportPass, SetupError, Stage, input, params, require,
    storage, storage_limit,
};
use crate::workgroup::{RefinementReport, report::decode_words};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SeamStatus {
    Matched,
    NoCandidate,
    Incomplete,
    Distortion,
    Protected,
    Topology,
    Contact,
    Limit,
}

/// One diagnostic per pair. Only Matched bypasses the exact producer.
/// The counters describe the proposal even when it was rejected.
/// Always use the final Boolean report to decide whether to consume a mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamReport {
    pub status: SeamStatus,
    pub candidates: u32,
    pub faces: [u32; 2],
    pub retained: [u32; 2],
    pub contacts: u32,
    pub paired: u32,
    pub short_collapses: u32,
    pub simplifications: u32,
    pub changed_faces: u32,
    pub contact_checks: u32,
    pub max_move: f32,
    pub inserted: u32,
    pub attribute_vetoes: u32,
}

impl SeamReport {
    pub const BYTES: usize = 64;
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        use SeamStatus::*;
        let [
            tag,
            candidates,
            a,
            b,
            ra,
            rb,
            contacts,
            paired,
            short_collapses,
            simplifications,
            changed_faces,
            contact_checks,
            movement,
            inserted,
            attribute_vetoes,
            reserved,
        ] = decode_words(bytes)?;
        let status = match tag {
            1 => Matched,
            2 => NoCandidate,
            3 => Incomplete,
            4 => Distortion,
            5 => Protected,
            6 => Topology,
            7 => Contact,
            8 => Limit,
            _ => return None,
        };
        let max_move = f32::from_bits(movement);
        if reserved != 0
            || a > 65536
            || b > 65536
            || contacts > candidates
            || ra > 2 * a
            || rb > 2 * b
            || inserted > 3 * (a + b)
            || !max_move.is_finite()
            || max_move < 0.
            || changed_faces > ra + rb
            || (status == Matched
                && (paired < 3
                    || contacts == 0
                    || changed_faces == 0
                    || u64::from(a + b + 2 * inserted)
                        != u64::from(ra + rb)
                            + 2 * (u64::from(short_collapses) + u64::from(simplifications))))
        {
            return None;
        }
        Some(Self {
            status,
            candidates,
            faces: [a, b],
            retained: [ra, rb],
            contacts,
            paired,
            short_collapses,
            simplifications,
            changed_faces,
            contact_checks,
            max_move,
            inserted,
            attribute_vetoes,
        })
    }
}

#[derive(Debug)]
#[must_use = "encode the pair before selecting a Boolean"]
pub struct SeamPair {
    intersections: Intersections,
    #[cfg(feature = "workgroup-bench")]
    workspace: wgpu::Buffer,
    plan: ReportPass<SeamReport>,
    zip: ReportPass<SeamReport>,
    fallback: Refinement,
    resolve: ReportPass<RefinementReport>,
    pair: PreparedPair,
}

impl Intersections {
    /// Consume an unencoded intersection plan. Try welding complete seams
    /// before creating exact cuts. A refused job falls back independently
    /// to the ordinary split and verifier on the original prepared inputs.
    /// Use the same candidate and source face capacities as for exact cuts.
    /// Attributes use source slot order including padding between jobs.
    /// Each connected region of contacting faces independently chooses
    /// a boundary on each mesh. All regions must weld or the whole pair
    /// takes the ordinary exact path. Up to seven missing samples per
    /// edge and one subdivided edge per source triangle are supported.
    /// Discovery searches up to twice `snap_distance`. The original
    /// limit still caps each donor's travel, including contractions.
    /// Without attributes, a short edge that cannot be collapsed may
    /// get a more evenly spaced counterpart along the opposite edge.
    /// Use max_normal_change_degrees = 0 for exact support-plane slides.
    /// If classification or final validation later fails on a matched job,
    /// retry by creating fresh intersections on the original captures and
    /// calling corefine and classify. Selecting again reuses the edits.
    pub fn match_seams(
        self,
        face_capacity: u32,
        snap_distance: f32,
        options: BooleanCleanup,
        attributes: Option<&[BooleanAttributes]>,
    ) -> Result<SeamPair, SetupError> {
        let fallback = self.corefine(face_capacity)?;
        let count = self.candidates.len();
        let groups = u64::from(count);
        let d = &self.defaults.device;
        let slots = fallback.faces().size() / Refinement::FACE_BYTES;
        let limit = storage_limit(&d.limits());
        let bytes = 6 * slots * 112;
        require("early seam workspace", bytes, limit)?;
        let work = storage(d, "early seam workspace", bytes);
        let settings = params(d, &options.words(snap_distance, slots, attributes, limit)?);
        let headers = input("private candidate reports", self.candidates.reports());
        let descs = input("descriptors", &self.descriptors);
        let plan = Stage::Match.kernel(&self.defaults)?.bind_rows(
            count,
            groups,
            [
                descs,
                input("triangles", &self.triangles),
                input("features", &self.features),
                headers,
                input("candidate pairs", &self.pairs),
                input("seam settings", &settings),
                input("seam workspace", &work),
            ],
            None,
            None,
        )?;
        let zip = Stage::Zip.kernel(&self.defaults)?.bind_rows(
            count,
            groups,
            [
                descs,
                headers,
                input("proposal", plan.reports()),
                input("seam workspace", &work),
                input("pieces", fallback.faces()),
                input("neighbors", fallback.links()),
            ],
            None,
            None,
        )?;
        let resolve = Stage::Resolve.kernel(&self.defaults)?.bind_rows(
            count,
            groups,
            [
                input("seam verdict", zip.reports()),
                input("fallback", fallback.reports()),
                headers,
            ],
            None,
            None,
        )?;
        let mut pair = fallback.classification(resolve.reports())?;
        pair.policy.early_match = Some((snap_distance, options));
        Ok(SeamPair {
            intersections: self,
            #[cfg(feature = "workgroup-bench")]
            workspace: work,
            plan,
            zip,
            fallback,
            resolve,
            pair,
        })
    }
}

impl SeamPair {
    /// One group per pair at each stage. Masked exact dispatches on a
    /// matched job see an inactive report and cannot overwrite its rows.
    pub fn encode(&self, e: &mut wgpu::CommandEncoder) -> &PreparedPair {
        self.propose(e);
        self.finish(e)
    }
    fn propose(&self, e: &mut wgpu::CommandEncoder) {
        self.intersections.candidates.encode(e);
        self.plan.encode(e);
        self.zip.encode(e);
    }
    /// Isolate discovery, matching and certification for timing. Produces
    /// diagnostic reports only. A Boolean still requires a full encode.
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_try_seam(&self, e: &mut wgpu::CommandEncoder) {
        self.propose(e);
    }
    /// Interpose a per-pair residual cutter before masking full fallback.
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_loops(
        &self,
        e: &mut wgpu::CommandEncoder,
        residual: impl FnOnce(&mut wgpu::CommandEncoder, [&wgpu::Buffer; 5]),
    ) -> &PreparedPair {
        // The experimental passes derive the dispatch count from the
        // physical reports. A zero-job binding still has one dummy row.
        assert!(!self.intersections.candidates.is_empty());
        assert_eq!(
            self.intersections.candidates.len(),
            self.fallback.split.len()
        );
        assert!(self.fallback.eligible_contacts.is_none());
        self.propose(e);
        residual(
            e,
            [
                self.intersections.candidates.reports(),
                self.intersections.faces(),
                self.reports(),
                self.fallback.faces(),
                self.fallback.links(),
            ],
        );
        self.finish(e)
    }
    /// Reuse the original cut, split and link buffers across two masked
    /// attempts. The experiment must restore per-job reports before resolve.
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_shared(
        &self,
        e: &mut wgpu::CommandEncoder,
        stages: impl FnOnce(&mut wgpu::CommandEncoder, &Intersections, &Refinement, &wgpu::Buffer),
    ) -> &PreparedPair {
        assert!(!self.intersections.candidates.is_empty());
        assert_eq!(
            self.intersections.candidates.len(),
            self.fallback.split.len()
        );
        assert!(self.fallback.eligible_contacts.is_none());
        assert!(!self.fallback.benchmark_index_bound());
        self.propose(e);
        stages(e, &self.intersections, &self.fallback, &self.workspace);
        self.resolve.encode(e);
        self.pair.encode(e);
        &self.pair
    }
    fn finish(&self, e: &mut wgpu::CommandEncoder) -> &PreparedPair {
        self.intersections.exact.encode(e);
        self.fallback.encode(e);
        self.resolve.encode(e);
        self.pair.encode(e);
        &self.pair
    }
    /// Raw proposal counters before verification. Only the final
    /// reports() buffer contains a verdict that can be consumed.
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_proposal(&self) -> &wgpu::Buffer {
        self.plan.reports()
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.zip.reports()
    }
    /// Raw ordinary refinement results. Matched jobs have NoPair with
    /// zero exact fragments and checks. Use reports() to disambiguate.
    pub fn fallback_reports(&self) -> &wgpu::Buffer {
        self.fallback.reports()
    }
    /// Keep both captures and the original pair jobs unchanged across uses.
    pub fn pair(&self) -> &PreparedPair {
        &self.pair
    }
}
