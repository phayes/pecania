// The consumer knows only the request and result types. A report from
// another revision, surface, edge or attempt must never authorize a read.
import examples::junction_result::{
    SplitRequest, SplitReport, VertexSample, split_outcome, split_can_retry, midpoint_matches,
    NO_REPORT, APPLIED, CONTENDED, NEEDS_CAPACITY, STALE_REQUEST, NOT_SUPPORTED,
    SURFACE_ROLLED_BACK, INVALID_SURFACE, REVISION_EXHAUSTED,
};
import mopmesh::workgroup::layout::INVALID;

const Q = SplitRequest(2u,4u,9u,27u);

@expects(true)
fn test_only_a_matching_publication_supplies_a_midpoint() -> bool {
    let r = SplitReport(Q,APPLIED,10u,4u,5u);
    var v = VertexSample(Q,4u,10u,0u,2u,15u,12u);
    if !midpoint_matches(v,r,Q) || split_can_retry(r,Q) { return false; }
    let stale = array(SplitRequest(1u,4u,9u,27u),SplitRequest(2u,5u,9u,27u),
        SplitRequest(2u,4u,8u,27u), SplitRequest(2u,4u,9u,28u));
    for (var i = 0u; i < 4u; i++) {
        v.request = stale[i];
        if split_outcome(r,stale[i]) != NO_REPORT || midpoint_matches(v,r,Q) { return false; }
    }
    v.request = Q;
    v.copies = 0u;
    if midpoint_matches(v,r,Q) { return false; }
    v.copies = 1u;
    v.revision = 9u;
    if midpoint_matches(v,r,Q) { return false; }
    v.revision = 10u;
    v.owner = INVALID;
    return !midpoint_matches(v,r,Q)
        && split_outcome(SplitReport(Q,APPLIED,10u,4u,4u),Q) == NO_REPORT
        && split_outcome(SplitReport(Q,APPLIED,9u,4u,5u),Q) == NO_REPORT
        && split_outcome(SplitReport(Q,APPLIED,10u,INVALID,5u),Q) == NO_REPORT;
}

@expects(true)
fn test_retry_requires_unchanged_revision_and_capacity_refusal() -> bool {
    let statuses = array(CONTENDED,NEEDS_CAPACITY,STALE_REQUEST,NOT_SUPPORTED,SURFACE_ROLLED_BACK);
    for (var i = 0u; i < 5u; i++) {
        let status = statuses[i];
        let same = SplitReport(Q,status,9u,INVALID,INVALID);
        let advanced = SplitReport(Q,status,10u,INVALID,INVALID);
        if split_can_retry(same,Q) != (status == NEEDS_CAPACITY) || split_can_retry(advanced,Q)
            || split_outcome(advanced,Q) != status
            || split_outcome(same,Q) != select(status,NO_REPORT,status == CONTENDED)
            || split_outcome(SplitReport(Q,status,10u,4u,5u),Q) != NO_REPORT { return false; }
    }
    let max = SplitRequest(2u,4u,INVALID-1u,27u);
    return split_outcome(SplitReport(Q,INVALID_SURFACE,INVALID,INVALID,INVALID),Q) == INVALID_SURFACE
        && split_outcome(SplitReport(max,REVISION_EXHAUSTED,INVALID-1u,INVALID,INVALID),max) == REVISION_EXHAUSTED
        && !split_can_retry(SplitReport(max,NEEDS_CAPACITY,INVALID-1u,INVALID,INVALID),max);
}
