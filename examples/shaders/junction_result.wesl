// Experimental value types for a single batch. A global edge belongs
// to one surface revision. Pick a fresh request tag when reusing results,
// including when running a different edit from the same input revision.
public struct SplitRequest {
    surface: u32,
    edge: u32,
    revision: u32,
    tag: u32,
}

public struct SplitReport {
    request: SplitRequest,
    status: u32,
    revision: u32, // Visible after the round. Absent on invalid input.
    midpoint: u32,
    other_half: u32,
}

public const NO_REPORT = 0u;
public const APPLIED = 1u;
public const CONTENDED = 2u;
public const NEEDS_CAPACITY = 3u;
public const STALE_REQUEST = 4u;
public const NOT_SUPPORTED = 5u;
// A failed trial supersedes all per-request outcomes on that surface.
public const SURFACE_ROLLED_BACK = 6u;
public const INVALID_SURFACE = 7u;
public const REVISION_EXHAUSTED = 8u;

const NONE = 0xffffffffu;

// Compare the whole request, then check the shape of the outcome. Only
// APPLIED authorizes using new global IDs at the reported revision.
public fn split_outcome(r: SplitReport, q: SplitRequest) -> u32 {
    if q.surface == NONE || q.edge == NONE || q.revision == NONE ||
        r.request.surface != q.surface || r.request.edge != q.edge ||
        r.request.revision != q.revision || r.request.tag != q.tag { return NO_REPORT; }
    if r.status == APPLIED {
        // Appended after an interior diamond of at least 4 vertices
        // and 5 edges. The producer checks the actual allocation.
        if r.revision == NONE || r.revision != q.revision + 1u ||
            r.midpoint < 4u || r.midpoint == NONE || r.other_half < 5u ||
            r.other_half == NONE || r.other_half <= q.edge {
            return NO_REPORT;
        }
        return APPLIED;
    }
    if r.midpoint != NONE || r.other_half != NONE { return NO_REPORT; }
    if r.status == INVALID_SURFACE {
        return select(NO_REPORT, INVALID_SURFACE, r.revision == NONE);
    }
    if r.revision == NONE { return NO_REPORT; }
    let advanced = r.revision == q.revision + 1u;
    let same = r.revision == q.revision;
    switch r.status {
        case CONTENDED: { return select(NO_REPORT, CONTENDED, advanced); }
        case NEEDS_CAPACITY, NOT_SUPPORTED: {
            return select(NO_REPORT, r.status, (same || advanced) && q.revision < NONE - 1u);
        }
        case REVISION_EXHAUSTED: {
            return select(NO_REPORT, r.status, same && r.revision == NONE - 1u);
        }
        // A stale request may have named the revision another split
        // just published. It was checked against the input revision.
        case STALE_REQUEST, SURFACE_ROLLED_BACK: { return r.status; }
        default: { return NO_REPORT; }
    }
}

// Even an untouched patch can belong to an advanced surface. Only
// reissue the same request after growth on a still-current input.
public fn split_can_retry(r: SplitReport, q: SplitRequest) -> bool {
    return split_outcome(r, q) == NEEDS_CAPACITY && r.revision == q.revision;
}

// One agreed value across the replicas of a published vertex. Patch
// numbers are relative to this surface. Zero copies means no sample.
public struct VertexSample {
    request: SplitRequest,
    vertex: u32,
    revision: u32,
    owner: u32,
    copies: u32,
    x: u32,
    y: u32,
}

public fn midpoint_matches(v: VertexSample, r: SplitReport, q: SplitRequest) -> bool {
    return split_outcome(r, q) == APPLIED &&
        v.request.surface == q.surface && v.request.edge == q.edge &&
        v.request.revision == q.revision && v.request.tag == q.tag &&
        v.vertex == r.midpoint && v.revision == r.revision &&
        v.copies != 0u && v.owner != NONE;
}
