//! Check that both inputs to a Boolean operation are current and admissible.
//! One ordered pair of prepared operands in a common frame.
//! The owning allocation must be the same across all passes.
import package::boolean::pair_job::PairJob;
import package::spatial::prepared::{PreparedDesc,Prepared};
import package::geom::source::{HIT,EMPTY};
import package::spatial::solid::{SolidReport,solid_matches,NO_FACES};

public const CANDIDATES = 1u;
public const INTERSECTIONS = 2u;
public const STALE = 3u;
public const NOT_SOLID = 4u;
public const LIMIT = 5u;
public const CAPACITY = 6u;
public const RANGE = 7u;
public const RESOURCE = 8u;

public struct PairReport {
    job: PairJob,
    status: u32,
    count: u32,
    base: u32,
    capacity: u32,
    units: vec3u,
    visits: u32,
    points: u32,
    segments: u32,
    areas: u32,
    first_unresolved: u32,
}

public alias Reports = ptr<storage,array<PairReport>,read>;
@if(!fused_boolean)
public alias Candidates = ptr<storage,array<vec2u>,read>;
@if(fused_boolean)
public alias Candidates = ptr<storage,array<vec2u>,read_write>;

/// Explicit pair-only policy. Never pass it off as a certificate. The
/// caller warrants a closed consistently oriented manifold, no self-
/// intersections and correct shell nesting. Otherwise even a verified
/// split can select the wrong region. Use actual check_solid results
/// when validation is required, including failed or unresolved results.
public fn assume_solid() -> SolidReport {
    return SolidReport(0x4153534du,0u,0u,0u,0u,0u,0xffffffffu,0xffffffffu);
}

public fn admissible(d: PreparedDesc, row: SolidReport) -> bool {
    if certified(d,row) { return true; }
    let marker = assume_solid();
    return row.status == marker.status && row.epoch == 0u && row.faces == 0u
        && row.components == 0u && row.reversed == 0u && row.ambiguous == 0u
        && row.first_reversed == marker.first_reversed && row.first_ambiguous == marker.first_ambiguous
        && d.capture.usable == d.capture.faces;
}

public fn certified(d: PreparedDesc, cert: SolidReport) -> bool {
    if d.status == EMPTY && d.capture.faces == 0u {
        return cert.status == NO_FACES && cert.epoch == d.epoch && d.epoch != 0u;
    }
    return solid_matches(cert,d);
}

fn current(d: PreparedDesc, epoch: u32) -> bool {
    return (d.status == HIT || d.status == EMPTY) && epoch != 0u && d.epoch == epoch;
}

/// Recapture, including a failed or exhausted one, invalidates the pair.
public fn pair_current(job: PairJob, surfaces: Prepared) -> bool {
    if job.a >= arrayLength(surfaces) || job.b >= arrayLength(surfaces) { return false; }
    return current((*surfaces)[job.a],job.epoch_a) && current((*surfaces)[job.b],job.epoch_b);
}
