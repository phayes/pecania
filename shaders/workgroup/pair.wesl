// One ordered pair of certified solids in a prepared batch.
// The owning allocation must be the same across all passes.
import super::prepared::{PreparedDesc,Prepared};
import super::projection::{HIT,EMPTY};
import super::solid::{SolidReport,solid_matches,NO_FACES};

public const CANDIDATES = 1u;
public const INTERSECTIONS = 2u;
public const STALE = 3u;
public const NOT_SOLID = 4u;
public const LIMIT = 5u;
public const CAPACITY = 6u;
public const RANGE = 7u;
public const RESOURCE = 8u;

public struct PairJob {
    a: u32, b: u32,
    epoch_a: u32, epoch_b: u32,
}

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

public fn certified(d: PreparedDesc, cert: SolidReport) -> bool {
    if d.status == EMPTY && d.capture.faces == 0u {
        return cert.status == NO_FACES && cert.epoch == d.epoch && d.epoch != 0u;
    }
    return solid_matches(cert,d);
}

fn current(d: PreparedDesc, epoch: u32) -> bool {
    return (d.status == HIT || d.status == EMPTY) && epoch != 0u && d.epoch == epoch;
}

// Recapture, including a failed or exhausted one, invalidates the pair.
public fn pair_current(job: PairJob, surfaces: Prepared) -> bool {
    if job.a >= arrayLength(surfaces) || job.b >= arrayLength(surfaces) { return false; }
    return current((*surfaces)[job.a],job.epoch_a) && current((*surfaces)[job.b],job.epoch_b);
}
