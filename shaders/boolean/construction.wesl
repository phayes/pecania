//! Producer reports and publication rules shared by indexed mesh consumers.
//! These records are independent of boundary selection and solid validation.
import package::boolean::pair_job::PairJob;

public const UNION = 1u;
public const INTERSECTION = 2u;
public const DIFFERENCE = 3u;
public const REVERSE_DIFFERENCE = 4u;
public const XOR = 5u;

public const SELECTED = 1u;
public const INDEXED = 2u;
public const VALID = 3u;
public const NO_PAIR = 4u;
public const STALE = 5u;
public const CAPACITY = 6u;
public const RESOURCE = 7u;
public const WORK_LIMIT = 8u;
public const NON_MANIFOLD = 9u;
public const NOT_SOLID = 10u;
public const PEER_FAILED = 11u;
public const STITCH_MISMATCH = 12u;

public struct BooleanReport {
    job: PairJob,
    operation: u32,
    status: u32,
    capacity: u32,
    faces: u32,
    vertices: u32,
    source_base: u32,
    faces_a: u32,
    faces_b: u32,
    build: u32,
    solid: u32,
    epoch: u32,
    form: u32,
}

public alias Reports = ptr<storage,array<BooleanReport>,read>;
@if(!fused_boolean)
public alias Origins = ptr<storage,array<u32>,read>;
@if(fused_boolean)
public alias Origins = ptr<storage,array<u32>,read_write>;

// Only for the unmodified reports of a single construction dispatch.
// Indexed geometry carries no solid certificate.
fn displayable(r: BooleanReport) -> bool {
    return r.status == INDEXED && r.epoch == 0u && r.build == 0u && r.solid == 0u &&
        r.job.epoch_a != 0u && r.job.epoch_b != 0u &&
        r.operation >= UNION && r.operation <= XOR &&
        (r.form == 1u || (r.form == 2u && r.operation == XOR)) &&
        r.capacity > 0u && r.faces <= r.capacity && r.faces <= 0xffffffffu/3u &&
        (r.faces == 0u) == (r.vertices == 0u) && r.vertices <= 3u*r.faces;
}

public fn mesh_ready(rows: Reports, slot: u32) -> bool {
    if slot >= arrayLength(rows) { return false; }
    let a = (*rows)[slot];
    if !displayable(a) { return false; }
    if a.operation != XOR { return true; }
    let other = slot ^ 1u;
    if other >= arrayLength(rows) { return false; }
    let b = (*rows)[other];
    return displayable(b) && b.operation == XOR && a.form == b.form &&
        a.job.a == b.job.a && a.job.b == b.job.b &&
        a.job.epoch_a == b.job.epoch_a && a.job.epoch_b == b.job.epoch_b &&
        a.capacity == b.capacity && a.source_base == b.source_base &&
        a.faces_a == b.faces_a && a.faces_b == b.faces_b;
}
