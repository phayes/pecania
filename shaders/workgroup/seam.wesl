// Pair-local workspace. Source vertex v on B starts at 3*faces_a+v.
// Every array shares the same stride of six slots per face capacity.
// Corner, vertex and face fields at a given offset have separate owners.
public struct Slot {
    head: atomic<u32>,
    degree: atomic<u32>,
    best: atomic<u32>,
    touched: atomic<u32>,
    id: u32,
    next: u32,
    keep: u32,
    peer: u32,
    original: vec3f,
    kind: u32,
    point: vec3f,
    queue: u32,
    start: atomic<u32>,
    valence: atomic<u32>,
    successor: u32,
    mapped: u32,
    low: vec3f,
    changed: u32,
    high: vec3f,
    live: u32,
}

public const PAIRED = 1u;
public const SHORT = 2u;
public const SIMPLIFY = 3u;
public const INSERT = 4u;

// The first six fields pass source counts through to the resolver.
public struct SeamReport {
    status: u32,
    candidates: u32,
    faces_a: u32,
    faces_b: u32,
    live_a: u32,
    live_b: u32,
    contacts: u32,
    paired: u32,
    short: u32,
    simplified: u32,
    changed: u32,
    checks: u32,
    max_move: f32,
    inserted: u32,
    vetoes: u32,
    reserved: u32,
}
public const PENDING = 0u;
public const MATCHED = 1u;
public const NO_CANDIDATE = 2u;
public const INCOMPLETE = 3u;
public const DISTORTION = 4u;
public const PROTECTED = 5u;
public const TOPOLOGY = 6u;
public const CONTACT = 7u;
public const LIMIT = 8u;
// Transient benchmark state only. Never mask exact fallback or return
// this as a public report. seam_commit resolves it after verification.
public const NEEDS_RESIDUAL = 9u;
public const MAX_FAN = 48u;
public const MAX_ROWS = 16384u;
public const SEAM_TAG = 0x5345414du;
