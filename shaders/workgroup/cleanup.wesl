// The original triangle soup and the classified pair stay immutable.
// Slot i stores both corner i's list entry and vertex i's proposal.
// No geometry or topology is overwritten before conflict resolution.
public const CUT = 1u;
public const NEW = 2u;
public const CHANGED = 4u;
public const OPEN = 8u;
public const SNAP_VERTEX = 1u;
public const SNAP_EDGE = 2u;
public const SHORT = 3u;
public const SIMPLIFY = 4u;

public struct Row {
    head: atomic<u32>,
    claim: atomic<u32>,
    next: u32,
    vertex: u32,
    origin: u32,
    flags: u32,
    survivor: u32,
    mapped: u32,
    position: vec3f,
    kind: u32,
    weights: vec3f,
    source: u32,
    degree: atomic<u32>,
    priority: u32,
    phase: u32,
    padding: u32,
}

// One row per surviving corner in result winding. The low four bits
// describe the outgoing edge. Bits 4..6 identify this vertex's edit.
public struct Donor {
    weights: vec3f,
    source: u32,
    flags: u32,
    original_vertex: u32,
    target_vertex: u32,
    original_corner: u32,
}

public struct CleanupReport {
    faces: u32,
    vertices: u32,
    cut_edges: u32,
    new_edges: u32,
    unmatched: u32,
    first_unmatched: u32,
    locked: u32,
    attempted: u32,
    vertex_snaps: u32,
    edge_snaps: u32,
    short_collapses: u32,
    simplifications: u32,
    geometry_rejections: u32,
    attribute_rejections: u32,
    conflicts: u32,
    max_move: f32,
}

public fn following(c: u32) -> u32 {
    return select(c+1u,c-2u,c%3u == 2u);
}
public fn previous(c: u32) -> u32 {
    return select(c-1u,c+2u,c%3u == 0u);
}
