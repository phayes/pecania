//! Collect the faces touching each edge in shared workgroup memory.
//! Each chunk covers up to `STAGED_EDGES` local edge slots starting at
//! `first`. This uses `STAGED_EDGES * 8` bytes per workgroup and adds
//! no buffer bindings.
//!
//! An edge can have at most two faces. If two faces share an edge, they
//! must follow it in opposite directions.
//!
//! Use `PATCH_LANES` invocations per workgroup (from `patches::layout`).
//! For each chunk, all lanes must follow these steps in order.
//!
//! 1. Call `clear_staged_edges`, then `workgroupBarrier()`.
//! 2. Divide the active faces among lanes. For each assigned face, call
//!    `stage_face_edge` for all three edges. Then call `workgroupBarrier()`.
//! 3. Read the results with `staged_edge_faces`. Call `workgroupBarrier()`
//!    before clearing the shared memory for the next chunk.

import package::topology::edge::INVALID_FACE;
import package::patches::layout::PATCH_LANES;

public const STAGED_EDGES: u32 = 512u;

var<workgroup> edge_faces: array<u32, 1024>;

/// Resets the chunk so each edge starts with no faces. All PATCH_LANES
/// invocations must call this with their local_invocation_index as `lane`
/// and the same `count`. Clears min(count, STAGED_EDGES) entries; read only
/// those entries.
public fn clear_staged_edges(lane: u32, count: u32) {
    for (var i = lane; i < 2u * min(count, STAGED_EDGES); i += PATCH_LANES) {
        edge_faces[i] = INVALID_FACE;
    }
}

/// Records a face touching an edge, using patch-local slot numbers.
/// Set `reversed` to 0 when the face follows the edge's vertex order, or 1
/// when it reverses that order. Ignores edges outside the chunk starting at
/// `first` and spanning STAGED_EDGES slots.
public fn stage_face_edge(first: u32, edge: u32, reversed: u32, face: u32) {
    if (edge < first || edge - first >= STAGED_EDGES) { return; }
    edge_faces[2u * (edge - first) + reversed] = face;
}

/// Returns the local face slots touching `edge`, with the smaller slot first.
/// A missing face is INVALID_FACE, as on the outer boundary of a mesh.
/// `edge` must be in the cleared portion of the current chunk, and staging
/// must be complete before reading.
public fn staged_edge_faces(first: u32, edge: u32) -> vec2<u32> {
    let a = edge_faces[2u * (edge - first)];
    let b = edge_faces[2u * (edge - first) + 1u];
    return vec2(min(a, b), max(a, b));
}
