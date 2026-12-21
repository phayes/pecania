//! Find the faces that meet at each edge, one chunk of edges at a time.
//! This module imports `patches::arena` for the read-only arena and masks
//! in group 1 and `patches::staging` for shared workgroup memory.
//!
//! Assign one workgroup of `PATCH_LANES` invocations (from `patches::layout`)
//! to the same patch. All lanes must call the staging functions in uniform
//! control flow. Wait for every lane to finish reading before reusing memory.
//!
//! ```wesl
//! let edges = patch_edge_end(lane, r);
//! for (var first = 0u; first < edges; first += STAGED_EDGES) {
//!     stage_patch_edges(lane, r, first, edges);
//!     // Read staged_edge_faces(first, e) for e in
//!     // [first, min(edges, first + STAGED_EDGES)).
//!     workgroupBarrier();
//! }
//! ```

import package::patches::layout::{PatchRecord, EDGE, FACE, PATCH_LANES};
import package::patches::arena::{slot_end, slot_active, face_edge};
import package::patches::staging::{clear_staged_edges, stage_face_edge};

var<workgroup> shared_edge_end: u32;

/// Returns slot_end(r, EDGE) as a value every invocation agrees on, so it can
/// bound a loop that contains barriers. `lane` is the invocation's
/// local_invocation_index.
public fn patch_edge_end(lane: u32, r: PatchRecord) -> u32 {
    if (lane == 0u) { shared_edge_end = slot_end(r, EDGE); }
    return workgroupUniformLoad(&shared_edge_end);
}

/// Records the faces of every edge slot in the chunk starting at `first`,
/// from all active faces of patch `r`. `edges` is the value returned by
/// patch_edge_end. Ends with a barrier, so staged_edge_faces can be read
/// right after it returns.
public fn stage_patch_edges(lane: u32, r: PatchRecord, first: u32, edges: u32) {
    clear_staged_edges(lane, edges - first);
    workgroupBarrier();
    let faces = slot_end(r, FACE);
    for (var f = lane; f < faces; f += PATCH_LANES) {
        if (!slot_active(r, FACE, f)) { continue; }
        for (var i = 0u; i < 3u; i++) {
            let e = face_edge(r, f, i);
            stage_face_edge(first, e.x, e.y, f);
        }
    }
    workgroupBarrier();
}
