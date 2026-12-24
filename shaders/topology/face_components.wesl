//! Label triangles connected by shared edges. Faces belong to the same piece if you can reach one
//! from the other by crossing edges. All faces on an edge connect, regardless of winding. A
//! shared vertex alone does not connect faces. A face that repeats a vertex forms its own piece.
//!
//! Build the [edge ring](edge_ring_step) first. It compares vertex indices, so
//! [weld](weld_vertices_step) first to connect seams. Piece numbers start at zero in order of
//! each piece's smallest face index. They stay the same even if ring order changes.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::device::compact::{CompactStep, compact_position};
import nibe_gpu::dispatch::linear_invocation_index;
import package::mesh::layout::INVALID;
import package::topology::edge_ring::{EDGES_READY, EdgeRing, Triangles, face_in_use};

/// The piece labels and lowest face indices are ready to use.
public const PIECES_READY = 1u;
/// The edge ring was unsuccessful or a buffer is too small.
public const PIECES_INPUT = 2u;
/// A search reached its step limit while joining faces.
public const PIECES_LIMIT = 4u;
/// The workgroup had too little scratch space to number the pieces.
public const PIECES_SCRATCH = 5u;

/// Reports the number of connected pieces. Ignore `labels` and `lowest` unless `status` is
/// `PIECES_READY`.
public struct PieceReport {
    /// `PIECES_READY` on success or a `PIECES_*` error code.
    status: u32,
    /// Input row count, including unused rows, even on failure.
    faces: u32,
    /// Distinct pieces, or zero if the pass failed.
    pieces: u32,
    padding: u32,
}

/// Start with each face in a separate piece.
public const PIECE_BEGIN = 0u;
/// Merge pieces across shared edges.
public const PIECE_JOIN = 1u;
/// Reduce the number of links to each piece's lowest face.
public const PIECE_SHORTEN = 2u;
/// Record the lowest face index for every used row.
public const PIECE_SETTLE = 3u;
/// Assign consecutive numbers to the pieces.
public const PIECE_COMPACT = 4u;
/// Write each face's piece number and the final report.
public const PIECE_FINISH = 5u;

/// Settings for one dispatch of [`face_components_step`].
public struct PieceStep {
    /// Use `CompactPlan::select(faces, lanes)` from Nibe. Supply the corresponding plan record
    /// for each `PIECE_COMPACT` dispatch and the final record for every other stage.
    compact: CompactStep,
    /// Stage to run, from `PIECE_BEGIN` to `PIECE_FINISH`.
    action: u32,
    /// Total rows, including unused rows. Keep this count fixed across dispatches.
    faces: u32,
    padding: vec2u,
}

private alias Parents = ptr<storage, array<atomic<u32>>, read_write>;

// One join shares this search budget across both faces and all retries.
private const MAX_STEPS = 65536u;
// Follow at most 256 links per dispatch. Three rounds of shortening and one final climb cover
// paths up to 256^4 links long.
private const CLIMB = 256u;

// Find the current root, the smallest face index in the piece, or return INVALID when the budget
// runs out. Skip a generation on each step and save the shortcut for later searches.
private fn find_root(parents: Parents, face: u32, budget: ptr<function, u32>) -> u32 {
    var at = face;
    while *budget > 0u {
        *budget -= 1u;
        let parent = atomicLoad(&(*parents)[at]);
        if parent == at { return at; }
        let above = atomicLoad(&(*parents)[parent]);
        if above != parent { atomicMin(&(*parents)[at], above); }
        at = above;
    }
    return INVALID;
}

// Follow parent links until reaching the root or taking CLIMB steps.
private fn climb(parents: Parents, face: u32) -> u32 {
    var at = face;
    for (var i = 0u; i < CLIMB; i++) {
        let parent = atomicLoad(&(*parents)[at]);
        if parent == at { break; }
        at = parent;
    }
    return at;
}

// Merge the two pieces. Return false if the searches exhaust their shared budget.
private fn join_faces(parents: Parents, a: u32, b: u32) -> bool {
    var x = a;
    var y = b;
    var budget = MAX_STEPS;
    while budget > 0u {
        x = find_root(parents, x, &budget);
        y = find_root(parents, y, &budget);
        if x == INVALID || y == INVALID { return false; }
        if x == y { return true; }
        // Link the larger root to the smaller one. Retry both searches if the root changed or the
        // weak exchange failed spuriously.
        let high = max(x, y);
        if atomicCompareExchangeWeak(&(*parents)[high], high, min(x, y)).exchanged { return true; }
    }
    return false;
}

/// Labels faces using a completed edge ring for the same, unchanged triangles. Pass the ring
/// report's status as `edges`. Keep the same buffers across dispatches. Every lane calls in
/// uniform control flow with the same `step` per dispatch. Compaction handles workgroup barriers
/// internally. Use separate dispatches in this order.
///
/// 1. `PIECE_BEGIN` needs at least `faces + 1` lanes.
/// 2. `PIECE_JOIN` needs at least one lane per corner (`3 * faces`).
/// 3. Dispatch `PIECE_SHORTEN` three times with at least one lane per row each time.
/// 4. Dispatch `PIECE_SETTLE` with at least one lane per row.
/// 5. Run every `PIECE_COMPACT` dispatch in the selection plan's order with its specified grid.
/// 6. Run `PIECE_FINISH` with at least one lane per row. For zero rows, use one workgroup.
///
/// Reserve three words per row in each of `triangles` and `ring`, one per row in each of `labels`
/// and `lowest`, and `faces + 1` words in `parents`. Provide the plan's `workspace`, one
/// four-word report and one ordinary scratch word per lane.
///
/// On success, `labels[face]` is the piece number or `INVALID` for an unused row. For each piece
/// number `p` below `pieces`, `lowest[p]` gives its first input row.
public fn face_components_step(step: PieceStep, triangles: Triangles, ring: EdgeRing, edges: u32,
        parents: Parents, labels: ptr<storage, array<u32>, read_write>,
        lowest: ptr<storage, array<u32>, read_write>,
        workspace: ptr<storage, array<u32>, read_write>,
        reports: ptr<storage, array<PieceReport>, read_write>,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let faces = step.faces;
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    let room = min(min(arrayLength(triangles) / 3u, arrayLength(ring) / 3u),
                   min(arrayLength(parents) - 1u, min(arrayLength(labels), arrayLength(lowest))));
    let ready = edges == EDGES_READY && faces <= room;

    // Even lanes without a piece to number must participate in the scan.
    if step.action == PIECE_COMPACT {
        let keep = ready && i < faces && (*labels)[i] == i;
        let place = compact_position(step.compact, keep, workspace, group, groups, ctx);
        if place.write_item {
            atomicStore(&(*parents)[i], place.destination);
            (*lowest)[place.destination] = i;
        }
        if scratch_max_missing(ctx) != 0u && ready {
            atomicStore(&(*parents)[faces], PIECES_SCRATCH);
        }
        return;
    }

    if !ready {
        if step.action == PIECE_FINISH && i == 0u {
            (*reports)[0] = PieceReport(PIECES_INPUT, faces, 0u, 0u);
        }
        return;
    }

    if step.action == PIECE_BEGIN {
        if i < faces { atomicStore(&(*parents)[i], i); }
        if i == faces { atomicStore(&(*parents)[i], PIECES_READY); }
        return;
    }

    if step.action == PIECE_JOIN {
        if i >= 3u * faces { return; }
        let other = (*ring)[i];
        // Skip self-links. In a two-corner ring, only the smaller corner needs to join the faces.
        if other == i || (other < i && (*ring)[other] == i) { return; }
        if !join_faces(parents, i / 3u, other / 3u) {
            atomicStore(&(*parents)[faces], PIECES_LIMIT);
        }
        return;
    }

    if step.action == PIECE_SHORTEN {
        if i < faces { atomicMin(&(*parents)[i], climb(parents, i)); }
        return;
    }

    if step.action == PIECE_SETTLE {
        if i >= faces { return; }
        var root = INVALID;
        if face_in_use(triangles, i) { root = climb(parents, i); }
        (*labels)[i] = root;
        return;
    }

    // Replace each used row's root index with the number assigned to that root.
    if i < faces && (*labels)[i] != INVALID {
        (*labels)[i] = atomicLoad(&(*parents)[(*labels)[i]]);
    }
    if i == 0u {
        let status = atomicLoad(&(*parents)[faces]);
        let pieces = select(0u, (*workspace)[0], status == PIECES_READY);
        (*reports)[0] = PieceReport(status, faces, pieces, 0u);
    }
}
