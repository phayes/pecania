//! Flip triangles to make the vertex order consistent across shared edges.
//!
//! A triangle's vertices run counterclockwise when viewed from the front. Neighbors agree
//! when they list the two ends of their shared edge in opposite orders. Each connected piece
//! gets the fewest flips needed for agreement. A mostly inside-out piece will still face inward.
//! Skip this pass if opposite directions are intentional, as on some two-sided cloth models.
//!
//! Only edges shared by exactly two triangles connect a piece. Edges match by vertex index,
//! so [weld](weld_vertices_step) any seams you want to connect before building the
//! [edge ring](edge_ring_step). A twisted piece, such as a Möbius strip, cannot be made
//! consistent and stays unchanged.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_min_u32, reduce_sum_i32, reduce_sum_vec4u};
import nibe_gpu::dispatch::linear_invocation_index;
import package::mesh::layout::INVALID;
import package::topology::edge_ring::{EDGES_READY, EdgeReport, EdgeRing, Triangles, face_in_use};
import package::topology::internal::groups_by_link::{climb, join, shorten};

/// The pass completed. You can use the output triangles and flip flags.
public const ORIENT_READY = 1u;
/// The edge ring was not ready or a per-row buffer was too small.
public const ORIENT_INPUT = 2u;
/// The search for connected triangles ran out of steps.
public const ORIENT_LIMIT = 4u;
/// The workgroup lacked scratch space to tally votes or count results.
public const ORIENT_SCRATCH = 5u;

/// Reports the outcome of the pass. On failure, all five counts are zero.
public struct OrientReport {
    /// Check for `ORIENT_READY` before reading either output buffer.
    status: u32,
    /// Number of occupied rows, including triangles with repeated vertex indices.
    faces: u32,
    /// Number of groups connected across edges shared by exactly two triangles.
    /// Each isolated triangle and each triangle with a repeated index forms its own piece.
    pieces: u32,
    /// Number of triangles whose second and third indices swapped places.
    flipped: u32,
    /// Number of pieces left unchanged because no set of flips can make all neighbors agree.
    twisted: u32,
    /// Number of edges shared by at least three triangles. The pass ignores these edges.
    crowded: u32,
    padding: vec2u,
}

/// Clear the report and votes and give each triangle two initial orientations.
public const ORIENT_BEGIN = 0u;
/// Link compatible orientations across shared edges.
public const ORIENT_JOIN = 1u;
/// Reduce the number of links to follow when finding a piece.
public const ORIENT_SHORTEN = 2u;
/// Tally which orientation would require fewer flips in each piece.
public const ORIENT_VOTE = 3u;
/// Store the output rows and flip flags and count the results.
public const ORIENT_WRITE = 4u;
/// Set the report status and clear all counts on failure.
public const ORIENT_FINISH = 5u;

/// Selects one stage of [`orient_triangles_step`] and the size of the input list.
public struct OrientStep {
    /// Which stage to run (`ORIENT_BEGIN` through `ORIENT_FINISH`).
    action: u32,
    /// Number of input rows, counting unused slots.
    faces: u32,
    padding: vec2u,
}

private alias Words = ptr<storage, array<atomic<u32>>, read_write>;

// Entry 2f represents row f as given, and 2f + 1 represents it flipped. Linking compatible
// entries gives two groups per piece, one for each possible orientation. In a twisted piece
// the links lead from one orientation back to its opposite, merging the groups.
private struct Facing {
    // Lowest row index in this piece.
    first: u32,
    // True if matching the first row requires a flip. Always false for a twisted piece.
    differs: bool,
}

private fn facing(parents: Words, face: u32) -> Facing {
    // The root is the smallest entry, so its low bit selects the orientation of the first row.
    let root = climb(parents, 2u * face);
    return Facing(root / 2u, (root & 1u) != 0u);
}

// Process an edge only from its lower corner index and only if exactly two triangles share it.
// Return false if either join runs out of search steps.
private fn join_across(parents: Words, triangles: Triangles, ring: EdgeRing, corner: u32) -> bool {
    let other = (*ring)[corner];
    if other <= corner || (*ring)[other] != corner { return true; }
    // When both rows list the edge in the same order, pair each orientation with its opposite.
    let same = u32((*triangles)[corner] == (*triangles)[other]);
    let a = 2u * (corner / 3u);
    let b = 2u * (other / 3u);
    return join(parents, a, b + same) && join(parents, a + 1u, b + 1u - same);
}

/// Writes a copy of `triangles` with consistent vertex order wherever possible. Rows keep
/// their positions. A flip changes `(a, b, c)` to `(a, c, b)`. If both orientations require
/// the same number of flips, the first row in the piece keeps its order.
///
/// Supply the completed edge ring and its report for the same unchanged input. Reserve
/// these sizes in 32-bit words, counting unused rows in `faces`.
///
/// - `triangles`, `ring` and `oriented` each need three words per row.
/// - `parents` needs two words per row. `votes` and `flips` each need one per row.
/// - `report` needs eight words. Allow four ordinary scratch words per lane.
///
/// Run eight separate dispatches in order, reusing the buffers. Every lane must call in
/// uniform control flow with the same `step` within each dispatch. The function handles
/// workgroup barriers. The lane counts below are minimum totals across all workgroups.
///
/// 1. `ORIENT_BEGIN` needs `2 * faces` lanes and at least one workgroup even for an empty list.
/// 2. `ORIENT_JOIN` needs `3 * faces` lanes, one per corner.
/// 3. Run `ORIENT_SHORTEN` three times with `2 * faces` lanes each time.
/// 4. `ORIENT_VOTE` needs `faces` lanes.
/// 5. `ORIENT_WRITE` needs `faces` lanes.
/// 6. Run `ORIENT_FINISH` with one workgroup.
///
/// Read `report` as an [`OrientReport`]. Use the outputs only for `ORIENT_READY`.
/// A failure before `ORIENT_WRITE` marks rows unused and clears flags wherever both outputs
/// have room. A failure during `ORIENT_WRITE` can leave partial results.
///
/// `flips[face]` is 1 for a flipped triangle and 0 otherwise. Swap the corresponding corner
/// data too, such as texture coordinates. Rebuild the edge ring before using it with `oriented`.
public fn orient_triangles_step(step: OrientStep, triangles: Triangles, ring: EdgeRing,
        edges: EdgeReport, parents: Words, votes: Words,
        oriented: ptr<storage, array<u32>, read_write>,
        flips: ptr<storage, array<u32>, read_write>, report: Words,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let faces = step.faces;
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    let room = min(min(arrayLength(triangles) / 3u, arrayLength(ring) / 3u),
                   min(arrayLength(parents) / 2u, min(arrayLength(votes),
                       min(arrayLength(oriented) / 3u, arrayLength(flips)))));
    let ready = edges.status == EDGES_READY && faces <= room;

    if step.action == ORIENT_BEGIN {
        if i == 0u {
            for (var word = 0u; word < 8u; word++) { atomicStore(&(*report)[word], 0u); }
        }
        if !ready { return; }
        if i < 2u * faces { atomicStore(&(*parents)[i], i); }
        if i < faces { atomicStore(&(*votes)[i], 0u); }
        return;
    }

    if step.action == ORIENT_JOIN {
        if ready && i < 3u * faces && !join_across(parents, triangles, ring, i) {
            atomicStore(&(*report)[0], ORIENT_LIMIT);
        }
        return;
    }

    if step.action == ORIENT_SHORTEN {
        if ready && i < 2u * faces { shorten(parents, i); }
        return;
    }

    let live = ready && i < faces && face_in_use(triangles, i);
    if step.action == ORIENT_VOTE {
        // A positive total means fewer flips if the first triangle flips.
        var first = INVALID;
        var vote = 0i;
        if live {
            let f = facing(parents, i);
            first = f.first;
            vote = select(-1i, 1i, f.differs);
        }

        // Combine votes for the piece with the lowest starting row in this workgroup.
        // This saves atomic updates when many lanes belong to the same piece.
        let lowest = reduce_min_u32(first, ctx);
        let sum = reduce_sum_i32(select(0i, vote, first == lowest), ctx);
        if scratch_max_missing(ctx) != 0u {
            atomicStore(&(*report)[0], ORIENT_SCRATCH);
        } else if ctx.index == 0u && lowest != INVALID {
            atomicAdd(&(*votes)[lowest], bitcast<u32>(sum));
        }
        // Other pieces vote individually. Skip lanes with no triangle.
        if first != lowest && first != INVALID { atomicAdd(&(*votes)[first], bitcast<u32>(vote)); }
        return;
    }

    if step.action == ORIENT_WRITE {
        var tally = vec4u();
        var flip = false;
        let write = live && atomicLoad(&(*report)[0]) == 0u;
        if write {
            let f = facing(parents, i);
            let majority_differs = bitcast<i32>(atomicLoad(&(*votes)[f.first])) > 0i;
            flip = f.differs != majority_differs;
            // The first row counts the piece and checks for a shared root.
            let starts_piece = f.first == i;
            let twisted = starts_piece && climb(parents, 2u * i + 1u) == 2u * i;
            tally = vec4u(1u, u32(starts_piece), u32(flip), u32(twisted));
        }
        if i < faces && i < arrayLength(oriented) / 3u && i < arrayLength(flips) {
            var v = vec3u(INVALID);
            if write { v = vec3u((*triangles)[3u * i], (*triangles)[3u * i + 1u], (*triangles)[3u * i + 2u]); }
            v = select(v, v.xzy, flip);
            for (var k = 0u; k < 3u; k++) { (*oriented)[3u * i + k] = v[k]; }
            (*flips)[i] = u32(flip);
        }

        let sums = reduce_sum_vec4u(tally, ctx);
        if ctx.index == 0u {
            for (var k = 0u; k < 4u; k++) { atomicAdd(&(*report)[1u + k], sums[k]); }
        }
        // Other workgroups may already have written rows when this error occurs.
        // The final status tells the caller to discard those rows.
        if scratch_max_missing(ctx) != 0u { atomicStore(&(*report)[0], ORIENT_SCRATCH); }
        return;
    }

    // Lane zero finalizes the report after all workgroups have finished writing.
    if i != 0u { return; }
    var status = atomicLoad(&(*report)[0]);
    if !ready { status = ORIENT_INPUT; }
    if status == 0u {
        atomicStore(&(*report)[5], edges.crowded);
        status = ORIENT_READY;
    } else {
        for (var word = 1u; word < 8u; word++) { atomicStore(&(*report)[word], 0u); }
    }
    atomicStore(&(*report)[0], status);
}
