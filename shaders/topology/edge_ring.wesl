//! Link all triangles that share an edge. Each entry in the index list is a corner. It represents
//! the edge from that vertex to the next one in the triangle, wrapping back to the first. Follow
//! `ring[corner]` to visit each face on the edge once and return to the starting corner.
//!
//! A border edge links to itself. So do corners in unused rows and in collapsed faces (those that
//! repeat a vertex). No cleanup is required. Any number of faces can share an edge. With three or
//! more faces, the ring order can change between runs.
//!
//! Edges match by vertex index. To connect faces across a texture seam where the same position
//! has different indices, [weld](weld_vertices_step) the vertices first.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_sum_u32, reduce_sum_vec4u};
import nibe_gpu::dispatch::linear_invocation_index;
import nibe_gpu::hash::integer::hash_combine;
import package::mesh::layout::INVALID;

/// The ring and edge counts are ready to use.
public const EDGES_READY = 1u;
/// The face count exceeds the limit or a buffer is too small.
public const EDGES_INPUT = 2u;
/// Face `first_bad` contains an out-of-range vertex index.
public const EDGES_VERTEX = 3u;
/// The edge lookup for face `first_bad` reached its search limit.
public const EDGES_LIMIT = 4u;
/// The workgroup had too little scratch space to count edges.
public const EDGES_SCRATCH = 5u;

/// Counts edges by how the faces meet. If `status` differs from `EDGES_READY`, ignore the ring.
/// All counts are then zero.
public struct EdgeReport {
    /// `EDGES_READY` on success or an `EDGES_*` error code.
    status: u32,
    /// Used rows, including collapsed faces.
    faces: u32,
    /// Distinct edges, equal to `borders + pairs + flipped + crowded`.
    edges: u32,
    /// Edges used by just one face.
    borders: u32,
    /// Edges shared by two faces that traverse the edge in opposite directions (consistent
    /// winding).
    pairs: u32,
    /// Edges shared by two faces that traverse the edge in the same direction (inconsistent
    /// winding).
    flipped: u32,
    /// Edges shared by at least three faces.
    crowded: u32,
    /// Lowest failing face index, or `INVALID` if no face caused an error.
    first_bad: u32,
}

/// Reset the edge table, chain ends and report.
public const EDGE_BEGIN = 0u;
/// Group corners that share an edge into a chain.
public const EDGE_INSERT = 1u;
/// Join each chain's ends and tally the edge types.
public const EDGE_LINK = 2u;
/// Write the final status and counts.
public const EDGE_FINISH = 3u;

/// Settings for one dispatch of [`edge_ring_step`].
public struct EdgeStep {
    /// Stage to run, from `EDGE_BEGIN` to `EDGE_FINISH`.
    action: u32,
    /// Total triangle rows, including unused rows.
    faces: u32,
    /// Vertex count. Each index in a used row must be less than `vertices`.
    vertices: u32,
    padding: u32,
}

public alias Triangles = ptr<storage, array<u32>, read>;
public alias EdgeRing = ptr<storage, array<u32>, read>;

private alias Words = ptr<storage, array<atomic<u32>>, read_write>;

// Report word for the smallest failure code. Encode face f as 2*f for a bad index or 2*f+1 for a
// lookup failure.
private const FIRST_BAD = 7u;
// The high bit marks the first corner in a chain. The remaining bits identify its table slot.
private const CHAIN_START = 0x80000000u;
// Number of nearby slots to try before hashing both endpoints.
private const NEARBY = 8u;

/// Returns the next corner index in this triangle, wrapping from the third corner to the first.
public fn next_in_face(corner: u32) -> u32 {
    return select(corner + 1u, corner - 2u, corner % 3u == 2u);
}

/// Returns false only when all three indices in row `face` are `INVALID`. Supply an existing row.
/// A true result does not guarantee valid indices.
public fn face_in_use(triangles: Triangles, face: u32) -> bool {
    return any(vec3u((*triangles)[3u * face], (*triangles)[3u * face + 1u],
                     (*triangles)[3u * face + 2u]) != vec3u(INVALID));
}

/// Returns the neighboring corner if exactly two faces traverse this edge in opposite directions.
/// Otherwise returns `INVALID`. Supply a valid corner and the completed ring for these triangles.
/// Divide a valid result by three to get the neighboring face index.
public fn edge_across(triangles: Triangles, ring: EdgeRing, corner: u32) -> u32 {
    let other = (*ring)[corner];
    if other == corner || (*ring)[other] != corner { return INVALID; }
    // Starting at the same endpoint means both faces follow the edge in the same direction.
    let same = (*triangles)[corner] == (*triangles)[other];
    return select(other, INVALID, same);
}

// Sort the endpoints so both directions identify the same edge.
private fn edge_key(triangles: Triangles, corner: u32) -> vec2u {
    let a = (*triangles)[corner];
    let b = (*triangles)[next_in_face(corner)];
    return vec2u(min(a, b), max(a, b));
}

// Find or reserve a slot for this edge. The first corner to claim it stays there as the lookup
// key. Return INVALID if the search limit is reached.
private fn claim_edge(triangles: Triangles, table: Words, slots: u32, vertices: u32,
        corner: u32) -> u32 {
    let key = edge_key(triangles, corner);
    // Start near other edges with the same lower vertex index. If the mesh uses a narrow range of
    // indices, nearby slots can fill up. Hash both endpoints to search farther away.
    let home = (key.x * max(slots / vertices, 1u)) % slots;
    let hash = hash_combine(key.x, key.y);
    // All corners of one edge must find the same slot. Advance only when a different edge owns the
    // current slot.
    var probe = 0u;
    for (var attempt = 0u; attempt < 256u; attempt++) {
        let slot = select(hash_combine(hash, probe), home + probe, probe < NEARBY) % slots;
        var owner = atomicLoad(&(*table)[slot]);
        if owner == INVALID {
            let claim = atomicCompareExchangeWeak(&(*table)[slot], INVALID, corner);
            if claim.exchanged { return slot; }
            // A weak exchange can fail on an empty slot. Try that slot again.
            if claim.old_value == INVALID { continue; }
            owner = claim.old_value;
        }
        if all(edge_key(triangles, owner) == key) { return slot; }
        probe++;
    }
    return INVALID;
}

/// Builds an edge ring in four ordered dispatches. Use the same buffers throughout. Every lane
/// calls in uniform control flow with the same `step` per dispatch. The reductions synchronize
/// within each workgroup. Separate dispatches synchronize the stages.
///
/// 1. `EDGE_BEGIN` needs at least one workgroup and enough lanes to cover every word of both
///    `table` and `tails`.
/// 2. `EDGE_INSERT` needs at least one lane per corner (`3 * faces`).
/// 3. `EDGE_LINK` also needs at least one lane per corner.
/// 4. Run `EDGE_FINISH` with one workgroup.
///
/// For zero faces, skip steps 2 and 3. Keep `6 * faces` at or below `2^31`. Per row, reserve
/// three words each in `triangles` and `ring` and six each in `table` and `tails`. Reserve eight
/// words for `report` and four ordinary scratch words per lane. Mark unused rows with three
/// `INVALID` indices.
public fn edge_ring_step(step: EdgeStep, triangles: Triangles, table: Words, tails: Words,
        ring: ptr<storage, array<u32>, read_write>,
        report: ptr<storage, array<atomic<u32>, 8>, read_write>,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let corners = 3u * step.faces;
    let slots = 6u * step.faces;
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);

    if step.action == EDGE_BEGIN {
        if i < arrayLength(table) { atomicStore(&(*table)[i], INVALID); }
        if i < arrayLength(tails) { atomicStore(&(*tails)[i], INVALID); }
        if i == 0u {
            for (var word = 0u; word < FIRST_BAD; word++) { atomicStore(&(*report)[word], 0u); }
            atomicStore(&(*report)[FIRST_BAD], INVALID);
        }
        return;
    }

    // Reserve the top bit of each slot index for CHAIN_START.
    let fits = step.faces <= CHAIN_START / 6u
        && corners <= min(arrayLength(triangles), arrayLength(ring))
        && slots <= min(arrayLength(table), arrayLength(tails));
    if step.action == EDGE_LINK {
        // Lanes without a corner contribute zeros to the workgroup totals.
        var counts = vec4u();
        if fits && i < corners && atomicLoad(&(*report)[FIRST_BAD]) == INVALID {
            counts = close_ring(triangles, tails, ring, i);
        }
        let live = u32(fits && i < step.faces && face_in_use(triangles, i));
        let sums = reduce_sum_vec4u(counts, ctx);
        let faces = reduce_sum_u32(live, ctx);
        if ctx.index == 0u {
            atomicAdd(&(*report)[1], faces);
            for (var k = 0u; k < 4u; k++) { atomicAdd(&(*report)[2u + k], sums[k]); }
        }
        if scratch_max_missing(ctx) != 0u { atomicStore(&(*report)[0], EDGES_SCRATCH); }
        return;
    }

    if step.action == EDGE_INSERT {
        if !fits || i >= corners { return; }
        (*ring)[i] = i;
        let face = i / 3u;
        if !face_in_use(triangles, face) { return; }
        let v = vec3u((*triangles)[3u * face], (*triangles)[3u * face + 1u], (*triangles)[3u * face + 2u]);
        if any(v >= vec3u(step.vertices)) {
            atomicMin(&(*report)[FIRST_BAD], 2u * face);
            return;
        }
        // Leave self-links in place so a collapsed face cannot match its own edges.
        if any(v == v.yzx) { return; }
        let slot = claim_edge(triangles, table, slots, step.vertices, i);
        if slot == INVALID {
            atomicMin(&(*report)[FIRST_BAD], 2u * face + 1u);
            return;
        }
        let previous = atomicExchange(&(*tails)[slot], i);
        (*ring)[i] = select(previous, CHAIN_START | slot, previous == INVALID);
        return;
    }

    // One lane decodes the earliest failure or derives the crowded count from the total.
    if i != 0u { return; }
    var status = atomicLoad(&(*report)[0]);
    let failure = atomicLoad(&(*report)[FIRST_BAD]);
    if failure != INVALID {
        status = select(EDGES_VERTEX, EDGES_LIMIT, (failure & 1u) != 0u);
        atomicStore(&(*report)[FIRST_BAD], failure / 2u);
    }
    if !fits { status = EDGES_INPUT; }
    if status != 0u {
        for (var word = 1u; word < FIRST_BAD; word++) { atomicStore(&(*report)[word], 0u); }
    } else {
        status = EDGES_READY;
        let known = atomicLoad(&(*report)[3]) + atomicLoad(&(*report)[4]) + atomicLoad(&(*report)[5]);
        atomicStore(&(*report)[6], atomicLoad(&(*report)[2]) - known);
    }
    atomicStore(&(*report)[0], status);
}

// Link the first corner to the last. Only the first corner contributes to the counts of all
// edges, borders, consistent pairs and flipped pairs, in that order.
private fn close_ring(triangles: Triangles, tails: Words, ring: ptr<storage, array<u32>, read_write>,
        corner: u32) -> vec4u {
    let link = (*ring)[corner];
    if (link & CHAIN_START) == 0u { return vec4u(); }
    let last = atomicLoad(&(*tails)[link & ~CHAIN_START]);
    (*ring)[corner] = last;

    if last == corner { return vec4u(1u, 1u, 0u, 0u); }
    // Only the first corner changes here, so the last corner's link is stable.
    if (*ring)[last] != corner { return vec4u(1u, 0u, 0u, 0u); }
    let same = (*triangles)[corner] == (*triangles)[last];
    return vec4u(1u, 0u, u32(!same), u32(same));
}
