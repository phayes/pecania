//! Selection for a batch of edge flips on one mesh: from the requested
//! candidates, choose a set whose quads share no vertex, in rounds, with every
//! lane of one workgroup cooperating. Scratch lives in two caller-owned
//! storage buffers at the bases the mesh's descriptor gives; small shared
//! counts live in a `FlipState` the caller declares in workgroup memory.
//!
//! The mesh must be valid, as `layout` defines it; check unverified input
//! first. The guarantee that selected quads share no vertex, and so that
//! their flips can be applied together, holds only on a valid mesh. On an
//! invalid one whose descriptor `mesh_desc_checked` accepted, selection
//! still writes only the mesh's own scratch ranges
//! and still ends within its round limit, and an edge reported with the
//! invalid-topology status is one fault it happened to meet, not a check of
//! the mesh.
import package::mesh::layout::{
    MeshWords, ClaimWords, EditWords, MeshDesc, FLIP_RESULT_WORDS, FLIP_CANDIDATE_WORDS,
};
import package::mesh::quad::{
    FLIP_PENDING, FLIP_SELECTED, FLIP_JOINED, FLIP_LOST_CLAIM, FLIP_RETRY, FLIP_FAN_LIMIT,
    FLIP_INVALID_TOPOLOGY, JOIN_NO, JOIN_YES, JOIN_LIMIT, JOIN_INVALID, quad_of, edge_joined,
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::hash::integer::lowbias32;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collections::bitset::{bitset_word_index, bitset_test};
import nibe_gpu::collections::device::bitset::bitset_try_set;

/// Where one mesh's flip scratch starts, in words: `claims` and `taken` in
/// the claim buffer; `results`, `candidates` and `statuses` in the edit
/// buffer. The status of edge `e` is word `statuses + e`.
public struct FlipScratch {
    claims: u32,
    taken: u32,
    results: u32,
    candidates: u32,
    statuses: u32,
}

/// Returns where mesh `d`'s flip scratch lies, from its claim and edit bases.
public fn flip_scratch(d: MeshDesc) -> FlipScratch {
    let candidates = d.edit_base + FLIP_RESULT_WORDS;
    return FlipScratch(
        d.claim_base,
        d.claim_base + d.vertex_capacity,
        d.edit_base,
        candidates,
        candidates + FLIP_CANDIDATE_WORDS * d.edge_capacity,
    );
}

/// Counts shared by the lanes of a workgroup running one flip batch. Declare
/// one in workgroup memory and pass the same pointer to every batch function.
///
/// - `candidates`: edges requested so far, in list order.
/// - `decided`: candidates decided so far in this pass.
/// - `selected`, `joined`, `lost`, `fan_limit`, `invalid`, `retry`: how
///   many candidates were decided each way.
/// - `boundary`, `degenerate`, `bad_offers`: offers that could not be
///   requested, by status: boundary, degenerate, invalid topology.
/// - `rounds`: selection rounds run in this pass.
/// - `passes`, `flips_total`: passes run and flips made in this dispatch.
/// - `settled`: 1 after a pass that flipped nothing and left nothing to retry.
public struct FlipState {
    candidates: atomic<u32>,
    decided: atomic<u32>,
    selected: atomic<u32>,
    joined: atomic<u32>,
    lost: atomic<u32>,
    fan_limit: atomic<u32>,
    invalid: atomic<u32>,
    retry: atomic<u32>,
    boundary: atomic<u32>,
    degenerate: atomic<u32>,
    bad_offers: atomic<u32>,
    rounds: atomic<u32>,
    passes: atomic<u32>,
    flips_total: atomic<u32>,
    settled: atomic<u32>,
}

/// A candidate as stored: its edge and the four corners of its quad.
public struct FlipCandidate {
    edge: u32,
    corners: vec4u,
}

/// Returns candidate `i` of mesh scratch `s`.
public fn flip_candidate(edits: EditWords, s: FlipScratch, i: u32) -> FlipCandidate {
    let at = s.candidates + FLIP_CANDIDATE_WORDS * i;
    return FlipCandidate(
        (*edits)[at],
        vec4((*edits)[at + 1u], (*edits)[at + 2u], (*edits)[at + 3u], (*edits)[at + 4u]),
    );
}

/// Stores `c` as candidate `i` of mesh scratch `s`.
public fn set_flip_candidate(edits: EditWords, s: FlipScratch, i: u32, c: FlipCandidate) {
    let at = s.candidates + FLIP_CANDIDATE_WORDS * i;
    (*edits)[at] = c.edge;
    (*edits)[at + 1u] = c.corners.x;
    (*edits)[at + 2u] = c.corners.y;
    (*edits)[at + 3u] = c.corners.z;
    (*edits)[at + 4u] = c.corners.w;
}

/// Returns the bid of `edge` under `seed`. Distinct edges always get distinct
/// bids for the same seed.
public fn flip_bid(edge: u32, seed: u32) -> u32 {
    return lowbias32(edge ^ seed);
}

// Returns whether any of the four corners is taken by a selected flip.
fn any_taken(claims: ClaimWords, s: FlipScratch, corners: vec4u) -> bool {
    var taken = false;
    for (var k = 0u; k < 4u; k++) {
        let word = atomicLoad(&(*claims)[bitset_word_index(s.taken, corners[k])]);
        taken = taken || bitset_test(word, corners[k]);
    }
    return taken;
}

// Returns whether `bid` is the claim at all four corners.
fn holds_all(claims: ClaimWords, s: FlipScratch, corners: vec4u, bid: u32) -> bool {
    var held = true;
    for (var k = 0u; k < 4u; k++) {
        held = held && atomicLoad(&(*claims)[s.claims + corners[k]]) == bid;
    }
    return held;
}

// Resolve a winner against the unmodified input, then mark its corners.
fn decide(
    mesh: MeshWords, claims: ClaimWords, edits: EditWords, d: MeshDesc,
    s: FlipScratch, c: FlipCandidate, fan_limit: u32, state: ptr<workgroup, FlipState>,
) {
    let q = quad_of(mesh, d, c.edge);
    var answer = JOIN_INVALID;
    if q.ok {
        answer = edge_joined(mesh, d, q, fan_limit);
    }
    var status = FLIP_SELECTED;
    if answer == JOIN_YES {
        status = FLIP_JOINED;
        atomicAdd(&(*state).joined, 1u);
    } else if answer == JOIN_LIMIT {
        status = FLIP_FAN_LIMIT;
        atomicAdd(&(*state).fan_limit, 1u);
    } else if answer != JOIN_NO {
        status = FLIP_INVALID_TOPOLOGY;
        atomicAdd(&(*state).invalid, 1u);
    } else {
        atomicAdd(&(*state).selected, 1u);
        for (var k = 0u; k < 4u; k++) {
            bitset_try_set(claims, s.taken, c.corners[k]);
        }
    }
    (*edits)[s.statuses + c.edge] = status;
    atomicAdd(&(*state).decided, 1u);
}

fn finish_selection(
    edits: EditWords, s: FlipScratch, count: u32, left: u32, round: u32,
    state: ptr<workgroup, FlipState>, ctx: WorkgroupContext,
) {
    // Record the rounds, and turn what is still pending into retries.
    if ctx.index == 0u {
        atomicStore(&(*state).rounds, round);
    }
    if left != 0u {
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let edge = flip_candidate(edits, s, i).edge;
            if (*edits)[s.statuses + edge] == FLIP_PENDING {
                (*edits)[s.statuses + edge] = FLIP_RETRY;
                atomicAdd(&(*state).retry, 1u);
            }
        }
    }
    storageBarrier();
    workgroupBarrier();
}

/// Selects which pending candidates of mesh `d` to flip, in up to `rounds`
/// rounds; each round decides at least one. A candidate whose bid is the
/// highest at all four corners runs the existing-edge check with
/// `fan_limit` steps per fan: if c and d are joined it becomes
/// `FLIP_JOINED`, if the check gives up `FLIP_FAN_LIMIT`, and otherwise
/// `FLIP_SELECTED`, taking its corners. A candidate with a corner taken by an
/// earlier round becomes `FLIP_LOST_CLAIM`. Candidates still pending when the
/// rounds run out become `FLIP_RETRY`.
///
/// For the same mesh, candidates, rule results and `seed`, the selected set
/// is the same at any workgroup size and in any candidate order.
///
/// Every lane of the workgroup must call it, in uniform control flow, with
/// the same `rounds`, `seed` and `fan_limit`, after the candidates are
/// listed. It contains barriers. Reads the mesh but does not write it.
public fn flip_select(
    mesh: MeshWords,
    claims: ClaimWords,
    edits: EditWords,
    d: MeshDesc,
    s: FlipScratch,
    rounds: u32,
    seed: u32,
    fan_limit: u32,
    state: ptr<workgroup, FlipState>,
    ctx: WorkgroupContext,
) {
    // Make the listed candidates and their statuses visible to every lane.
    storageBarrier();
    let count = workgroupUniformLoad(&(*state).candidates);
    var left = count - workgroupUniformLoad(&(*state).decided);
    var round = 0u;
    while left != 0u && round < rounds {
        // Clear every claim.
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            atomicStore(&(*claims)[s.claims + v], 0u);
        }
        storageBarrier();

        // A candidate next to a taken corner loses; the others bid.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let c = flip_candidate(edits, s, i);
            if (*edits)[s.statuses + c.edge] != FLIP_PENDING {
                continue;
            }
            if any_taken(claims, s, c.corners) {
                (*edits)[s.statuses + c.edge] = FLIP_LOST_CLAIM;
                atomicAdd(&(*state).lost, 1u);
                atomicAdd(&(*state).decided, 1u);
                continue;
            }
            let bid = flip_bid(c.edge, seed);
            for (var k = 0u; k < 4u; k++) {
                atomicMax(&(*claims)[s.claims + c.corners[k]], bid);
            }
        }
        storageBarrier();

        // A candidate holding all four corners is decided by the existing-
        // edge check, and takes its corners if selected.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let c = flip_candidate(edits, s, i);
            if (*edits)[s.statuses + c.edge] != FLIP_PENDING
                || !holds_all(claims, s, c.corners, flip_bid(c.edge, seed)) {
                continue;
            }
            decide(mesh, claims, edits, d, s, c, fan_limit, state);
        }
        storageBarrier();
        left = count - workgroupUniformLoad(&(*state).decided);
        round++;
    }

    finish_selection(edits, s, count, left, round, state, ctx);
}

// Temporary status with four low bits for the corners still tied for
// first place. No published FLIP_* outcome has this bit.
const PREFIX: u32 = 0x80000000u;

/// Like flip_select, but bid the largest (priority, tie key, edge ID)
/// lexicographically. Store (priority, tie key) at keys[d.edge_base + e].
/// Keep the table stable for this call. Distinct pairs for conflicting
/// edges give an ID-independent selection. Even duplicate pairs are safe.
/// Returns false for a short table. In that case no flip is selected and
/// all candidates get FLIP_RETRY. Complete the batch as usual in both cases.
public fn flip_select_ranked(
    mesh: MeshWords,
    claims: ClaimWords,
    edits: EditWords,
    d: MeshDesc,
    s: FlipScratch,
    keys: ptr<storage, array<vec2u>, read>,
    rounds: u32,
    fan_limit: u32,
    state: ptr<workgroup, FlipState>,
    ctx: WorkgroupContext,
) -> bool {
    // Reuse the existing claim and status words. After each digit, a corner
    // bit remains set iff this candidate matches the maximum prefix at that
    // corner. A candidate that lost elsewhere still bids on its tied corners.
    // The unique last digit ensures at most one winner per corner.
    storageBarrier();
    let count = workgroupUniformLoad(&(*state).candidates);
    let fits = d.edge_count == 0u || d.edge_base + d.edge_count <= arrayLength(keys);
    let ready = broadcast_u32(select(0u, 1u, fits), 0u, ctx) == 1u;
    var left = count - workgroupUniformLoad(&(*state).decided);
    var round = 0u;
    while ready && left != 0u && round < rounds {
        for (var digit = 0u; digit < 3u; digit++) {
            for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
                atomicStore(&(*claims)[s.claims + v], 0u);
            }
            storageBarrier();

            for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
                let c = flip_candidate(edits, s, i);
                let at = s.statuses + c.edge;
                let status = (*edits)[at];
                var mask = status & 15u;
                if digit == 0u {
                    if status != FLIP_PENDING { continue; }
                    if any_taken(claims, s, c.corners) {
                        (*edits)[at] = FLIP_LOST_CLAIM;
                        atomicAdd(&(*state).lost, 1u);
                        atomicAdd(&(*state).decided, 1u);
                        continue;
                    }
                    mask = 15u;
                } else if (status & PREFIX) == 0u || mask == 0u {
                    continue;
                }
                let bid = vec3u((*keys)[d.edge_base + c.edge], c.edge)[digit];
                for (var k = 0u; k < 4u; k++) {
                    if (mask & (1u << k)) != 0u {
                        atomicMax(&(*claims)[s.claims + c.corners[k]], bid);
                    }
                }
            }
            storageBarrier();

            for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
                let c = flip_candidate(edits, s, i);
                let at = s.statuses + c.edge;
                let status = (*edits)[at];
                if digit == 2u {
                    if (status & PREFIX) != 0u {
                        if (status & 15u) == 15u && holds_all(claims, s, c.corners, c.edge) {
                            decide(mesh, claims, edits, d, s, c, fan_limit, state);
                        } else {
                            (*edits)[at] = FLIP_PENDING;
                        }
                    }
                    continue;
                }
                if status != FLIP_PENDING && (status & PREFIX) == 0u { continue; }
                var mask = select(status & 15u, 15u, digit == 0u);
                let bid = (*keys)[d.edge_base + c.edge][digit];
                for (var k = 0u; k < 4u; k++) {
                    if atomicLoad(&(*claims)[s.claims + c.corners[k]]) != bid {
                        mask &= ~(1u << k);
                    }
                }
                (*edits)[at] = PREFIX | mask;
            }
            storageBarrier();
        }
        left = count - workgroupUniformLoad(&(*state).decided);
        round++;
    }
    finish_selection(edits, s, count, left, round, state, ctx);
    return ready;
}
