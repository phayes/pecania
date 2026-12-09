// Selection for a batch of edge flips on one mesh: from the requested
// candidates, choose a set whose quads share no vertex, in rounds, with every
// lane of one workgroup cooperating. Scratch lives in two caller-owned
// storage buffers at the bases the mesh's descriptor gives; small shared
// counts live in a `FlipState` the caller declares in workgroup memory.
//
// The mesh must be valid, as `layout` defines it; check unverified input
// first. The guarantee that selected quads share no vertex, and so that
// their flips can be applied together, holds only on a valid mesh. On an
// invalid one, selection still writes only the mesh's own scratch ranges
// and still ends within its round limit, and an edge reported with the
// invalid-topology status is one fault it happened to meet, not a check of
// the mesh.
import super::layout::{MeshWords, ClaimWords, EditWords, MeshDesc};
import super::quad::{
    FLIP_PENDING, FLIP_SELECTED, FLIP_JOINED, FLIP_LOST_CLAIM, FLIP_RETRY, FLIP_FAN_LIMIT,
    FLIP_INVALID_TOPOLOGY, JOIN_NO, JOIN_YES, JOIN_LIMIT, JOIN_INVALID, quad_of, edge_joined,
};
import nibe_gpu::workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::hash::integer::lowbias32_u32;
import nibe_gpu::collections::bitset::{bitset_word_index, bitset_test};
import nibe_gpu::collections::device::bitset::bitset_try_set;

// Words of the per-mesh result block at the start of a mesh's edit scratch.
public const FLIP_RESULT_WORDS: u32 = 16u;
// Words per candidate: its edge, then a, b, c and d.
public const FLIP_CANDIDATE_WORDS: u32 = 5u;

// Returns the claim-buffer words one mesh needs for flips: a claim word per
// vertex of capacity, then a taken bit per vertex in whole words.
public fn flip_claim_words(vertex_capacity: u32) -> u32 {
    return vertex_capacity + (vertex_capacity + 31u) / 32u;
}

// Returns the edit-buffer words one mesh needs for flips: the result block,
// then a candidate and a status word per edge of capacity.
public fn flip_edit_words(edge_capacity: u32) -> u32 {
    return FLIP_RESULT_WORDS + (FLIP_CANDIDATE_WORDS + 1u) * edge_capacity;
}

// Where one mesh's flip scratch starts, in words: `claims` and `taken` in
// the claim buffer; `results`, `candidates` and `statuses` in the edit
// buffer. The status of edge `e` is word `statuses + e`.
public struct FlipScratch {
    claims: u32,
    taken: u32,
    results: u32,
    candidates: u32,
    statuses: u32,
}

// Returns where mesh `d`'s flip scratch lies, from its claim and edit bases.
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

// Counts shared by the lanes of a workgroup running one flip batch. Declare
// one in workgroup memory and pass the same pointer to every batch function.
//
// - `candidates`: edges requested so far, in list order.
// - `decided`: candidates decided so far in this pass.
// - `selected`, `joined`, `lost`, `fan_limit`, `invalid`, `retry`: how
//   many candidates were decided each way.
// - `boundary`, `degenerate`, `bad_offers`: offers that could not be
//   requested, by status: boundary, degenerate, invalid topology.
// - `rounds`: selection rounds run in this pass.
// - `passes`, `flips_total`: passes run and flips made in this dispatch.
// - `settled`: 1 after a pass that flipped nothing and left nothing to retry.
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

// A candidate as stored: its edge and the four corners of its quad.
public struct FlipCandidate {
    edge: u32,
    corners: vec4u,
}

// Returns candidate `i` of mesh scratch `s`.
public fn flip_candidate(edits: EditWords, s: FlipScratch, i: u32) -> FlipCandidate {
    let at = s.candidates + FLIP_CANDIDATE_WORDS * i;
    return FlipCandidate(
        (*edits)[at],
        vec4((*edits)[at + 1u], (*edits)[at + 2u], (*edits)[at + 3u], (*edits)[at + 4u]),
    );
}

// Stores `c` as candidate `i` of mesh scratch `s`.
public fn set_flip_candidate(edits: EditWords, s: FlipScratch, i: u32, c: FlipCandidate) {
    let at = s.candidates + FLIP_CANDIDATE_WORDS * i;
    (*edits)[at] = c.edge;
    (*edits)[at + 1u] = c.corners.x;
    (*edits)[at + 2u] = c.corners.y;
    (*edits)[at + 3u] = c.corners.z;
    (*edits)[at + 4u] = c.corners.w;
}

// Returns the bid of `edge` under `seed`. Distinct edges always get distinct
// bids for the same seed.
public fn flip_bid(edge: u32, seed: u32) -> u32 {
    return lowbias32_u32(edge ^ seed);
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

// Selects which pending candidates of mesh `d` to flip, in up to `rounds`
// rounds; each round decides at least one. A candidate whose bid is the
// highest at all four corners runs the existing-edge check with
// `fan_limit` steps per fan: if c and d are joined it becomes
// `FLIP_JOINED`, if the check gives up `FLIP_FAN_LIMIT`, and otherwise
// `FLIP_SELECTED`, taking its corners. A candidate with a corner taken by an
// earlier round becomes `FLIP_LOST_CLAIM`. Candidates still pending when the
// rounds run out become `FLIP_RETRY`.
//
// For the same mesh, candidates, rule results and `seed`, the selected set
// is the same at any workgroup size and in any candidate order.
//
// Every lane of the workgroup must call it, in uniform control flow, with
// the same `rounds`, `seed` and `fan_limit`, after the candidates are
// listed. It contains barriers. Reads the mesh but does not write it.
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
        storageBarrier();
        left = count - workgroupUniformLoad(&(*state).decided);
        round++;
    }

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
