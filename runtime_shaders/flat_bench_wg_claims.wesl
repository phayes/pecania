// Benchmark variant of `flat_flip` (P1.7): each workgroup keeps its mesh's
// claim words and taken bits in workgroup memory instead of the claim
// buffer, at the same offsets from 0 that the library uses from
// `claim_base`. `constants::CLAIM_WORDS` sizes the array and must be at least
// `flip_claim_words(vertex_capacity)` for every mesh. The claim buffer stays
// bound but unused. Barriers that ordered only claims become workgroup
// barriers. Bindings and rules are `flat_flip`'s; for the same input and
// parameters its relations, statuses and results must equal `flat_flip`'s.
public import nibe_gpu::workgroup::context::WORKGROUP_SIZE;
import nibe_gpu::workgroup::context::WorkgroupContext;
import nibe_gpu::collections::bitset::{bitset_word_index, bitset_mask, bitset_test};
import package::shaders::flat::layout::{MeshWords, EditWords, MeshDesc, mesh_desc};
import package::shaders::flat::quad::{
    FLIP_NOT_REQUESTED, FLIP_PENDING, FLIP_SELECTED, FLIP_JOINED, FLIP_LOST_CLAIM, FLIP_RETRY,
    FLIP_FAN_LIMIT, FLIP_INVALID_TOPOLOGY, JOIN_NO, JOIN_YES, JOIN_LIMIT, JOIN_INVALID, quad_of,
    edge_joined,
};
import package::shaders::flat::select::{FLIP_RESULT_WORDS, FlipState, FlipScratch, flip_candidate, flip_bid};
import package::shaders::flat::batch::{flip_offer, flip_request, flip_apply, flip_settled, flip_end};
import package::runtime_shaders::flat_flip::{mesh, edits, params, state, wanted, count_valence};
import constants::CLAIM_WORDS;

var<workgroup> wg_claims: array<atomic<u32>, CLAIM_WORDS>;

// Where mesh `d`'s scratch lies: claims from word 0 of `wg_claims`, then
// taken bits; edit scratch as in the library.
fn wg_scratch(d: MeshDesc) -> FlipScratch {
    let candidates = d.edit_base + FLIP_RESULT_WORDS;
    return FlipScratch(
        0u,
        d.vertex_capacity,
        d.edit_base,
        candidates,
        candidates + 5u * d.edge_capacity,
    );
}

// `flip_begin` from `shaders/flat/batch.wesl`, clearing the taken bits in
// workgroup memory.
fn begin_wg(
    edit_words: EditWords,
    d: MeshDesc,
    s: FlipScratch,
    pass_index: u32,
    shared_state: ptr<workgroup, FlipState>,
    ctx: WorkgroupContext,
) {
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        (*edit_words)[s.statuses + e] = FLIP_NOT_REQUESTED;
    }
    for (var w = ctx.index; w < (d.vertex_count + 31u) / 32u; w += WORKGROUP_SIZE) {
        atomicStore(&wg_claims[s.taken + w], 0u);
    }
    if ctx.index == 0u {
        atomicStore(&(*shared_state).candidates, 0u);
        atomicStore(&(*shared_state).decided, 0u);
        atomicStore(&(*shared_state).selected, 0u);
        atomicStore(&(*shared_state).joined, 0u);
        atomicStore(&(*shared_state).lost, 0u);
        atomicStore(&(*shared_state).fan_limit, 0u);
        atomicStore(&(*shared_state).invalid, 0u);
        atomicStore(&(*shared_state).retry, 0u);
        atomicStore(&(*shared_state).boundary, 0u);
        atomicStore(&(*shared_state).degenerate, 0u);
        atomicStore(&(*shared_state).bad_offers, 0u);
        atomicStore(&(*shared_state).rounds, 0u);
        atomicStore(&(*shared_state).settled, 0u);
        if pass_index == 0u {
            atomicStore(&(*shared_state).passes, 0u);
            atomicStore(&(*shared_state).flips_total, 0u);
        }
    }
    storageBarrier();
    workgroupBarrier();
}

// `any_taken` and `holds_all` from `shaders/flat/select.wesl`, on
// `wg_claims`.
fn any_taken(s: FlipScratch, corners: vec4u) -> bool {
    var taken = false;
    for (var k = 0u; k < 4u; k++) {
        let word = atomicLoad(&wg_claims[bitset_word_index(s.taken, corners[k])]);
        taken = taken || bitset_test(word, corners[k]);
    }
    return taken;
}

fn holds_all(s: FlipScratch, corners: vec4u, bid: u32) -> bool {
    var held = true;
    for (var k = 0u; k < 4u; k++) {
        held = held && atomicLoad(&wg_claims[s.claims + corners[k]]) == bid;
    }
    return held;
}

// `flip_select` from `shaders/flat/select.wesl`, with claims and taken bits
// in `wg_claims`.
fn select_wg(
    mesh_words: MeshWords,
    edit_words: EditWords,
    d: MeshDesc,
    s: FlipScratch,
    rounds: u32,
    seed: u32,
    fan_limit: u32,
    shared_state: ptr<workgroup, FlipState>,
    ctx: WorkgroupContext,
) {
    storageBarrier();
    let count = workgroupUniformLoad(&(*shared_state).candidates);
    var left = count - workgroupUniformLoad(&(*shared_state).decided);
    var round = 0u;
    while left != 0u && round < rounds {
        // Clear every claim.
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            atomicStore(&wg_claims[s.claims + v], 0u);
        }
        workgroupBarrier();

        // A candidate next to a taken corner loses; the others bid. A
        // candidate's status is read and written only by the lane that
        // handles it, until the barriers that end the round.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let c = flip_candidate(edit_words, s, i);
            if (*edit_words)[s.statuses + c.edge] != FLIP_PENDING {
                continue;
            }
            if any_taken(s, c.corners) {
                (*edit_words)[s.statuses + c.edge] = FLIP_LOST_CLAIM;
                atomicAdd(&(*shared_state).lost, 1u);
                atomicAdd(&(*shared_state).decided, 1u);
                continue;
            }
            let bid = flip_bid(c.edge, seed);
            for (var k = 0u; k < 4u; k++) {
                atomicMax(&wg_claims[s.claims + c.corners[k]], bid);
            }
        }
        workgroupBarrier();

        // A candidate holding all four corners is decided by the existing-
        // edge check, and takes its corners if selected.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let c = flip_candidate(edit_words, s, i);
            if (*edit_words)[s.statuses + c.edge] != FLIP_PENDING
                || !holds_all(s, c.corners, flip_bid(c.edge, seed)) {
                continue;
            }
            let q = quad_of(mesh_words, d, c.edge);
            var answer = JOIN_INVALID;
            if q.ok {
                answer = edge_joined(mesh_words, d, q, fan_limit);
            }
            var status = FLIP_SELECTED;
            if answer == JOIN_YES {
                status = FLIP_JOINED;
                atomicAdd(&(*shared_state).joined, 1u);
            } else if answer == JOIN_LIMIT {
                status = FLIP_FAN_LIMIT;
                atomicAdd(&(*shared_state).fan_limit, 1u);
            } else if answer != JOIN_NO {
                status = FLIP_INVALID_TOPOLOGY;
                atomicAdd(&(*shared_state).invalid, 1u);
            } else {
                atomicAdd(&(*shared_state).selected, 1u);
                for (var k = 0u; k < 4u; k++) {
                    atomicOr(&wg_claims[bitset_word_index(s.taken, c.corners[k])], bitset_mask(c.corners[k]));
                }
            }
            (*edit_words)[s.statuses + c.edge] = status;
            atomicAdd(&(*shared_state).decided, 1u);
        }
        left = count - workgroupUniformLoad(&(*shared_state).decided);
        round++;
    }

    // Record the rounds, and turn what is still pending into retries.
    if ctx.index == 0u {
        atomicStore(&(*shared_state).rounds, round);
    }
    if left != 0u {
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let edge = flip_candidate(edit_words, s, i).edge;
            if (*edit_words)[s.statuses + edge] == FLIP_PENDING {
                (*edit_words)[s.statuses + edge] = FLIP_RETRY;
                atomicAdd(&(*shared_state).retry, 1u);
            }
        }
    }
    storageBarrier();
    workgroupBarrier();
}

// `flat_flip`'s entry point with claims in workgroup memory.
@compute @workgroup_size(WORKGROUP_SIZE)
fn flip(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= params.mesh_count {
        return;
    }
    let d = mesh_desc(&mesh, group.x);
    let s = wg_scratch(d);
    for (var pass_index = 0u; pass_index < params.passes; pass_index++) {
        begin_wg(&edits, d, s, pass_index, &state, ctx);
        if params.rule == 2u {
            count_valence(d, ctx);
        }
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            let offer = flip_offer(&mesh, d, e);
            flip_request(&edits, s, offer, offer.ok && wanted(d, offer), &state);
        }
        select_wg(&mesh, &edits, d, s, params.rounds, params.seed, params.fan_limit, &state, ctx);
        flip_apply(&mesh, &edits, d, s, &state, ctx);
        if flip_settled(&state) {
            break;
        }
    }
    flip_end(&edits, s, &state, ctx);
}
