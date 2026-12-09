// Benchmark variant of `flat_flip` (P1.7): each selection round clears only
// the claims at pending candidates' corners, instead of every vertex's claim.
// Bindings, rules and everything else are `flat_flip`'s, so its output must
// equal `flat_flip`'s for the same input and parameters.
public import nibe_gpu::workgroup::context::WORKGROUP_SIZE;
import nibe_gpu::workgroup::context::WorkgroupContext;
import nibe_gpu::collections::bitset::{bitset_word_index, bitset_test};
import nibe_gpu::collections::device::bitset::bitset_try_set;
import package::shaders::flat::layout::{MeshWords, ClaimWords, EditWords, MeshDesc, mesh_desc};
import package::shaders::flat::quad::{
    FLIP_PENDING, FLIP_SELECTED, FLIP_JOINED, FLIP_LOST_CLAIM, FLIP_RETRY, FLIP_FAN_LIMIT,
    FLIP_INVALID_TOPOLOGY, JOIN_NO, JOIN_YES, JOIN_LIMIT, JOIN_INVALID, quad_of, edge_joined,
};
import package::shaders::flat::select::{FlipState, FlipScratch, flip_scratch, flip_candidate, flip_bid};
import package::shaders::flat::batch::{
    flip_begin, flip_offer, flip_request, flip_apply, flip_settled, flip_end,
};
import package::runtime_shaders::flat_flip::{mesh, claims, edits, params, state, wanted, count_valence};

// `any_taken` and `holds_all` as in `shaders/flat/select.wesl`.
fn any_taken(claim_words: ClaimWords, s: FlipScratch, corners: vec4u) -> bool {
    var taken = false;
    for (var k = 0u; k < 4u; k++) {
        let word = atomicLoad(&(*claim_words)[bitset_word_index(s.taken, corners[k])]);
        taken = taken || bitset_test(word, corners[k]);
    }
    return taken;
}

fn holds_all(claim_words: ClaimWords, s: FlipScratch, corners: vec4u, bid: u32) -> bool {
    var held = true;
    for (var k = 0u; k < 4u; k++) {
        held = held && atomicLoad(&(*claim_words)[s.claims + corners[k]]) == bid;
    }
    return held;
}

// `flip_select` from `shaders/flat/select.wesl`, except for the clear at the
// start of each round.
fn flip_select_pending(
    mesh_words: MeshWords,
    claim_words: ClaimWords,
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
        // Clear the claims at the corners of pending candidates only. Bids
        // are read back only at those corners.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let c = flip_candidate(edit_words, s, i);
            if (*edit_words)[s.statuses + c.edge] == FLIP_PENDING {
                for (var k = 0u; k < 4u; k++) {
                    atomicStore(&(*claim_words)[s.claims + c.corners[k]], 0u);
                }
            }
        }
        storageBarrier();

        // A candidate next to a taken corner loses; the others bid.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let c = flip_candidate(edit_words, s, i);
            if (*edit_words)[s.statuses + c.edge] != FLIP_PENDING {
                continue;
            }
            if any_taken(claim_words, s, c.corners) {
                (*edit_words)[s.statuses + c.edge] = FLIP_LOST_CLAIM;
                atomicAdd(&(*shared_state).lost, 1u);
                atomicAdd(&(*shared_state).decided, 1u);
                continue;
            }
            let bid = flip_bid(c.edge, seed);
            for (var k = 0u; k < 4u; k++) {
                atomicMax(&(*claim_words)[s.claims + c.corners[k]], bid);
            }
        }
        storageBarrier();

        // A candidate holding all four corners is decided by the existing-
        // edge check, and takes its corners if selected.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let c = flip_candidate(edit_words, s, i);
            if (*edit_words)[s.statuses + c.edge] != FLIP_PENDING
                || !holds_all(claim_words, s, c.corners, flip_bid(c.edge, seed)) {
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
                    bitset_try_set(claim_words, s.taken, c.corners[k]);
                }
            }
            (*edit_words)[s.statuses + c.edge] = status;
            atomicAdd(&(*shared_state).decided, 1u);
        }
        storageBarrier();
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

// `flat_flip`'s entry point, calling `flip_select_pending`.
@compute @workgroup_size(WORKGROUP_SIZE)
fn flip(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= params.mesh_count {
        return;
    }
    let d = mesh_desc(&mesh, group.x);
    let s = flip_scratch(d);
    for (var pass_index = 0u; pass_index < params.passes; pass_index++) {
        flip_begin(&claims, &edits, d, s, pass_index, &state, ctx);
        if params.rule == 2u {
            count_valence(d, ctx);
        }
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            let offer = flip_offer(&mesh, d, e);
            flip_request(&edits, s, offer, offer.ok && wanted(d, offer), &state);
        }
        flip_select_pending(&mesh, &claims, &edits, d, s, params.rounds, params.seed, params.fan_limit, &state, ctx);
        flip_apply(&mesh, &edits, d, s, &state, ctx);
        if flip_settled(&state) {
            break;
        }
    }
    flip_end(&edits, s, &state, ctx);
}
