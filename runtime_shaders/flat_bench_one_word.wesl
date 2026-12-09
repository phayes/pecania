// Benchmark variant of `flat_flip` (P1.7): a candidate is one word, its
// edge, instead of five; selection and apply re-read the quad's corners from
// the mesh when they need them. Each mesh's edit scratch is the result
// block, then one candidate word per edge of capacity, then one status word
// per edge of capacity: `16 + 2 * edge_capacity` words at the descriptor's
// `edit_base`. Bindings and rules are `flat_flip`'s; for the same input and
// parameters its relations, statuses and results must equal `flat_flip`'s.
public import nibe_gpu::workgroup::context::WORKGROUP_SIZE;
import nibe_gpu::workgroup::context::WorkgroupContext;
import nibe_gpu::collections::bitset::{bitset_word_index, bitset_test};
import nibe_gpu::collections::device::bitset::bitset_try_set;
import package::shaders::flat::layout::{MeshWords, ClaimWords, EditWords, MeshDesc, mesh_desc};
import package::shaders::flat::quad::{
    Quad, FLIP_PENDING, FLIP_SELECTED, FLIP_JOINED, FLIP_LOST_CLAIM, FLIP_RETRY, FLIP_FAN_LIMIT,
    FLIP_INVALID_TOPOLOGY, FLIP_BOUNDARY, FLIP_DEGENERATE, JOIN_NO, JOIN_YES, JOIN_LIMIT,
    JOIN_INVALID, quad_of, edge_joined,
};
import package::shaders::flat::select::{FLIP_RESULT_WORDS, FlipState, FlipScratch, flip_bid};
import package::shaders::flat::batch::{
    flip_begin, flip_offer, flip_apply_one, flip_applied, flip_settled, flip_end,
};
import package::runtime_shaders::flat_flip::{mesh, claims, edits, params, state, wanted, count_valence};

// Where mesh `d`'s scratch lies with one-word candidates.
fn one_word_scratch(d: MeshDesc) -> FlipScratch {
    let candidates = d.edit_base + FLIP_RESULT_WORDS;
    return FlipScratch(
        d.claim_base,
        d.claim_base + d.vertex_capacity,
        d.edit_base,
        candidates,
        candidates + d.edge_capacity,
    );
}

// The four corners of the quad of `edge`, which must be ok.
fn corners_of(mesh_words: MeshWords, d: MeshDesc, edge: u32) -> vec4u {
    let q = quad_of(mesh_words, d, edge);
    return vec4(q.a, q.b, q.c, q.d);
}

// `flip_request` from `shaders/flat/batch.wesl`, storing only the edge.
fn request_one_word(
    edit_words: EditWords,
    s: FlipScratch,
    offer: Quad,
    wanted_flip: bool,
    shared_state: ptr<workgroup, FlipState>,
) {
    if !offer.ok {
        (*edit_words)[s.statuses + offer.edge] = offer.status;
        if offer.status == FLIP_BOUNDARY {
            atomicAdd(&(*shared_state).boundary, 1u);
        } else if offer.status == FLIP_DEGENERATE {
            atomicAdd(&(*shared_state).degenerate, 1u);
        } else {
            atomicAdd(&(*shared_state).bad_offers, 1u);
        }
        return;
    }
    if !wanted_flip {
        return;
    }
    let i = atomicAdd(&(*shared_state).candidates, 1u);
    (*edit_words)[s.candidates + i] = offer.edge;
    (*edit_words)[s.statuses + offer.edge] = FLIP_PENDING;
}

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

// `flip_select` from `shaders/flat/select.wesl`, reading one-word candidates
// and the corners of pending ones from the mesh.
fn select_one_word(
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
        // Clear every claim.
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            atomicStore(&(*claim_words)[s.claims + v], 0u);
        }
        storageBarrier();

        // A candidate next to a taken corner loses; the others bid.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let edge = (*edit_words)[s.candidates + i];
            if (*edit_words)[s.statuses + edge] != FLIP_PENDING {
                continue;
            }
            let corners = corners_of(mesh_words, d, edge);
            if any_taken(claim_words, s, corners) {
                (*edit_words)[s.statuses + edge] = FLIP_LOST_CLAIM;
                atomicAdd(&(*shared_state).lost, 1u);
                atomicAdd(&(*shared_state).decided, 1u);
                continue;
            }
            let bid = flip_bid(edge, seed);
            for (var k = 0u; k < 4u; k++) {
                atomicMax(&(*claim_words)[s.claims + corners[k]], bid);
            }
        }
        storageBarrier();

        // A candidate holding all four corners is decided by the existing-
        // edge check, and takes its corners if selected.
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            let edge = (*edit_words)[s.candidates + i];
            if (*edit_words)[s.statuses + edge] != FLIP_PENDING {
                continue;
            }
            let q = quad_of(mesh_words, d, edge);
            let corners = vec4(q.a, q.b, q.c, q.d);
            if !holds_all(claim_words, s, corners, flip_bid(edge, seed)) {
                continue;
            }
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
                    bitset_try_set(claim_words, s.taken, corners[k]);
                }
            }
            (*edit_words)[s.statuses + edge] = status;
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
            let edge = (*edit_words)[s.candidates + i];
            if (*edit_words)[s.statuses + edge] == FLIP_PENDING {
                (*edit_words)[s.statuses + edge] = FLIP_RETRY;
                atomicAdd(&(*shared_state).retry, 1u);
            }
        }
    }
    storageBarrier();
    workgroupBarrier();
}

// `flip_apply` from `shaders/flat/batch.wesl`, reading one-word candidates.
fn apply_one_word(
    mesh_words: MeshWords,
    edit_words: EditWords,
    d: MeshDesc,
    s: FlipScratch,
    shared_state: ptr<workgroup, FlipState>,
    ctx: WorkgroupContext,
) {
    let count = workgroupUniformLoad(&(*shared_state).candidates);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let edge = (*edit_words)[s.candidates + i];
        if (*edit_words)[s.statuses + edge] == FLIP_SELECTED {
            _ = flip_apply_one(mesh_words, edit_words, d, s, quad_of(mesh_words, d, edge));
        }
    }
    flip_applied(shared_state, ctx);
}

// `flat_flip`'s entry point with one-word candidates.
@compute @workgroup_size(WORKGROUP_SIZE)
fn flip(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= params.mesh_count {
        return;
    }
    let d = mesh_desc(&mesh, group.x);
    let s = one_word_scratch(d);
    for (var pass_index = 0u; pass_index < params.passes; pass_index++) {
        flip_begin(&claims, &edits, d, s, pass_index, &state, ctx);
        if params.rule == 2u {
            count_valence(d, ctx);
        }
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            let offer = flip_offer(&mesh, d, e);
            request_one_word(&edits, s, offer, offer.ok && wanted(d, offer), &state);
        }
        select_one_word(&mesh, &claims, &edits, d, s, params.rounds, params.seed, params.fan_limit, &state, ctx);
        apply_one_word(&mesh, &edits, d, s, &state, ctx);
        if flip_settled(&state) {
            break;
        }
    }
    flip_end(&edits, s, &state, ctx);
}
