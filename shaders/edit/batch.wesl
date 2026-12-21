//! A batch of edge flips on one mesh, driven by the caller's kernel: every
//! lane of one workgroup calls these functions around the caller's own rule.
//!
//! ```wesl
//! var<workgroup> state: FlipState;
//!
//! @compute @workgroup_size(WORKGROUP_SIZE)
//! fn flip(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
//!     let checked = mesh_desc_checked(&mesh, group.x, arrayLength(&claims), arrayLength(&edits));
//!     if broadcast_u32(select(0u, 1u, checked.ok), 0u, ctx) == 0u {
//!         return;
//!     }
//!     let d = checked.desc;
//!     let s = flip_scratch(d);
//!     flip_begin(&claims, &edits, d, s, 0u, &state, ctx);
//!     for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
//!         let offer = flip_offer(&mesh, d, e);
//!         flip_request(&edits, s, offer, offer.ok && my_rule(offer), &state);
//!     }
//!     flip_select(&mesh, &claims, &edits, d, s, ROUNDS, seed, FLIP_FAN_LIMIT, &state, ctx);
//!     flip_apply(&mesh, &edits, d, s, &state, ctx);
//!     flip_end(&edits, s, &state, ctx);
//! }
//! ```
//!
//! For caller priorities, use flip_select_ranked(..., s, &keys, ROUNDS,
//! FLIP_FAN_LIMIT, &state, ctx). It takes the key table and drops the seed.
//! If it returns false, finish this batch but stop the settle loop until
//! the key table is fixed. FLIP_RETRY alone cannot diagnose a short table.
//!
//! Load the descriptor with `mesh_desc_checked`, as above, and return before
//! calling anything here when it refuses; `broadcast_u32` is Nibe's, and
//! makes lane 0's answer workgroup-uniform. A workgroup past the header's
//! mesh count is refused too. With an unchecked descriptor, dispatch one
//! workgroup per mesh and no more: a workgroup past the mesh count would
//! write its results over mesh 0's. `flip_begin`, `flip_select`,
//! `flip_apply`, `flip_applied`, `flip_settled` and `flip_end` contain
//! barriers: every lane must call them, in uniform control flow, in this
//! order. `flip_offer`, `flip_request`, `flip_selected` and `flip_apply_one`
//! are per lane.
//!
//! A dispatch applies what it selected and marks requests it could not decide
//! `FLIP_RETRY`; nothing but the mesh carries over to the next dispatch, which
//! asks the rule again. Scratch need not be cleared between dispatches.
//!
//! Input contract. The layout and every mesh in it must be valid, as
//! `layout` defines them; check unverified input once before the first
//! batch. A batch on a valid mesh leaves a valid mesh, so later batches
//! need no check unless the caller's own code wrote the mesh words. On an
//! invalid mesh whose descriptor `mesh_desc_checked` accepted, and whose
//! ranges overlap no other mesh's, a batch still writes only that mesh's
//! rows and scratch ranges and still ends, but the mesh it leaves and the
//! results it reports are unspecified. `FLIP_RESULT_INVALID` counts the
//! faults the batch happened to meet; zero does not mean the mesh is valid.
import package::mesh::layout::{MeshWords, ClaimWords, EditWords, MeshDesc};
import package::mesh::quad::{
    Quad, FlipDelta, FLIP_NOT_REQUESTED, FLIP_PENDING, FLIP_SELECTED, FLIP_FLIPPED,
    FLIP_BOUNDARY, FLIP_DEGENERATE, quad_of, flip_quad,
};
import package::edit::select::{FlipState, FlipScratch, FlipCandidate, flip_candidate, set_flip_candidate};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

/// Steps per fan the existing-edge check takes before it gives up, for
/// callers with no reason to choose another limit.
public const FLIP_FAN_LIMIT: u32 = 4096u;

/// Words of the per-mesh result block that `flip_end` writes at
/// `FlipScratch.results`. A pass is one round of offer, select and apply; the
/// counts are those of the dispatch's last pass.
///
/// - `FLIP_RESULT_REQUESTED`: edges the rule asked to flip.
/// - `FLIP_RESULT_FLIPPED`, `_RETRY`, `_JOINED`, `_LOST`, `_FAN_LIMIT`: how
///   many requests ended each way.
/// - `FLIP_RESULT_BOUNDARY`, `_DEGENERATE`: offers that could not be
///   requested.
/// - `FLIP_RESULT_INVALID`: offers and requests that met invalid topology.
/// - `FLIP_RESULT_ROUNDS`: selection rounds run.
/// - `FLIP_RESULT_PASSES`, `_FLIPS_TOTAL`: passes run and flips made in the
///   whole dispatch.
/// - `FLIP_RESULT_CONVERGED`: 1 when the rule requested nothing.
/// - `FLIP_RESULT_SETTLED`: 1 when nothing was flipped and nothing is left to
///   retry, so another pass would change nothing. A converged pass is settled;
///   a settled one may still have requests, all rejected.
public const FLIP_RESULT_REQUESTED: u32 = 0u;
public const FLIP_RESULT_FLIPPED: u32 = 1u;
public const FLIP_RESULT_RETRY: u32 = 2u;
public const FLIP_RESULT_BOUNDARY: u32 = 3u;
public const FLIP_RESULT_DEGENERATE: u32 = 4u;
public const FLIP_RESULT_JOINED: u32 = 5u;
public const FLIP_RESULT_LOST: u32 = 6u;
public const FLIP_RESULT_FAN_LIMIT: u32 = 7u;
public const FLIP_RESULT_INVALID: u32 = 8u;
public const FLIP_RESULT_ROUNDS: u32 = 9u;
public const FLIP_RESULT_PASSES: u32 = 10u;
public const FLIP_RESULT_FLIPS_TOTAL: u32 = 11u;
public const FLIP_RESULT_CONVERGED: u32 = 12u;
public const FLIP_RESULT_SETTLED: u32 = 13u;

/// Starts pass `pass_index` of a dispatch (0 for the first) on mesh `d`:
/// marks every edge `FLIP_NOT_REQUESTED`, clears the taken bits and the
/// pass's counts, and on the first pass the dispatch's totals. Every lane
/// calls it, in uniform control flow, with the same `pass_index`. Contains
/// barriers.
public fn flip_begin(
    claims: ClaimWords,
    edits: EditWords,
    d: MeshDesc,
    s: FlipScratch,
    pass_index: u32,
    state: ptr<workgroup, FlipState>,
    ctx: WorkgroupContext,
) {
    // Statuses and taken bits.
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        (*edits)[s.statuses + e] = FLIP_NOT_REQUESTED;
    }
    for (var w = ctx.index; w < (d.vertex_count + 31u) / 32u; w += WORKGROUP_SIZE) {
        atomicStore(&(*claims)[s.taken + w], 0u);
    }

    // Counts.
    if ctx.index == 0u {
        atomicStore(&(*state).candidates, 0u);
        atomicStore(&(*state).decided, 0u);
        atomicStore(&(*state).selected, 0u);
        atomicStore(&(*state).joined, 0u);
        atomicStore(&(*state).lost, 0u);
        atomicStore(&(*state).fan_limit, 0u);
        atomicStore(&(*state).invalid, 0u);
        atomicStore(&(*state).retry, 0u);
        atomicStore(&(*state).boundary, 0u);
        atomicStore(&(*state).degenerate, 0u);
        atomicStore(&(*state).bad_offers, 0u);
        atomicStore(&(*state).rounds, 0u);
        atomicStore(&(*state).settled, 0u);
        if pass_index == 0u {
            atomicStore(&(*state).passes, 0u);
            atomicStore(&(*state).flips_total, 0u);
        }
    }
    storageBarrier();
    workgroupBarrier();
}

/// Returns the quad of edge `e` of mesh `d` for the caller's rule to judge.
/// If it is not `ok`, its status says why, and the rule need not be asked.
public fn flip_offer(mesh: MeshWords, d: MeshDesc, e: u32) -> Quad {
    return quad_of(mesh, d, e);
}

/// Records the rule's answer for `offer`, which must come from `flip_offer`
/// in this pass and name an edge no other call names: if `wanted` and the
/// offer is `ok` the edge becomes a candidate; an offer that is not `ok` gets
/// its own status whatever `wanted` is. Per lane, no barriers.
public fn flip_request(
    edits: EditWords,
    s: FlipScratch,
    offer: Quad,
    wanted: bool,
    state: ptr<workgroup, FlipState>,
) {
    // An offer that cannot be flipped.
    if !offer.ok {
        (*edits)[s.statuses + offer.edge] = offer.status;
        if offer.status == FLIP_BOUNDARY {
            atomicAdd(&(*state).boundary, 1u);
        } else if offer.status == FLIP_DEGENERATE {
            atomicAdd(&(*state).degenerate, 1u);
        } else {
            atomicAdd(&(*state).bad_offers, 1u);
        }
        return;
    }
    if !wanted {
        return;
    }

    // A request: list it as a candidate.
    let i = atomicAdd(&(*state).candidates, 1u);
    set_flip_candidate(edits, s, i, FlipCandidate(offer.edge, vec4(offer.a, offer.b, offer.c, offer.d)));
    (*edits)[s.statuses + offer.edge] = FLIP_PENDING;
}

/// Returns how many candidates this pass listed, the same in every lane.
/// Every lane calls it, in uniform control flow, after `flip_select`.
public fn flip_candidate_count(state: ptr<workgroup, FlipState>) -> u32 {
    return workgroupUniformLoad(&(*state).candidates);
}

/// Returns the quad of candidate `i` if selection chose it, with `ok` true;
/// otherwise a quad with `ok` false. The quad describes the mesh before the
/// flip, so the caller can read its old values here. Call between
/// `flip_select` and `flip_apply_one`, for `i` below the candidate count.
public fn flip_selected(mesh: MeshWords, edits: EditWords, d: MeshDesc, s: FlipScratch, i: u32) -> Quad {
    // Only a selected candidate's rows are safe to read while others flip.
    let edge = flip_candidate(edits, s, i).edge;
    if (*edits)[s.statuses + edge] != FLIP_SELECTED {
        var none: Quad;
        none.ok = false;
        none.status = FLIP_NOT_REQUESTED;
        none.edge = edge;
        return none;
    }
    return quad_of(mesh, d, edge);
}

/// Flips selected quad `q`, from `flip_selected`, marks its edge
/// `FLIP_FLIPPED`, and returns what changed. The caller may then write new
/// values for the flip's edge, two faces, four outer edges and four vertices
/// without atomics: selected flips share none of them. Per lane, no barriers.
public fn flip_apply_one(mesh: MeshWords, edits: EditWords, d: MeshDesc, s: FlipScratch, q: Quad) -> FlipDelta {
    (*edits)[s.statuses + q.edge] = FLIP_FLIPPED;
    return flip_quad(mesh, d, q);
}

/// Ends the apply step after every selected candidate has been passed to
/// `flip_apply_one`: the mesh is complete for the next pass's offers, and the
/// pass's totals are counted. Every lane calls it, in uniform control flow.
/// Contains barriers.
public fn flip_applied(state: ptr<workgroup, FlipState>, ctx: WorkgroupContext) {
    storageBarrier();
    workgroupBarrier();
    if ctx.index == 0u {
        let flipped = atomicLoad(&(*state).selected);
        atomicAdd(&(*state).passes, 1u);
        atomicAdd(&(*state).flips_total, flipped);
        atomicStore(&(*state).settled, select(0u, 1u, flipped == 0u && atomicLoad(&(*state).retry) == 0u));
    }
    workgroupBarrier();
}

/// Flips every selected candidate. Equivalent to a loop over `flip_selected`
/// and `flip_apply_one`, then `flip_applied`. Every lane calls it, in
/// uniform control flow. Contains barriers.
public fn flip_apply(
    mesh: MeshWords,
    edits: EditWords,
    d: MeshDesc,
    s: FlipScratch,
    state: ptr<workgroup, FlipState>,
    ctx: WorkgroupContext,
) {
    let count = flip_candidate_count(state);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let q = flip_selected(mesh, edits, d, s, i);
        if q.ok {
            _ = flip_apply_one(mesh, edits, d, s, q);
        }
    }
    flip_applied(state, ctx);
}

/// Returns whether the last pass flipped nothing and left nothing to retry,
/// so another pass would change nothing; the same in every lane. Every lane
/// calls it, in uniform control flow, after `flip_applied`.
public fn flip_settled(state: ptr<workgroup, FlipState>) -> bool {
    return workgroupUniformLoad(&(*state).settled) == 1u;
}

/// Writes the result block of mesh scratch `s` from the last pass. Every
/// lane calls it, in uniform control flow, after the last `flip_applied`.
/// Contains barriers.
public fn flip_end(edits: EditWords, s: FlipScratch, state: ptr<workgroup, FlipState>, ctx: WorkgroupContext) {
    workgroupBarrier();
    if ctx.index == 0u {
        let requested = atomicLoad(&(*state).candidates);
        let words = array(
            requested,
            atomicLoad(&(*state).selected),
            atomicLoad(&(*state).retry),
            atomicLoad(&(*state).boundary),
            atomicLoad(&(*state).degenerate),
            atomicLoad(&(*state).joined),
            atomicLoad(&(*state).lost),
            atomicLoad(&(*state).fan_limit),
            atomicLoad(&(*state).bad_offers) + atomicLoad(&(*state).invalid),
            atomicLoad(&(*state).rounds),
            atomicLoad(&(*state).passes),
            atomicLoad(&(*state).flips_total),
            select(0u, 1u, requested == 0u),
            atomicLoad(&(*state).settled),
            0u,
            0u,
        );
        for (var w = 0u; w < 16u; w++) {
            (*edits)[s.results + w] = words[w];
        }
    }
    storageBarrier();
}
