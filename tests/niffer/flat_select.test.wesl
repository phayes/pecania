// Checks flip selection on fixed footprints: candidates listed by hand on a
// small mesh, decided by `flip_select` with every lane cooperating, at each
// workgroup size.
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::layout::{mesh_desc, flip_claim_words, flip_edit_words};
import mopmesh::workgroup::quad::{
    FLIP_PENDING, FLIP_SELECTED, FLIP_JOINED, FLIP_LOST_CLAIM, FLIP_RETRY, quad_of,
};
import mopmesh::workgroup::select::{
    FlipState, FlipCandidate, FlipScratch, flip_scratch, flip_bid, flip_select,
    set_flip_candidate,
};
import package::flat_support::{build_mesh, find_edge, grid_triangles};

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage, read_write> tris: array<u32>;
@group(1) @binding(2) var<storage, read_write> claims: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> edits: array<u32>;

var<workgroup> state: FlipState;

// The bid that no other bid beats.
const MAX_BID_INPUT: u32 = 0xd5f9efc4u;

// A 5 x 5 vertex grid; its 25 vertices' taken bits share one word.
fn grid5(lane: u32) {
    if lane == 0u {
        build_mesh(&mesh, &tris, grid_triangles(&tris, 5u), 25u);
    }
}

// A 4 x 4 vertex grid with vertex 16 inserted into triangle (0, 1, 4), so
// vertex 16 has three edges and flipping any of them would duplicate one.
fn grid4_with_valence3(lane: u32) {
    if lane == 0u {
        let faces = grid_triangles(&tris, 4u);
        let extra = array(0u, 1u, 16u, 1u, 4u, 16u, 4u, 0u, 16u);
        for (var i = 0u; i < 3u; i++) { tris[i] = extra[i]; }
        for (var i = 3u; i < 9u; i++) { tris[3u * faces + i - 3u] = extra[i]; }
        build_mesh(&mesh, &tris, faces + 2u, 17u);
    }
}

// Clears the shared counts; every lane calls it.
fn reset_state(lane: u32) {
    if lane == 0u {
        atomicStore(&state.candidates, 0u);
        atomicStore(&state.decided, 0u);
        atomicStore(&state.selected, 0u);
        atomicStore(&state.joined, 0u);
        atomicStore(&state.lost, 0u);
        atomicStore(&state.fan_limit, 0u);
        atomicStore(&state.invalid, 0u);
        atomicStore(&state.retry, 0u);
        atomicStore(&state.boundary, 0u);
        atomicStore(&state.degenerate, 0u);
        atomicStore(&state.bad_offers, 0u);
        atomicStore(&state.rounds, 0u);
    }
    workgroupBarrier();
}

// Lists edge `e` as a pending candidate. Call from one lane.
fn list(s: FlipScratch, e: u32) {
    let q = quad_of(&mesh, mesh_desc(&mesh, 0u), e);
    let i = atomicAdd(&state.candidates, 1u);
    set_flip_candidate(&edits, s, i, FlipCandidate(e, vec4(q.a, q.b, q.c, q.d)));
    edits[s.statuses + e] = FLIP_PENDING;
}

// Clears mesh 0's taken bits. Call from one lane.
fn clear_taken(s: FlipScratch, words: u32) {
    for (var w = 0u; w < words; w++) {
        atomicStore(&claims[s.taken + w], 0u);
    }
}

// Returns the smallest seed under which edge `high` outbids edge `low`.
fn seed_favouring(high: u32, low: u32) -> u32 {
    var seed = 0u;
    while flip_bid(high, seed) < flip_bid(low, seed) {
        seed++;
    }
    return seed;
}

// Lists two candidates sharing corners 1 and 6, the first favoured, and
// selects with `rounds`. Returns their statuses, the rounds run and the
// selected and lost counts.
fn conflict(ctx: WorkgroupContext, rounds: u32) -> array<u32, 5> {
    reset_state(ctx.index);
    let d = mesh_desc(&mesh, 0u);
    let s = flip_scratch(d);
    let first = find_edge(&mesh, 1u, 5u);
    let second = find_edge(&mesh, 2u, 6u);
    if ctx.index == 0u {
        clear_taken(s, 1u);
        list(s, second);
        list(s, first);
    }
    flip_select(&mesh, &claims, &edits, d, s, rounds, seed_favouring(first, second), 64u, &state, ctx);
    return array(
        edits[s.statuses + first], edits[s.statuses + second], atomicLoad(&state.rounds),
        atomicLoad(&state.selected), atomicLoad(&state.lost),
    );
}

// The higher bid takes the shared corners in round one; the other loses in
// round two.
@buffer(mesh, 640u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@buffer(claims, 32u, 0u)
@buffer(edits, 640u, 0u)
@setup(grid5)
@expects(array<u32, 5>(10u, 5u, 2u, 1u, 1u))
fn test_conflict_goes_to_the_higher_bid(ctx: WorkgroupContext) -> array<u32, 5> {
    return conflict(ctx, 8u);
}

// With one round, the loser is still undecided and must retry.
@buffer(mesh, 640u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@buffer(claims, 32u, 0u)
@buffer(edits, 640u, 0u)
@setup(grid5)
@expects(array<u32, 5>(10u, 6u, 1u, 1u, 0u))
fn test_rounds_running_out_leave_retries(ctx: WorkgroupContext) -> array<u32, 5> {
    return conflict(ctx, 1u);
}

// A candidate whose new edge exists wins its corners but takes none, so a
// lower bid sharing them is selected in the next round.
@buffer(mesh, 640u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@buffer(claims, 32u, 0u)
@buffer(edits, 512u, 0u)
@setup(grid4_with_valence3)
@expects(array<u32, 5>(4u, 10u, 2u, 65586u, 1u))
fn test_joined_candidate_releases_its_corners(ctx: WorkgroupContext) -> array<u32, 5> {
    reset_state(ctx.index);
    let d = mesh_desc(&mesh, 0u);
    let s = flip_scratch(d);
    let joined = find_edge(&mesh, 1u, 16u);
    let other = find_edge(&mesh, 1u, 4u);
    if ctx.index == 0u {
        clear_taken(s, 1u);
        list(s, joined);
        list(s, other);
    }
    flip_select(&mesh, &claims, &edits, d, s, 8u, seed_favouring(joined, other), 64u, &state, ctx);
    return array(
        edits[s.statuses + joined], edits[s.statuses + other], atomicLoad(&state.rounds),
        atomicLoad(&claims[s.taken]), atomicLoad(&state.joined),
    );
}

// Two flips selected in one round set taken bits in the same word, and a
// third candidate next to one of them loses. Returns the three statuses and
// the taken word.
fn shared_word(ctx: WorkgroupContext) -> array<u32, 4> {
    reset_state(ctx.index);
    let d = mesh_desc(&mesh, 0u);
    let s = flip_scratch(d);
    let first = find_edge(&mesh, 1u, 5u);
    let far = find_edge(&mesh, 19u, 23u);
    let near = find_edge(&mesh, 2u, 6u);
    if ctx.index == 0u {
        clear_taken(s, 1u);
        list(s, near);
        list(s, far);
        list(s, first);
    }
    flip_select(&mesh, &claims, &edits, d, s, 8u, seed_favouring(first, near), 64u, &state, ctx);
    return array(
        edits[s.statuses + first], edits[s.statuses + far], edits[s.statuses + near],
        atomicLoad(&claims[s.taken]),
    );
}

@buffer(mesh, 640u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@buffer(claims, 32u, 0u)
@buffer(edits, 640u, 0u)
@setup(grid5)
@expects(array<u32, 4>(10u, 10u, 5u, 25952355u))
fn test_taken_bits_share_a_word(ctx: WorkgroupContext) -> array<u32, 4> {
    return shared_word(ctx);
}

// Claims start as garbage and the result is the same: every round clears
// them first.
@buffer(mesh, 640u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@buffer(claims, 32u, 0xfeedfaceu)
@buffer(edits, 640u, 0xa5a5a5a5u)
@setup(grid5)
@expects(array<u32, 4>(10u, 10u, 5u, 25952355u))
fn test_dirty_claims_change_nothing(ctx: WorkgroupContext) -> array<u32, 4> {
    return shared_word(ctx);
}

// Bids at both ends of the range: the maximum bid beats its neighbour, a
// zero bid loses to its neighbour, and a zero bid with no rival is
// selected.
@buffer(mesh, 640u, 0xffffffffu)
@buffer(tris, 128u, 0u)
@buffer(claims, 32u, 0u)
@buffer(edits, 640u, 0u)
@setup(grid5)
@expects(array<u32, 5>(10u, 5u, 5u, 10u, 10u))
fn test_zero_and_maximum_bids(ctx: WorkgroupContext) -> array<u32, 5> {
    let d = mesh_desc(&mesh, 0u);
    let s = flip_scratch(d);
    let a = find_edge(&mesh, 1u, 5u);
    let b = find_edge(&mesh, 2u, 6u);
    var out: array<u32, 5>;

    // Edge a bids the maximum.
    reset_state(ctx.index);
    if ctx.index == 0u {
        clear_taken(s, 1u);
        list(s, a);
        list(s, b);
    }
    flip_select(&mesh, &claims, &edits, d, s, 8u, a ^ MAX_BID_INPUT, 64u, &state, ctx);
    out[0] = edits[s.statuses + a];
    out[1] = edits[s.statuses + b];
    workgroupBarrier();

    // Edge a bids zero.
    reset_state(ctx.index);
    if ctx.index == 0u {
        clear_taken(s, 1u);
        list(s, a);
        list(s, b);
    }
    flip_select(&mesh, &claims, &edits, d, s, 8u, a, 64u, &state, ctx);
    out[2] = edits[s.statuses + a];
    out[3] = edits[s.statuses + b];
    workgroupBarrier();

    // Edge a bids zero alone.
    reset_state(ctx.index);
    if ctx.index == 0u {
        clear_taken(s, 1u);
        list(s, a);
    }
    flip_select(&mesh, &claims, &edits, d, s, 8u, a, 64u, &state, ctx);
    out[4] = edits[s.statuses + a];
    return out;
}

// The scratch sizes match the Rust builder's.
@expects(array<u32, 4>(26u, 18u, 592u, 16u))
fn test_scratch_sizes() -> array<u32, 4> {
    return array(flip_claim_words(25u), flip_claim_words(17u), flip_edit_words(96u), flip_edit_words(0u));
}
