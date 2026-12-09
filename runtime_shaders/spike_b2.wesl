// Spike, variant B with stage 2: one workgroup flips edges of one whole
// mesh in two phases of one dispatch.
//
//   1. As in `spike_b`: each lane works alone on its own group of vertices,
//      flipping wanted edges whose four corners are all in its group.
//   2. As in `spike_a`, for the edges stage 1 can't touch: all lanes offer
//      every edge whose quad spans more than one group to the rule, select
//      wanted ones that share no vertex by bidding on a vertex claim table,
//      and flip them.
//
// A storage barrier separates the phases. Dispatch one workgroup per mesh
// along x.

import package::runtime_shaders::spike_flat::{
    INVALID, DESC_WORDS, MeshDesc, Quad, mesh_desc, quad_of, connected, flip_quad, delaunay_wants,
};
import constants::LANES;

requires unrestricted_pointer_parameters;

struct Params {
    mesh_count: u32,
    // 0 requests every edge, 1 applies the Delaunay rule.
    rule: u32,
    // Times each lane walks its edges in phase 1, stopping early after a
    // walk that flips nothing.
    sweeps: u32,
    // Varies the phase 2 priorities from batch to batch.
    seed: u32,
    max_rounds: u32,
}

@group(0) @binding(0) var<storage, read> desc: array<u32>;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ev: array<u32>;
@group(0) @binding(3) var<storage, read_write> fe: array<u32>;
@group(0) @binding(4) var<storage, read_write> ef: array<u32>;
// Each vertex's group, which is also the lane that owns it.
@group(0) @binding(5) var<storage, read> labels: array<u32>;
// Per mesh, starting at the word its descriptor gives at LANE_TABLE: a begin
// and end index for each lane; then each edge's home lane, the one whose
// list holds it, or INVALID; then the list of edges the ranges index.
@group(0) @binding(6) var<storage, read> lanes: array<u32>;
// One bid per vertex.
@group(0) @binding(7) var<storage, read_write> claims: array<atomic<u32>>;
// CAND_WORDS words per edge: each mesh's candidate list, at its edge base.
@group(0) @binding(8) var<storage, read_write> cands: array<u32>;
// STAT_WORDS words per mesh, written at the end of each batch.
@group(0) @binding(9) var<storage, read_write> stats: array<u32>;
@group(0) @binding(10) var<uniform> params: Params;

const LANE_TABLE: u32 = 6u;

// A candidate: its edge with a state in the top two bits, then a, b, c, d.
const CAND_WORDS: u32 = 5u;
const STATE_SHIFT: u32 = 30u;
const EDGE_MASK: u32 = 0x3fffffffu;
const PENDING: u32 = 0u;
const SELECTED: u32 = 1u;
const DROPPED: u32 = 2u;

// Per-mesh results: phase 1 flips, phase 2 candidates, phase 2 flips,
// candidates still undecided when the rounds ran out, candidates dropped
// because c and d were joined, candidates that lost a corner to a selected
// flip, and rounds run.
const STAT_WORDS: u32 = 8u;

const TAKEN: u32 = 0xffffffffu;

var<workgroup> lane_flips: atomic<u32>;
var<workgroup> candidates: atomic<u32>;
var<workgroup> undecided: atomic<u32>;
var<workgroup> flips: atomic<u32>;
var<workgroup> joined: atomic<u32>;
var<workgroup> lost: atomic<u32>;

fn hash(value: u32) -> u32 {
    var x = value;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// See `bid` in `spike_a`.
fn bid(edge: u32, round: u32) -> u32 {
    return ((round + 1u) << 26u) | ((hash(edge ^ params.seed) & 0x3ffu) << 16u) | edge;
}

fn wanted(d: MeshDesc, q: Quad) -> bool {
    if (params.rule == 0u) { return true; }
    return delaunay_wants(
        positions[d.vertex_base + q.a].xyz, positions[d.vertex_base + q.b].xyz,
        positions[d.vertex_base + q.c].xyz, positions[d.vertex_base + q.d].xyz,
    );
}

// Returns whether the four corners of `q` are all in group `lane`.
fn all_in(d: MeshDesc, q: Quad, lane: u32) -> bool {
    return labels[d.vertex_base + q.a] == lane && labels[d.vertex_base + q.b] == lane
        && labels[d.vertex_base + q.c] == lane && labels[d.vertex_base + q.d] == lane;
}

@compute @workgroup_size(LANES)
fn flip(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let m = group.x;
    if (m >= params.mesh_count) { return; }
    let d = mesh_desc(&desc, m);

    // Reset the claims and counters.
    for (var v = lane; v < d.vertex_count; v += LANES) {
        atomicStore(&claims[d.vertex_base + v], 0u);
    }
    if (lane == 0u) {
        atomicStore(&lane_flips, 0u);
        atomicStore(&candidates, 0u);
        atomicStore(&flips, 0u);
        atomicStore(&joined, 0u);
        atomicStore(&lost, 0u);
    }
    workgroupBarrier();

    // Phase 1: walk this lane's edges, flipping as it goes. The list was
    // made before any flip, and a phase 2 flip can since have moved one of
    // its edges out of the group, so check all four corners.
    let table = desc[m * DESC_WORDS + LANE_TABLE];
    let begin = lanes[table + 2u * lane];
    let end = lanes[table + 2u * lane + 1u];
    let home = table + 2u * LANES;
    let walk = home + d.edge_count;
    var flipped = 0u;
    var sweep = 0u;
    while (sweep < params.sweeps) {
        sweep++;
        var changed = 0u;
        for (var i = begin; i < end; i++) {
            let q = quad_of(&ev, &fe, &ef, d, lanes[walk + i]);
            if (!q.ok || !all_in(d, q, lane)) { continue; }
            if (!wanted(d, q) || connected(&ev, &fe, &ef, d, q)) { continue; }
            flip_quad(&ev, &fe, &ef, d, q);
            changed++;
        }
        flipped += changed;
        if (changed == 0u) { break; }
    }
    atomicAdd(&lane_flips, flipped);
    storageBarrier();
    workgroupBarrier();

    // Phase 2: offer every edge phase 1 could not reach to the rule, and
    // list the wanted ones. Phase 1 reaches an edge only from its home
    // lane's list, and only while its whole quad is in that lane's group.
    let list = d.edge_base * CAND_WORDS;
    for (var e = lane; e < d.edge_count; e += LANES) {
        let q = quad_of(&ev, &fe, &ef, d, e);
        if (!q.ok) { continue; }
        let owner = lanes[home + e];
        if ((owner != INVALID && all_in(d, q, owner)) || !wanted(d, q)) { continue; }
        let at = list + atomicAdd(&candidates, 1u) * CAND_WORDS;
        cands[at] = e;
        cands[at + 1u] = q.a;
        cands[at + 2u] = q.b;
        cands[at + 3u] = q.c;
        cands[at + 4u] = q.d;
    }
    storageBarrier();
    workgroupBarrier();
    let count = workgroupUniformLoad(&candidates);

    // Select a set of candidates that share no vertex.
    var rounds = 0u;
    var left = count;
    while (left != 0u && rounds < params.max_rounds) {
        if (lane == 0u) { atomicStore(&undecided, 0u); }
        workgroupBarrier();

        // Candidates next to a selected flip lose; the others bid.
        for (var i = lane; i < count; i += LANES) {
            let at = list + i * CAND_WORDS;
            let edge = cands[at];
            if ((edge >> STATE_SHIFT) != PENDING) { continue; }
            var taken = false;
            for (var k = 1u; k < 5u; k++) {
                taken = taken || atomicLoad(&claims[d.vertex_base + cands[at + k]]) == TAKEN;
            }
            if (taken) {
                cands[at] = edge | (DROPPED << STATE_SHIFT);
                atomicAdd(&lost, 1u);
                continue;
            }
            let mine = bid(edge, rounds);
            for (var k = 1u; k < 5u; k++) {
                atomicMax(&claims[d.vertex_base + cands[at + k]], mine);
            }
        }
        storageBarrier();

        // A candidate with the highest bid at all four corners takes them,
        // unless its new edge already exists.
        for (var i = lane; i < count; i += LANES) {
            let at = list + i * CAND_WORDS;
            let edge = cands[at];
            if ((edge >> STATE_SHIFT) != PENDING) { continue; }
            let mine = bid(edge, rounds);
            var won = true;
            for (var k = 1u; k < 5u; k++) {
                won = won && atomicLoad(&claims[d.vertex_base + cands[at + k]]) == mine;
            }
            if (!won) {
                atomicAdd(&undecided, 1u);
                continue;
            }
            let q = quad_of(&ev, &fe, &ef, d, edge);
            if (connected(&ev, &fe, &ef, d, q)) {
                cands[at] = edge | (DROPPED << STATE_SHIFT);
                atomicAdd(&joined, 1u);
                continue;
            }
            cands[at] = edge | (SELECTED << STATE_SHIFT);
            for (var k = 1u; k < 5u; k++) {
                atomicStore(&claims[d.vertex_base + cands[at + k]], TAKEN);
            }
        }
        storageBarrier();
        workgroupBarrier();
        left = workgroupUniformLoad(&undecided);
        rounds++;
    }

    // Flip the selected candidates.
    for (var i = lane; i < count; i += LANES) {
        let edge = cands[list + i * CAND_WORDS];
        if ((edge >> STATE_SHIFT) != SELECTED) { continue; }
        flip_quad(&ev, &fe, &ef, d, quad_of(&ev, &fe, &ef, d, edge & EDGE_MASK));
        atomicAdd(&flips, 1u);
    }
    workgroupBarrier();
    if (lane == 0u) {
        let at = m * STAT_WORDS;
        stats[at] = atomicLoad(&lane_flips);
        stats[at + 1u] = count;
        stats[at + 2u] = atomicLoad(&flips);
        stats[at + 3u] = left;
        stats[at + 4u] = atomicLoad(&joined);
        stats[at + 5u] = atomicLoad(&lost);
        stats[at + 6u] = rounds;
    }
}
