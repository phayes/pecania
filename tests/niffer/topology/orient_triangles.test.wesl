// Use one workgroup to check the output rows, flip flags and report after all eight dispatch
// steps. The Rust tests also exercise multiple workgroups on larger meshes.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::{SCRATCH_SIZE, scratch_acquire, scratch_release};
import pecania::topology::edge_ring::{EDGES_READY, EdgeReport};
import pecania::topology::orient_triangles::{
    ORIENT_BEGIN, ORIENT_FINISH, ORIENT_INPUT, ORIENT_READY, ORIENT_SCRATCH, ORIENT_SHORTEN,
    ORIENT_VOTE, ORIENT_WRITE, OrientStep, orient_triangles_step,
};

const NONE = 0xffffffffu;

@group(1) @binding(0) var<storage, read> triangles: array<u32>;
@group(1) @binding(1) var<storage, read> ring: array<u32>;
@group(1) @binding(2) var<storage, read_write> parents: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> votes: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> oriented: array<u32>;
@group(1) @binding(5) var<storage, read_write> flips: array<u32>;
@group(1) @binding(6) var<storage, read_write> report: array<atomic<u32>>;
@group(1) @binding(7) var<storage, read_write> triangles_out: array<u32>;
@group(1) @binding(8) var<storage, read_write> ring_out: array<u32>;

// Simulate each workgroup in turn so even one lane can cover the whole list. Visit higher
// group IDs first to exercise long chains. Set `held` to the stage that should have no scratch
// space available, or NONE to leave scratch available throughout.
fn orient(faces: u32, edges: u32, held: u32, ctx: WorkgroupContext) {
    let ring_report = EdgeReport(edges, 0u, 0u, 0u, 0u, 0u, 9u, NONE);
    let groups = vec3u((3u * faces + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE, 1u, 1u);
    for (var action = ORIENT_BEGIN; action <= ORIENT_FINISH; action++) {
        let taken = scratch_acquire(select(0u, SCRATCH_SIZE, action == held), ctx);
        let rounds = select(1u, 3u, action == ORIENT_SHORTEN);
        for (var round = 0u; round < rounds; round++) {
            for (var group = 0u; group < groups.x; group++) {
                orient_triangles_step(OrientStep(action, faces, vec2u()), &triangles, &ring,
                    ring_report, &parents, &votes, &oriented, &flips, &report,
                    vec3u(groups.x - 1u - group, 0u, 0u), groups, ctx);
                storageBarrier();
            }
        }
        scratch_release(taken, ctx);
    }
}

fn differs(word: u32, want: u32) -> u32 { return u32(word != want); }

// Only row 0 needs a flip to match rows 1 and 2. Row 3 is empty and row 4 stands alone.
@buffer(triangles, array(1u, 0u, 2u, 2u, 1u, 3u, 2u, 3u, 4u,
                         0xffffffffu, 0xffffffffu, 0xffffffffu, 5u, 6u, 7u))
@buffer(ring, array(0u, 1u, 3u, 2u, 4u, 6u, 5u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u))
@buffer(parents, 10u, 77u)
@buffer(votes, 5u, 77u)
@buffer(oriented, 18u, 77u)
@buffer(flips, 6u, 77u)
@buffer(report, 8u, 77u)
@expects(0u)
fn test_the_minority_flips(ctx: WorkgroupContext) -> u32 {
    orient(5u, EDGES_READY, NONE, ctx);
    let want = array(1u, 2u, 0u, 2u, 1u, 3u, 2u, 3u, 4u, NONE, NONE, NONE, 5u, 6u, 7u);
    let flipped = array(1u, 0u, 0u, 0u, 0u);
    let counts = array(ORIENT_READY, 4u, 2u, 1u, 0u, 9u, 0u, 0u);

    var wrong = 0u;
    for (var i = 0u; i < 15u; i++) { wrong += differs(oriented[i], want[i]); }
    for (var i = 0u; i < 5u; i++) { wrong += differs(flips[i], flipped[i]); }
    for (var i = 0u; i < 8u; i++) { wrong += differs(atomicLoad(&report[i]), counts[i]); }
    // Check the first word beyond each output for an out-of-bounds write.
    return wrong + differs(oriented[15], 77u) + differs(flips[5], 77u);
}

// Wrap the vertex indices of (i, i + 1, i + 2) around a loop. Each triangle lists its second
// edge in the same direction as the next triangle's first edge. The third edge is unshared.
fn fill_band(lane: u32) {
    let faces = arrayLength(&ring_out) / 3u;
    if lane != 0u { return; }
    for (var i = 0u; i < faces; i++) {
        let next = (i + 1u) % faces;
        triangles_out[3u * i] = i;
        triangles_out[3u * i + 1u] = next;
        triangles_out[3u * i + 2u] = (i + 2u) % faces;
        ring_out[3u * i + 1u] = 3u * next;
        ring_out[3u * next] = 3u * i + 1u;
        ring_out[3u * i + 2u] = 3u * i + 2u;
    }
}

// Flipping the 300 odd rows makes all 600 triangles agree around the loop.
@buffer(triangles, 1800u, 0u)
@buffer_view(triangles_out, triangles)
@buffer(ring, 1800u, 0u)
@buffer_view(ring_out, ring)
@buffer(parents, 1200u, 77u)
@buffer(votes, 600u, 77u)
@buffer(oriented, 1800u, 77u)
@buffer(flips, 600u, 77u)
@buffer(report, 8u, 77u)
@setup(fill_band)
@expects(vec4u(0u, 1u, 300u, 0u))
fn test_long_links_still_agree(ctx: WorkgroupContext) -> vec4u {
    orient(600u, EDGES_READY, NONE, ctx);
    var wrong = 0u;
    for (var i = 0u; i < 600u; i++) { wrong += differs(flips[i], i % 2u); }
    return vec4u(wrong, atomicLoad(&report[2]), atomicLoad(&report[3]), atomicLoad(&report[4]));
}

// With 601 triangles, alternating flips cannot close the loop. The whole band must stay unchanged.
@buffer(triangles, 1803u, 0u)
@buffer_view(triangles_out, triangles)
@buffer(ring, 1803u, 0u)
@buffer_view(ring_out, ring)
@buffer(parents, 1202u, 77u)
@buffer(votes, 601u, 77u)
@buffer(oriented, 1803u, 77u)
@buffer(flips, 601u, 77u)
@buffer(report, 8u, 77u)
@setup(fill_band)
@expects(vec4u(0u, 1u, 0u, 1u))
fn test_a_twisted_band_stays_unchanged(ctx: WorkgroupContext) -> vec4u {
    orient(601u, EDGES_READY, NONE, ctx);
    var wrong = 0u;
    for (var i = 0u; i < 1803u; i++) { wrong += differs(oriented[i], triangles[i]); }
    return vec4u(wrong, atomicLoad(&report[2]), atomicLoad(&report[3]), atomicLoad(&report[4]));
}

// Count mismatches against the expected error status followed by seven zero words.
fn wrong_failure(status: u32) -> u32 {
    var wrong = differs(atomicLoad(&report[0]), status);
    for (var i = 1u; i < 8u; i++) { wrong += differs(atomicLoad(&report[i]), 0u); }
    return wrong;
}

@buffer(triangles, array(0u, 1u, 2u, 1u, 2u, 3u))
@buffer(ring, array(0u, 3u, 2u, 1u, 4u, 5u))
@buffer(parents, 4u, 77u)
@buffer(votes, 1u, 77u)
@buffer(oriented, 6u, 77u)
@buffer(flips, 2u, 77u)
@buffer(report, 8u, 77u)
@expects(0u)
fn test_a_short_buffer_is_refused(ctx: WorkgroupContext) -> u32 {
    // Two triangles need two vote words. Supply just one to trigger ORIENT_INPUT.
    orient(2u, EDGES_READY, NONE, ctx);
    var wrong = wrong_failure(ORIENT_INPUT);
    for (var i = 0u; i < 6u; i++) { wrong += differs(oriented[i], NONE); }
    return wrong + differs(flips[0], 0u) + differs(flips[1], 0u);
}

@buffer(triangles, array(0u, 1u, 2u, 1u, 2u, 3u))
@buffer(ring, array(0u, 3u, 2u, 1u, 4u, 5u))
@buffer(parents, 4u, 77u)
@buffer(votes, 2u, 77u)
@buffer(oriented, 6u, 77u)
@buffer(flips, 2u, 77u)
@buffer(report, 8u, 77u)
@expects(0u)
fn test_a_failed_ring_is_refused(ctx: WorkgroupContext) -> u32 {
    orient(2u, EDGES_READY + 1u, NONE, ctx);
    var wrong = wrong_failure(ORIENT_INPUT);
    for (var i = 0u; i < 6u; i++) { wrong += differs(oriented[i], NONE); }
    return wrong + differs(flips[0], 0u) + differs(flips[1], 0u);
}

@buffer(triangles, array(0u, 1u, 2u, 1u, 2u, 3u))
@buffer(ring, array(0u, 3u, 2u, 1u, 4u, 5u))
@buffer(parents, 4u, 77u)
@buffer(votes, 2u, 77u)
@buffer(oriented, 6u, 77u)
@buffer(flips, 2u, 77u)
@buffer(report, 8u, 77u)
@expects(0u)
fn test_votes_need_scratch(ctx: WorkgroupContext) -> u32 {
    orient(2u, EDGES_READY, ORIENT_VOTE, ctx);
    var wrong = wrong_failure(ORIENT_SCRATCH);
    for (var i = 0u; i < 6u; i++) { wrong += differs(oriented[i], NONE); }
    return wrong;
}

@buffer(triangles, array(0u, 1u, 2u, 1u, 2u, 3u))
@buffer(ring, array(0u, 3u, 2u, 1u, 4u, 5u))
@buffer(parents, 4u, 77u)
@buffer(votes, 2u, 77u)
@buffer(oriented, 6u, 77u)
@buffer(flips, 2u, 77u)
@buffer(report, 8u, 77u)
@expects(0u)
fn test_counts_need_scratch(ctx: WorkgroupContext) -> u32 {
    orient(2u, EDGES_READY, ORIENT_WRITE, ctx);
    return wrong_failure(ORIENT_SCRATCH);
}
