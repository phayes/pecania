// Checks that a function can take a pointer to a workgroup struct of atomics:
// lanes update members through the pointer, and a uniform load of a member
// through the pointer can bound a loop that contains barriers.
import nibe_gpu::workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

struct Counters {
    hits: atomic<u32>,
    total: atomic<u32>,
}

var<workgroup> counters: Counters;

// Clears both members. Call from every lane; returns after a barrier.
fn clear(state: ptr<workgroup, Counters>, lane: u32) {
    if lane == 0u {
        atomicStore(&(*state).hits, 0u);
        atomicStore(&(*state).total, 0u);
    }
    workgroupBarrier();
}

// Counts this lane once and adds its index to the total.
fn count_lane(state: ptr<workgroup, Counters>, lane: u32) {
    atomicAdd(&(*state).hits, 1u);
    atomicAdd(&(*state).total, lane);
}

// Returns the number of lanes counted so far, the same in every lane. Call
// from every lane, in uniform control flow.
fn uniform_hits(state: ptr<workgroup, Counters>) -> u32 {
    return workgroupUniformLoad(&(*state).hits);
}

// Every lane sees the lane count and the sum of lane indices, and can loop
// over barriers as many times as there are lanes.
@expects(true)
fn test_workgroup_struct_pointer(ctx: WorkgroupContext) -> bool {
    clear(&counters, ctx.index);
    count_lane(&counters, ctx.index);
    let hits = uniform_hits(&counters);
    var loops = 0u;
    for (var i = 0u; i < hits; i++) {
        workgroupBarrier();
        loops++;
    }
    let total = atomicLoad(&counters.total);
    return hits == WORKGROUP_SIZE && loops == WORKGROUP_SIZE
        && total == WORKGROUP_SIZE * (WORKGROUP_SIZE - 1u) / 2u;
}
