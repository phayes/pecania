// Checks that tests can use Nibe beside MOPMesh: a workgroup collective that
// follows the run's workgroup size, and a function that takes a pointer to a
// storage buffer, which needs the `unrestricted_pointer_parameters` flag.
import nibe_gpu::workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import nibe_gpu::collections::device::bitset::bitset_try_set;
import mopmesh::topology::edge::edge_face_count;

// One bit per lane, for up to 256 lanes.
@group(1) @binding(0) var<storage, read_write> flags: array<atomic<u32>>;

// Every lane sees the sum of all lane indices.
@expects(true)
fn test_reduce_sums_lane_indices(ctx: WorkgroupContext) -> bool {
    let expected = WORKGROUP_SIZE * (WORKGROUP_SIZE - 1u) / 2u;
    return reduce_sum_u32(ctx.index, ctx) == expected;
}

// A MOPMesh value feeds a Nibe collective: each lane contributes the two
// faces of an interior edge.
@expects(true)
fn test_reduce_sums_a_mopmesh_value(ctx: WorkgroupContext) -> bool {
    let faces = edge_face_count(vec2(ctx.index, ctx.index + 1u));
    return reduce_sum_u32(faces, ctx) == 2u * WORKGROUP_SIZE;
}

// Each lane's own bit starts clear, so setting it succeeds.
@buffer(flags, 8u, 0u)
@expects(true)
fn test_bitset_sets_a_clear_bit(lane: u32) -> bool {
    return bitset_try_set(&flags, 0u, lane);
}

fn set_own_bit(lane: u32) {
    bitset_try_set(&flags, 0u, lane);
}

// A bit set by an earlier dispatch cannot be set again.
@buffer(flags, 8u, 0u)
@setup(set_own_bit)
@expects(false)
fn test_bitset_refuses_a_set_bit(lane: u32) -> bool {
    return bitset_try_set(&flags, 0u, lane);
}
