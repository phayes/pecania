// A downstream kernel that links Pecania's package and Nibe's together: a
// Pecania helper, a Nibe workgroup collective that uses shared workgroup
// scratch, and a storage-pointer function from Nibe's `collections::device`.
//
// Each invocation takes one word of `values` (zero past the end), sets bit
// `value % (32 * arrayLength(&flags))` of the `flags` bitset, and each
// workgroup writes three words: the sum, the number of newly set bits, and
// the scratch shortfall in words. Discard both reductions on a shortfall.

public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import nibe_gpu::collections::device::bitset::bitset_try_set;
import pecania::parallel::grid::flat_group;

@group(0) @binding(0) var<storage, read> values: array<u32>;
@group(0) @binding(1) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> results: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(
    ctx: WorkgroupContext,
    @builtin(workgroup_id) group_id: vec3u,
    @builtin(num_workgroups) groups: vec3u,
) {
    // Read this invocation's value and claim its bit.
    let group = flat_group(group_id, groups);
    let i = group * WORKGROUP_SIZE + ctx.index;
    var value = 0u;
    var claimed = false;
    if i < arrayLength(&values) {
        value = values[i];
        claimed = bitset_try_set(&flags, 0u, value % (32u * arrayLength(&flags)));
    }

    // Two reductions in a row, so the second reuses released scratch.
    let sum = reduce_sum_u32(value, ctx);
    let newly_set = reduce_sum_u32(select(0u, 1u, claimed), ctx);
    let missing = scratch_max_missing(ctx);
    if ctx.index == 0u {
        results[3u * group] = sum;
        results[3u * group + 1u] = newly_set;
        results[3u * group + 2u] = missing;
    }
}
