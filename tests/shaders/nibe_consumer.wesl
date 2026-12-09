// A downstream kernel that links MOPMesh's package and Nibe's together: a
// MOPMesh helper, a Nibe workgroup collective that uses Nibe's workgroup
// scratch, and a storage-pointer function from Nibe's `collections::device`.
//
// Each invocation takes one word of `values` (zero past the end), sets bit
// `value % (32 * arrayLength(&flags))` of the `flags` bitset, and each
// workgroup `g` writes the sum of its values to `results[2g]` and how many of
// its invocations newly set their bit to `results[2g + 1]`.

public import nibe_gpu::workgroup::context::WORKGROUP_SIZE;
import nibe_gpu::workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import nibe_gpu::collections::device::bitset::bitset_try_set;
import mopmesh::parallel::grid::flat_group;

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
    if ctx.index == 0u {
        results[2u * group] = sum;
        results[2u * group + 1u] = newly_set;
    }
}
