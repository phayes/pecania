// Link with mesh_read_only. Dispatch one workgroup per mesh along x and
// provide one result per mesh. Use a validated layout and topology.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::workgroup::layout::mesh_desc_checked_rows;
import mopmesh::workgroup::reduce::{TopologyCounts, mesh_topology_counts};

// Only use counts when accepted == 1 and missing == 0.
struct Result {
    accepted: u32,
    missing: u32,
    counts: TopologyCounts,
}

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> results: array<Result>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn count(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    // The result address is independent of the descriptor being checked.
    let m = group.x;
    if m >= arrayLength(&results) {
        return;
    }
    let checked = mesh_desc_checked_rows(&mesh, m);
    // Every lane must agree to enter the reduction.
    let accepted = broadcast_u32(select(0u, 1u, checked.ok), 0u, ctx);
    var result: Result;
    if accepted == 1u {
        result.accepted = 1u;
        result.counts = mesh_topology_counts(&mesh, checked.desc, ctx);
        result.missing = scratch_max_missing(ctx);
    }
    if ctx.index == 0u {
        results[m] = result;
    }
}
