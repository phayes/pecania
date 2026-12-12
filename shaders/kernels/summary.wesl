// Compile with mesh_read_only on. Dispatch one workgroup per mesh.
// Check topology separately after import or untrusted writes.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import super::super::workgroup::layout::mesh_desc_checked_rows;
import super::super::workgroup::reduce::{TopologyCounts, mesh_topology_counts};

// A ready slot (1) includes the caller's revision. A refused descriptor
// (2) and insufficient scratch (3) return zero counts. Zero is unwritten.
public struct SummaryReport {
    status: u32,
    missing: u32,
    revision: u32,
    counts: TopologyCounts,
}
@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> reports: array<SummaryReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn summarize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    let checked = mesh_desc_checked_rows(&mesh,m);
    var result: SummaryReport;
    result.status = 2u;
    if broadcast_u32(select(0u,1u,checked.ok),0u,ctx) == 1u {
        let counts = mesh_topology_counts(&mesh,checked.desc,ctx);
        let missing = scratch_max_missing(ctx);
        if missing == 0u {
            result.status = 1u;
            result.revision = checked.desc.revision;
            result.counts = counts;
        } else {
            result.status = 3u;
            result.missing = missing;
        }
    }
    if ctx.index == 0u { reports[m] = result; }
}
