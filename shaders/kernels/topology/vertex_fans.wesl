//! Build a list of neighbor pairs for each vertex.
//!
//! Supply the edge ring and sorted corners for the same triangles. Dispatch at least one workgroup
//! and one lane per corner. See [`vertex_fans_step`] for buffer sizes.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::topology::edge_ring::EdgeReport;
import package::topology::vertex_corners::CornerReport;
import package::topology::vertex_fans::{FanReport, FanStep, vertex_fans_step};

@group(0) @binding(0) var<uniform> step: FanStep;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read> ring: array<u32>;
@group(0) @binding(3) var<storage, read> edges: EdgeReport;
@group(0) @binding(4) var<storage, read> corners: array<u32>;
@group(0) @binding(5) var<storage, read> corner_report: CornerReport;
@group(0) @binding(6) var<storage, read_write> fans: array<u32>;
@group(0) @binding(7) var<storage, read_write> report: FanReport;

@compute @workgroup_size(WORKGROUP_SIZE)
fn vertex_fans(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
               @builtin(num_workgroups) groups: vec3u) {
    vertex_fans_step(step, &triangles, &ring, edges.status, &corners, corner_report.status,
                     &fans, &report, group, groups, ctx);
}
