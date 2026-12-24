//! Write one winding number per point to test which points lie inside a closed mesh.
//! Set `mode[0]` to a nonzero value to use the prepared index or zero to scan every triangle. Set
//! `mode[1]` to the job count. Dispatch enough workgroups along x for one lane per job. Each job
//! needs a matching row in `reports`. Lanes beyond either buffer or the job count write nothing.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::spatial::bvh::BvhNode;
import package::geom::source::SourceTriangle;
import package::spatial::prepared::{PointJob, PreparedDesc};
import package::spatial::winding::{PointWinding, winding_at};

@group(0) @binding(0) var<storage, read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage, read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> jobs: array<PointJob>;
@group(0) @binding(4) var<storage, read> mode: array<u32>;
@group(0) @binding(5) var<storage, read_write> reports: array<PointWinding>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_winding(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x * WORKGROUP_SIZE + ctx.index;
    if i < mode[1] && i < arrayLength(&jobs) && i < arrayLength(&reports) {
        reports[i] = winding_at(&descs, &triangles, &nodes, jobs[i], mode[0] != 0u);
    }
}
