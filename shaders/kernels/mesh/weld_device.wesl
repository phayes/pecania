//! Merge matching vertices across workgroups and write the new indices and a report.
//! Bind one `WeldStep` per dispatch. Use the buffer sizes and dispatch order
//! given by `mesh::weld::weld_vertices_step`.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::weld::{weld_vertices_step, WeldReport, WeldStep};

@group(0) @binding(0) var<uniform> step: WeldStep;
@group(0) @binding(1) var<storage, read> rows: array<vec4u>;
@group(0) @binding(2) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> remap: array<u32>;
@group(0) @binding(4) var<storage, read_write> source: array<u32>;
@group(0) @binding(5) var<storage, read_write> unique: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> workspace: array<u32>;
@group(0) @binding(7) var<storage, read_write> reports: array<WeldReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn weld_device(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
               @builtin(num_workgroups) groups: vec3u) {
    weld_vertices_step(step, &rows, &table, &remap, &source, &unique, &workspace, &reports,
                       group, groups, ctx);
}
