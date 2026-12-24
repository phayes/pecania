//! Build a table of cumulative triangle areas for drawing random surface points.
//!
//! Bind an `AreasStep` for each dispatch. Follow `surface::area_samples::surface_areas_step` for
//! buffer sizes, dispatch order and lane counts. Keep the table and report for the draw pass.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::surface::area_samples::{AreasStep, surface_areas_step};

@group(0) @binding(0) var<uniform> step: AreasStep;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read> positions: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> table: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> workspace: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> tallies: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> report: array<atomic<u32>>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn surface_areas(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                 @builtin(num_workgroups) groups: vec3u) {
    surface_areas_step(step, &triangles, &positions, &table, &workspace, &tallies, &report,
                       group, groups, ctx);
}
