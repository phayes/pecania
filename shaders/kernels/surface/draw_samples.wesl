//! Write random points in triangle order, giving larger triangles a proportionally larger share.
//!
//! Run [`surface_areas`](surface_areas.md) first and reuse its mesh, table and report. Allocate one
//! `SurfaceSample` and dispatch at least one lane per point. See
//! `surface::area_samples::draw_samples_step` for the draw settings.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::surface::area_samples::{AreasReport, DrawStep, SurfaceSample, draw_samples_step};

@group(0) @binding(0) var<uniform> step: DrawStep;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read> positions: array<vec4f>;
@group(0) @binding(3) var<storage, read> table: array<vec2u>;
@group(0) @binding(4) var<storage, read> areas: AreasReport;
@group(0) @binding(5) var<storage, read_write> samples: array<SurfaceSample>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn draw_samples(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                @builtin(num_workgroups) groups: vec3u) {
    draw_samples_step(step, &triangles, &positions, &table, areas.status, &samples,
                      group, groups, ctx);
}
