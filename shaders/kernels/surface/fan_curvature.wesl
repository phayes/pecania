//! Estimate how the surface curves at each vertex.
//!
//! Follow [`fan_curvature_step`] for buffer sizes and dispatch order. Check each
//! [`VertexCurvature`] row to distinguish interior, boundary, isolated and undefined results.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::surface::curvature::VertexCurvature;
import package::surface::fan_fields::{FieldStep, fan_curvature_step};
import package::topology::vertex_fans::FanReport;

@group(0) @binding(0) var<uniform> step: FieldStep;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> first: array<u32>;
@group(0) @binding(3) var<storage, read> fans: array<u32>;
@group(0) @binding(4) var<storage, read> fan_report: FanReport;
@group(0) @binding(5) var<storage, read_write> values: array<VertexCurvature>;
@group(0) @binding(6) var<storage, read_write> report: array<atomic<u32>, 4>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn fan_curvature(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
    @builtin(num_workgroups) groups: vec3u) {
    fan_curvature_step(step, &positions, &first, &fans, fan_report.status, &values, &report,
        group, groups, ctx);
}
