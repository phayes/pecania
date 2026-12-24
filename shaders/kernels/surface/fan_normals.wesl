//! Compute a surface normal at each vertex, weighting faces by area.
//!
//! Use the [`fan_normals_step`] dispatch sequence. A zero vector means the vertex has no usable
//! faces or their combined direction is unreliable.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::surface::fan_fields::{FieldStep, fan_normals_step};
import package::topology::vertex_fans::FanReport;

@group(0) @binding(0) var<uniform> step: FieldStep;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> first: array<u32>;
@group(0) @binding(3) var<storage, read> fans: array<u32>;
@group(0) @binding(4) var<storage, read> fan_report: FanReport;
@group(0) @binding(5) var<storage, read_write> normals: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> report: array<atomic<u32>, 4>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn fan_normals(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
    @builtin(num_workgroups) groups: vec3u) {
    fan_normals_step(step, &positions, &first, &fans, fan_report.status, &normals, &report,
        group, groups, ctx);
}
