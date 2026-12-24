//! Smooth vertex positions while keeping borders and locked vertices fixed.
//!
//! Follow [`fan_smooth_step`] and swap the input and output position buffers between rounds.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::surface::fan_fields::{FieldStep, fan_smooth_step};
import package::topology::vertex_fans::FanReport;

@group(0) @binding(0) var<uniform> step: FieldStep;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read> first: array<u32>;
@group(0) @binding(3) var<storage, read> fans: array<u32>;
@group(0) @binding(4) var<storage, read> fan_report: FanReport;
@group(0) @binding(5) var<storage, read> locks: array<u32>;
@group(0) @binding(6) var<storage, read_write> moved: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> report: array<atomic<u32>, 4>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn fan_smooth(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
    @builtin(num_workgroups) groups: vec3u) {
    fan_smooth_step(step, &positions, &first, &fans, fan_report.status, &locks, &moved, &report,
        group, groups, ctx);
}
