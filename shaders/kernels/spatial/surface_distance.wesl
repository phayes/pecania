//! Summarize nearest-point searches in one report with the mean, root mean square and largest
//! distance.
//!
//! Bind a `DistanceStep` for each dispatch. Run `DISTANCE_RUN` before `DISTANCE_FINISH`. See
//! `spatial::surface_distance::surface_distance_step` for buffer sizes and lane counts.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::spatial::prepared::QueryHit;
import package::spatial::surface_distance::{DistanceStep, SurfaceDistance, surface_distance_step};

@group(0) @binding(0) var<uniform> step: DistanceStep;
@group(0) @binding(1) var<storage, read> hits: array<QueryHit>;
@group(0) @binding(2) var<storage, read_write> parts: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> report: array<SurfaceDistance>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn surface_distance(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                    @builtin(num_workgroups) groups: vec3u) {
    surface_distance_step(step, &hits, &parts, &report, group, groups, ctx);
}
