//! Create a job for each sample to find the nearest point on the target mesh.
//!
//! Capture the target mesh before this dispatch so each job uses its current snapshot. Set `step.x`
//! to the sample count and `step.y` to the target mesh index. Supply one `SurfaceSample`, one
//! `PointJob` output slot and at least one lane per sample.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::dispatch::linear_invocation_index;
import package::spatial::prepared::{PointJob, PreparedDesc};
import package::spatial::surface_distance::sample_job;
import package::surface::area_samples::SurfaceSample;

@group(0) @binding(0) var<uniform> step: vec4u;
@group(0) @binding(1) var<storage, read> surface: array<PreparedDesc>;
@group(0) @binding(2) var<storage, read> samples: array<SurfaceSample>;
@group(0) @binding(3) var<storage, read_write> jobs: array<PointJob>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn sample_jobs(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
               @builtin(num_workgroups) groups: vec3u) {
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    if i >= min(step.x, min(arrayLength(&samples), arrayLength(&jobs))) { return; }
    jobs[i] = sample_job(&surface, samples[i], step.y);
}
