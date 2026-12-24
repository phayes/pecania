//! Write one sort key per nearest-point job to group nearby searches by mesh.
//! Use an indexed surface. Bind at least `step.count` entries in both `jobs`
//! and `keys`, and dispatch at least that many lanes.
//! Sort the job indices by key, keeping ties. Pass the indices to
//! `spatial::nearest` as `order` and leave `jobs` in its original order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::spatial::prepared::{PointJob, PreparedDesc, nearest_key};
import nibe_gpu::dispatch::linear_invocation_index;
import nibe_gpu::spatial::bvh::BvhNode;

/// Set `count` to the number of jobs. The other three words are padding.
struct KeyStep {
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> step: KeyStep;
@group(0) @binding(1) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(2) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage,read> jobs: array<PointJob>;
@group(0) @binding(4) var<storage,read_write> keys: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_nearest_keys(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                         @builtin(num_workgroups) groups: vec3u) {
    let i = linear_invocation_index(group,groups,ctx.index,WORKGROUP_SIZE);
    if i >= step.count { return; }
    keys[i] = nearest_key(&descs,&nodes,jobs[i]);
}
