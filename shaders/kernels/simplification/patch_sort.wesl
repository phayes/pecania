//! Reorder triangles so each patch groups nearby triangles for simplification.
//! Bind one `PatchStep` per dispatch. Follow the order and dispatch sizes in
//! `simplification::patches`.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::simplification::patches::{PatchStep, sort_patches_step};

@group(0) @binding(0) var<uniform> step: PatchStep;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> indices: array<u32>;
@group(0) @binding(3) var<storage,read_write> state: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn simplify_patch_sort(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                       @builtin(num_workgroups) groups: vec3u) {
    sort_patches_step(step, &points, &indices, &state, group, groups, ctx);
}
