//! Check the mesh and lock shared positions so adjacent patches still fit together.
//! Bind one `PatchStep` per dispatch. Follow the order and dispatch sizes in
//! `simplification::patches`.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::simplification::patches::{PatchStep, mark_borders_step};
import package::simplification::simplify::SimplifyJob;

@group(0) @binding(0) var<uniform> step: PatchStep;
@group(0) @binding(1) var<storage,read> jobs: array<SimplifyJob>;
@group(0) @binding(2) var<storage,read> points: array<vec4f>;
@group(0) @binding(3) var<storage,read> tags: array<vec2u>;
@group(0) @binding(4) var<storage,read> values: array<f32>;
@group(0) @binding(5) var<storage,read> indices: array<u32>;
@group(0) @binding(6) var<storage,read_write> marks: array<atomic<u32>>;
@group(0) @binding(7) var<storage,read_write> pinned: array<vec2u>;
@group(0) @binding(8) var<storage,read_write> state: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn simplify_patch_borders(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                          @builtin(num_workgroups) groups: vec3u) {
    mark_borders_step(step, &jobs, &points, &tags, &values, &indices, &marks, &pinned, &state,
                      group, groups, ctx);
}
