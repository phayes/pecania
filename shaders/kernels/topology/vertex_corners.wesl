//! Find the range of sorted corners for each vertex. Sort corners separately between validation
//! and the offset lookup. Bind one `CornerStep` per dispatch. See
//! `topology::vertex_corners::vertex_corners_step` for sizes, order and lane counts.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::topology::vertex_corners::{CornerStep, vertex_corners_step};

@group(0) @binding(0) var<uniform> step: CornerStep;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read> corners: array<u32>;
@group(0) @binding(3) var<storage, read_write> first: array<u32>;
@group(0) @binding(4) var<storage, read_write> report: array<atomic<u32>, 4>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn vertex_corners(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                  @builtin(num_workgroups) groups: vec3u) {
    vertex_corners_step(step, &triangles, &corners, &first, &report, group, groups, ctx);
}
