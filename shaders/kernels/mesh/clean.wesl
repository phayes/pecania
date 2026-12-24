//! Copy triangles that survive the collapse and duplicate checks. Bind one `CleanStep` per
//! dispatch. See `mesh::clean::clean_triangles_step` for sizes, order and lane counts.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::clean::{CleanStep, clean_triangles_step};

@group(0) @binding(0) var<uniform> step: CleanStep;
@group(0) @binding(1) var<storage, read> triangles: array<u32>;
@group(0) @binding(2) var<storage, read> remap: array<u32>;
@group(0) @binding(3) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> owners: array<u32>;
@group(0) @binding(5) var<storage, read_write> cleaned: array<u32>;
@group(0) @binding(6) var<storage, read_write> source: array<u32>;
@group(0) @binding(7) var<storage, read_write> workspace: array<u32>;
@group(0) @binding(8) var<storage, read_write> report: array<atomic<u32>, 8>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn clean_triangles(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                   @builtin(num_workgroups) groups: vec3u) {
    clean_triangles_step(step, &triangles, &remap, &table, &owners, &cleaned, &source,
                         &workspace, &report, group, groups, ctx);
}
