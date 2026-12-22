//! Reorder each meshlet's vertices and triangles in place and compute its bounds.
//! Assign one lane per meshlet. A failed build skips this pass.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::build::{ChunkReport, CHUNK_DONE};
import package::meshlets::bounds::{MeshletBounds, meshlet_bounds};
import package::meshlets::layout::Meshlet;
import package::meshlets::optimize::optimize_meshlet;

@group(0) @binding(0) var<storage,read> meshlets: array<Meshlet>;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> vertices: array<u32>;
@group(0) @binding(3) var<storage,read_write> triangles: array<u32>;
@group(0) @binding(4) var<storage,read_write> bounds: array<MeshletBounds>;
@group(0) @binding(5) var<storage,read_write> totals: array<ChunkReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_finish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x * WORKGROUP_SIZE + ctx.index;
    if totals[0].status != CHUNK_DONE || m >= min(totals[0].meshlets, arrayLength(&bounds)) { return; }
    optimize_meshlet(&vertices, &triangles, meshlets[m]);
    bounds[m] = meshlet_bounds(&points, &vertices, &triangles, meshlets[m]);
}
