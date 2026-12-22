//! Copy completed chunks into the output ranges assigned by the total pass. Dispatch
//! one workgroup per chunk.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::build::{ChunkJob, ChunkReport, copy_chunk};
import package::meshlets::layout::Meshlet;

@group(0) @binding(0) var<storage,read> jobs: array<ChunkJob>;
@group(0) @binding(1) var<storage,read_write> words: array<u32>;
@group(0) @binding(2) var<storage,read> offsets: array<vec4u>;
@group(0) @binding(3) var<storage,read_write> meshlets: array<Meshlet>;
@group(0) @binding(4) var<storage,read_write> vertices: array<u32>;
@group(0) @binding(5) var<storage,read_write> triangles: array<u32>;
@group(0) @binding(6) var<storage,read_write> reports: array<ChunkReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_copy(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&offsets) { return; }
    copy_chunk(
        &jobs, &words, &reports, group.x, offsets[group.x].xyz, &meshlets, &vertices, &triangles, ctx,
    );
}
