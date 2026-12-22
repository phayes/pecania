//! Validate each chunk and initialize its build state. Dispatch one workgroup per
//! chunk.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::build::{ChunkJob, ChunkReport, begin_chunk};

@group(0) @binding(0) var<storage,read> jobs: array<ChunkJob>;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> indices: array<u32>;
@group(0) @binding(3) var<storage,read_write> words: array<u32>;
@group(0) @binding(4) var<storage,read_write> reports: array<ChunkReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_begin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    begin_chunk(&jobs, &points, &indices, &words, &reports, group.x, ctx);
}
