//! Assign up to 256 more triangles to meshlets. Dispatch one workgroup per chunk.
//! Completed and refused chunks stay unchanged.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::build::{ChunkJob, ChunkReport, advance_chunk};

@group(0) @binding(0) var<storage,read> jobs: array<ChunkJob>;
@group(0) @binding(1) var<storage,read_write> words: array<u32>;
@group(0) @binding(2) var<storage,read_write> reports: array<ChunkReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_advance(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_chunk(&jobs, &words, &reports, group.x, 256u, ctx);
}
