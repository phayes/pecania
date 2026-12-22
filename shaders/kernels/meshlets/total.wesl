//! Find where the meshlets of each chunk go in the final buffers. Dispatch one
//! workgroup. If any chunk was refused, the whole build is refused.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::build::{ChunkReport, CHUNK_DONE, CHUNK_ACTIVE, CHUNK_RESOURCE};

// One report per chunk.
@group(0) @binding(0) var<storage,read> chunks: array<ChunkReport>;
// The meshlets, vertices and triangles before each chunk.
@group(0) @binding(1) var<storage,read_write> offsets: array<vec4u>;
// The sums over all chunks.
@group(0) @binding(2) var<storage,read_write> totals: array<ChunkReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_total(ctx: WorkgroupContext) {
    // There is one chunk for thousands of triangles, so one lane is enough.
    if ctx.index != 0u { return; }
    var sum = vec3u();
    var status = CHUNK_DONE;
    for (var c = 0u; c < arrayLength(&chunks); c++) {
        let r = chunks[c];
        offsets[c] = vec4u(sum, 0u);
        sum += vec3u(r.meshlets, r.vertices, r.triangles);
        if r.status != CHUNK_DONE && status == CHUNK_DONE {
            status = select(r.status, CHUNK_RESOURCE, r.status <= CHUNK_ACTIVE);
        }
    }
    if status != CHUNK_DONE { sum = vec3u(); }
    totals[0] = ChunkReport(status, sum.x, sum.y, sum.z);
}
