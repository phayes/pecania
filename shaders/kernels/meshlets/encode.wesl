//! Write the encoded bytes of each meshlet to the place that the `measure` kernel
//! found for it. Dispatch one workgroup per 64 meshlets.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::decode::EncodedMeshlet;
import package::meshlets::encode::encode_meshlet;
import package::meshlets::layout::Meshlet;

struct Step {
    meshlets: u32,
    // Three separate words, because a vector would start at the next 16 bytes.
    padding_a: u32,
    padding_b: u32,
    padding_c: u32,
}

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage,read> meshlets: array<Meshlet>;
@group(0) @binding(2) var<storage,read> vertices: array<u32>;
@group(0) @binding(3) var<storage,read> triangles: array<u32>;
@group(0) @binding(4) var<storage,read> table: array<EncodedMeshlet>;
@group(0) @binding(5) var<storage,read_write> stream: array<u32>;

const TILE = 64u;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_encode(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let first = group.x * TILE;
    for (var m = first + ctx.index; m < min(first + TILE, step.meshlets); m += WORKGROUP_SIZE) {
        _ = encode_meshlet(meshlets[m], &vertices, &triangles, &stream, table[m].first_word);
    }
}
