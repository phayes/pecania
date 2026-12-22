//! Restore one meshlet per lane. Dispatch one workgroup per `WORKGROUP_SIZE` meshlets
//! and bind one report word per meshlet.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::meshlets::decode::{EncodedMeshlet, decode_meshlet};
import package::meshlets::layout::Meshlet;

@group(0) @binding(0) var<storage,read> table: array<EncodedMeshlet>;
@group(0) @binding(1) var<storage,read> stream: array<u32>;
// Each row supplies the output offsets and expected counts for both lists.
@group(0) @binding(2) var<storage,read> meshlets: array<Meshlet>;
@group(0) @binding(3) var<storage,read_write> vertices: array<u32>;
@group(0) @binding(4) var<storage,read_write> triangles: array<u32>;
// A value of 1 means both lists were written. Discard both lists on 2.
@group(0) @binding(5) var<storage,read_write> reports: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn meshlets_decode(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x * WORKGROUP_SIZE + ctx.index;
    if m >= arrayLength(&reports) { return; }
    let encoded = table[m];
    let meshlet = meshlets[m];
    var decoded = encoded.vertex_count == meshlet.vertex_count && encoded.triangle_count == meshlet.triangle_count;
    if decoded {
        decoded = decode_meshlet(
            encoded, &stream, &vertices, meshlet.first_vertex, &triangles, meshlet.first_triangle,
        );
    }
    reports[m] = select(2u, 1u, decoded);
}
