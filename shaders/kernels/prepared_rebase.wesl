// Concatenate two immutable prepared batches without rebuilding either
// index. All BVH child and parent links and all feature IDs are local.
// The caller copied the two full descriptor arrays and their associated
// storage into fresh buffers in the same order.
public import workgroup::context::WORKGROUP_SIZE;
import super::super::workgroup::prepared::PreparedDesc;
struct Offsets { first: u32, faces: u32, nodes: u32 }
@group(0) @binding(0) var<storage,read> offsets: Offsets;
@group(0) @binding(1) var<storage,read_write> descs: array<PreparedDesc>;
@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_rebase(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x;
    if i>=offsets.first && i<arrayLength(&descs) {
        descs[i].capture.base+=offsets.faces;
        descs[i].tree.offset+=offsets.nodes;
    }
}
