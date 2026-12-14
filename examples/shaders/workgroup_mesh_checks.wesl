// Consume validation results on the GPU. Check both XOR slots when
// accepting an exclusive-or as a single operation.
import mopmesh::workgroup::checks::{MeshCheckReport,passed,MANIFOLD,CLOSED,SELF_INTERSECTION};

@group(0) @binding(0) var<storage,read> rows: array<MeshCheckReport>;
@group(0) @binding(1) var<storage,read_write> accept: array<u32>;

@compute @workgroup_size(1)
fn consume_checks(@builtin(workgroup_id) group:vec3u) {
    let m=group.x;
    if m>=arrayLength(&accept) { return; }
    let required=MANIFOLD | CLOSED | SELF_INTERSECTION;
    accept[m]=u32(m<arrayLength(&rows) && rows[m].slot==m && passed(rows[m],required));
}
