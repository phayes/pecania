// One workgroup per output slot, including both halves of XOR.
// Keep an empty result distinct from a refused operation.
import pecania::workgroup::construction::{BooleanReport,mesh_ready};

@group(0) @binding(0) var<storage,read> reports: array<BooleanReport>;
@group(0) @binding(1) var<storage,read_write> display: array<vec2u>;

@compute @workgroup_size(1)
fn indexed_counts(@builtin(workgroup_id) group: vec3u) {
    let slot = group.x;
    if slot >= arrayLength(&display) { return; }
    var counts = vec2u();
    if mesh_ready(&reports,slot) {
        counts = vec2u(1u,3u*reports[slot].faces);
    }
    display[slot] = counts;
}
