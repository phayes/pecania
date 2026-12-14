import pecania::workgroup::layout::{mesh_desc_checked_rows};
import pecania::workgroup::collapse::collapse_offer;
@if(mesh_read_only)
@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@if(!mesh_read_only)
@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> decisions: array<vec4u>;

@compute @workgroup_size(64)
fn classify(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane:u32) {
    let checked = mesh_desc_checked_rows(&mesh, id.x);
    if !checked.ok { return; }
    let d = checked.desc;
    for (var e = lane; e < d.edge_count; e += 64u) {
        let a = collapse_offer(&mesh, d, e, false);
        let b = collapse_offer(&mesh, d, e, true);
        if a.kept != b.removed || b.kept != a.removed { continue; }
        decisions[d.edge_base + e] = vec4u(a.status, b.status, a.kept, b.kept);
    }
}
