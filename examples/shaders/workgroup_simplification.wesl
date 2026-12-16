// An application consuming the Rust pass and its refreshed normals.
// Link with mesh_read_only. Dispatch one invocation per mesh.
import pecania::workgroup::layout::mesh_desc_checked_rows;
import pecania::workgroup::positions::{VertexReport, normals_match};
import pecania::workgroup::simplify::{SimplificationReport, simplification_matches};

@group(0) @binding(0) var<storage,read> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> positions: array<VertexReport>;
@group(0) @binding(2) var<storage,read> normals: array<VertexReport>;
@group(0) @binding(3) var<storage,read> reports: array<SimplificationReport>;
@group(0) @binding(4) var<storage,read_write> counts: array<vec2u>;

@compute @workgroup_size(1)
fn ready_counts(@builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    let ready = checked.ok && simplification_matches(d, positions[m], reports[m])
        && normals_match(d, positions[m], normals[m]);
    counts[m] = select(vec2u(), vec2u(d.vertex_count, d.face_count), ready);
}
