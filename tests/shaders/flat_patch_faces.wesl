// Test-only control. Fuse the three face queries over the static patch
// layout, using the same Nibe functions and output format as FaceQuery.
import pecania::topology::patch::FACE;
import pecania::topology::patch_arena::{
    patch_count, patch_record, slot_end, slot_active, slot_owned,
    face_edge, edge_vertices, global_vertex, global_face,
};
import pecania::parallel::grid::flat_group;
import nibe_gpu::geom::triangle::{triangle_centroid_3d, triangle_area_3d, triangle_normal};

@group(0) @binding(0) var<storage, read> positions: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> geometry: array<vec4f>;

@compute @workgroup_size(64)
fn patch_faces(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) grid: vec3u,
               @builtin(local_invocation_index) lane: u32) {
    let p = flat_group(group, grid);
    if p >= patch_count() { return; }
    let record = patch_record(p);
    let end = slot_end(record, FACE);
    for (var f = lane; f < end; f += 64u) {
        if !slot_active(record, FACE, f) || !slot_owned(record, FACE, f) { continue; }
        var ids: vec3u;
        for (var i = 0u; i < 3u; i++) {
            let side = face_edge(record, f, i);
            let start = edge_vertices(record, side.x)[side.y];
            ids[i] = global_vertex(record, start);
        }
        let a = positions[ids.x].xyz;
        let b = positions[ids.y].xyz;
        let c = positions[ids.z].xyz;
        let row = 2u * global_face(record, f);
        geometry[row] = vec4f(triangle_centroid_3d(a,b,c), triangle_area_3d(a,b,c));
        geometry[row + 1u] = vec4f(triangle_normal(a,b,c), 0.0);
    }
}
