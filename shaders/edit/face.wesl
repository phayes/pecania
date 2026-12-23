//! Check a face and collect its corners and edges before insertion or
//! splitting.
import package::mesh::layout::{MeshWords, MeshDesc, face_edges, packed_edge, packed_start, packed_end};

/// Face-local snapshot. outer holds the original three oriented FE words.
/// Read the other fields only when ok is true.
public struct FaceSnapshot {
    ok: bool,
    face: u32,
    vertices: vec3u,
    outer: vec3u,
}

/// Requires a checked descriptor. Test both range and ownership before
/// allocating IDs. Adjacent faces own opposite scalar EF words. Finish
/// these reads before any potentially overlapping rewrite.
public fn checked_face(mesh: MeshWords, d: MeshDesc, face: u32) -> FaceSnapshot {
    var out: FaceSnapshot;
    if face >= d.face_count { return out; }
    let outer = face_edges(mesh, d, face);
    var vertices: vec3u;
    for (var i = 0u; i < 3u; i++) {
        let w = outer[i];
        if packed_edge(w) >= d.edge_count { return out; }
        if (*mesh)[d.ef + w] != face { return out; }
        vertices[i] = packed_start(mesh, d, w);
        if vertices[i] >= d.vertex_count { return out; }
    }
    for (var i = 0u; i < 3u; i++) {
        let next = (i + 1u) % 3u;
        if vertices[i] == vertices[next] || packed_end(mesh, d, outer[i]) != vertices[next] {
            return out;
        }
    }
    return FaceSnapshot(true, face, vertices, outer);
}
