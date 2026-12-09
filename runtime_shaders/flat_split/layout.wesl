// Benchmark variant of `shaders/flat/layout.wesl` (P1.7): the same functions,
// but each mesh's relations live in three separate storage buffers, `ev`,
// `fe` and `ef`, bound here at 6, 7 and 8. The buffer passed as `mesh` holds
// only the header and descriptors, whose `ev`, `fe` and `ef` give where a
// mesh's rows start in the matching relation buffer. Relation accessors
// ignore their `mesh` argument.
//
// `quad.wesl`, `select.wesl` and `batch.wesl` beside this file are exact
// copies of the library's, so the only change is where relations are read
// and written.

@group(0) @binding(6) var<storage, read_write> ev: array<u32>;
@group(0) @binding(7) var<storage, read_write> fe: array<u32>;
@group(0) @binding(8) var<storage, read_write> ef: array<u32>;

public const INVALID: u32 = 0xffffffffu;
public const MESH_MAGIC: u32 = 0x4d4f504du;
public const MESH_LAYOUT_VERSION: u32 = 1u;
public const HEADER_WORDS: u32 = 8u;
public const DESC_WORDS: u32 = 16u;

public alias MeshWords = ptr<storage, array<u32>, read_write>;
public alias ClaimWords = ptr<storage, array<atomic<u32>>, read_write>;
public alias EditWords = ptr<storage, array<u32>, read_write>;

public struct MeshHeader {
    magic: u32,
    version: u32,
    total_words: u32,
    mesh_count: u32,
    desc_base: u32,
    desc_stride: u32,
}

public struct MeshDesc {
    ev: u32,
    fe: u32,
    ef: u32,
    vertex_count: u32,
    edge_count: u32,
    face_count: u32,
    vertex_capacity: u32,
    edge_capacity: u32,
    face_capacity: u32,
    vertex_base: u32,
    edge_base: u32,
    face_base: u32,
    revision: u32,
    claim_base: u32,
    edit_base: u32,
}

public fn mesh_header(mesh: MeshWords) -> MeshHeader {
    return MeshHeader(
        (*mesh)[0], (*mesh)[1], (*mesh)[2], (*mesh)[3], (*mesh)[4], (*mesh)[5],
    );
}

public fn empty_mesh_desc() -> MeshDesc {
    return MeshDesc(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
}

public fn mesh_desc(mesh: MeshWords, m: u32) -> MeshDesc {
    let header = mesh_header(mesh);
    if m >= header.mesh_count {
        return empty_mesh_desc();
    }
    let at = header.desc_base + m * header.desc_stride;
    return MeshDesc(
        (*mesh)[at], (*mesh)[at + 1u], (*mesh)[at + 2u],
        (*mesh)[at + 3u], (*mesh)[at + 4u], (*mesh)[at + 5u],
        (*mesh)[at + 6u], (*mesh)[at + 7u], (*mesh)[at + 8u],
        (*mesh)[at + 9u], (*mesh)[at + 10u], (*mesh)[at + 11u],
        (*mesh)[at + 12u], (*mesh)[at + 13u], (*mesh)[at + 14u],
    );
}

public fn pack_face_edge(edge: u32, reversed: bool) -> u32 {
    return (edge << 1u) | select(0u, 1u, reversed);
}

public fn packed_edge(packed: u32) -> u32 {
    return packed >> 1u;
}

public fn packed_reversed(packed: u32) -> bool {
    return (packed & 1u) == 1u;
}

public fn edge_vertices(mesh: MeshWords, d: MeshDesc, e: u32) -> vec2u {
    let at = d.ev + 2u * e;
    return vec2(ev[at], ev[at + 1u]);
}

public fn edge_faces(mesh: MeshWords, d: MeshDesc, e: u32) -> vec2u {
    let at = d.ef + 2u * e;
    return vec2(ef[at], ef[at + 1u]);
}

public fn face_edges(mesh: MeshWords, d: MeshDesc, f: u32) -> vec3u {
    let at = d.fe + 3u * f;
    return vec3(fe[at], fe[at + 1u], fe[at + 2u]);
}

public fn packed_start(mesh: MeshWords, d: MeshDesc, packed: u32) -> u32 {
    return ev[d.ev + 2u * packed_edge(packed) + (packed & 1u)];
}

public fn packed_end(mesh: MeshWords, d: MeshDesc, packed: u32) -> u32 {
    return ev[d.ev + 2u * packed_edge(packed) + 1u - (packed & 1u)];
}

public fn face_vertices(mesh: MeshWords, d: MeshDesc, f: u32) -> vec3u {
    let edges = face_edges(mesh, d, f);
    return vec3(
        packed_start(mesh, d, edges.x),
        packed_start(mesh, d, edges.y),
        packed_start(mesh, d, edges.z),
    );
}

public fn set_edge_vertices(mesh: MeshWords, d: MeshDesc, e: u32, ends: vec2u) {
    let at = d.ev + 2u * e;
    ev[at] = ends.x;
    ev[at + 1u] = ends.y;
}

public fn set_edge_faces(mesh: MeshWords, d: MeshDesc, e: u32, faces: vec2u) {
    let at = d.ef + 2u * e;
    ef[at] = faces.x;
    ef[at + 1u] = faces.y;
}

public fn set_edge_face(mesh: MeshWords, d: MeshDesc, e: u32, reversed: bool, f: u32) {
    ef[d.ef + 2u * e + select(0u, 1u, reversed)] = f;
}

public fn set_face_edges(mesh: MeshWords, d: MeshDesc, f: u32, edges: vec3u) {
    let at = d.fe + 3u * f;
    fe[at] = edges.x;
    fe[at + 1u] = edges.y;
    fe[at + 2u] = edges.z;
}
