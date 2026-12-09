// Checks the packed flat mesh layout's decoding and accessors on a literal
// buffer of two meshes.
//
// Mesh 0 is two triangles, (0, 1, 2) and (1, 0, 3), sharing edge 0 from 0 to
// 1, with every capacity equal to its count. Mesh 1 is the triangle
// (0, 1, 2) with spare room for one more edge, one more face and two more
// vertices; its unused rows hold INVALID.
import mopmesh::flat::layout::{
    INVALID, MESH_MAGIC, MESH_LAYOUT_VERSION, HEADER_WORDS, DESC_WORDS,
    mesh_header, mesh_desc, edge_vertices, edge_faces, face_edges, face_vertices,
    pack_face_edge, packed_edge, packed_reversed, packed_start, packed_end,
    set_edge_vertices, set_edge_faces, set_edge_face, set_face_edges,
    mesh_relation_words, mesh_prefix_words,
};

const I = 0xffffffffu;

const WORDS = array<u32, 88>(
    // Header: magic, version, total words, meshes, descriptor base and stride.
    0x4d4f504du, 1u, 88u, 2u, 8u, 16u, 0u, 0u,
    // Mesh 0: EV, FE, EF offsets; counts; capacities; attribute bases;
    // revision; claim and edit bases; reserved.
    40u, 50u, 56u, 4u, 5u, 2u, 4u, 5u, 2u, 0u, 0u, 0u, 7u, 0u, 0u, 0u,
    // Mesh 1.
    66u, 74u, 80u, 3u, 3u, 1u, 5u, 4u, 2u, 4u, 5u, 2u, 0u, 9u, 100u, 0u,
    // Mesh 0 EV, FE, EF.
    0u, 1u, 1u, 2u, 2u, 0u, 0u, 3u, 3u, 1u,
    0u, 2u, 4u, 1u, 6u, 8u,
    0u, 1u, 0u, I, 0u, I, 1u, I, 1u, I,
    // Mesh 1 EV, FE, EF.
    0u, 1u, 1u, 2u, 2u, 0u, I, I,
    0u, 2u, 4u, I, I, I,
    0u, I, 0u, I, 0u, I, I, I,
);

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;

fn write_words() {
    for (var i = 0u; i < 88u; i++) {
        mesh[i] = WORDS[i];
    }
}

@buffer(mesh, 88u, 0u)
@setup(write_words)
@expects(array<u32, 6>(1u, 1u, 88u, 2u, 8u, 16u))
fn test_header() -> array<u32, 6> {
    let h = mesh_header(&mesh);
    return array(
        select(0u, 1u, h.magic == MESH_MAGIC), h.version, h.total_words, h.mesh_count,
        h.desc_base, h.desc_stride,
    );
}

@buffer(mesh, 88u, 0u)
@setup(write_words)
@expects(array<u32, 15>(66u, 74u, 80u, 3u, 3u, 1u, 5u, 4u, 2u, 4u, 5u, 2u, 0u, 9u, 100u))
fn test_second_descriptor() -> array<u32, 15> {
    let d = mesh_desc(&mesh, 1u);
    return array(
        d.ev, d.fe, d.ef, d.vertex_count, d.edge_count, d.face_count,
        d.vertex_capacity, d.edge_capacity, d.face_capacity,
        d.vertex_base, d.edge_base, d.face_base, d.revision, d.claim_base, d.edit_base,
    );
}

// A mesh past the end reads as empty, however the words beyond look.
@buffer(mesh, 88u, 0u)
@setup(write_words)
@expects(array<u32, 7>(0u, 0u, 0u, 0u, 0u, 0u, 7u))
fn test_missing_mesh_is_empty() -> array<u32, 7> {
    let d = mesh_desc(&mesh, 2u);
    let first = mesh_desc(&mesh, 0u);
    return array(
        d.vertex_count, d.edge_count, d.face_count,
        d.vertex_capacity, d.edge_capacity, d.face_capacity, first.revision,
    );
}

// Relations of mesh 0, through each accessor.
@buffer(mesh, 88u, 0u)
@setup(write_words)
@expects(array<u32, 12>(3u, 1u, 0u, 1u, 1u, 6u, 8u, 1u, 0u, 3u, 1u, 0xffffffffu))
fn test_relations_of_the_first_mesh() -> array<u32, 12> {
    let d = mesh_desc(&mesh, 0u);
    let ends = edge_vertices(&mesh, d, 4u);
    let faces = edge_faces(&mesh, d, 0u);
    let edges = face_edges(&mesh, d, 1u);
    let corners = face_vertices(&mesh, d, 1u);
    return array(
        ends.x, ends.y, faces.x, faces.y, edges.x, edges.y, edges.z,
        corners.x, corners.y, corners.z, edge_faces(&mesh, d, 3u).x, edge_faces(&mesh, d, 3u).y,
    );
}

// The second mesh's relations are mesh-local: its edge 0 and face 0 are its
// own, not the first mesh's.
@buffer(mesh, 88u, 0u)
@setup(write_words)
@expects(array<u32, 7>(1u, 2u, 0u, 0xffffffffu, 0u, 1u, 2u))
fn test_relations_are_mesh_local() -> array<u32, 7> {
    let d = mesh_desc(&mesh, 1u);
    let ends = edge_vertices(&mesh, d, 1u);
    let faces = edge_faces(&mesh, d, 2u);
    let corners = face_vertices(&mesh, d, 0u);
    return array(ends.x, ends.y, faces.x, faces.y, corners.x, corners.y, corners.z);
}

// Packed FE words: edge 0 reversed starts at 1 and ends at 0.
@buffer(mesh, 88u, 0u)
@setup(write_words)
@expects(array<u32, 7>(13u, 6u, 6u, 1u, 0u, 1u, 0u))
fn test_packed_face_edges() -> array<u32, 7> {
    let d = mesh_desc(&mesh, 0u);
    return array(
        pack_face_edge(6u, true), pack_face_edge(3u, false), packed_edge(13u),
        select(0u, 1u, packed_reversed(13u)), select(0u, 1u, packed_reversed(6u)),
        packed_start(&mesh, d, pack_face_edge(0u, true)), packed_end(&mesh, d, pack_face_edge(0u, true)),
    );
}

// The setters write only the rows they name: mesh 1's spare edge and face
// get values, and the neighbouring words stay as they were.
@buffer(mesh, 88u, 0u)
@setup(write_words)
@expects(array<u32, 12>(2u, 3u, 0u, 1u, 9u, 6u, 7u, 8u, 4u, 0xffffffffu, 0u, 0xffffffffu))
fn test_setters_write_their_rows() -> array<u32, 12> {
    let d = mesh_desc(&mesh, 1u);
    set_edge_vertices(&mesh, d, 3u, vec2(2u, 3u));
    set_edge_faces(&mesh, d, 3u, vec2(0u, 0u));
    set_edge_face(&mesh, d, 3u, true, 1u);
    set_face_edges(&mesh, d, 1u, vec3(6u, 7u, 8u));
    set_edge_face(&mesh, d, 2u, false, 9u);
    return array(
        mesh[72], mesh[73], mesh[86], mesh[87], mesh[84],
        mesh[77], mesh[78], mesh[79], mesh[76], mesh[85], mesh[71], mesh[65],
    );
}

@expects(array<u32, 5>(26u, 22u, 40u, 8u, 1u))
fn test_sizes() -> array<u32, 5> {
    return array(
        mesh_relation_words(5u, 2u), mesh_relation_words(4u, 2u), mesh_prefix_words(2u),
        HEADER_WORDS + 0u * DESC_WORDS, MESH_LAYOUT_VERSION,
    );
}
