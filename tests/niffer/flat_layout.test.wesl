// Checks the packed flat mesh layout's decoding and accessors on a literal
// buffer of two meshes.
//
// Mesh 0 is two triangles, (0, 1, 2) and (1, 0, 3), sharing edge 0 from 0 to
// 1, with every capacity equal to its count. Mesh 1 is the triangle
// (0, 1, 2) with spare room for one more edge, one more face and two more
// vertices; its unused rows hold INVALID. Every vertex of both is on the
// boundary, so each VE word names the boundary edge leaving it.
import pecania::workgroup::layout::{
    INVALID, MESH_MAGIC, MESH_LAYOUT_VERSION, HEADER_WORDS, DESC_WORDS,
    mesh_header, mesh_desc, mesh_desc_checked, edge_vertices, edge_faces, face_edges,
    face_vertices, vertex_edge, pack_face_edge, packed_edge, packed_reversed, packed_start,
    packed_end, set_edge_vertices, set_edge_faces, set_edge_face, set_face_edges,
    set_mesh_revision, set_vertex_edge, mesh_relation_words, mesh_prefix_words, flip_claim_words, flip_edit_words,
};

const I = 0xffffffffu;

const WORDS = array<u32, 97>(
    // Header: magic, version, total words, meshes, descriptor base and stride.
    0x4d4f504du, 2u, 97u, 2u, 8u, 16u, 0u, 0u,
    // Mesh 0: EV, FE, EF offsets; counts; capacities; attribute bases;
    // revision; claim and edit bases; VE offset.
    40u, 50u, 56u, 4u, 5u, 2u, 4u, 5u, 2u, 0u, 0u, 0u, 7u, 0u, 0u, 66u,
    // Mesh 1.
    70u, 78u, 84u, 3u, 3u, 1u, 5u, 4u, 2u, 4u, 5u, 2u, 0u, 9u, 100u, 92u,
    // Mesh 0 EV, FE, EF, VE.
    0u, 1u, 1u, 2u, 2u, 0u, 0u, 3u, 3u, 1u,
    0u, 2u, 4u, 1u, 6u, 8u,
    0u, 1u, 0u, I, 0u, I, 1u, I, 1u, I,
    6u, 2u, 4u, 8u,
    // Mesh 1 EV, FE, EF, VE.
    0u, 1u, 1u, 2u, 2u, 0u, I, I,
    0u, 2u, 4u, I, I, I,
    0u, I, 0u, I, 0u, I, I, I,
    0u, 2u, 4u, I, I,
);

// Claim and edit words the two meshes' flip scratch needs: mesh 1's claims
// end at 9 + 6, its edits at 100 + 40.
const CLAIM_WORDS = 15u;
const EDIT_WORDS = 140u;

@group(1) @binding(0) var<storage, read_write> mesh: array<u32>;

fn write_words() {
    for (var i = 0u; i < 97u; i++) {
        mesh[i] = WORDS[i];
    }
}

@buffer(mesh, 97u, 0u)
@setup(write_words)
@expects(array<u32, 6>(1u, 2u, 97u, 2u, 8u, 16u))
fn test_header() -> array<u32, 6> {
    let h = mesh_header(&mesh);
    return array(
        select(0u, 1u, h.magic == MESH_MAGIC), h.version, h.total_words, h.mesh_count,
        h.desc_base, h.desc_stride,
    );
}

@buffer(mesh, 97u, 0u)
@setup(write_words)
@expects(array<u32, 16>(70u, 78u, 84u, 3u, 3u, 1u, 5u, 4u, 2u, 4u, 5u, 2u, 0u, 9u, 100u, 92u))
fn test_second_descriptor() -> array<u32, 16> {
    let d = mesh_desc(&mesh, 1u);
    return array(
        d.ev, d.fe, d.ef, d.vertex_count, d.edge_count, d.face_count,
        d.vertex_capacity, d.edge_capacity, d.face_capacity,
        d.vertex_base, d.edge_base, d.face_base, d.revision, d.claim_base, d.edit_base, d.ve,
    );
}

// A mesh past the end reads as empty, however the words beyond look.
@buffer(mesh, 97u, 0u)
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
@buffer(mesh, 97u, 0u)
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
@buffer(mesh, 97u, 0u)
@setup(write_words)
@expects(array<u32, 7>(1u, 2u, 0u, 0xffffffffu, 0u, 1u, 2u))
fn test_relations_are_mesh_local() -> array<u32, 7> {
    let d = mesh_desc(&mesh, 1u);
    let ends = edge_vertices(&mesh, d, 1u);
    let faces = edge_faces(&mesh, d, 2u);
    let corners = face_vertices(&mesh, d, 0u);
    return array(ends.x, ends.y, faces.x, faces.y, corners.x, corners.y, corners.z);
}

// VE words start at their vertex: mesh 0's vertex 3 names edge 4, 3 -> 1,
// and vertex 0 names edge 3, 0 -> 3. Mesh 1's spare vertex holds INVALID.
@buffer(mesh, 97u, 0u)
@setup(write_words)
@expects(array<u32, 7>(8u, 3u, 1u, 6u, 0u, 3u, 0xffffffffu))
fn test_vertex_edges_start_at_their_vertex() -> array<u32, 7> {
    let d = mesh_desc(&mesh, 0u);
    let at_3 = vertex_edge(&mesh, d, 3u);
    let at_0 = vertex_edge(&mesh, d, 0u);
    return array(
        at_3, packed_start(&mesh, d, at_3), packed_end(&mesh, d, at_3),
        at_0, packed_start(&mesh, d, at_0), packed_end(&mesh, d, at_0),
        vertex_edge(&mesh, mesh_desc(&mesh, 1u), 3u),
    );
}

// Packed FE words: edge 0 reversed starts at 1 and ends at 0.
@buffer(mesh, 97u, 0u)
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

// The setters write only the rows they name: mesh 1's spare edge, face and
// vertex get values, and the neighbouring words stay as they were.
@buffer(mesh, 97u, 0u)
@setup(write_words)
@expects(array<u32, 15>(2u, 3u, 0u, 1u, 9u, 6u, 7u, 8u, 4u, 0xffffffffu, 0u, 0xffffffffu, 6u, 8u, 0xffffffffu))
fn test_setters_write_their_rows() -> array<u32, 15> {
    let d = mesh_desc(&mesh, 1u);
    set_edge_vertices(&mesh, d, 3u, vec2(2u, 3u));
    set_edge_faces(&mesh, d, 3u, vec2(0u, 0u));
    set_edge_face(&mesh, d, 3u, true, 1u);
    set_face_edges(&mesh, d, 1u, vec3(6u, 7u, 8u));
    set_edge_face(&mesh, d, 2u, false, 9u);
    set_vertex_edge(&mesh, d, 3u, 6u);
    return array(
        mesh[76], mesh[77], mesh[90], mesh[91], mesh[88],
        mesh[81], mesh[82], mesh[83], mesh[80], mesh[89], mesh[75], mesh[65],
        mesh[95], mesh[69], mesh[96],
    );
}

// Both meshes pass the checked load, which returns the same descriptor as
// `mesh_desc`; a mesh the header does not hold, or scratch one word short,
// is refused.
@buffer(mesh, 97u, 0u)
@setup(write_words)
@expects(array<u32, 7>(1u, 1u, 92u, 100u, 0u, 0u, 0u))
fn test_checked_load_accepts_valid_meshes() -> array<u32, 7> {
    let first = mesh_desc_checked(&mesh, 0u, CLAIM_WORDS, EDIT_WORDS);
    let second = mesh_desc_checked(&mesh, 1u, CLAIM_WORDS, EDIT_WORDS);
    let missing = mesh_desc_checked(&mesh, 2u, CLAIM_WORDS, EDIT_WORDS);
    return array(
        select(0u, 1u, first.ok && first.desc.ve == mesh_desc(&mesh, 0u).ve),
        select(0u, 1u, second.ok), second.desc.ve, second.desc.edit_base,
        select(0u, 1u, missing.ok),
        select(0u, 1u, mesh_desc_checked(&mesh, 1u, CLAIM_WORDS - 1u, EDIT_WORDS).ok),
        select(0u, 1u, mesh_desc_checked(&mesh, 1u, CLAIM_WORDS, EDIT_WORDS - 1u).ok),
    );
}

// One word at a time made wrong in itself, mesh 1 is refused with an empty
// descriptor; restored, it passes. Several faults wrap in `u32`.
@buffer(mesh, 97u, 0u)
@setup(write_words)
@expects(array<u32, 15>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u))
fn test_checked_load_refuses_each_fault() -> array<u32, 15> {
    let d = 24u;
    let faults = array(
        // Header: version, total past the buffer, descriptor table past it.
        vec2(1u, 1u), vec2(2u, 98u), vec2(3u, 0x10000000u),
        // A count above its capacity; an edge capacity past the limit.
        vec2(d + 3u, 6u), vec2(d + 7u, 0x80000000u),
        // EV in the descriptor table; FE wrapping to word 0; VE past the
        // end; VE inside EF; a vertex capacity running VE past the end.
        vec2(d, 39u), vec2(d + 1u, 0xfffffffau), vec2(d + 15u, 93u), vec2(d + 15u, 85u),
        vec2(d + 6u, 6u),
        // Claims past the end; edits past the end and wrapping.
        vec2(d + 13u, 10u), vec2(d + 14u, 101u), vec2(d + 14u, 0xffffffecu),
        // The magic.
        vec2(0u, 0u),
    );
    var out: array<u32, 15>;
    for (var i = 0u; i < 14u; i++) {
        let kept = mesh[faults[i].x];
        mesh[faults[i].x] = faults[i].y;
        let checked = mesh_desc_checked(&mesh, 1u, CLAIM_WORDS, EDIT_WORDS);
        out[i] = select(0u, 1u, checked.ok || checked.desc.vertex_capacity != 0u);
        mesh[faults[i].x] = kept;
    }
    out[14] = select(0u, 1u, mesh_desc_checked(&mesh, 1u, CLAIM_WORDS, EDIT_WORDS).ok);
    return out;
}

// Sizes, and sizes too large for `u32`, which saturate.
@expects(array<u32, 11>(
    30u, 27u, 40u, 8u, 2u,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffc00000u,
))
fn test_sizes() -> array<u32, 11> {
    return array(
        mesh_relation_words(4u, 5u, 2u), mesh_relation_words(5u, 4u, 2u), mesh_prefix_words(2u),
        HEADER_WORDS + 0u * DESC_WORDS, MESH_LAYOUT_VERSION,
        mesh_relation_words(0xffffffffu, 0u, 1u), mesh_relation_words(0u, 0x40000000u, 0u),
        mesh_prefix_words(0x10000000u), flip_claim_words(0xffffffffu),
        flip_edit_words(0x30000000u), flip_claim_words(0xf8000000u),
    );
}

@buffer(mesh, 97u, 0u)
@setup(write_words)
@expects(1u)
fn test_revision_publication_only_writes_a_valid_descriptor() -> u32 {
    set_mesh_revision(&mesh, 2u, 99u);
    set_mesh_revision(&mesh, 0xffffffffu, 101u);
    mesh[8] = 0u;
    set_mesh_revision(&mesh, 0u, 103u);
    mesh[8] = WORDS[8];
    set_mesh_revision(&mesh, 1u, 9u);
    for (var i = 0u; i < 97u; i++) {
        let expected = select(WORDS[i], 9u, i == HEADER_WORDS + DESC_WORDS + 12u);
        if mesh[i] != expected { return 0u; }
    }
    return 1u;
}
