// The packed flat mesh layout: a batch of triangle meshes in one storage
// buffer of `u32` words, read and written through a pointer the caller
// passes in. Nothing here declares a binding, so a kernel may bind the
// buffer wherever it likes.
//
// The buffer starts with a header, then one descriptor per mesh, then each
// mesh's relations. IDs are mesh-local: vertex, edge and face `i` of a mesh
// are its own `i`-th rows, whatever other meshes the buffer holds.
//
// Stored relations, one word per entry:
// - EV, 2 words per edge: its two vertices, in the edge's stored order.
// - FE, 3 words per face, in winding order: `edge << 1 | reversed`, where
//   `reversed` is 1 when the face runs the edge against its stored order.
//   Corner `i` of a face is the vertex where its edge `i` starts.
// - EF, 2 words per edge: the face that runs the edge in stored order, then
//   the face that runs it reversed. A missing face is `INVALID`.
//
// Each relation has room for its mesh's capacity; rows from the count up
// to the capacity are unused and must not be read.
//
// What the caller must pass. Every function in this module group expects a
// valid layout holding valid meshes, and none of them checks for either.
// Check input you have not verified once, before the first edit; edits
// keep a valid mesh valid, so check again only after your own code writes
// the mesh words.
//
// A valid layout:
// - The header holds `MESH_MAGIC` and `MESH_LAYOUT_VERSION`, and every
//   descriptor lies inside the buffer.
// - Each mesh's counts are at most its capacities.
// - Each relation's range, sized by its capacity, lies inside the buffer
//   and overlaps no other range, descriptor or the header.
// - Each mesh's claim and edit scratch ranges lie inside their buffers and
//   overlap no other mesh's.
// - The caller's per-vertex, per-edge and per-face arrays have room for
//   each mesh's base plus its capacity, and no two meshes share elements.
//
// A valid mesh:
// - Every stored vertex, edge and face index is below its count.
// - Each face's three edges run head to tail around three distinct
//   vertices.
// - EF names exactly the faces whose FE entries hold the edge, each in the
//   slot for the direction it runs the edge. So an edge has one or two
//   faces, and two faces run it in opposite directions.
// - No two edges join the same pair of vertices.
// - The faces around each vertex form one fan: a single run of faces, each
//   sharing an edge with the next, closed or open at boundary edges.
//
// What holds on any mesh, valid or not, in a valid layout: an edit writes
// only its own mesh's rows below their counts and its own scratch ranges,
// and every loop ends. Beyond that, the results on an invalid mesh are
// unspecified. In an invalid layout nothing is promised.

// A missing face, vertex or edge.
public const INVALID: u32 = 0xffffffffu;

// The first header word of a packed mesh buffer.
public const MESH_MAGIC: u32 = 0x4d4f504du;
// The layout version this module reads and writes.
public const MESH_LAYOUT_VERSION: u32 = 1u;
// Words in the header, before the first descriptor.
public const HEADER_WORDS: u32 = 8u;
// Words in each mesh's descriptor.
public const DESC_WORDS: u32 = 16u;

// The packed mesh buffer.
public alias MeshWords = ptr<storage, array<u32>, read_write>;
// Per-vertex claim words and bits used while selecting edits.
public alias ClaimWords = ptr<storage, array<atomic<u32>>, read_write>;
// Per-edit candidates, statuses and results.
public alias EditWords = ptr<storage, array<u32>, read_write>;

// The header: `magic` is `MESH_MAGIC`, `version` is `MESH_LAYOUT_VERSION`,
// `total_words` is the length of the whole layout, and mesh `m`'s descriptor
// starts at word `desc_base + m * desc_stride`.
public struct MeshHeader {
    magic: u32,
    version: u32,
    total_words: u32,
    mesh_count: u32,
    desc_base: u32,
    desc_stride: u32,
}

// One mesh's descriptor.
//
// - `ev`, `fe` and `ef`: the word where each relation starts in the mesh
//   buffer.
// - Counts: the rows in use. Capacities: the rows each relation has room
//   for. Counts never exceed capacities.
// - `vertex_base`, `edge_base`, `face_base`: where the mesh's rows start in
//   the caller's own per-vertex, per-edge and per-face arrays, as element
//   indices. Vertex `v` of this mesh is element `vertex_base + v`.
// - `revision`: a number the caller may use to tell versions of the mesh
//   apart. The functions in these modules never change it.
// - `claim_base` and `edit_base`: where the mesh's scratch starts in the
//   claim and edit buffers, in words.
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

// Returns the header of the packed buffer `mesh`.
public fn mesh_header(mesh: MeshWords) -> MeshHeader {
    return MeshHeader(
        (*mesh)[0], (*mesh)[1], (*mesh)[2], (*mesh)[3], (*mesh)[4], (*mesh)[5],
    );
}

// Returns a descriptor with no rows: every count and capacity zero.
public fn empty_mesh_desc() -> MeshDesc {
    return MeshDesc(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
}

// Returns the descriptor of mesh `m`, or an empty descriptor if the buffer
// holds fewer than `m + 1` meshes. The result is read from storage, so a
// kernel must not use it to decide whether to reach a barrier.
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

// Returns the packed FE word for `edge`, run against its stored order when
// `reversed` is true.
public fn pack_face_edge(edge: u32, reversed: bool) -> u32 {
    return (edge << 1u) | select(0u, 1u, reversed);
}

// Returns the edge of a packed FE word.
public fn packed_edge(packed: u32) -> u32 {
    return packed >> 1u;
}

// Returns whether a packed FE word runs its edge against its stored order.
public fn packed_reversed(packed: u32) -> bool {
    return (packed & 1u) == 1u;
}

// Returns the two vertices of edge `e` of mesh `d`, in stored order.
public fn edge_vertices(mesh: MeshWords, d: MeshDesc, e: u32) -> vec2u {
    let at = d.ev + 2u * e;
    return vec2((*mesh)[at], (*mesh)[at + 1u]);
}

// Returns the two faces of edge `e`: the one that runs it in stored order,
// then the one that runs it reversed. A missing face is `INVALID`.
public fn edge_faces(mesh: MeshWords, d: MeshDesc, e: u32) -> vec2u {
    let at = d.ef + 2u * e;
    return vec2((*mesh)[at], (*mesh)[at + 1u]);
}

// Returns the three packed FE words of face `f`, in winding order.
public fn face_edges(mesh: MeshWords, d: MeshDesc, f: u32) -> vec3u {
    let at = d.fe + 3u * f;
    return vec3((*mesh)[at], (*mesh)[at + 1u], (*mesh)[at + 2u]);
}

// Returns the vertex where a face's packed edge `packed` starts, as the face
// runs it.
public fn packed_start(mesh: MeshWords, d: MeshDesc, packed: u32) -> u32 {
    return (*mesh)[d.ev + 2u * packed_edge(packed) + (packed & 1u)];
}

// Returns the vertex where a face's packed edge `packed` ends, as the face
// runs it.
public fn packed_end(mesh: MeshWords, d: MeshDesc, packed: u32) -> u32 {
    return (*mesh)[d.ev + 2u * packed_edge(packed) + 1u - (packed & 1u)];
}

// Returns the corners of face `f` in winding order.
public fn face_vertices(mesh: MeshWords, d: MeshDesc, f: u32) -> vec3u {
    let edges = face_edges(mesh, d, f);
    return vec3(
        packed_start(mesh, d, edges.x),
        packed_start(mesh, d, edges.y),
        packed_start(mesh, d, edges.z),
    );
}

// Sets the vertices of edge `e`, in stored order.
public fn set_edge_vertices(mesh: MeshWords, d: MeshDesc, e: u32, ends: vec2u) {
    let at = d.ev + 2u * e;
    (*mesh)[at] = ends.x;
    (*mesh)[at + 1u] = ends.y;
}

// Sets the two faces of edge `e`: the one that runs it in stored order, then
// the one that runs it reversed.
public fn set_edge_faces(mesh: MeshWords, d: MeshDesc, e: u32, faces: vec2u) {
    let at = d.ef + 2u * e;
    (*mesh)[at] = faces.x;
    (*mesh)[at + 1u] = faces.y;
}

// Sets the face of edge `e` on one side: the side that runs it in stored
// order when `reversed` is false, the other side otherwise.
public fn set_edge_face(mesh: MeshWords, d: MeshDesc, e: u32, reversed: bool, f: u32) {
    (*mesh)[d.ef + 2u * e + select(0u, 1u, reversed)] = f;
}

// Sets the three packed FE words of face `f`, in winding order.
public fn set_face_edges(mesh: MeshWords, d: MeshDesc, f: u32, edges: vec3u) {
    let at = d.fe + 3u * f;
    (*mesh)[at] = edges.x;
    (*mesh)[at + 1u] = edges.y;
    (*mesh)[at + 2u] = edges.z;
}

// Returns the words a mesh's relations take with the given capacities.
public fn mesh_relation_words(edge_capacity: u32, face_capacity: u32) -> u32 {
    return 4u * edge_capacity + 3u * face_capacity;
}

// Returns the words the header and descriptors of `mesh_count` meshes take,
// before the first mesh's relations.
public fn mesh_prefix_words(mesh_count: u32) -> u32 {
    return HEADER_WORDS + DESC_WORDS * mesh_count;
}
