//! Read and write the connections between vertices, edges and faces.
//! A batch of meshes occupies one storage buffer of `u32` words. The caller
//! passes a pointer to the buffer. Nothing here declares a binding, so a
//! kernel may bind the buffer wherever it likes.
//!
//! The buffer starts with a header, then one descriptor per mesh, then each
//! mesh's relations. IDs are mesh-local: vertex, edge and face `i` of a mesh
//! are its own `i`-th rows, whatever other meshes the buffer holds.
//!
//! Stored relations, one word per entry:
//! - EV, 2 words per edge: its two vertices, in the edge's stored order.
//! - FE, 3 words per face, in winding order: `edge << 1 | reversed`, where
//!   `reversed` is 1 when the face runs the edge against its stored order.
//!   Corner `i` of a face is the vertex where its edge `i` starts.
//! - EF, 2 words per edge: the face that runs the edge in stored order, then
//!   the face that runs it reversed. A missing face is `INVALID`.
//! - VE, 1 word per vertex: one edge at the vertex, `edge << 1 | end`, where
//!   the vertex is word `end` of the edge's EV row. It has the format of a
//!   packed FE word, and that word's start is the vertex. A boundary vertex
//!   names the boundary edge that leaves it with a face on its side; a
//!   vertex with no edge holds `INVALID`.
//!
//! Each relation has room for its mesh's capacity; rows from the count up
//! to the capacity are unused and must not be read.
//!
//! Query and edit operations expect a valid layout holding valid meshes.
//! On unverified input check the layout on the host, then check each mesh
//! on the host or with `validate::validate_mesh`. The checked descriptor
//! loads alone cannot establish topology. Edits keep a valid mesh valid,
//! so check again only after your own code writes the mesh words.
//!
//! A valid layout:
//! - The header holds `MESH_MAGIC` and `MESH_LAYOUT_VERSION`, and every
//!   descriptor lies inside the buffer.
//! - Each mesh's counts are at most its capacities, and its edge capacity is
//!   at most `MAX_EDGE_CAPACITY`.
//! - Each relation's range, sized by its capacity, lies inside the buffer
//!   and overlaps no other range, descriptor or the header.
//! - Each mesh's claim and edit scratch ranges, sized by `flip_claim_words`
//!   and `flip_edit_words`, lie inside their buffers and overlap no other
//!   mesh's.
//! - Each attribute base plus capacity fits in a u32. Capacity ranges
//!   for the same kind are disjoint. Supply arrays covering all nonempty
//!   allocations unless the operation explicitly checks shorter bindings.
//!   For example, growth_bindings checks live rows and limits admission
//!   to the spare rows actually present.
//!
//! A valid mesh:
//! - Every stored vertex, edge and face index is below its count.
//! - Each face's three edges run head to tail around three distinct
//!   vertices.
//! - EF names exactly the faces whose FE entries hold the edge, each in the
//!   slot for the direction it runs the edge. So an edge has one or two
//!   faces, and two faces run it in opposite directions.
//! - No two edges join the same pair of vertices.
//! - The faces around each vertex form one fan: a single run of faces, each
//!   sharing an edge with the next, closed or open at boundary edges.
//! - Each vertex with an edge has a VE entry naming one of its edges, with
//!   the end that is the vertex. A boundary vertex's entry names the
//!   boundary edge whose one face starts the edge at the vertex. Every other
//!   vertex holds `INVALID`.
//!
//! What holds on any mesh words at all. A kernel loads each descriptor with
//! `mesh_desc_checked` and edits nothing when it refuses. A descriptor that
//! is wrong in itself is then refused before anything is written, and,
//! provided no two meshes' ranges overlap, an edit writes only its own
//! mesh's live rows, reserved new rows within capacity, descriptor counts,
//! revision and scratch ranges. Every loop ends. Beyond that, the results on an invalid mesh are unspecified.
//!
//! `mesh_desc_checked` cannot see other meshes' ranges or the caller's own
//! arrays. Whether ranges overlap, and whether the caller's arrays have room,
//! is for the layout validator, run once on a layout the library did not
//! build.

/// A missing face, vertex or edge.
public const INVALID: u32 = 0xffffffffu;

/// The first header word of a packed mesh buffer.
public const MESH_MAGIC: u32 = 0x4d4f504du;
/// The layout version this module reads and writes.
public const MESH_LAYOUT_VERSION: u32 = 2u;
/// Words in the header, before the first descriptor.
public const HEADER_WORDS: u32 = 8u;
/// Words in each mesh's descriptor.
public const DESC_WORDS: u32 = 16u;
const REVISION_WORD: u32 = 12u;
/// The largest edge capacity a mesh may have. Below it, no packed FE or VE
/// word equals `INVALID`.
public const MAX_EDGE_CAPACITY: u32 = 0x7fffffffu;
/// Words of the per-mesh result block at the start of a mesh's edit scratch.
public const FLIP_RESULT_WORDS: u32 = 16u;
/// Words per flip candidate: its edge, then a, b, c and d.
public const FLIP_CANDIDATE_WORDS: u32 = 5u;

/// The packed mesh buffer. Linked with the `mesh_read_only` condition, it
/// is a read-only pointer, so a kernel may bind the mesh as
/// `var<storage, read>`; every function that writes the mesh is then left out.
@if(mesh_read_only)
public alias MeshWords = ptr<storage, array<u32>, read>;
@else
public alias MeshWords = ptr<storage, array<u32>, read_write>;
/// Per-vertex claim words and bits used while selecting edits.
public alias ClaimWords = ptr<storage, array<atomic<u32>>, read_write>;
/// Per-edit candidates, statuses and results.
public alias EditWords = ptr<storage, array<u32>, read_write>;

/// The header: `magic` is `MESH_MAGIC`, `version` is `MESH_LAYOUT_VERSION`,
/// `total_words` is the length of the whole layout, and mesh `m`'s descriptor
/// starts at word `desc_base + m * desc_stride`.
public struct MeshHeader {
    magic: u32,
    version: u32,
    total_words: u32,
    mesh_count: u32,
    desc_base: u32,
    desc_stride: u32,
}

/// One mesh's descriptor.
///
/// - `ev`, `fe`, `ef` and `ve`: the word where each relation starts in the
///   mesh buffer.
/// - Counts: the rows in use. Capacities: the rows each relation has room
///   for. Counts never exceed capacities.
/// - `vertex_base`, `edge_base`, `face_base`: where the mesh's rows start in
///   the caller's own per-vertex, per-edge and per-face arrays, as element
///   indices. Vertex `v` of this mesh is element `vertex_base + v`.
/// - `revision`: a number the caller may use to tell versions of the mesh
///   apart. Only an explicit publication by the caller changes it.
/// - `claim_base` and `edit_base`: where the mesh's scratch starts in the
///   claim and edit buffers, in words.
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
    ve: u32,
}

/// A zero-length prefix never dereferences its base. This matters for
/// imported empty allocations whose bases lie beyond the binding.
public fn attribute_rows_fit(base: u32, count: u32, length: u32) -> bool {
    return count == 0u || (base <= length && count <= length - base);
}

/// Local capacity checks for application arrays. Length counts entries,
/// e.g. vec2f values for a corner array. The caller still checks
/// descriptor validity and disjointness across the batch.
public fn vertex_rows_fit(d: MeshDesc, length: u32) -> bool {
    return attribute_rows_fit(d.vertex_base, d.vertex_capacity, length);
}

public fn edge_rows_fit(d: MeshDesc, length: u32) -> bool {
    return attribute_rows_fit(d.edge_base, d.edge_capacity, length);
}

public fn face_rows_fit(d: MeshDesc, length: u32) -> bool {
    return attribute_rows_fit(d.face_base, d.face_capacity, length);
}

/// Three consecutive values per face. Divide first to avoid u32 wrap.
public fn corner_rows_fit(d: MeshDesc, length: u32) -> bool {
    return face_rows_fit(d, length / 3u);
}

/// Returns the header of the packed buffer `mesh`.
public fn mesh_header(mesh: MeshWords) -> MeshHeader {
    return MeshHeader(
        (*mesh)[0], (*mesh)[1], (*mesh)[2], (*mesh)[3], (*mesh)[4], (*mesh)[5],
    );
}

/// Returns a descriptor with no rows: every count and capacity zero.
public fn empty_mesh_desc() -> MeshDesc {
    return MeshDesc(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
}

/// Returns the descriptor of mesh `m`, or an empty descriptor if the buffer
/// holds fewer than `m + 1` meshes. Nothing else is checked: on a layout
/// you have not verified, use `mesh_desc_checked`. The result is read from
/// storage, so a kernel must not use it to decide whether to reach a
/// barrier.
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
        (*mesh)[at + REVISION_WORD], (*mesh)[at + 13u], (*mesh)[at + 14u], (*mesh)[at + 15u],
    );
}

/// A descriptor from `mesh_desc_checked`: `ok` is true when the checks
/// passed, and then `desc` is mesh `m`'s descriptor. When `ok` is false,
/// `desc` is empty and must not be passed to any edit.
public struct CheckedMeshDesc {
    ok: bool,
    desc: MeshDesc,
}

// Returns whether `rows` rows of `stride` words starting at word `start`
// lie inside words `floor` up to `limit`, with `floor <= limit`.
fn rows_fit(start: u32, rows: u32, stride: u32, floor: u32, limit: u32) -> bool {
    return start >= floor && start <= limit && rows <= (limit - start) / stride;
}

// Returns whether two word ranges share no word. An empty range shares
// none. Both ranges must end at or below `0xffffffff`.
fn ranges_disjoint(first: u32, first_len: u32, second: u32, second_len: u32) -> bool {
    return first_len == 0u || second_len == 0u
        || first + first_len <= second || second + second_len <= first;
}

// Returns `bits` divided by 32, rounded up.
fn words_for_bits(bits: u32) -> u32 {
    return bits / 32u + select(0u, 1u, bits % 32u != 0u);
}

/// Returns mesh `m`'s descriptor and whether it passes every check that
/// needs only the header and that descriptor, for a kernel that edits the
/// mesh with the flip functions. `claim_words` and `edit_words` are the
/// lengths in words of the claim and edit buffers the kernel will pass, such
/// as `arrayLength(&claims)`.
///
/// It makes the checks of `mesh_desc_checked_rows`, and checks that the
/// mesh's flip scratch, sized by `flip_claim_words` and `flip_edit_words`,
/// lies inside the claim and edit buffers.
///
/// It does not check other meshes' ranges, the caller's own arrays or the
/// mesh's topology. The result is read from storage, so a kernel that
/// branches on `ok` around a barrier must first make it workgroup-uniform,
/// for example with Nibe's `broadcast_u32` from one lane.
public fn mesh_desc_checked(mesh: MeshWords, m: u32, claim_words: u32, edit_words: u32) -> CheckedMeshDesc {
    let refused = CheckedMeshDesc(false, empty_mesh_desc());
    let checked = mesh_desc_checked_rows(mesh, m);
    if !checked.ok {
        return refused;
    }
    let d = checked.desc;

    // Flip scratch: claim words then taken bits; the result block then a
    // candidate and a status per edge.
    if d.claim_base > claim_words || d.vertex_capacity > claim_words - d.claim_base
        || words_for_bits(d.vertex_capacity) > claim_words - d.claim_base - d.vertex_capacity {
        return refused;
    }
    if d.edit_base > edit_words || FLIP_RESULT_WORDS > edit_words - d.edit_base
        || d.edge_capacity > (edit_words - d.edit_base - FLIP_RESULT_WORDS) / (FLIP_CANDIDATE_WORDS + 1u) {
        return refused;
    }
    return checked;
}

/// Returns mesh `m`'s descriptor and whether its header and rows pass every
/// check that needs only the header and that descriptor, for a kernel that
/// reads the mesh and uses no scratch, such as one running queries.
///
/// It checks that:
/// - the header holds `MESH_MAGIC` and `MESH_LAYOUT_VERSION`, its total
///   length fits in `mesh`, and the descriptor table, which holds mesh `m`,
///   lies inside that length;
/// - each count is at most its capacity, and the edge capacity at most
///   `MAX_EDGE_CAPACITY`;
/// - each of the four relations' ranges lies inside the total length, after
///   the header and descriptor table, and clear of the other three;
/// - attribute bases plus capacities fit in a u32 before applying strides.
///
/// It does not check scratch, other meshes' ranges, the caller's own arrays
/// or the mesh's topology. The result is read from storage, so a kernel that
/// branches on `ok` around a barrier must first make it workgroup-uniform.
public fn mesh_desc_checked_rows(mesh: MeshWords, m: u32) -> CheckedMeshDesc {
    let refused = CheckedMeshDesc(false, empty_mesh_desc());

    // The header, then the descriptor table, against the buffer's length.
    let length = arrayLength(mesh);
    if length < HEADER_WORDS {
        return refused;
    }
    let h = mesh_header(mesh);
    if h.magic != MESH_MAGIC || h.version != MESH_LAYOUT_VERSION || h.total_words > length
        || h.desc_stride != DESC_WORDS || h.desc_base < HEADER_WORDS || h.desc_base > h.total_words {
        return refused;
    }
    if h.mesh_count > (h.total_words - h.desc_base) / DESC_WORDS || m >= h.mesh_count {
        return refused;
    }
    let prefix = h.desc_base + DESC_WORDS * h.mesh_count;
    let d = mesh_desc(mesh, m);

    // Counts and capacities.
    if d.vertex_count > d.vertex_capacity || d.edge_count > d.edge_capacity
        || d.face_count > d.face_capacity || d.edge_capacity > MAX_EDGE_CAPACITY {
        return refused;
    }
    if d.vertex_base > 0xffffffffu - d.vertex_capacity
        || d.edge_base > 0xffffffffu - d.edge_capacity
        || d.face_base > 0xffffffffu - d.face_capacity {
        return refused;
    }

    // Each relation inside the buffer, then clear of the others.
    let total = h.total_words;
    if !rows_fit(d.ev, d.edge_capacity, 2u, prefix, total)
        || !rows_fit(d.fe, d.face_capacity, 3u, prefix, total)
        || !rows_fit(d.ef, d.edge_capacity, 2u, prefix, total)
        || !rows_fit(d.ve, d.vertex_capacity, 1u, prefix, total) {
        return refused;
    }
    let ev_len = 2u * d.edge_capacity;
    let fe_len = 3u * d.face_capacity;
    let ef_len = 2u * d.edge_capacity;
    let ve_len = d.vertex_capacity;
    if !ranges_disjoint(d.ev, ev_len, d.fe, fe_len) || !ranges_disjoint(d.ev, ev_len, d.ef, ef_len)
        || !ranges_disjoint(d.ev, ev_len, d.ve, ve_len) || !ranges_disjoint(d.fe, fe_len, d.ef, ef_len)
        || !ranges_disjoint(d.fe, fe_len, d.ve, ve_len) || !ranges_disjoint(d.ef, ef_len, d.ve, ve_len) {
        return refused;
    }

    return CheckedMeshDesc(true, d);
}

/// Returns the packed FE word for `edge`, run against its stored order when
/// `reversed` is true.
public fn pack_face_edge(edge: u32, reversed: bool) -> u32 {
    return (edge << 1u) | select(0u, 1u, reversed);
}

/// Returns the edge of a packed FE word.
public fn packed_edge(packed: u32) -> u32 {
    return packed >> 1u;
}

/// Returns whether a packed FE word runs its edge against its stored order.
public fn packed_reversed(packed: u32) -> bool {
    return (packed & 1u) == 1u;
}

/// Returns the two vertices of edge `e` of mesh `d`, in stored order.
public fn edge_vertices(mesh: MeshWords, d: MeshDesc, e: u32) -> vec2u {
    let at = d.ev + 2u * e;
    return vec2((*mesh)[at], (*mesh)[at + 1u]);
}

/// Returns the two faces of edge `e`: the one that runs it in stored order,
/// then the one that runs it reversed. A missing face is `INVALID`.
public fn edge_faces(mesh: MeshWords, d: MeshDesc, e: u32) -> vec2u {
    let at = d.ef + 2u * e;
    return vec2((*mesh)[at], (*mesh)[at + 1u]);
}

/// Returns the three packed FE words of face `f`, in winding order.
public fn face_edges(mesh: MeshWords, d: MeshDesc, f: u32) -> vec3u {
    let at = d.fe + 3u * f;
    return vec3((*mesh)[at], (*mesh)[at + 1u], (*mesh)[at + 2u]);
}

/// Returns the vertex where a face's packed edge `packed` starts, as the face
/// runs it.
public fn packed_start(mesh: MeshWords, d: MeshDesc, packed: u32) -> u32 {
    return (*mesh)[d.ev + 2u * packed_edge(packed) + (packed & 1u)];
}

/// Returns the vertex where a face's packed edge `packed` ends, as the face
/// runs it.
public fn packed_end(mesh: MeshWords, d: MeshDesc, packed: u32) -> u32 {
    return (*mesh)[d.ev + 2u * packed_edge(packed) + 1u - (packed & 1u)];
}

/// Returns the corners of face `f` in winding order.
public fn face_vertices(mesh: MeshWords, d: MeshDesc, f: u32) -> vec3u {
    let edges = face_edges(mesh, d, f);
    return vec3(
        packed_start(mesh, d, edges.x),
        packed_start(mesh, d, edges.y),
        packed_start(mesh, d, edges.z),
    );
}

/// Returns the VE word of vertex `v` of mesh `d`: one edge at `v` as
/// `edge << 1 | end`, or `INVALID` if `v` has no edge. `packed_start` of a
/// word that is not `INVALID` is `v`.
public fn vertex_edge(mesh: MeshWords, d: MeshDesc, v: u32) -> u32 {
    return (*mesh)[d.ve + v];
}

/// Publish the caller's topology revision from one lane after edits have
/// completed and all lanes have synchronized storage. Refuses an invalid
/// descriptor or mesh ID. Invalidate caches before reusing a revision.
@if(!mesh_read_only)
public fn set_mesh_revision(mesh: MeshWords, m: u32, revision: u32) {
    if !mesh_desc_checked_rows(mesh, m).ok { return; }
    let header = mesh_header(mesh);
    let at = header.desc_base + m * header.desc_stride;
    (*mesh)[at + REVISION_WORD] = revision;
}

/// Publish nondecreasing live counts and the caller's revision in one
/// lane after synchronizing all writes. Counts are vertex, edge, face.
/// Readers may resume after another storage barrier or in a later dispatch.
/// Requires a checked layout and complete initialization of every new row.
@if(!mesh_read_only)
public fn set_mesh_growth(mesh: MeshWords, m: u32, counts: vec3u, revision: u32) {
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    if !checked.ok || any(counts < vec3(d.vertex_count, d.edge_count, d.face_count))
        || any(counts > vec3(d.vertex_capacity, d.edge_capacity, d.face_capacity)) {
        return;
    }
    publish_counts(mesh, m, counts, revision);
}

/// Publish nonincreasing live counts. The caller must have completed
/// all row moves, retirements, attribute updates and repairs first.
@if(!mesh_read_only)
public fn set_mesh_shrink(mesh: MeshWords, m: u32, counts: vec3u, revision: u32) {
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    if !checked.ok || any(counts > vec3(d.vertex_count, d.edge_count, d.face_count)) {
        return;
    }
    publish_counts(mesh, m, counts, revision);
}

@if(!mesh_read_only)
fn publish_counts(mesh: MeshWords, m: u32, counts: vec3u, revision: u32) {
    let header = mesh_header(mesh);
    let at = header.desc_base + m * header.desc_stride;
    (*mesh)[at + 3u] = counts.x;
    (*mesh)[at + 4u] = counts.y;
    (*mesh)[at + 5u] = counts.z;
    (*mesh)[at + REVISION_WORD] = revision;
}

/// Sets the VE word of vertex `v` of mesh `d` to `packed`, which must be
/// `edge << 1 | end` for an edge whose EV word `end` is `v`, or `INVALID`.
@if(!mesh_read_only)
public fn set_vertex_edge(mesh: MeshWords, d: MeshDesc, v: u32, packed: u32) {
    (*mesh)[d.ve + v] = packed;
}

/// Sets the vertices of edge `e`, in stored order.
@if(!mesh_read_only)
public fn set_edge_vertices(mesh: MeshWords, d: MeshDesc, e: u32, ends: vec2u) {
    let at = d.ev + 2u * e;
    (*mesh)[at] = ends.x;
    (*mesh)[at + 1u] = ends.y;
}

/// Sets the two faces of edge `e`: the one that runs it in stored order, then
/// the one that runs it reversed.
@if(!mesh_read_only)
public fn set_edge_faces(mesh: MeshWords, d: MeshDesc, e: u32, faces: vec2u) {
    let at = d.ef + 2u * e;
    (*mesh)[at] = faces.x;
    (*mesh)[at + 1u] = faces.y;
}

/// Sets the face of edge `e` on one side: the side that runs it in stored
/// order when `reversed` is false, the other side otherwise.
@if(!mesh_read_only)
public fn set_edge_face(mesh: MeshWords, d: MeshDesc, e: u32, reversed: bool, f: u32) {
    (*mesh)[d.ef + 2u * e + select(0u, 1u, reversed)] = f;
}

/// Sets the three packed FE words of face `f`, in winding order.
@if(!mesh_read_only)
public fn set_face_edges(mesh: MeshWords, d: MeshDesc, f: u32, edges: vec3u) {
    let at = d.fe + 3u * f;
    (*mesh)[at] = edges.x;
    (*mesh)[at + 1u] = edges.y;
    (*mesh)[at + 2u] = edges.z;
}

// Returns `a + b`, or `0xffffffff` if the sum does not fit in `u32`.
fn saturating_add(a: u32, b: u32) -> u32 {
    return select(a + b, 0xffffffffu, a > 0xffffffffu - b);
}

// Returns `a * b` for a nonzero `b`, or `0xffffffff` if the product does not
// fit in `u32`.
fn saturating_mul(a: u32, b: u32) -> u32 {
    return select(a * b, 0xffffffffu, a > 0xffffffffu / b);
}

/// Returns the words a mesh's relations take with the given capacities, or
/// `0xffffffff` if that does not fit in `u32`.
public fn mesh_relation_words(vertex_capacity: u32, edge_capacity: u32, face_capacity: u32) -> u32 {
    let edges_and_faces = saturating_add(saturating_mul(edge_capacity, 4u), saturating_mul(face_capacity, 3u));
    return saturating_add(vertex_capacity, edges_and_faces);
}

/// Returns the words the header and descriptors of `mesh_count` meshes take,
/// before the first mesh's relations, or `0xffffffff` if that does not fit in
/// `u32`.
public fn mesh_prefix_words(mesh_count: u32) -> u32 {
    return saturating_add(HEADER_WORDS, saturating_mul(mesh_count, DESC_WORDS));
}

/// Returns the claim-buffer words one mesh needs for flips: a claim word per
/// vertex of capacity, then a taken bit per vertex in whole words. Returns
/// `0xffffffff` if that does not fit in `u32`.
public fn flip_claim_words(vertex_capacity: u32) -> u32 {
    return saturating_add(vertex_capacity, words_for_bits(vertex_capacity));
}

/// Returns the edit-buffer words one mesh needs for flips: the result block,
/// then a candidate and a status word per edge of capacity. Returns
/// `0xffffffff` if that does not fit in `u32`.
public fn flip_edit_words(edge_capacity: u32) -> u32 {
    return saturating_add(FLIP_RESULT_WORDS, saturating_mul(edge_capacity, FLIP_CANDIDATE_WORDS + 1u));
}
