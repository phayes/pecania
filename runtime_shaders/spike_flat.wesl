// Spike: edge flips on a flat, ribbon-free triangle mesh held in storage
// buffers. A batch holds many meshes; each mesh is a range of every buffer,
// given by its descriptor, and stores mesh-local IDs.
//
// The functions take the relation buffers as storage pointers, so they
// declare no bindings and a kernel may bind the buffers wherever it likes.
//
// Stored relations, one `u32` word per entry:
// - EV, 2 words per edge: its two vertices, in the edge's stored order.
// - FE, 3 words per face, in winding order: `edge << 1 | reversed`, where
//   `reversed` is 1 when the face runs the edge against its stored order.
//   Corner `i` of the face is where its edge `i` starts.
// - EF, 2 words per edge: the face that runs the edge in stored order, then
//   the face that runs it reversed. A missing face is INVALID.

import constants::FAULT;

public const INVALID: u32 = 0xffffffffu;

// Words per mesh in the descriptor buffer.
public const DESC_WORDS: u32 = 8u;

// Where one mesh's rows start in each buffer, and how many it has. Vertex
// rows are positions and other per-vertex words; edge rows are EV and EF;
// face rows are FE.
public struct MeshDesc {
    vertex_base: u32,
    vertex_count: u32,
    edge_base: u32,
    edge_count: u32,
    face_base: u32,
    face_count: u32,
}

public alias Words = ptr<storage, array<u32>, read_write>;
public alias ReadWords = ptr<storage, array<u32>, read>;

// Returns the descriptor of mesh `m`.
public fn mesh_desc(desc: ReadWords, m: u32) -> MeshDesc {
    let at = m * DESC_WORDS;
    return MeshDesc(
        (*desc)[at], (*desc)[at + 1u], (*desc)[at + 2u],
        (*desc)[at + 3u], (*desc)[at + 4u], (*desc)[at + 5u],
    );
}

// The two triangles on an edge. `first` runs a -> b -> c and holds the edge
// at `first_slot`; `second` runs b -> a -> d and holds it at `second_slot`.
// Vertices, faces and `edge` are mesh-local. `ok` is false for a boundary
// edge or when c equals d, and then the other fields are unspecified.
public struct Quad {
    ok: bool,
    edge: u32,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    first: u32,
    second: u32,
    first_slot: u32,
    second_slot: u32,
}

fn face_edges(fe: Words, d: MeshDesc, face: u32) -> array<u32, 3> {
    let at = (d.face_base + face) * 3u;
    return array((*fe)[at], (*fe)[at + 1u], (*fe)[at + 2u]);
}

// Returns the slot (0, 1 or 2) of `edge` in a face's packed edges, or 0 if
// the face doesn't hold it.
fn slot_of(edges: array<u32, 3>, edge: u32) -> u32 {
    return select(select(0u, 2u, (edges[2] >> 1u) == edge), 1u, (edges[1] >> 1u) == edge);
}

// Returns the vertex where a face's packed edge starts.
fn start_of(ev: Words, d: MeshDesc, packed: u32) -> u32 {
    return (*ev)[(d.edge_base + (packed >> 1u)) * 2u + (packed & 1u)];
}

// Finds the two triangles on mesh-local edge `edge` of mesh `d`.
public fn quad_of(ev: Words, fe: Words, ef: Words, d: MeshDesc, edge: u32) -> Quad {
    var q: Quad;
    q.ok = false;
    q.edge = edge;
    let at = (d.edge_base + edge) * 2u;
    q.first = (*ef)[at];
    q.second = (*ef)[at + 1u];
    if (q.first == INVALID || q.second == INVALID) { return q; }
    q.a = (*ev)[at];
    q.b = (*ev)[at + 1u];

    // The edge after next starts at c in the first face and at d in the second.
    let first = face_edges(fe, d, q.first);
    let second = face_edges(fe, d, q.second);
    q.first_slot = slot_of(first, edge);
    q.second_slot = slot_of(second, edge);
    q.c = start_of(ev, d, first[(q.first_slot + 2u) % 3u]);
    q.d = start_of(ev, d, second[(q.second_slot + 2u) % 3u]);
    q.ok = q.c != q.d;
    return q;
}

// Steps allowed around one vertex before `connected` gives up and reports
// the vertices as joined, which blocks the flip.
const MAX_FAN: u32 = 4096u;

// Walks the faces around `center`, starting in `face` and leaving through
// the edge it holds at `slot`, and returns whether an edge joins `center` to
// `other`. `outgoing` says whether that edge starts at `center` in `face`
// (the walk then continues through each next face's edge starting at
// `center`) or ends there. `done` is set when the walk came back to `face`
// rather than stopping at the mesh boundary.
fn fan_has(
    ev: Words, fe: Words, ef: Words, d: MeshDesc,
    face: u32, slot: u32, outgoing: bool, other: u32, done: ptr<function, bool>,
) -> bool {
    var f = face;
    var s = slot;
    *done = false;
    for (var step = 0u; step < MAX_FAN; step++) {
        // The far end of the edge, as this face runs it.
        let packed = face_edges(fe, d, f)[s];
        let edge = packed >> 1u;
        let rev = packed & 1u;
        let far = (*ev)[(d.edge_base + edge) * 2u + select(rev, 1u - rev, outgoing)];
        if (far == other) { return true; }

        // Cross it. The next face runs it the other way, so the next edge at
        // `center` is the one after it (outgoing) or the one before it.
        f = (*ef)[(d.edge_base + edge) * 2u + (1u - rev)];
        if (f == INVALID) { return false; }
        if (f == face) { *done = true; return false; }
        s = (slot_of(face_edges(fe, d, f), edge) + select(2u, 1u, outgoing)) % 3u;
    }
    return true;
}

// Returns whether an edge already joins c and d of `q`, which must be `ok`.
// Flipping such an edge would duplicate the c-d edge. Reads every face
// around c, so no other invocation may be rewriting them.
public fn connected(ev: Words, fe: Words, ef: Words, d: MeshDesc, q: Quad) -> bool {
    // In the first face c -> a starts at c and b -> c ends there. Go around
    // one way, and the other way too if the mesh boundary stopped the walk.
    var done: bool;
    if (fan_has(ev, fe, ef, d, q.first, (q.first_slot + 2u) % 3u, true, q.d, &done)) { return true; }
    if (done) { return false; }
    return fan_has(ev, fe, ef, d, q.first, (q.first_slot + 1u) % 3u, false, q.d, &done);
}

// Flips the edge of `q`, which must be `ok`, rewriting every relation: the
// edge now joins c to d, `first` becomes a -> d -> c and `second` becomes
// d -> b -> c. Writes 12 words: the edge's EV and EF rows, both faces' FE
// rows, and one EF word of edges b-c and a-d. No other invocation may read
// or write those rows meanwhile; flips whose quads share no vertex are safe
// to run together.
public fn flip_quad(ev: Words, fe: Words, ef: Words, d: MeshDesc, q: Quad) {
    let first = face_edges(fe, d, q.first);
    let second = face_edges(fe, d, q.second);
    let bc = first[(q.first_slot + 1u) % 3u];
    let ca = first[(q.first_slot + 2u) % 3u];
    let ad = second[(q.second_slot + 1u) % 3u];
    let db = second[(q.second_slot + 2u) % 3u];

    // The edge is stored as c -> d: `second` runs it forward, `first` reversed.
    let e = (d.edge_base + q.edge) * 2u;
    (*ev)[e] = q.c;
    (*ev)[e + 1u] = q.d;
    (*ef)[e] = q.second;
    (*ef)[e + 1u] = q.first;
    let f = (d.face_base + q.first) * 3u;
    (*fe)[f] = ad;
    (*fe)[f + 1u] = (q.edge << 1u) | 1u;
    (*fe)[f + 2u] = ca;
    let s = (d.face_base + q.second) * 3u;
    (*fe)[s] = db;
    (*fe)[s + 1u] = bc;
    (*fe)[s + 2u] = q.edge << 1u;

    // Edge b-c moved to `second` and edge a-d to `first`, each keeping its
    // direction. A nonzero FAULT leaves edge b-c's face stale, so the tests
    // can show that they catch a flip that misses one relation.
    if (FAULT == 0u) {
        (*ef)[(d.edge_base + (bc >> 1u)) * 2u + (bc & 1u)] = q.second;
    }
    (*ef)[(d.edge_base + (ad >> 1u)) * 2u + (ad & 1u)] = q.first;
}

const PI: f32 = 3.14159265;
// Extra angle, in radians, required beyond 180 degrees, as in the Delaunay example.
const TOLERANCE: f32 = 1e-3;

fn angle_at(corner: vec3<f32>, p: vec3<f32>, q: vec3<f32>) -> f32 {
    let u = normalize(p - corner);
    let v = normalize(q - corner);
    return acos(clamp(dot(u, v), -1.0, 1.0));
}

// The Delaunay example's rule: true when the angles at c and d, opposite the
// edge a-b, sum to more than 180 degrees plus a small tolerance. The
// arguments are the four positions.
public fn delaunay_wants(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> bool {
    return angle_at(c, a, b) + angle_at(d, a, b) > PI + TOLERANCE;
}
