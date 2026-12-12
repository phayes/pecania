// Edge flips on the packed flat mesh layout, one edge at a time: the two
// triangles on an edge, whether its other diagonal is already an edge, and
// the flip itself. Every function reads and writes the mesh through the
// pointer the caller passes, and declares no bindings. Linked with the
// `mesh_read_only` condition, `flip_quad` is left out and the rest only
// read.
//
// The mesh must be valid, as `layout` defines it; check unverified input
// first. On an invalid mesh whose descriptor `mesh_desc_checked` accepted,
// these functions still read and write only the mesh's own rows and still
// return, but what they report and write is
// otherwise unspecified. `FLIP_INVALID_TOPOLOGY` and `JOIN_INVALID` report
// the faults these functions happen to meet around one edge. They are a
// diagnostic, not a validity check: an invalid mesh can pass them, and a
// flip on it can report `FLIP_FLIPPED`.
import super::layout::{
    INVALID, MeshWords, MeshDesc, face_edges, edge_vertices, edge_faces, packed_edge,
    packed_start, pack_face_edge, vertex_edge,
};
@if(!mesh_read_only)
import super::layout::{
    set_edge_vertices, set_edge_faces, set_edge_face, set_face_edges, set_vertex_edge,
};
import super::fan::{FAN_EDGE_BAD_EDGE, FAN_EDGE_BOUNDARY, FAN_EDGE_BAD_FACE, fan_edge};

// Statuses of an edge in a flip batch. The quad and existing-edge checks
// report the ones that apply to them.
//
// - `FLIP_NOT_REQUESTED`: the caller's rule did not ask for the edge.
// - `FLIP_FLIPPED`: the edge was flipped.
// - `FLIP_BOUNDARY`: the edge has fewer than two faces.
// - `FLIP_DEGENERATE`: the two faces do not form a four-sided region: their
//   corners opposite the edge are the same vertex.
// - `FLIP_JOINED`: the flipped edge already exists.
// - `FLIP_LOST_CLAIM`: a flip selected in the same batch uses one of the
//   edge's four corners.
// - `FLIP_RETRY`: still undecided when the batch's selection rounds ran out;
//   ask again in a later batch.
// - `FLIP_FAN_LIMIT`: the existing-edge check gave up after its step limit.
// - `FLIP_INVALID_TOPOLOGY`: the stored relations around the edge do not
//   describe two triangles sharing it.
// - `FLIP_PENDING` and `FLIP_SELECTED`: only while a batch is running.
public const FLIP_NOT_REQUESTED: u32 = 0u;
public const FLIP_FLIPPED: u32 = 1u;
public const FLIP_BOUNDARY: u32 = 2u;
public const FLIP_DEGENERATE: u32 = 3u;
public const FLIP_JOINED: u32 = 4u;
public const FLIP_LOST_CLAIM: u32 = 5u;
public const FLIP_RETRY: u32 = 6u;
public const FLIP_FAN_LIMIT: u32 = 7u;
public const FLIP_INVALID_TOPOLOGY: u32 = 8u;
public const FLIP_PENDING: u32 = 9u;
public const FLIP_SELECTED: u32 = 10u;

// The two triangles on an edge. `first` runs a -> b -> c and holds the edge
// at `first_slot`; `second` runs b -> a -> d and holds it at `second_slot`.
// Vertices, faces and `edge` are mesh-local.
//
// `ok` is true when the edge can be flipped as far as its own two faces
// show. Otherwise `status` is `FLIP_BOUNDARY`, `FLIP_DEGENERATE` or
// `FLIP_INVALID_TOPOLOGY`, and the other fields are unspecified; when `ok`
// is true, `status` is `FLIP_NOT_REQUESTED`.
public struct Quad {
    ok: bool,
    status: u32,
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

// Returns the slot (0, 1 or 2) where a face's packed words hold `packed`, or
// 3 if none does.
fn slot_of(edges: vec3u, packed: u32) -> u32 {
    return select(select(select(3u, 2u, edges.z == packed), 1u, edges.y == packed), 0u, edges.x == packed);
}

// Returns a quad that is not ok, with `status`.
fn failed_quad(edge: u32, status: u32) -> Quad {
    var q: Quad;
    q.ok = false;
    q.status = status;
    q.edge = edge;
    return q;
}

// Finds the two triangles on edge `edge` of mesh `d`, which must be below
// its edge count. Reports a boundary edge, two faces whose opposite corners
// coincide, and relations that do not agree: a face out of range, a face
// that does not hold the edge in the direction EF says, another edge of
// either face out of range, or repeated corners.
public fn quad_of(mesh: MeshWords, d: MeshDesc, edge: u32) -> Quad {
    // Both faces must exist and be in range.
    let faces = edge_faces(mesh, d, edge);
    if faces.x == INVALID && faces.y == INVALID {
        return failed_quad(edge, FLIP_INVALID_TOPOLOGY);
    }
    if faces.x == INVALID || faces.y == INVALID {
        return failed_quad(edge, FLIP_BOUNDARY);
    }
    if faces.x >= d.face_count || faces.y >= d.face_count || faces.x == faces.y {
        return failed_quad(edge, FLIP_INVALID_TOPOLOGY);
    }

    // Each face must hold the edge in the direction EF files it under.
    let first = face_edges(mesh, d, faces.x);
    let second = face_edges(mesh, d, faces.y);
    let first_slot = slot_of(first, pack_face_edge(edge, false));
    let second_slot = slot_of(second, pack_face_edge(edge, true));
    if first_slot == 3u || second_slot == 3u {
        return failed_quad(edge, FLIP_INVALID_TOPOLOGY);
    }

    // The four outer edges must be edges of this mesh.
    let outer = vec4(
        packed_edge(first[(first_slot + 1u) % 3u]),
        packed_edge(first[(first_slot + 2u) % 3u]),
        packed_edge(second[(second_slot + 1u) % 3u]),
        packed_edge(second[(second_slot + 2u) % 3u]),
    );
    if any(outer >= vec4(d.edge_count)) {
        return failed_quad(edge, FLIP_INVALID_TOPOLOGY);
    }

    // The edge after next starts at c in the first face and at d in the
    // second.
    var q: Quad;
    q.edge = edge;
    q.first = faces.x;
    q.second = faces.y;
    q.first_slot = first_slot;
    q.second_slot = second_slot;
    let ends = edge_vertices(mesh, d, edge);
    q.a = ends.x;
    q.b = ends.y;
    q.c = packed_start(mesh, d, first[(first_slot + 2u) % 3u]);
    q.d = packed_start(mesh, d, second[(second_slot + 2u) % 3u]);

    // Corners must be in range, and neither triangle may repeat a corner.
    let corners = vec4(q.a, q.b, q.c, q.d);
    let in_range = all(corners < vec4(d.vertex_count));
    let distinct = q.a != q.b && q.c != q.a && q.c != q.b && q.d != q.a && q.d != q.b;
    if !in_range || !distinct {
        return failed_quad(edge, FLIP_INVALID_TOPOLOGY);
    }
    q.ok = q.c != q.d;
    q.status = select(FLIP_DEGENERATE, FLIP_NOT_REQUESTED, q.ok);
    return q;
}

// Answers of `edge_joined`.
//
// - `JOIN_NO`: c and d are not joined by an edge.
// - `JOIN_YES`: an edge already joins c and d.
// - `JOIN_LIMIT`: neither fan answered within the step limit.
// - `JOIN_INVALID`: a fan walk met relations that do not agree.
public const JOIN_NO: u32 = 0u;
public const JOIN_YES: u32 = 1u;
public const JOIN_LIMIT: u32 = 2u;
public const JOIN_INVALID: u32 = 3u;

// States of one fan walk.
const FAN_WALKING: u32 = 0u;
const FAN_FOUND: u32 = 1u;
const FAN_DONE: u32 = 2u;
const FAN_BROKEN: u32 = 3u;

// A walk around one vertex looking for an edge to `sought`. It starts in
// face `start` and examines the edge leaving the vertex there, then each
// next one, turning through the face that runs it towards the vertex. If it
// meets the boundary it goes back to `start` and walks the other way, from
// the edge entering the vertex there. Edges are VE-format words at the
// vertex, as `fan` takes them.
struct FanWalk {
    sought: u32,
    start: u32,
    // The edge to examine next, and whether the walk turns forward, as
    // `fan_edge` means it, through the face that runs it away from the
    // vertex.
    word: u32,
    forward: bool,
    // The first edge of the second leg: the one entering the vertex in
    // `start`, as a word at the vertex.
    back: u32,
    // Whether the walk has met the boundary and turned back.
    turned: bool,
    state: u32,
}

// Examines one edge of the fan and moves to the next face.
fn fan_step(mesh: MeshWords, d: MeshDesc, walk: FanWalk) -> FanWalk {
    var w = walk;

    // The edge must be in range; its far end may be the one sought.
    let step = fan_edge(mesh, d, w.word, w.forward);
    if step.state == FAN_EDGE_BAD_EDGE {
        w.state = FAN_BROKEN;
        return w;
    }
    if step.far == w.sought {
        w.state = FAN_FOUND;
        return w;
    }

    // At the boundary, turn back once; otherwise cross into the next face,
    // and stop on coming back to the first.
    if step.state == FAN_EDGE_BOUNDARY {
        if w.turned {
            w.state = FAN_DONE;
        } else {
            w.turned = true;
            w.word = w.back;
            w.forward = true;
        }
        return w;
    }
    if step.state == FAN_EDGE_BAD_FACE {
        w.state = FAN_BROKEN;
        return w;
    }
    if step.face == w.start {
        w.state = FAN_DONE;
        return w;
    }
    w.word = step.next;
    return w;
}

// Returns a fan walk around a vertex starting in face `start`, whose packed
// words are `edges`: the edge at `out_slot` leaves the vertex and the edge at
// `in_slot` enters it.
fn fan_walk(sought: u32, start: u32, edges: vec3u, out_slot: u32, in_slot: u32) -> FanWalk {
    return FanWalk(sought, start, edges[out_slot], false, edges[in_slot] ^ 1u, false, FAN_WALKING);
}

// Returns whether an edge already joins c and d of `q`, which must be `ok`;
// flipping such an edge would duplicate it. Walks the faces around c and
// around d one step each in turn, so the cost follows the smaller fan, and
// answers `JOIN_LIMIT` if neither walk has finished after `limit` steps of
// each. A fan with `k` edges finishes in `k` steps, whether closed or open.
//
// The faces around c, and around d, must each form a single fan, as they do
// on a manifold surface; an edge to a second fan of the same vertex can be
// missed.
//
// Reads the faces around c and d, so no invocation may be rewriting them;
// any number of invocations may run it at once while no one writes.
public fn edge_joined(mesh: MeshWords, d: MeshDesc, q: Quad, limit: u32) -> u32 {
    // In the first face c -> a leaves c and b -> c enters it; in the second
    // d -> b leaves d and a -> d enters it.
    let first = face_edges(mesh, d, q.first);
    let second = face_edges(mesh, d, q.second);
    var around_c = fan_walk(q.d, q.first, first, (q.first_slot + 2u) % 3u, (q.first_slot + 1u) % 3u);
    var around_d = fan_walk(q.c, q.second, second, (q.second_slot + 2u) % 3u, (q.second_slot + 1u) % 3u);
    for (var step = 0u; step < limit; step++) {
        around_c = fan_step(mesh, d, around_c);
        if around_c.state != FAN_WALKING {
            return fan_answer(around_c.state);
        }
        around_d = fan_step(mesh, d, around_d);
        if around_d.state != FAN_WALKING {
            return fan_answer(around_d.state);
        }
    }
    return JOIN_LIMIT;
}

// The answer for a finished fan walk.
fn fan_answer(state: u32) -> u32 {
    return select(select(JOIN_INVALID, JOIN_NO, state == FAN_DONE), JOIN_YES, state == FAN_FOUND);
}

// What one flip changed, for a caller that keeps its own values per vertex,
// edge, face or face corner. The flip of edge a-b with faces a-b-c and
// b-a-d keeps every ID:
//
// - `edge` joined `old_ends` (a, b) and now joins `new_ends` (c, d), stored
//   in that order.
// - `faces` are the first and second face. Their corners by slot before and
//   after are `first_old` / `first_new` and `second_old` / `second_new`:
//   corner `i` of a face is where its edge `i` starts, so the value of a
//   face corner at vertex `v` moves to the new slot holding `v`. The first
//   face becomes a-d-c and the second d-b-c.
// - `outer_edges` are b-c, c-a, a-d and d-b, whose endpoints and stored
//   direction are unchanged; `outer_faces` is the face each now belongs to
//   on the flipped side: second, first, first, second.
// - Vertices a and b each lose an edge, and c and d each gain one.
public struct FlipDelta {
    edge: u32,
    old_ends: vec2u,
    new_ends: vec2u,
    faces: vec2u,
    first_old: vec3u,
    first_new: vec3u,
    second_old: vec3u,
    second_new: vec3u,
    outer_edges: vec4u,
    outer_faces: vec4u,
}

// Returns a face's corners by slot when the edge at `slot` runs `tail` ->
// `head` and the third corner is `third`.
fn corners_by_slot(slot: u32, tail: u32, head: u32, third: u32) -> vec3u {
    var corners: vec3u;
    corners[slot] = tail;
    corners[(slot + 1u) % 3u] = head;
    corners[(slot + 2u) % 3u] = third;
    return corners;
}

// Flips the edge of `q`, which must be `ok`, rewriting every relation it
// touches, and returns what changed. Writes 12 to 14 words: the edge's EV
// and EF rows, both faces' FE rows, one EF word of edges b-c and a-d, and
// the VE word of a or b where it named the flipped edge. VE words of c and
// d never need to change.
//
// No other invocation may read or write those rows or the VE words of a
// and b meanwhile, or read the fans of a, b, c and d. Flips whose quads
// share no vertex touch disjoint rows, so they may run at the same time.
@if(!mesh_read_only)
public fn flip_quad(mesh: MeshWords, d: MeshDesc, q: Quad) -> FlipDelta {
    // The four outer edges, as the faces run them.
    let first = face_edges(mesh, d, q.first);
    let second = face_edges(mesh, d, q.second);
    let bc = first[(q.first_slot + 1u) % 3u];
    let ca = first[(q.first_slot + 2u) % 3u];
    let ad = second[(q.second_slot + 1u) % 3u];
    let db = second[(q.second_slot + 2u) % 3u];

    // The edge is stored as c -> d: `second` runs it forward and `first`
    // reversed. The first face becomes a -> d -> c, the second d -> b -> c.
    set_edge_vertices(mesh, d, q.edge, vec2(q.c, q.d));
    set_edge_faces(mesh, d, q.edge, vec2(q.second, q.first));
    set_face_edges(mesh, d, q.first, vec3(ad, pack_face_edge(q.edge, true), ca));
    set_face_edges(mesh, d, q.second, vec3(db, bc, pack_face_edge(q.edge, false)));

    // Edge b-c moved to `second` and edge a-d to `first`, each keeping its
    // direction.
    set_edge_face(mesh, d, packed_edge(bc), (bc & 1u) == 1u, q.second);
    set_edge_face(mesh, d, packed_edge(ad), (ad & 1u) == 1u, q.first);

    // An entry of a or b naming the edge moves to the outer edge that starts
    // there: a-d in the second face, b-c in the first.
    if packed_edge(vertex_edge(mesh, d, q.a)) == q.edge {
        set_vertex_edge(mesh, d, q.a, ad);
    }
    if packed_edge(vertex_edge(mesh, d, q.b)) == q.edge {
        set_vertex_edge(mesh, d, q.b, bc);
    }

    // Report the change.
    var delta: FlipDelta;
    delta.edge = q.edge;
    delta.old_ends = vec2(q.a, q.b);
    delta.new_ends = vec2(q.c, q.d);
    delta.faces = vec2(q.first, q.second);
    delta.first_old = corners_by_slot(q.first_slot, q.a, q.b, q.c);
    delta.first_new = vec3(q.a, q.d, q.c);
    delta.second_old = corners_by_slot(q.second_slot, q.b, q.a, q.d);
    delta.second_new = vec3(q.d, q.b, q.c);
    delta.outer_edges = vec4(packed_edge(bc), packed_edge(ca), packed_edge(ad), packed_edge(db));
    delta.outer_faces = vec4(q.second, q.first, q.first, q.second);
    return delta;
}
