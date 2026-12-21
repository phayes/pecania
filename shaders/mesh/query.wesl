//! Queries on one mesh of the packed flat mesh layout: walking the edges and
//! faces around a vertex, valence, boundary tests, an edge's two triangles
//! and a face's neighbours. Every function is per lane, with no barriers, and
//! reads the mesh through the pointer the caller passes; none writes it, so a
//! kernel linked with the `mesh_read_only` condition may use them all.
//!
//! They return indices, never geometry: a kernel fetches its own positions or
//! other per-element values at the mesh's bases.
//!
//! The mesh must be valid, as `layout` defines it, for the answers to be
//! right. On any mesh whose descriptor `mesh_desc_checked_rows` accepted,
//! they still read only the mesh's rows below its counts and still return:
//! a walk that meets relations that disagree ends broken.
//!
//! A vertex walk goes like this:
//!
//! ```wesl
//! var fan = vertex_fan_begin(&mesh, d, v, limit);
//! loop {
//!     fan = vertex_fan_next(&mesh, d, fan);
//!     if fan.state != VERTEX_FAN_WALKING {
//!         break;
//!     }
//!     // Use fan.edge, fan.far and fan.face.
//! }
//! // fan.state is VERTEX_FAN_DONE if every edge was visited.
//! ```
import package::mesh::layout::{
    INVALID, MeshWords, MeshDesc, edge_vertices, edge_faces, face_edges, vertex_edge,
};
import package::mesh::fan::{FAN_EDGE_BOUNDARY, FAN_EDGE_CROSSED, fan_edge};
import package::mesh::quad::{Quad, quad_of};

/// States of a vertex walk.
///
/// - `VERTEX_FAN_WALKING`: the walk has not ended. After `vertex_fan_next`,
///   `edge`, `far` and `face` describe the step it just took.
/// - `VERTEX_FAN_DONE`: every edge at the vertex has been visited.
/// - `VERTEX_FAN_BROKEN`: the walk met relations that disagree, or a vertex
///   at or above the vertex count; it may have missed edges.
/// - `VERTEX_FAN_LIMIT`: the walk took its step limit without finishing.
public const VERTEX_FAN_WALKING: u32 = 0u;
public const VERTEX_FAN_DONE: u32 = 1u;
public const VERTEX_FAN_BROKEN: u32 = 2u;
public const VERTEX_FAN_LIMIT: u32 = 3u;

/// A walk around one vertex, `center`, from `vertex_fan_begin` or
/// `vertex_fan_from_seed`, advanced by `vertex_fan_next`.
///
/// While `state` is `VERTEX_FAN_WALKING` after a step, `edge` is an edge at
/// the vertex, `far` its other end, and `face` the face after it in the walk,
/// or `INVALID` for the last edge of an open fan. Each face of the fan is
/// some step's `face` exactly once. Once the walk has ended, all three are
/// `INVALID`. `steps` counts the steps taken.
///
/// The other fields belong to the walk and must not be changed.
public struct VertexFan {
    state: u32,
    edge: u32,
    far: u32,
    face: u32,
    steps: u32,
    center: u32,
    next: u32,
    first: u32,
    limit: u32,
}

/// Returns a walk around vertex `v` of mesh `d` that will visit every edge at
/// `v` once, in turn around the vertex, the last boundary edge of an open fan
/// included, taking at most `limit` steps. It starts from `v`'s VE edge, so
/// on a valid mesh a boundary vertex's walk covers its whole fan. A vertex
/// with no edge gives a walk that is done at the first step; a vertex at or
/// above the vertex count, one that is broken.
public fn vertex_fan_begin(mesh: MeshWords, d: MeshDesc, v: u32, limit: u32) -> VertexFan {
    if v >= d.vertex_count {
        var fan = vertex_fan_from_seed(v, INVALID, limit);
        fan.state = VERTEX_FAN_BROKEN;
        return fan;
    }
    return vertex_fan_from_seed(v, vertex_edge(mesh, d, v), limit);
}

/// Returns a walk around vertex `v` that starts from `seed`, an edge at `v`
/// as a VE-format word, `edge << 1 | end`, with the vertex at word `end` of
/// the edge's EV row; `INVALID` gives a walk that is done at the first step.
/// The walk turns the same way as one from `vertex_fan_begin`. Around an
/// interior vertex it visits every edge from any seed; around a boundary
/// vertex, only the seed and the edges after it, up to the boundary.
public fn vertex_fan_from_seed(v: u32, seed: u32, limit: u32) -> VertexFan {
    return VertexFan(VERTEX_FAN_WALKING, INVALID, INVALID, INVALID, 0u, v, seed, seed, limit);
}

// Returns `fan` ended in `state`.
fn ended(fan: VertexFan, state: u32) -> VertexFan {
    var out = fan;
    out.state = state;
    out.edge = INVALID;
    out.far = INVALID;
    out.face = INVALID;
    return out;
}

/// Returns `fan` advanced by one step: the next edge at the vertex, or the
/// end of the walk. A walk that has ended stays as it is.
///
/// The walk takes at most the smaller of its limit and the mesh's edge count
/// steps. It ends broken if an edge, face or vertex it is about to use is at
/// or above its count, if an edge's EV row does not hold the vertex at the
/// end its word names, or if a face does not hold the edge as EF says.
public fn vertex_fan_next(mesh: MeshWords, d: MeshDesc, fan: VertexFan) -> VertexFan {
    if fan.state != VERTEX_FAN_WALKING {
        return fan;
    }
    if fan.next == INVALID {
        return ended(fan, VERTEX_FAN_DONE);
    }
    if fan.steps >= fan.limit {
        return ended(fan, VERTEX_FAN_LIMIT);
    }
    // No vertex has as many edges as the mesh: a longer walk is a loop.
    if fan.steps >= d.edge_count {
        return ended(fan, VERTEX_FAN_BROKEN);
    }

    // The next edge must be in range and hold the vertex at its word's end.
    let word = fan.next;
    let edge = word >> 1u;
    if edge >= d.edge_count || edge_vertices(mesh, d, edge)[word & 1u] != fan.center {
        return ended(fan, VERTEX_FAN_BROKEN);
    }
    let step = fan_edge(mesh, d, word, true);
    let examined = step.state == FAN_EDGE_CROSSED || step.state == FAN_EDGE_BOUNDARY;
    if !examined || step.far >= d.vertex_count {
        return ended(fan, VERTEX_FAN_BROKEN);
    }
    // A crossed step must lead to an edge in range. Checking here keeps a
    // next word of `INVALID`, which only broken relations give, from being
    // taken for the end of the walk.
    if step.state == FAN_EDGE_CROSSED && (step.next >> 1u) >= d.edge_count {
        return ended(fan, VERTEX_FAN_BROKEN);
    }

    // Take the step; the walk finishes after a boundary edge or when it
    // comes back to its first edge.
    var out = fan;
    out.edge = step.edge;
    out.far = step.far;
    out.face = select(step.face, INVALID, step.state == FAN_EDGE_BOUNDARY);
    out.steps = fan.steps + 1u;
    let finished = step.state == FAN_EDGE_BOUNDARY || step.next == fan.first;
    out.next = select(step.next, INVALID, finished);
    return out;
}

/// Returns the number of edges at vertex `v`, walking at most `limit` steps,
/// or `INVALID` if the walk did not finish (broken relations or the limit).
/// A vertex with no edge has valence 0.
public fn vertex_valence(mesh: MeshWords, d: MeshDesc, v: u32, limit: u32) -> u32 {
    var fan = vertex_fan_begin(mesh, d, v, limit);
    loop {
        fan = vertex_fan_next(mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING {
            break;
        }
    }
    return select(INVALID, fan.steps, fan.state == VERTEX_FAN_DONE);
}

/// Returns whether vertex `v` is on the boundary, in constant time, from its
/// VE edge: a boundary vertex names a boundary edge. A vertex with no edge,
/// or at or above the vertex count, is not on the boundary.
public fn vertex_is_boundary(mesh: MeshWords, d: MeshDesc, v: u32) -> bool {
    if v >= d.vertex_count {
        return false;
    }
    let word = vertex_edge(mesh, d, v);
    let edge = word >> 1u;
    if word == INVALID || edge >= d.edge_count {
        return false;
    }
    return edge_faces(mesh, d, edge)[1u - (word & 1u)] == INVALID;
}

/// Follow the boundary in incident face winding order. The VE seed
/// of a boundary vertex is its outgoing boundary edge. Interior,
/// isolated and out-of-range vertices have no successor.
public fn boundary_next(mesh: MeshWords, d: MeshDesc, v: u32) -> u32 {
    if v >= d.vertex_count { return INVALID; }
    let seed = vertex_edge(mesh, d, v);
    let e = seed >> 1u;
    if e >= d.edge_count { return INVALID; }
    let side = seed & 1u;
    let faces = edge_faces(mesh, d, e);
    if faces[side] >= d.face_count || faces[1u - side] != INVALID { return INVALID; }
    let ends = edge_vertices(mesh, d, e);
    let next = ends[1u - side];
    return select(INVALID, next, ends[side] == v && next < d.vertex_count);
}

/// Returns whether edge `e` has fewer than two faces. An edge at or above the
/// edge count is not on the boundary.
public fn edge_is_boundary(mesh: MeshWords, d: MeshDesc, e: u32) -> bool {
    if e >= d.edge_count {
        return false;
    }
    let faces = edge_faces(mesh, d, e);
    return faces.x == INVALID || faces.y == INVALID;
}

/// Returns the two triangles on edge `e`, which must be below the edge count,
/// as `quad_of` in `quad` does: the diamond whose diagonal is `e`.
public fn edge_diamond(mesh: MeshWords, d: MeshDesc, e: u32) -> Quad {
    return quad_of(mesh, d, e);
}

/// Returns the corners of face `f` in winding order, as `face_vertices` in
/// `layout` does, with every index checked first: if the face, one of its
/// edges or one of its corners is at or above its count, all three are
/// `INVALID`.
public fn face_corners(mesh: MeshWords, d: MeshDesc, f: u32) -> vec3u {
    let none = vec3(INVALID);
    if f >= d.face_count {
        return none;
    }
    let edges = face_edges(mesh, d, f);
    var corners: vec3u;
    for (var i = 0u; i < 3u; i++) {
        let edge = edges[i] >> 1u;
        if edge >= d.edge_count {
            return none;
        }
        corners[i] = edge_vertices(mesh, d, edge)[edges[i] & 1u];
        if corners[i] >= d.vertex_count {
            return none;
        }
    }
    return corners;
}

/// Returns the faces across each edge of face `f`, in its winding order: the
/// face across edge `i` shares that edge. A boundary edge gives `INVALID`, as
/// do a face at or above the face count and an edge, or a face across it, at
/// or above its count.
public fn face_neighbours(mesh: MeshWords, d: MeshDesc, f: u32) -> vec3u {
    var out = vec3(INVALID);
    if f >= d.face_count {
        return out;
    }
    let edges = face_edges(mesh, d, f);
    for (var i = 0u; i < 3u; i++) {
        // The face runs its edge with reversed bit `r`, so it sits in EF slot
        // `r` and its neighbour in the other.
        let edge = edges[i] >> 1u;
        if edge < d.edge_count {
            let other = edge_faces(mesh, d, edge)[1u - (edges[i] & 1u)];
            out[i] = select(INVALID, other, other < d.face_count);
        }
    }
    return out;
}
