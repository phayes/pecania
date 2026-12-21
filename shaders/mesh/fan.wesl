//! One step of a walk around a vertex on the packed flat mesh layout: from
//! one edge at the vertex, across the face beside it, to the next edge at the
//! same vertex. The vertex queries in `query` and the existing-edge check in
//! `quad` build their walks from it. Nothing here declares a binding.
//!
//! An edge at a vertex is given as a packed word in the VE format,
//! `edge << 1 | end`, where the vertex is word `end` of the edge's EV row.
//! Such a word starts at the vertex, so `packed_start` of it is the vertex.
//!
//! Each step reads only rows below the mesh's counts, checking each index
//! before it reads with it, and reports relations that disagree instead of
//! following them. On a valid mesh no step reports them.
import package::mesh::layout::{INVALID, MeshWords, MeshDesc, edge_vertices, edge_faces, face_edges};

/// How a step ended.
///
/// - `FAN_EDGE_CROSSED`: the edge was examined and the walk crossed into
///   `face`; `next` is the next edge at the vertex.
/// - `FAN_EDGE_BOUNDARY`: the edge was examined, and it has no face on the
///   side the walk turns to.
/// - `FAN_EDGE_BAD_EDGE`: the word names an edge at or above the edge count;
///   nothing was examined.
/// - `FAN_EDGE_BAD_FACE`: the edge was examined, but the face beside it is
///   at or above the face count or does not hold the edge as EF says.
public const FAN_EDGE_CROSSED: u32 = 0u;
public const FAN_EDGE_BOUNDARY: u32 = 1u;
public const FAN_EDGE_BAD_EDGE: u32 = 2u;
public const FAN_EDGE_BAD_FACE: u32 = 3u;

/// One step of a walk around a vertex. `edge` and `far`, the edge's other
/// end, are set unless `state` is `FAN_EDGE_BAD_EDGE`. `face` is the face
/// crossed into, or `INVALID` at the boundary. `next` is the next edge at the
/// vertex as a VE-format word, set only when `state` is `FAN_EDGE_CROSSED`.
public struct FanEdge {
    state: u32,
    edge: u32,
    far: u32,
    face: u32,
    next: u32,
}

/// Returns the slot (0, 1 or 2) where a face's packed words hold `packed`, or
/// 3 if none does.
public fn face_slot(edges: vec3u, packed: u32) -> u32 {
    return select(select(select(3u, 2u, edges.z == packed), 1u, edges.y == packed), 0u, edges.x == packed);
}

/// Examines the edge `word`, a VE-format word at some vertex, and steps to the
/// next edge at that vertex.
///
/// Walking `forward`, the step crosses the face that runs the edge away from
/// the vertex: the face on the side of a boundary vertex's VE edge, so a walk
/// that starts there meets every edge and ends at the other boundary edge.
/// Walking backward, it crosses the face that runs the edge towards the
/// vertex. Two walks from the same edge, one each way, turn in opposite
/// directions.
///
/// It does not check that the word's end of the edge is the vertex the caller
/// means; a walk that needs that must check it.
public fn fan_edge(mesh: MeshWords, d: MeshDesc, word: u32, forward: bool) -> FanEdge {
    var step = FanEdge(FAN_EDGE_BAD_EDGE, INVALID, INVALID, INVALID, INVALID);

    // The edge and its far end.
    let edge = word >> 1u;
    let end = word & 1u;
    if edge >= d.edge_count {
        return step;
    }
    step.edge = edge;
    step.far = edge_vertices(mesh, d, edge)[1u - end];

    // The face beside it on the walk's side.
    let faces = edge_faces(mesh, d, edge);
    step.face = select(faces[1u - end], faces[end], forward);
    if step.face == INVALID {
        step.state = FAN_EDGE_BOUNDARY;
        return step;
    }
    if step.face >= d.face_count {
        step.state = FAN_EDGE_BAD_FACE;
        return step;
    }

    // In that face, the edge before this one (forward) or after it
    // (backward) is the next edge at the vertex.
    let edges = face_edges(mesh, d, step.face);
    let slot = face_slot(edges, select(word ^ 1u, word, forward));
    if slot == 3u {
        step.state = FAN_EDGE_BAD_FACE;
        return step;
    }
    step.next = select(edges[(slot + 1u) % 3u], edges[(slot + 2u) % 3u] ^ 1u, forward);
    step.state = FAN_EDGE_CROSSED;
    return step;
}
