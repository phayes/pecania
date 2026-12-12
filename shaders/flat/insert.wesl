// Strictly interior face insertion. First validate the mesh and evaluate
// every request against the same live counts. Check the local offer,
// locks and application geometry before calling reserve_growth with
// INSERT_COST. At most one request may win per face.
//
// For each admitted rank initialize fresh rows, attributes and provenance.
// After storageBarrier(), commit the same face/rank pairs, finish updating
// attributes and publish the counts. A rank must come from this mesh's
// successful plan. No lane may abandon a winner midway through the edit.
import super::layout::{
    MeshWords, MeshDesc, face_edges, packed_edge, packed_start, packed_end,
    pack_face_edge, packed_reversed,
};
@if(!mesh_read_only)
import super::layout::{
    set_edge_vertices, set_edge_faces, set_face_edges, set_vertex_edge, set_edge_face,
};
import super::growth::GrowthRows;
import nibe_gpu::geom::predicates::orient2d_grid;

public const INSERT_COST = GrowthRows(1u, 3u, 2u);

// Optional exact projected-domain policy. Accept either winding, reject
// a degenerate parent, a point on the boundary, and a coordinate span
// outside Nibe's signed-difference domain. Unsigned subtraction computes
// the nonnegative span without overflowing a signed integer.
public fn strictly_inside_grid(a: vec2i, b: vec2i, c: vec2i, p: vec2i) -> bool {
    let lo = min(min(a, b), min(c, p));
    let hi = max(max(a, b), max(c, p));
    if any(vec2u(hi) - vec2u(lo) > vec2u(0x7fffffffu)) { return false; }
    let sign_ab = orient2d_grid(a, b, p);
    return sign_ab != 0 && orient2d_grid(b, c, p) == sign_ab && orient2d_grid(c, a, p) == sign_ab;
}

// A spoke changes incidence at each old vertex. The original boundary
// edges are retained, including their endpoint locks and discontinuities.
public fn insert_allowed(locked_face: bool, locked_vertices: vec3<bool>) -> bool {
    return !locked_face && !any(locked_vertices);
}

// Face-local snapshot. outer holds the original three oriented FE words.
// Read the other fields only when ok is true.
public struct InsertOffer {
    ok: bool,
    face: u32,
    vertices: vec3u,
    outer: vec3u,
}

// Requires a checked descriptor. Test both range and ownership before
// allocating IDs. Two adjacent offers own opposite scalar EF words, so
// no claim between neighbors is needed. All lanes complete these reads
// before any old row is rewritten.
public fn insert_offer(mesh: MeshWords, d: MeshDesc, face: u32) -> InsertOffer {
    var out: InsertOffer;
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
    return InsertOffer(true, face, vertices, outer);
}

// All IDs local. faces[0] reuses the parent. Spoke i runs from the
// new vertex to old vertex i. Child i starts on original side i.
public struct InsertDelta {
    vertex: u32,
    spokes: vec3u,
    faces: vec3u,
}

public fn insert_delta(d: MeshDesc, face: u32, rank: u32) -> InsertDelta {
    let e = d.edge_count + 3u * rank;
    let f = d.face_count + 2u * rank;
    return InsertDelta(d.vertex_count + rank, e + vec3u(0, 1, 2), vec3(face, f, f + 1u));
}

fn rank_fits(d: MeshDesc, rank: u32) -> bool {
    return rank < d.vertex_capacity - d.vertex_count
        && rank < (d.edge_capacity - d.edge_count) / 3u
        && rank < (d.face_capacity - d.face_count) / 2u;
}

fn child(outer: u32, delta: InsertDelta, i: u32) -> vec3u {
    let next = (i + 1u) % 3u;
    return vec3(outer, pack_face_edge(delta.spokes[next], true), pack_face_edge(delta.spokes[i], false));
}

// Per winner. Only new rows are written. Use the offer for the same
// face and snapshot that supplied the eligibility flag.
@if(!mesh_read_only)
public fn insert_initialize(mesh: MeshWords, d: MeshDesc, site: InsertOffer, rank: u32) {
    if !site.ok || site.face >= d.face_count || !rank_fits(d, rank) { return; }
    let delta = insert_delta(d, site.face, rank);
    for (var i = 0u; i < 3u; i++) {
        let previous = (i + 2u) % 3u;
        set_edge_vertices(mesh, d, delta.spokes[i], vec2(delta.vertex, site.vertices[i]));
        set_edge_faces(mesh, d, delta.spokes[i], vec2(delta.faces[i], delta.faces[previous]));
        if i != 0u {
            set_face_edges(mesh, d, delta.faces[i], child(site.outer[i], delta, i));
        }
    }
    set_vertex_edge(mesh, d, delta.vertex, pack_face_edge(delta.spokes.x, false));
}

// Per winner, after initialization and a storage barrier. No old vertex
// changes its seed. Only the caller's FE row and the two EF words proved
// to belong to this face can move. Do not load the opposite EF words.
@if(!mesh_read_only)
public fn insert_commit(mesh: MeshWords, d: MeshDesc, face: u32, rank: u32) {
    if face >= d.face_count || !rank_fits(d, rank) { return; }
    let outer = face_edges(mesh, d, face);
    if packed_edge(outer.y) >= d.edge_count || packed_edge(outer.z) >= d.edge_count { return; }
    let delta = insert_delta(d, face, rank);
    for (var i = 1u; i < 3u; i++) {
        let w = outer[i];
        set_edge_face(mesh, d, packed_edge(w), packed_reversed(w), delta.faces[i]);
    }
    set_face_edges(mesh, d, face, child(outer.x, delta, 0u));
}
