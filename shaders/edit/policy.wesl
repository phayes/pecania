//! Check edit constraints and map triangle corners for attribute transfer.
//! These are value functions. The caller supplies the storage, formats,
//! seam comparisons and lock bits. Use a checked descriptor, q.ok and
//! arrays checked for the full capacity at the strides below.
import package::mesh::layout::{MeshDesc, MeshWords, INVALID};
import package::edit::collapse::{CollapseOffer, COLLAPSE_ALLOWED};
import package::mesh::query::{VertexFan, VERTEX_FAN_WALKING, face_corners};
import package::mesh::quad::Quad;

/// Absolute indices into the caller's vertex, edge and face arrays.
/// A flip removes the diagonal, changes the incidence of all four
/// vertices (a,b,c,d), and rewrites both faces (first,second). It keeps
/// all four outer edges, including any constraints on their endpoints.
public struct FlipRows {
    diagonal: u32,
    vertices: vec4u,
    faces: vec2u,
}

public fn flip_rows(desc: MeshDesc, q: Quad) -> FlipRows {
    return FlipRows(
        desc.edge_base + q.edge,
        desc.vertex_base + vec4(q.a, q.b, q.c, q.d),
        desc.face_base + vec2(q.first, q.second),
    );
}

/// Slot numbers in the old corner array, three consecutive entries per
/// face. a and b each name the same vertex on both sides, in first,
/// second order. Compare both pairs for a seam. first and second give
/// the source indices in new winding order. Snapshot the values before
/// writing either destination. Use this map only for continuous data.
public struct FlipCorners {
    a: vec2u,
    b: vec2u,
    first: vec3u,
    second: vec3u,
}

public fn flip_corners(desc: MeshDesc, q: Quad) -> FlipCorners {
    let f = 3u * (desc.face_base + q.first);
    let g = 3u * (desc.face_base + q.second);
    let a = vec2(f + q.first_slot, g + (q.second_slot + 1u) % 3u);
    let b = vec2(f + (q.first_slot + 1u) % 3u, g + q.second_slot);
    let c = f + (q.first_slot + 2u) % 3u;
    let d = g + (q.second_slot + 2u) % 3u;
    return FlipCorners(a, b, vec3(a.x, d, c), vec3(d, b.y, c));
}

/// A vertex lock protects incidence. A face lock protects the triangle.
/// A diagonal lock protects the unordered endpoint pair. A discontinuity
/// is an application-defined reason to keep this diagonal, for instance
/// a UV seam, a material boundary or incompatible corner normals.
public struct FlipProtection {
    diagonal: bool,
    vertices: vec4<bool>,
    faces: vec2<bool>,
    discontinuity: bool,
}

/// Check before requesting the flip. Topology and geometry checks still
/// apply. The result says only whether application constraints allow it.
public fn flip_allowed(protection: FlipProtection) -> bool {
    return !(protection.diagonal || any(protection.vertices)
        || any(protection.faces) || protection.discontinuity);
}

/// One triangle in the removed endpoint's fan. All indices are local.
/// before and after retain the face's slot order, so 'corner' is the
/// slot whose original vertex is replaced. Ignore after if erased.
public struct CollapseWedge {
    ok: bool,
    erased: bool,
    corner: u32,
    before: vec3u,
    after: vec3u,
}

/// Pass a step returned by vertex_fan_next around q.removed. The last
/// step of an open fan has an edge but no face (ok = false). Inspect
/// that edge separately when checking locks.
public fn collapse_wedge(mesh: MeshWords, d: MeshDesc, q: CollapseOffer, fan: VertexFan) -> CollapseWedge {
    var w: CollapseWedge;
    if q.status != COLLAPSE_ALLOWED || fan.state != VERTEX_FAN_WALKING
        || fan.center != q.removed || fan.face == INVALID { return w; }
    w.before = face_corners(mesh, d, fan.face);
    if any(w.before >= vec3u(d.vertex_count)) { return w; }
    for (var k = 0u; k < 3u; k++) {
        if w.before[k] != q.removed { continue; }
        if w.before[(k + 1u) % 3u] != fan.far { return w; }
        w.ok = true;
        w.erased = any(w.before == vec3u(q.kept));
        w.corner = k;
        w.after = w.before;
        w.after[k] = q.kept;
        break;
    }
    return w;
}
