//! Find an edge to split, collapse or flip without changing the mesh.
//!
//! Use a nonempty triangle mesh that has passed all simplicial validation
//! checks, including those for duplicate edges and faces. Call `choose_edit`
//! in every lane of one workgroup with one scratch word per lane.
//!
//! Keep the mesh and its attributes unchanged from selection until you
//! apply the edit. Only `SELECTED` gives you an edge. After an edit, update
//! the mesh and all its attributes before choosing again.
//! See [how to select and apply an edit](../../docs/uniform_remeshing.md#select-one-edit-in-wesl).
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_min_u32, reduce_sum_u32};
import package::mesh::layout::{
    MeshWords, MeshDesc, INVALID, mesh_desc_checked_rows, edge_vertices,
    vertex_rows_fit, edge_rows_fit,
};
import package::mesh::positions::{Positions, Locks};
import package::geom::triangle_frame::{
    TriangleFrame, triangle_frame, point_supported, orientation_agrees, preserves_orientation,
};
import package::mesh::query::{
    face_corners, vertex_is_boundary, vertex_fan_begin, vertex_fan_next,
    VERTEX_FAN_WALKING, VERTEX_FAN_DONE,
};
import package::edit::split::split_offer;
import package::edit::collapse::{CollapseOffer, collapse_offer, COLLAPSE_ALLOWED};
import package::edit::policy::collapse_wedge;
import package::mesh::quad::{quad_of, edge_joined, JOIN_NO};

public const SELECTED = 1u;
public const NO_EDIT = 2u;
public const BAD_INPUT = 3u;
public const RESOURCE = 4u;

alias Ids = ptr<storage, array<u32>, read>;

const SPLIT = 1u;
const COLLAPSE = 2u;
const FLIP = 3u;

/// Use only values from the constructors below. Both limits are inclusive.
/// An unsupported target produces an invalid request.
public struct Step {
    kind: u32,
    low_squared: f32,
    high_squared: f32,
    inserted: u32,
}

fn uniform_step(kind: u32, h: f32, inserted: u32) -> Step {
    let bits = bitcast<u32>(h);
    if bits < 0x30800000u || bits > 0x4e800000u { return Step(); }
    let low = h * (2.0 / 3.0);
    return Step(kind, low*low, 4.0*(low*low), inserted);
}

public fn split_long(h: f32) -> Step {
    return uniform_step(SPLIT, h, INVALID);
}

/// inserted is the local vertex row just created by this round's split,
/// or INVALID. Do not collapse any incident edge in this round.
public fn collapse_short(h: f32, inserted: u32) -> Step {
    return uniform_step(COLLAPSE, h, inserted);
}

public fn improve_shape(h: f32) -> Step {
    return uniform_step(FLIP, h, INVALID);
}

/// Only SELECTED supplies a mesh-local edge and a positive score.
/// kept is a mesh-local vertex for a collapse, INVALID otherwise.
/// Scores are squared lengths for splits and collapses, gain for flips.
public struct Choice {
    status: u32,
    edge: u32,
    kept: u32,
    score: f32,
}

fn none(status: u32) -> Choice {
    return Choice(status, INVALID, INVALID, 0.0);
}

fn distance2(a: vec3f, b: vec3f) -> f32 {
    return dot(b-a, b-a);
}

/// Commit exactly this point, including f32 rounding at large offsets.
public fn split_midpoint(a: vec3f, b: vec3f) -> vec3f {
    return (a + b) * 0.5;
}

fn split_side(a: vec3f, b: vec3f, c: vec3f, p: vec3f, parent: f32) -> bool {
    if distance2(p,c) > parent { return false; }
    let old = triangle_frame(a,b,c);
    let left = triangle_frame(a,p,c);
    let right = triangle_frame(p,b,c);
    return orientation_agrees(old,left) && orientation_agrees(old,right);
}

fn can_split(a: vec3f, b: vec3f, c: vec3f, d: vec3f, parent: f32, step: Step) -> bool {
    let p = split_midpoint(a,b);
    let halves = vec2f(distance2(a,p),distance2(p,b));
    return all(halves >= vec2f(step.low_squared)) && all(halves < vec2f(parent))
        && split_side(a,b,c,p,parent) && split_side(b,a,d,p,parent);
}

/// Supply a supported, nondegenerate frame from triangle_frame.
public fn quality(t: TriangleFrame) -> f32 {
    let sides = vec3f(dot(t.ab,t.ab),dot(t.ac,t.ac),dot(t.bc,t.bc));
    return sqrt(12.0 * dot(t.area,t.area)) / (sides.x + sides.y + sides.z);
}

// The old faces run a-b-c and b-a-d. Reject a new face if its normal
// disagrees with either old face. A positive gain alone is insufficient.
fn flip_gain(a: vec3f, b: vec3f, c: vec3f, d: vec3f, step: Step) -> f32 {
    let diagonal = distance2(c,d);
    if diagonal < step.low_squared || diagonal > step.high_squared { return 0.0; }
    let first = triangle_frame(a,b,c);
    let second = triangle_frame(b,a,d);
    let left = triangle_frame(c,d,b);
    let right = triangle_frame(d,c,a);
    if !orientation_agrees(left,first) || !orientation_agrees(left,second)
        || !orientation_agrees(right,first) || !orientation_agrees(right,second) {
        return 0.0;
    }
    return min(quality(left),quality(right)) - min(quality(first),quality(second));
}

fn can_collapse(mesh: MeshWords, d: MeshDesc, points: Positions, pins: Locks,
                segments: Locks, q: CollapseOffer, step: Step) -> bool {
    if (*pins)[d.vertex_base + q.removed] != 0u || vertex_is_boundary(mesh,d,q.removed) {
        return false;
    }
    let old = (*points)[d.vertex_base + q.removed].xyz;
    let keep = (*points)[d.vertex_base + q.kept].xyz;
    var fan = vertex_fan_begin(mesh,d,q.removed,d.edge_count);
    loop {
        fan = vertex_fan_next(mesh,d,fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        if (*segments)[d.edge_base + fan.edge] != 0u { return false; }
        let w = collapse_wedge(mesh,d,q,fan);
        if !w.ok { return false; }
        if w.erased { continue; }
        let u = w.before[(w.corner + 1u) % 3u];
        let v = w.before[(w.corner + 2u) % 3u];
        let b = (*points)[d.vertex_base + u].xyz;
        let c = (*points)[d.vertex_base + v].xyz;
        // A legal interior collapse has exactly two common neighbors.
        // Only the edges to these neighbors already exist at the survivor.
        if (all(q.site.opposite != vec2u(u)) && distance2(keep,b) > step.high_squared)
            || (all(q.site.opposite != vec2u(v)) && distance2(keep,c) > step.high_squared)
            || !preserves_orientation(old,keep,b,c) { return false; }
    }
    return fan.state == VERTEX_FAN_DONE;
}

// Ordered key = price, smaller stable ID, larger stable ID, edge and
// survivor bit. Prefer removing the smaller ID if both directions work.
fn bid(mesh: MeshWords, d: MeshDesc, points: Positions, ids: Ids, pins: Locks,
       segments: Locks, step: Step, edge: u32) -> vec4u {
    let skip = vec4u(INVALID);
    if (*segments)[d.edge_base + edge] != 0u { return skip; }
    let ends = edge_vertices(mesh,d,edge);
    if any(ends >= vec2u(d.vertex_count)) { return skip; }
    let rows = d.vertex_base + ends;
    let a = (*points)[rows.x].xyz;
    let b = (*points)[rows.y].xyz;
    let l2 = distance2(a,b);
    let x = (*ids)[rows.x];
    let y = (*ids)[rows.y];
    let pair = vec2u(min(x,y),max(x,y));
    if step.kind == SPLIT {
        if l2 <= step.high_squared { return skip; }
        let s = split_offer(mesh,d,edge);
        if !s.ok || s.boundary { return skip; }
        let c = (*points)[d.vertex_base + s.opposite.x].xyz;
        let f = (*points)[d.vertex_base + s.opposite.y].xyz;
        if !can_split(a,b,c,f,l2,step) { return skip; }
        return vec4u(~bitcast<u32>(l2),pair,edge*2u);
    }
    if step.kind == COLLAPSE {
        if l2 >= step.low_squared || any(ends == vec2u(step.inserted)) { return skip; }
        var q = collapse_offer(mesh,d,edge,false);
        if q.status != COLLAPSE_ALLOWED || q.site.boundary { return skip; }
        for (var i = 0u; i < 2u; i++) {
            let side = u32(x < y) ^ i;
            q.kept = ends[side];
            q.removed = ends[1u-side];
            if can_collapse(mesh,d,points,pins,segments,q,step) {
                return vec4u(bitcast<u32>(l2),pair,edge*2u+side);
            }
        }
        return skip;
    }
    let q = quad_of(mesh,d,edge);
    if !q.ok { return skip; }
    let c = (*points)[d.vertex_base + q.c].xyz;
    let f = (*points)[d.vertex_base + q.d].xyz;
    let gain = flip_gain(a,b,c,f,step);
    if gain <= 1e-6 || edge_joined(mesh,d,q,d.edge_count) != JOIN_NO { return skip; }
    return vec4u(~bitcast<u32>(gain),pair,edge*2u);
}

fn better(a: vec4u, b: vec4u) -> bool {
    if a.x != b.x { return a.x < b.x; }
    if a.y != b.y { return a.y < b.y; }
    if a.z != b.z { return a.z < b.z; }
    return a.w < b.w;
}

/// One lane's share. The caller checks topology and attribute capacities first.
public fn valid_geometry(mesh: MeshWords, d: MeshDesc, points: Positions, ids: Ids, lane: u32) -> bool {
    for (var v = lane; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let row = d.vertex_base + v;
        if (*ids)[row] == INVALID || !point_supported((*points)[row].xyz) { return false; }
    }
    for (var f = lane; f < d.face_count; f += WORKGROUP_SIZE) {
        let corners = face_corners(mesh,d,f);
        if any(corners >= vec3u(d.vertex_count)) { return false; }
        let rows = d.vertex_base + corners;
        let a = (*points)[rows.x].xyz;
        let b = (*points)[rows.y].xyz;
        let c = (*points)[rows.z].xyz;
        if !point_supported(a) || !point_supported(b) || !point_supported(c)
            || triangle_frame(a,b,c).unit == 0.0 { return false; }
    }
    return true;
}

/// Collective, all lanes of one workgroup with identical arguments.
/// Supply compact live prefixes with no retired slots, and a fresh,
/// unique stable ID other than INVALID for every new vertex. Pins protect
/// vertices, segment marks protect edges and both ends. Include chart
/// separators in segments. The boundary is implicit. Neither position
/// nor topology is written. Reserve capacity separately before splitting.
public fn choose_edit(mesh: MeshWords, m: u32, points: Positions, ids: Ids, pins: Locks,
                      segments: Locks, step: Step, ctx: WorkgroupContext) -> Choice {
    let checked = mesh_desc_checked_rows(mesh,m);
    let d = checked.desc;
    let ready = checked.ok && vertex_rows_fit(d,arrayLength(points))
        && vertex_rows_fit(d,arrayLength(ids)) && vertex_rows_fit(d,arrayLength(pins))
        && edge_rows_fit(d,arrayLength(segments));
    let ok = ready && d.face_count > 0u && step.kind >= SPLIT && step.kind <= FLIP
        && (step.inserted == INVALID || step.inserted < d.vertex_count)
        && valid_geometry(mesh,d,points,ids,ctx.index);
    let bad = reduce_sum_u32(u32(!ok),ctx);
    let deficit = scratch_max_missing(ctx);
    var best = vec4u(INVALID);
    if ready && bad == 0u && deficit == 0u {
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            let b = bid(mesh,d,points,ids,pins,segments,step,e);
            if better(b,best) { best = b; }
        }
    }
    let price = reduce_min_u32(best.x,ctx);
    let low = reduce_min_u32(select(INVALID,best.y,best.x == price),ctx);
    let high = reduce_min_u32(select(INVALID,best.z,best.x == price && best.y == low),ctx);
    let code = reduce_min_u32(select(INVALID,best.w,all(best.xyz == vec3u(price,low,high))),ctx);
    let missing = scratch_max_missing(ctx);
    var result = none(NO_EDIT);
    if !ready || deficit != 0u || missing != 0u {
        result = none(RESOURCE);
    } else if bad != 0u {
        result = none(BAD_INPUT);
    } else if code != INVALID {
        let edge = code >> 1u;
        if step.kind == COLLAPSE {
            let kept = edge_vertices(mesh,d,edge)[code & 1u];
            result = Choice(SELECTED,edge,kept,bitcast<f32>(price));
        } else {
            result = Choice(SELECTED,edge,INVALID,bitcast<f32>(~price));
        }
    }
    // Finish every lane's final read of the survivor before edits.
    storageBarrier();
    return result;
}
