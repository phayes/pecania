// Checks triangle order and bounds against meshoptimizer's results for the same
// meshlets. See tests/fixtures/README.md for the data layout.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import pecania::meshlets::bounds::{MeshletBounds, meshlet_bounds, faces_away};
import pecania::meshlets::layout::{Meshlet, unpack_triangle};
import pecania::meshlets::optimize::optimize_meshlet;

@group(1) @binding(0) var<storage,read> rows: array<vec4u>;
@group(1) @binding(1) var<storage,read> coordinates: array<f32>;
@group(1) @binding(2) var<storage,read> before_vertices: array<u32>;
@group(1) @binding(3) var<storage,read> before_triangles: array<u32>;
@group(1) @binding(4) var<storage,read> after_vertices: array<u32>;
@group(1) @binding(5) var<storage,read> after_triangles: array<u32>;
@group(1) @binding(6) var<storage,read_write> points_out: array<vec4f>;
@group(1) @binding(7) var<storage,read> points: array<vec4f>;
@group(1) @binding(8) var<storage,read_write> vertices: array<u32>;
@group(1) @binding(9) var<storage,read_write> triangles: array<u32>;
@group(1) @binding(10) var<storage,read> expected: array<array<vec4f,2>>;

fn meshlet(m: u32) -> Meshlet {
    let row = rows[m];
    return Meshlet(row.x,row.y,row.z,row.w,0u,0u);
}

fn load(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let row = rows[group.x];
    for (var i = ctx.index; i < row.y; i += WORKGROUP_SIZE) { vertices[row.x+i] = before_vertices[row.x+i]; }
    for (var i = ctx.index; i < row.w; i += WORKGROUP_SIZE) { triangles[row.z+i] = before_triangles[row.z+i]; }
}

// Triangle order can affect the bounds, so measure after reordering as
// meshoptimizer does.
fn load_ordered(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let row = rows[group.x];
    for (var i = ctx.index; i < row.y; i += WORKGROUP_SIZE) { vertices[row.x+i] = after_vertices[row.x+i]; }
    for (var i = ctx.index; i < row.w; i += WORKGROUP_SIZE) { triangles[row.z+i] = after_triangles[row.z+i]; }
}

fn load_points(ctx: WorkgroupContext) {
    for (var v = ctx.index; v < arrayLength(&points_out); v += WORKGROUP_SIZE) {
        points_out[v] = vec4f(coordinates[3u*v],coordinates[3u*v+1u],coordinates[3u*v+2u],9.0);
    }
}

// A single lane processes this meshlet.
fn optimize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if ctx.index == 0u { optimize_meshlet(&vertices,&triangles,meshlet(group.x)); }
}

@buffer(rows,fixture(meshlets.rows))
@buffer(before_vertices,fixture(meshlets.vertices))
@buffer(before_triangles,fixture(meshlets.triangles))
@buffer(after_vertices,fixture(meshlets.ordered_vertices))
@buffer(after_triangles,fixture(meshlets.ordered_triangles))
@buffer(vertices,2063u,0u)
@buffer(triangles,3104u,0u)
@setup(load,25,1,1)
@setup(optimize,25,1,1)
@dispatch(25,1,1)
@expects(vec2u(0u))
fn test_order_matches_meshoptimizer(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec2u {
    let row = rows[group.x];
    var wrong = vec2u();
    for (var i = ctx.index; i < row.y; i += WORKGROUP_SIZE) { wrong.x += u32(vertices[row.x+i] != after_vertices[row.x+i]); }
    for (var i = ctx.index; i < row.w; i += WORKGROUP_SIZE) { wrong.y += u32(triangles[row.z+i] != after_triangles[row.z+i]); }
    return wrong;
}

const OUTSIDE = 1u;
const LARGE = 2u;
const WRONG_AXIS = 4u;
const WRONG_CUTOFF = 8u;
const NOT_TIGHT = 16u;
const HID_A_FRONT = 32u;
const NEVER_HIDES = 64u;

fn corner(m: Meshlet, local: u32) -> vec3f { return points[vertices[m.first_vertex+local]].xyz; }

@buffer(rows,fixture(meshlets.rows))
@buffer(coordinates,fixture(meshlets.points))
@buffer(after_vertices,fixture(meshlets.ordered_vertices))
@buffer(after_triangles,fixture(meshlets.ordered_triangles))
@buffer(expected,fixture(meshlets.bounds))
@buffer(points_out,7036u,0u)
@buffer_view(points,points_out)
@buffer(vertices,2063u,0u)
@buffer(triangles,3104u,0u)
@setup(load_ordered,25,1,1)
@setup(load_points)
@dispatch(25,1,1)
@expects(vec3f(0.0))
fn test_bounds_match_meshoptimizer(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec3f {
    if ctx.index != 0u { return vec3f(); }
    let m = meshlet(group.x);
    let b = meshlet_bounds(&points,&vertices,&triangles,m);
    let sphere = expected[group.x][0];
    let cone = expected[group.x][1];
    var fault = 0u;

    // Both bounds must enclose all vertices. Each face of the box must touch at
    // least one vertex.
    var touching = array<vec3<bool>,2>();
    for (var i = 0u; i < m.vertex_count; i++) {
        let p = corner(m,i);
        if distance(p,b.sphere.xyz) > b.sphere.w || any(p < b.low) || any(p > b.high) { fault |= OUTSIDE; }
        touching[0] |= p == b.low;
        touching[1] |= p == b.high;
    }
    if !all(touching[0]) || !all(touching[1]) { fault |= NOT_TIGHT; }
    if b.sphere.w > 1.01*sphere.w { fault |= LARGE; }

    // A cutoff of 1 and a zero direction mark a cone too wide to rule out
    // visibility. Symmetric surfaces can have several equally valid directions
    // for wide cones, so compare directions only for narrower cones.
    if cone.w < 0.95 && distance(b.cone.xyz,cone.xyz) > 0.01 { fault |= WRONG_AXIS; }
    if abs(b.cone.w-cone.w) > 0.01 { fault |= WRONG_CUTOFF; }

    // Keep the meshlet visible from every camera that sees the front of even
    // one triangle.
    var hidden = 0u;
    for (var e = 0u; e < 128u; e++) {
        let turn = 2.3999632*f32(e);
        let height = (f32(e)+0.5)/64.0 - 1.0;
        let around = sqrt(1.0-height*height);
        let reach = b.sphere.w*(1.05+f32(e%4u)*3.0);
        let eye = b.sphere.xyz + reach*vec3f(around*cos(turn),around*sin(turn),height);
        if !faces_away(b,eye) { continue; }
        hidden++;
        for (var f = 0u; f < m.triangle_count; f++) {
            let v = unpack_triangle(triangles[m.first_triangle+f]);
            let a = corner(m,v.x);
            if dot(cross(corner(m,v.y)-a,corner(m,v.z)-a),eye-a) > 0.0 { fault |= HID_A_FRONT; }
        }
    }
    if b.cone.w < 0.7 && hidden == 0u { fault |= NEVER_HIDES; }
    if fault == 0u { return vec3f(); }
    return vec3f(f32(fault),b.sphere.w/sphere.w,b.cone.w-cone.w);
}

// These meshlets stress rounding near the limits of floating-point precision.
// Each starts at offset zero in both lists.
fn load_small(@builtin(workgroup_id) group: vec3u, ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    let tiny = 8.271806125530277e-25;
    let thin = 1.4901161193847656e-8;
    let steps = array(
        // Squaring these lengths underflows in single precision.
        vec3f(0,0,0), vec3f(tiny,0,0), vec3f(0,tiny,0), vec3f(tiny,tiny,0),
        // The triangles face down and up respectively. Rounding can hide the
        // first triangle's orientation.
        vec3f(1,1,0), vec3f(0,0,0), vec3f(0,thin,0), vec3f(1,0,0),
        // Rounding can rotate this thin triangle's normal by about 70 degrees.
        vec3f(0,0,0), vec3f(1,0.9998779296875,0), vec3f(0.9998779296875,0.999755859375,3.725290298461914e-9), vec3f(0,0,0),
        // This wider triangle's normal can still shift by a few degrees.
        vec3f(0,0,0), vec3f(1,0,0), vec3f(0.5,1e-5,0),
        // A GPU may round the tiny differences in z to zero, rotating the
        // normal by 35 degrees.
        vec3f(3e-38,3e-38,3e-38), vec3f(5e-38,3e-38,4e-38), vec3f(3e-38,5e-38,4e-38),
        // At the tiny square's scale, one triangle faces +z and the other +x.
        vec3f(0,0,0), vec3f(tiny,0,0), vec3f(0,tiny,0), vec3f(0,0,tiny),
        // The triangles face up and down respectively. The setup below replaces
        // the second corner of the downward-facing triangle.
        vec3f(0,0,0), vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,0), vec3f(0,0,0), vec3f(0,-1,0),
    );
    for (var i = 0u; i < 28u; i++) {
        points_out[i] = vec4f(steps[i],0.0);
        vertices[i] = i;
    }
    // The GPU may round this value (2^-130) to zero.
    points_out[26].x = bitcast<f32>(0x00080000u + ctx.index);
    triangles[0] = 0x020100u;
    triangles[1] = 0x010203u;
    triangles[2] = 0x020100u;
    triangles[3] = 0x030100u;
    triangles[4] = 0x020100u;
    triangles[5] = 0x020100u;
    triangles[6] = 0x020100u;
    triangles[7] = 0x030200u;
    triangles[8] = 0x020100u;
    triangles[9] = 0x050403u;
}

fn load_thin(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    let corners = array(
        vec3f(0,0,0), vec3f(4096,12288,0), vec3f(12288,36864,0),
        vec3f(0,0,0), vec3f(3,0,0), vec3f(0,0,4),
        vec3f(0,0,0), vec3f(1048576,0,0), vec3f(0,0,9.5367431640625e-7),
    );
    for (var i = 0u; i < 9u; i++) {
        points_out[i] = vec4f(corners[i],0.0);
        vertices[i] = i;
    }
    for (var f = 0u; f < 3u; f++) { triangles[f] = 0x020100u + f * 0x030303u; }
}

// The first triangle lies on a line and must contribute exactly zero. The other
// two are right triangles. Legs of 3 and 4 give area 6, and legs of 2^20 and
// 2^-20 give area 0.5. Allow 1e-5 for rounding in the areas and their sum.
@buffer(points_out,36u,0u)
@buffer_view(points,points_out)
@buffer(vertices,9u,0u)
@buffer(triangles,3u,0u)
@setup(load_thin)
@expects(vec4<bool>(true))
fn test_area_survives_thin_triangles() -> vec4<bool> {
    var areas = vec3f();
    for (var f = 0u; f < 3u; f++) {
        areas[f] = meshlet_bounds(&points,&vertices,&triangles,Meshlet(0u,9u,f,1u,0u,0u)).area;
    }
    let all_three = meshlet_bounds(&points,&vertices,&triangles,Meshlet(0u,9u,0u,3u,0u,0u)).area;
    return vec4<bool>(
        areas.x == 0.0, abs(areas.y-6.0) < 1e-5, abs(areas.z-0.5) < 1e-5, abs(all_three-6.5) < 1e-5,
    );
}

@buffer(points_out,112u,0u)
@buffer_view(points,points_out)
@buffer(vertices,28u,0u)
@buffer(triangles,10u,0u)
@setup(load_small)
@expects(vec4<bool>(true))
fn test_rounding_cannot_hide_a_small_meshlet(ctx: WorkgroupContext) -> vec4<bool> {
    let tiny = meshlet_bounds(&points,&vertices,&triangles,Meshlet(0u,4u,0u,2u,0u,0u));
    // Multiplying by 2^80 preserves the values exactly at a larger scale for
    // measurement.
    let scale = 1.2089258196146292e24;
    var inside = tiny.sphere.w*scale < 0.8;
    for (var i = 0u; i < 4u; i++) {
        inside &= length((points[i].xyz-tiny.sphere.xyz)*scale) <= tiny.sphere.w*scale;
    }
    let hidden_normal = meshlet_bounds(&points,&vertices,&triangles,Meshlet(4u,4u,2u,2u,0u,0u));
    let sliver = meshlet_bounds(&points,&vertices,&triangles,Meshlet(8u,3u,4u,1u,0u,0u));
    let thin = meshlet_bounds(&points,&vertices,&triangles,Meshlet(12u,3u,4u,1u,0u,0u));
    let smallest = meshlet_bounds(&points,&vertices,&triangles,Meshlet(15u,3u,5u,1u,0u,0u));
    // A camera behind the flat square should still see no front faces at this
    // scale.
    let behind = faces_away(tiny,vec3f(0,0,-10)) && !faces_away(tiny,vec3f(0,0,10));
    // This camera faces the front of the +x triangle even though the squared
    // distance underflows in single precision.
    let pair = meshlet_bounds(&points,&vertices,&triangles,Meshlet(18u,4u,6u,2u,0u,0u));
    let near = pair.cone.w < 0.9 && !faces_away(pair,vec3f(2,0,-6)/scale);
    // The triangle with two nearly coincident corners faces this camera.
    let needle = meshlet_bounds(&points,&vertices,&triangles,Meshlet(22u,6u,8u,2u,0u,0u));
    let kept = !faces_away(needle,vec3f(0,0,-100));
    return vec4<bool>(
        inside,
        behind && tiny.cone.w < 0.01 && thin.cone.w > 0.05,
        !faces_away(hidden_normal,vec3f(0,0,-10)) && near && kept,
        !faces_away(sliver,sliver.sphere.xyz+100.0*vec3f(-0.707,0.707,-1))
            && !faces_away(smallest,vec3f(-100,-100,-50)),
    );
}
