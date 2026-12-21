import workgroup::context::{WorkgroupContext, WORKGROUP_SIZE};
import pecania::workgroup::source::{
    source_triangle, SourceTriangle, HIT, EMPTY, BAD_INPUT, LIMIT, RESOURCE,
};
import pecania::workgroup::projection::{project_triangle, project_point};

@expects(1u)
fn test_project_oblique_and_reversed() -> u32 {
    let a = vec3f(1,2,3);
    let b = a + vec3f(2,2,0);
    let c = a + vec3f(0,2,2);
    let p = a + vec3f(0.5,1.5,1.0);
    let q = p + vec3f(2,-2,2);
    let hit = project_triangle(source_triangle(a,b,c),q);
    let reversed = project_triangle(source_triangle(c,b,a),q);
    if hit.status != HIT || reversed.status != HIT || hit.distance_squared != 12.0 { return 0u; }
    if any(hit.point != p) || any(reversed.point != p) { return 0u; }
    return u32(all(hit.barycentric == vec3f(0.25,0.25,0.5))
        && all(hit.barycentric == reversed.barycentric.zyx));
}

@expects(1u)
fn test_project_thin_and_collapsed() -> u32 {
    let a = vec3f();
    let b = vec3f(1,0,0);
    let c = vec3f(0.5,0,0);
    if project_triangle(source_triangle(a,b,c), c).status != EMPTY { return 0u; }
    if project_triangle(source_triangle(a,b,a), a).status != EMPTY { return 0u; }
    if project_triangle(SourceTriangle(), b).status != BAD_INPUT { return 0u; }
    let thin = c + vec3f(0,1.0/4096.0,0);
    if project_triangle(source_triangle(a,b,thin), b).status != BAD_INPUT { return 0u; }
    let ok = source_triangle(a,b,c+vec3f(0,1.0/2048.0,0));
    let hit = project_triangle(ok, thin + vec3f(0,0,1));
    return u32(hit.status == HIT && all(hit.point == thin)
        && all(hit.barycentric == vec3f(0.25,0.25,0.5)));
}

@expects(1u)
fn test_project_translated_and_extreme_corner() -> u32 {
    let a = vec3f(1048576,-1048576,0);
    let b = a + vec3f(1,0,0);
    let c = a + vec3f(1,1,0);
    let p = a + vec3f(0.75,0.25,0);
    let hit = project_triangle(source_triangle(a,b,c), p + vec3f(0,0,4));
    if hit.status != HIT || any(hit.point != p) { return 0u; }
    let x = vec3f(1073741824.0,0,0);
    let y = vec3f(1.0,0,0);
    let z = vec3f(0,1073741824.0,0);
    let corner = project_triangle(source_triangle(x,y,z), y);
    return u32(corner.status == HIT && all(corner.point == y)
        && all(corner.barycentric == vec3f(0,1,0)));
}

@group(1) @binding(0) var<storage,read> cases: array<f32>;
@group(1) @binding(1) var<storage,read_write> records: array<SourceTriangle>;
@group(1) @binding(2) var<storage,read> surface: array<SourceTriangle>;

fn triple(i: u32) -> vec3f {
    return vec3f(cases[i],cases[i+1u],cases[i+2u]);
}

@buffer(cases,fixture(projection.cases))
@dispatch(8,1,1)
@expects(0u)
fn test_projection_against_f64_reference(@builtin(global_invocation_id) id: vec3u) -> u32 {
    if arrayLength(&cases) != 353u*21u { return 0xffffffffu; }
    for (var i = id.x; i < 353u; i += 8u*WORKGROUP_SIZE) {
        let j = i*21u;
        let tri = source_triangle(triple(j),triple(j+3u),triple(j+6u));
        let hit = project_triangle(tri,triple(j+9u));
        let scale = cases[j+19u];
        let w = hit.barycentric;
        if hit.status != HIT || !all(abs(hit.point-triple(j+12u)) < vec3f(4e-6*scale))
            || !(abs(hit.distance_squared-cases[j+15u]) < 4e-6*scale*scale)
            || !all(abs(w-triple(j+16u)) < vec3f(cases[j+20u]))
            || any(w < vec3f()) || any(w > vec3f(1.0))
            || abs(w.x+w.y+w.z-1.0) >= 3e-7 { return i+1u; }
    }
    return 0u;
}

fn make_surface(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    records[0] = source_triangle(vec3f(),vec3f(),vec3f());
    records[1] = source_triangle(vec3f(0,0,1),vec3f(1,0,1),vec3f(0,1,1));
    records[2] = source_triangle(vec3f(0,0,-1),vec3f(1,0,-1),vec3f(0,1,-1));
    records[3] = SourceTriangle();
}

@buffer(records,64u,0u)
@buffer_view(surface,records)
@setup(make_surface)
@expects(true)
fn test_bounded_scan_skips_empty_faces_and_keeps_first_tie() -> bool {
    let p = vec3f(0.25,0.25,0);
    let hit = project_point(&surface,0u,3u,3u,p);
    let below = project_point(&surface,1u,2u,2u,p-vec3f(0,0,0.25));
    return hit.status == HIT && hit.face == 1u && hit.point.z == 1.0
        && below.status == HIT && below.face == 1u && below.point.z == -1.0
        && project_point(&surface,0u,1u,1u,p).status == EMPTY
        && project_point(&surface,4u,0u,0u,p).status == EMPTY
        && project_point(&surface,0u,3u,2u,p).status == LIMIT
        && project_point(&surface,0u,4u,4u,p).status == BAD_INPUT
        && project_point(&surface,0xffffffffu,2u,2u,p).status == RESOURCE;
}
