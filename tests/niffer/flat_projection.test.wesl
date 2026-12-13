import mopmesh::workgroup::projection::{
    source_triangle, project_triangle, SourceTriangle, HIT, EMPTY, BAD_INPUT,
};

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
