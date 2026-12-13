import mopmesh::workgroup::projection::source_triangle;
import mopmesh::workgroup::contact::triangle_contact;

struct Face {
    a: vec3f, x: u32,
    b: vec3f, y: u32,
    c: vec3f, z: u32,
}
@group(0) @binding(0) var<storage, read> faces: array<Face>;
@group(0) @binding(1) var<storage, read_write> results: array<vec2u>;

@compute @workgroup_size(64)
fn check(@builtin(global_invocation_id) pos: vec3u) {
    let i = pos.x;
    if i >= arrayLength(&results) { return; }
    let a = faces[2u*i];
    let b = faces[2u*i+1u];
    let u = source_triangle(a.a,a.b,a.c);
    let v = source_triangle(b.a,b.b,b.c);
    let ids = vec3u(a.x,a.y,a.z);
    let other = vec3u(b.x,b.y,b.z);
    var answers: vec2u;
    for (var k = 0u; k < 2u; k++) {
        answers[k] = triangle_contact(u,v,ids,other,k == 1u);
    }
    results[i] = answers;
}
