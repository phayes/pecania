import mopmesh::workgroup::projection::{SourceTriangle, source_triangle};
import mopmesh::workgroup::contact::triangle_contact;
import mopmesh::workgroup::intersection::triangle_cut;
import mopmesh::workgroup::rational::{grid_corner, compare_points, rounded_point};
import workgroup::context::WORKGROUP_SIZE;

struct Face {
    a: vec3f, x: u32,
    b: vec3f, y: u32,
    c: vec3f, z: u32,
}
// Use scalar-packed records for the 26-word contact corpus.
@group(1) @binding(0) var<storage, read> pairs: array<u32>;
@group(1) @binding(1) var<storage, read> jobs: array<vec4u>;
@group(1) @binding(2) var<storage, read> hits: array<vec4u>;

fn corner(i: u32) -> vec3f { return bitcast<vec3f>(vec3u(pairs[i],pairs[i+1u],pairs[i+2u])); }
fn face(i: u32) -> Face {
    return Face(corner(i),pairs[i+3u],corner(i+4u),pairs[i+7u],corner(i+8u),pairs[i+11u]);
}

@buffer(pairs, fixture(contact.pairs))
@dispatch(8,1,1)
@expects(0u)
fn test_triangle_contact_with_and_without_shared_ids(@builtin(global_invocation_id) id: vec3u) -> u32 {
    if arrayLength(&pairs) != 26u*257u { return 0xffffffffu; }
    for (var i = id.x; i < 257u; i += 8u*WORKGROUP_SIZE) {
        let j = i*26u;
        let a = face(j);
        let b = face(j+12u);
        let u = source_triangle(a.a,a.b,a.c);
        let v = source_triangle(b.a,b.b,b.c);
        for (var k = 0u; k < 2u; k++) {
            let actual = triangle_contact(u,v,vec3u(a.x,a.y,a.z),vec3u(b.x,b.y,b.z),k == 1u);
            if actual != pairs[j+24u+k] { return i+1u; }
        }
    }
    return 0u;
}

fn triangle(i: u32) -> SourceTriangle {
    return source_triangle(bitcast<vec3f>(jobs[i].xyz),bitcast<vec3f>(jobs[i+1u].xyz),
        bitcast<vec3f>(jobs[i+2u].xyz));
}

// Compare the independent reduced fractions before rounding, then check
// the correctly rounded result and both edge membership masks.
@buffer(jobs, fixture(cuts.jobs))
@buffer(hits, fixture(cuts.hits))
@dispatch(8,1,1)
@expects(0u)
fn test_exact_cuts_and_rounded_positions(@builtin(global_invocation_id) id: vec3u) -> u32 {
    if arrayLength(&jobs) != 135u*7u || arrayLength(&hits) != 135u*12u { return 0xffffffffu; }
    for (var i = id.x; i < 135u; i += 8u*WORKGROUP_SIZE) {
        let j = i*7u;
        let info = jobs[j+6u];
        let cut = triangle_cut(triangle(j),triangle(j+3u),info.xyz);
        if cut.kind != 1u+min(3u,info.w/2u) || cut.count != info.w/2u
            || cut.coplanar != info.w%2u { return i+1u; }
        for (var k = 0u; k < cut.count; k++) {
            let exact = hits[i*12u+2u*k];
            let rounded = hits[i*12u+2u*k+1u];
            let v = cut.vertices[k];
            var want = grid_corner(bitcast<vec3i>(exact.xyz));
            want.d = grid_corner(vec3i(i32(exact.w),0,0)).xyz[0];
            if compare_points(v.point,want) != 0i { return i+1u; }
            let p = rounded_point(v.point,info.xyz);
            if !p.ok || any(bitcast<vec3u>(p.xyz) != rounded.xyz)
                || v.on_a+256u*v.on_b != rounded.w { return i+1u; }
        }
    }
    return 0u;
}
