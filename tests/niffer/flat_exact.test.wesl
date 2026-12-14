// Independent i128 answers from tests/flat_{grid,height,qem}.rs at 530c591.
// "special" holds the explicit boundary cases. Reproduce the random corpus
// from its original seeds. Each test returns the first failing row plus one.
import mopmesh::workgroup::grid::delaunay_grid;
import mopmesh::workgroup::height::{height_error_grid, height_located, height_error_cmp, height_error_over};
import mopmesh::workgroup::qem::{
    GridQuadric, vertex_quadric, plane_quadric, add_quadrics, quadric_cost, quadric_fits,
};
import workgroup::context::WORKGROUP_SIZE;

@group(1) @binding(0) var<storage, read> special: array<vec4u>;
@group(1) @binding(1) var<storage, read> expected: array<u32>;

// Jump ahead by composing affine maps, modulo 2^32.
fn advance(seed: u32, count: u32) -> u32 {
    var m = 1664525u;
    var b = 1013904223u;
    var value = seed;
    for (var n = count; n != 0u; n >>= 1u) {
        if (n & 1u) != 0u { value = m * value + b; }
        b *= m + 1u;
        m *= m;
    }
    return value;
}

fn draw(state: ptr<function,u32>) -> u32 {
    *state = *state * 1664525u + 1013904223u;
    return *state;
}

// Grid status and flip bit occupy one nibble. Exercise reversal of each
// edge and both windings, including the geometric tie break on a circle.
@buffer(special, fixture(grid.special))
@buffer(expected, fixture(grid.expected))
@dispatch(16,1,1)
@expects(0u)
fn test_grid_determinants(@builtin(global_invocation_id) id: vec3u) -> u32 {
    if arrayLength(&expected) != 518u || arrayLength(&special) != 24u { return 0xffffffffu; }
    for (var i = id.x; i < 1036u; i += WORKGROUP_SIZE * 16u) {
        var v: array<vec2i,4>;
        if i < 12u {
            let ab = bitcast<vec4i>(special[2u*i]);
            let cd = bitcast<vec4i>(special[2u*i+1u]);
            v = array(ab.xy, ab.zw, cd.xy, cd.zw);
        } else {
            var state = advance(0x5a17293bu, (i-12u)*8u);
            for (var j = 0u; j < 4u; j++) {
                let x = bitcast<i32>(draw(&state)) >> 1u;
                let y = bitcast<i32>(draw(&state)) >> 1u;
                v[j] = vec2i(x,y);
            }
        }
        for (var j = 0u; j < 4u; j++) {
            let a = v[j%2u];
            let b = v[1u-j%2u];
            let c = v[2u+u32(j==1u || j==2u)];
            let d = v[3u-u32(j==1u || j==2u)];
            let k = 4u*i+j;
            let hit = delaunay_grid(a,b,c,d);
            let answer = (expected[k/8u] >> (4u*(k%8u))) & 15u;
            if hit.status*2u + u32(hit.wanted) != answer { return k+1u; }
            if hit.wanted && delaunay_grid(c,d,b,a).wanted { return k+1u; }
        }
    }
    return 0u;
}

fn height_case(i: u32) -> array<vec4i,4> {
    if i < 148u {
        let j = 4u*i;
        return array(bitcast<vec4i>(special[j]), bitcast<vec4i>(special[j+1u]),
            bitcast<vec4i>(special[j+2u]), bitcast<vec4i>(special[j+3u]));
    }
    var state = advance(123u, (i-148u)*7u);
    let hi = 2147483647i;
    let x = bitcast<u32>(abs(bitcast<i32>(draw(&state)))) % u32(hi);
    let y = bitcast<u32>(abs(bitcast<i32>(draw(&state)))) % (u32(hi)-x);
    let a = vec4i(0,0,bitcast<i32>(draw(&state)),0);
    let b = vec4i(hi,0,bitcast<i32>(draw(&state)),0);
    let c = vec4i(0,hi,bitcast<i32>(draw(&state)),0);
    let z = draw(&state);
    return array(a,b,c,bitcast<vec4i>(vec4u(x,y,z,draw(&state))));
}

@buffer(special, fixture(height.special))
@buffer(expected, fixture(height.expected))
@dispatch(16,1,1)
@expects(0u)
fn test_height_exact_plane_and_order(@builtin(global_invocation_id) id: vec3u) -> u32 {
    if arrayLength(&expected) != 10980u || arrayLength(&special) != 592u { return 0xffffffffu; }
    for (var i = id.x; i < 1098u; i += WORKGROUP_SIZE * 16u) {
        let a = height_case(2u*i);
        let b = height_case(2u*i+1u);
        let x = height_error_grid(a[0].xyz,a[1].xyz,a[2].xyz,a[3].xyz);
        let y = height_error_grid(b[0].xyz,b[1].xyz,b[2].xyz,b[3].xyz);
        var order = 2i;
        if height_located(x) && height_located(y) { order = height_error_cmp(x,y); }
        let n = x.numerator.words;
        let d = x.denominator.words;
        let row = array(x.site,x.slot,n.x,n.y,n.z,n.w,d.x,d.y,bitcast<u32>(order),
            u32(height_error_over(x,bitcast<u32>(a[3].w))));
        for (var j = 0u; j < 10u; j++) {
            if row[j] != expected[10u*i+j] { return i+1u; }
        }
    }
    return 0u;
}

fn trial(i:u32) -> array<vec4u,6> {
    var t: array<vec4u,6>;
    if i < 23u {
        for (var j = 0u; j < 6u; j++) { t[j] = special[6u*i+j]; }
    } else {
        let k = i-23u;
        let large = k%2u==0u;
        let r = select(9u,128u,large);
        var state = advance(0x33217465u, k*23u);
        for (var j = 0u; j < 5u; j++) {
            for (var c = 0u; c < 4u; c++) {
                t[j][c] = (draw(&state) >> 8u) % select(r,256u,c==3u);
            }
        }
        let planes = (draw(&state) >> 8u) % select(40u,12289u,large);
        let vertices = (draw(&state) >> 8u) % select(30u,8193u,large);
        let weight = (draw(&state) >> 8u) % select(128u,65536u,large);
        t[5] = vec4u(planes,vertices,weight,select(0u,0xffffffffu,large));
    }
    return t;
}
fn repeat_sum(q: GridQuadric, count: u32) -> GridQuadric {
    var out: GridQuadric;
    var power = q;
    for (var n = count; n != 0u; n >>= 1u) {
        if (n & 1u) != 0u { out = add_quadrics(out, power); }
        if n > 1u { power = add_quadrics(power, power); }
    }
    return out;
}

@buffer(special, fixture(qem.special))
@buffer(expected, fixture(qem.expected))
@dispatch(16,1,1)
@expects(0u)
fn test_quadrics_against_unexpanded_residuals(@builtin(global_invocation_id) id: vec3u) -> u32 {
    if arrayLength(&expected) != 8238u || arrayLength(&special) != 138u { return 0xffffffffu; }
    for (var i = id.x; i < 4119u; i += WORKGROUP_SIZE*16u) {
        let t = trial(i);
        let planes = t[5].x;
        let vertices = t[5].y;
        let p = repeat_sum(plane_quadric(t[0].xyz,t[1].xyz,t[2].xyz), planes/3u);
        let q = repeat_sum(plane_quadric(t[3].xyz,t[2].xyz,t[1].xyz), planes-planes/3u);
        let a = repeat_sum(vertex_quadric(t[0]), vertices/2u);
        let d = repeat_sum(vertex_quadric(t[3]), vertices-vertices/2u);
        let first = add_quadrics(add_quadrics(p,a), add_quadrics(q,d));
        let second = add_quadrics(add_quadrics(a,d), add_quadrics(q,p));
        let cost = quadric_cost(first,t[4],t[5].z);
        let other = quadric_cost(second,t[4],t[5].z);
        let want = vec2u(expected[2u*i],expected[2u*i+1u]);
        if any(cost.words != want) || any(other.words != want) { return i+1u; }
        if quadric_fits(cost,t[5].w) != (want.y==0u && want.x<=t[5].w) { return i+1u; }
        if want.y==0u && (!quadric_fits(cost,want.x)
            || (want.x>0u && quadric_fits(cost,want.x-1u))) { return i+1u; }
    }
    return 0u;
}
