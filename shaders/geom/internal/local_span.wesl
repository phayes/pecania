// Compute exact 3D signs on the caller's original grid. Only the
// accumulator width changes. The existing grid admission and i32 span
// check must precede every call, including on the wide path.
import nibe_gpu::geom::predicates::orient3d_grid;
import nibe_gpu::math::integer::wide::{I64,add_i64,mul_i64,mul_wide_i32,sub_i64,i64_from_i32,sign_i64};

const LIMIT=1u<<20u;

public fn fits(lo:vec3i,hi:vec3i)->bool {
    return all(bitcast<vec3u>(hi)-bitcast<vec3u>(lo)<vec3u(LIMIT));
}

private fn local(a:vec3i,b:vec3i,c:vec3i,d:vec3i)->bool {
    return fits(min(min(a,b),min(c,d)),max(max(a,b),max(c,d)));
}

// All six triple products have magnitude below 2^60. Even their
// absolute sum fits signed 64 bits. Widen from the first multiply.
fn minor(u:vec2i,v:vec2i,z:i32)->I64 {
    let det=sub_i64(mul_wide_i32(u.x,v.y),mul_wide_i32(u.y,v.x));
    return mul_i64(det,i64_from_i32(z));
}

fn narrow(u:vec3i,v:vec3i,w:vec3i)->i32 {
    let x=minor(u.yz,v.yz,w.x);
    let y=minor(u.zx,v.zx,w.y);
    let z=minor(u.xy,v.xy,w.z);
    return sign_i64(add_i64(add_i64(x,y),z));
}

// The caller proves that all four points are inside the box
// used to select the path, even when the guard covers both faces.
public fn choose(a:vec3i,b:vec3i,c:vec3i,d:vec3i,small:bool)->i32 {
    if !small {return orient3d_grid(a,b,c,d);}
    return narrow(b-a,c-a,d-a);
}

public fn orient(a:vec3i,b:vec3i,c:vec3i,d:vec3i)->i32{
    return choose(a,b,c,d,local(a,b,c,d));
}
