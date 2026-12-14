// Benchmark exact 3D signs on the caller's original grid. Only the
// accumulator width changes. The existing grid admission and i32 span
// check must precede every call, including on the wide path.
import nibe_gpu::geom::predicates::orient3d_grid;
import nibe_gpu::math::integer::wide::{I64,add_i64,mul_i64,mul_wide_i32,sub_i64,i64_from_i32,sign_i64};

@if(bench_narrow19) const LIMIT=1u<<19u;
@if(!bench_narrow19) const LIMIT=1u<<20u;

public fn fits(lo:vec3i,hi:vec3i)->bool {
    return all(bitcast<vec3u>(hi)-bitcast<vec3u>(lo)<vec3u(LIMIT));
}

public fn local(a:vec3i,b:vec3i,c:vec3i,d:vec3i)->bool {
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

// Read back route choices separately from timings. A word holds
// the active and narrow masks for one contact or six plane signs.
@if(bench_narrow_stats)
var<private> routes:array<u32,192>;
@if(bench_narrow_stats)
var<private> counts:vec4u;
@if(bench_narrow_stats)
var<private> sample_id:u32;
@if(bench_narrow_stats)
var<private> site:u32;

@if(bench_narrow_stats)
public fn clear() {
    for(var i=0u;i<192u;i++){routes[i]=0u;}
    counts=vec4u();
    sample_id=192u;
}

@if(bench_narrow_stats)
public fn report()->vec4u {
    let out=counts;
    counts=vec4u();
    sample_id=192u;
    return out;
}

@if(bench_narrow_stats)
public fn visit(id:u32,offset:u32){
    sample_id=id;
    site=offset;
    if id>=192u || routes[min(id,191u)]!=0u {counts.w++;}
}

@if(bench_narrow_stats)
public fn jump(offset:u32){site=offset;}

@if(bench_narrow_stats)
public fn route(i:u32)->u32{return routes[i];}

// The caller proves that all four points are inside the box
// used to select the path, even when the guard covers both faces.
public fn choose(a:vec3i,b:vec3i,c:vec3i,d:vec3i,small:bool)->i32 {
    @if(bench_narrow_stats) {
        counts.x++;
        counts.y+=u32(small);
        let end=select(16u,6u,sample_id<16u);
        if sample_id<192u && site<end {
            routes[sample_id]|=(1u|(u32(small)<<16u))<<site;
            site++;
        }
    }
    if !small {return orient3d_grid(a,b,c,d);}
    // Keep the guard live without changing the exact sign. A cyclic
    // permutation of the first three points is even.
    @if(bench_narrow_guard) return orient3d_grid(b,c,a,d);
    @if(!bench_narrow_guard) {
        let sign=narrow(b-a,c-a,d-a);
        @if(bench_narrow_stats) if sign!=orient3d_grid(a,b,c,d) {counts.z++;}
        return sign;
    }
}

public fn orient(a:vec3i,b:vec3i,c:vec3i,d:vec3i)->i32{
    return choose(a,b,c,d,local(a,b,c,d));
}
