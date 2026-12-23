//! Trace oriented Marching Cubes contours in one trilinear cell.
//! Corners have bits x,y,z. Edge `4*k+i` points in positive direction k,
//! with i packing the two remaining coordinates in cyclic order.
import nibe_gpu::math::integer::wide::mul_wide_u32;

public const NETS = 1u;
public const CUBES = 2u;
public const DUAL = 3u;
public const UNCERTAIN = 4u;
public const MULTIPLE = 5u;
public const SINGULAR = 6u;

public struct Cell {
    values: array<f32,8>,
}

public struct Contours {
    status: u32,
    edges: u32,
    next: array<u32,12>,
    loops: u32,
    centers: u32,
    triangles: u32,
    tunnel: bool,
}

public fn corner(index: u32) -> vec3u {
    return vec3u(index,index>>1u,index>>2u)&vec3u(1u);
}

public fn low(e: u32) -> u32 {
    let k = e/4u;
    return ((e&1u) << ((k+1u)%3u)) | (((e>>1u)&1u) << ((k+2u)%3u));
}

fn edge(a: u32, b: u32) -> u32 {
    let k = firstTrailingBit(a^b);
    let u = (a >> ((k+1u)%3u))&1u;
    let v = (a >> ((k+2u)%3u))&1u;
    return 4u*k+u+2u*v;
}

// Exact magnitude of a product of two finite normals or zeros.
// The leading bit of the significand is always in bit 47.
fn product(a: f32, b: f32) -> vec3u {
    let u = bitcast<u32>(abs(a));
    let v = bitcast<u32>(abs(b));
    if min(u,v) == 0u { return vec3u(); }
    let p = mul_wide_u32((u&0x7fffffu)|0x800000u,(v&0x7fffffu)|0x800000u).words;
    let exponent = (u>>23u)+(v>>23u);
    if p.y >= 32768u { return vec3u(exponent,p.y,p.x); }
    return vec3u(exponent-1u,(p.y<<1u)|(p.x>>31u),p.x<<1u);
}

/// Compare absolute products. All inputs must be finite normals or zeros.
public fn compare_products(a: f32,b: f32,c: f32,d: f32) -> i32 {
    let p = product(a,b);
    let q = product(c,d);
    for (var i = 0u; i < 3u; i++) {
        if p[i] != q[i] { return select(-1i,1i,p[i]>q[i]); }
    }
    return 0i;
}

fn link(c: ptr<function,Contours>,a: u32,b: u32,forward: bool) {
    (*c).edges |= (1u<<a)|(1u<<b);
    (*c).next[select(b,a,forward)] = select(a,b,forward);
}

// Conditions certifying that every loop bounds a separate disk.
// Each comparison is exact. An equality at a corner or midplane
// sample is outside under the common positive infinitesimal.
// All parallel edges must encounter the requested sign at the same
// parameter. Bound their open intervals by |a|/(|a|+|b|).
// In a tie the common positive perturbation opens only positive gaps.
fn plane(f: Cell,k: u32,negative: bool) -> bool {
    var lo=vec2f(0.0,1.0);
    var hi=vec2f(1.0,0.0);
    for (var i=0u;i<4u;i++) {
        let j=low(4u*k+i);
        let a=f.values[j];
        let b=f.values[j|(1u<<k)];
        let left=(a<0.0)==negative;
        let right=(b<0.0)==negative;
        if !left && !right { return false; }
        if !left && compare_products(a,lo.y,lo.x,b)>0i { lo=vec2f(a,b); }
        if !right && compare_products(a,hi.y,hi.x,b)<0i { hi=vec2f(a,b); }
    }
    let cmp=compare_products(lo.x,hi.y,hi.x,lo.y);
    return cmp<0i || (cmp==0i && !negative);
}

fn disks(f: Cell) -> bool {
    for (var k = 0u; k < 3u; k++) {
        var counts = vec3u();
        var up = true;
        var down = true;
        for (var i = 0u; i < 4u; i++) {
            let j = low(4u*k+i);
            let a = f.values[j];
            let b = f.values[j|(1u<<k)];
            counts += vec3u(u32(a<0.0),u32(b<0.0),u32(a < -b));
            // A nonconstant monotone fiber family has a strict
            // derivative in the open cell. A constant family extrudes
            // the tested bilinear end face. See field_extraction.md.
            up = up && a <= b;
            down = down && a >= b;
        }
        if up || down || any(counts==vec3u(0u)) || any(counts==vec3u(4u)) { return true; }
    }
    for (var k=0u;k<3u;k++) {
        if plane(f,k,false) || plane(f,k,true) { return true; }
    }
    return false;
}

// A body diagonal with two equal values opposite six equal values.
// Only used when all samples are nonzero. See docs/field_extraction.md.
fn diagonal(f: Cell, inside: u32) -> u32 {
    let rare = select(inside,inside^255u,countOneBits(inside)==6u);
    if countOneBits(rare)!=2u { return UNCERTAIN; }
    let i = firstTrailingBit(rare);
    if (rare & (1u<<(7u-i)))==0u { return UNCERTAIN; }
    let n = f.values[i];
    let p = f.values[i^1u];
    if n==0.0 || p==0.0 { return UNCERTAIN; }
    for (var j = 0u; j < 8u; j++) {
        if f.values[j]!=select(p,n,(rare & (1u<<j))!=0u) { return UNCERTAIN; }
    }
    let cmp = compare_products(n,1.0,p,3.0);
    if cmp==0i { return SINGULAR; }
    return select(0u,1u,cmp>0i);
}

/// Pass finite normal or zero residuals and the NETS, DUAL or CUBES method.
public fn contours(f: Cell, method: u32) -> Contours {
    var c: Contours;
    var inside = 0u;
    for (var i = 0u; i<8u; i++) {
        inside |= u32(f.values[i]<0.0)<<i;
    }
    if inside == 0u || inside == 255u { return c; }
    var ambiguous = false;
    for (var plane = 0u; plane < 6u; plane++) {
        let k = plane/2u;
        let upper = (plane&1u)!=0u;
        let base = (plane&1u)<<k;
        let u = 1u<<((k+1u)%3u);
        let v = 1u<<((k+2u)%3u);
        let ids = vec4u(base,base+u,base+u+v,base+v);
        var hits = vec4u();
        var outgoing = vec4u();
        var count = 0u;
        for (var j=0u; j<4u; j++) {
            let a = ids[j];
            let b = ids[(j+1u)%4u];
            let negative = f.values[a]<0.0;
            if negative != (f.values[b]<0.0) {
                hits[count]=edge(a,b);
                outgoing[count]=u32(upper != negative);
                count++;
            }
        }
        if count==2u { link(&c,hits.x,hits.y,outgoing.x!=0u); }
        if count==4u {
            ambiguous = true;
            let test = compare_products(f.values[ids.x],f.values[ids.z],f.values[ids.y],f.values[ids.w]);
            if test==0i { c.status=SINGULAR; return c; }
            if test>0i {
                link(&c,hits.x,hits.y,outgoing.x!=0u);
                link(&c,hits.z,hits.w,outgoing.z!=0u);
            } else {
                link(&c,hits.y,hits.z,outgoing.y!=0u);
                link(&c,hits.w,hits.x,outgoing.w!=0u);
            }
        }
    }
    var left = c.edges;
    for (var i=0u; i<12u; i++) {
        if left==0u { break; }
        let first = firstTrailingBit(left);
        var e = first;
        var n = 0u;
        loop {
            if e>=12u || n>=12u || (left & (1u<<e))==0u { c.status=UNCERTAIN; return c; }
            left &= ~(1u<<e);
            n++;
            e = c.next[e];
            if e==first { break; }
        }
        if n<3u { c.status=UNCERTAIN; return c; }
        c.loops++;
        c.centers += u32(n>3u);
        c.triangles += select(n,1u,n==3u);
    }
    if !disks(f) {
        let shape = diagonal(f,inside);
        if shape>1u { c.status=shape; return c; }
        if shape==1u {
            c.tunnel=true;
            c.triangles=6u;
        }
    }
    if (method==NETS || method==DUAL) && (c.loops!=1u || ambiguous) { c.status=MULTIPLE; }
    return c;
}
