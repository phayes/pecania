//! Fit a dual contouring vertex to planes inside a grid cell. The symmetric
//! normal matrix is stored by columns. A zero constructor starts an empty fit.
import package::field::contours::{Cell,corner,low};

public struct Qef {
    matrix: mat3x3f,
    rhs: vec3f,
    sum: vec3f,
    count: u32,
}

/// Supply up to 12 points in [0,1]^3 and finite normals in the field
/// domain. A zero normal (or all subnormal components) contributes nothing.
public fn add_plane(q: ptr<function,Qef>, point: vec3f, normal: vec3f) {
    let scale = max(max(abs(normal.x),abs(normal.y)),abs(normal.z));
    if bitcast<u32>(scale) < 0x00800000u || any((bitcast<vec3u>(normal)&vec3u(0x7fffffffu))>=vec3u(0x7f800000u)) { return; }
    let n = normalize(normal/scale);
    (*q).matrix += mat3x3f(n*n.x,n*n.y,n*n.z);
    (*q).rhs += n*dot(n,point);
    (*q).sum += point;
    (*q).count++;
}

// Eliminate x then y. The diagonal bias bounds every pivot away from zero.
fn solve(a: mat3x3f,b: vec3f) -> vec3f {
    let y = a[1]-a[0]*(a[1].x/a[0].x);
    let z = a[2]-a[0]*(a[2].x/a[0].x);
    let d = b.yz-b.x*(a[0].yz/a[0].x);
    let pz = (d.y-d.x*(z.y/y.y))/(z.z-y.z*(z.y/y.y));
    let py = (d.x-y.z*pz)/y.y;
    return vec3f((b.x-dot(a[0].yz,vec2f(py,pz)))/a[0].x,py,pz);
}

/// Minimize mean squared plane distance plus 0.01 times squared distance
/// to the crossings' centroid. Keep the result 1/1024 inside the cell.
public fn fit(q: Qef) -> vec3f {
    if q.count==0u { return vec3f(0.5); }
    let lo = 1.0/1024.0;
    let hi = 1.0-lo;
    let r = 0.01*f32(q.count);
    let a = q.matrix+mat3x3f(r,0,0, 0,r,0, 0,0,r);
    let b = q.rhs+0.01*q.sum;
    let free = solve(a,b);
    var best = clamp(free,vec3f(lo),vec3f(hi));
    if all(free==best) { return best; }

    // A constrained minimum lies on a face. Try its 2D stationary
    // point and the minimum on each edge (including the endpoints).
    var score = dot(best,a*best-2.0*b);
    for (var k=0u;k<3u;k++) {
        let u=(k+1u)%3u;
        let v=(k+2u)%3u;
        for (var side=0u;side<2u;side++) {
            var x: vec3f;
            x[k]=select(lo,hi,side==1u);
            let d=b-a[k]*x[k];
            for (var j=0u;j<5u;j++) {
                if j==0u {
                    let r=a[u][v]/a[u][u];
                    x[v]=(d[v]-r*d[u])/(a[v][v]-r*a[u][v]);
                    x[u]=(d[u]-a[v][u]*x[v])/a[u][u];
                    if any(x<vec3f(lo)) || any(x>vec3f(hi)) { continue; }
                } else {
                    let fixed_axis=select(u,v,j>2u);
                    let other=select(v,u,j>2u);
                    x[fixed_axis]=select(lo,hi,j%2u==0u);
                    x[other]=clamp((d[other]-a[fixed_axis][other]*x[fixed_axis])/a[other][other],lo,hi);
                }
                let value=dot(x,a*x-2.0*b);
                if value<score { best=x; score=value; }
            }
        }
    }
    return best;
}

/// Evaluate the trilinear gradient on a crossing edge. Transverse
/// derivatives interpolate the two parallel differences at its endpoints.
public fn dual_vertex(f: Cell,edges: u32) -> vec3f {
    var q: Qef;
    var rest=edges;
    while rest!=0u {
        let e=firstTrailingBit(rest);
        rest &= rest-1u;
        let axis=e/4u;
        let i=low(e);
        let j=i|(1u<<axis);
        let a=f.values[i];
        let b=f.values[j];
        let t=clamp(a/(a-b),0.0009765625,0.9990234375);
        var p=vec3f(corner(i));
        p[axis]=t;
        var n: vec3f;
        for (var k=0u;k<3u;k++) {
            let bit=1u<<k;
            n[k]=mix(f.values[i^bit]-a,f.values[j^bit]-b,t)*select(1.0,-1.0,(i&bit)!=0u);
        }
        n[axis]=b-a;
        add_plane(&q,p,n);
    }
    return fit(q);
}
