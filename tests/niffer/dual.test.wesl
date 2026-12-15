import pecania::workgroup::dual::{Qef,add_plane,fit,dual_vertex};
import pecania::workgroup::contours::{Cell,DUAL,MULTIPLE,contours};

@expects(0u)
fn test_hermite_fit() -> u32 {
    var q: Qef;
    add_plane(&q,vec3f(0.0),vec3f());
    add_plane(&q,vec3f(0.0),vec3f(bitcast<f32>(0x007fffffu)));
    if any(fit(q)!=vec3f(0.5)) { return 1u; }
    add_plane(&q,vec3f(0.25,0.1,0.2),vec3f(bitcast<f32>(0x00800000u),0,0));
    add_plane(&q,vec3f(0.25,0.5,0.8),vec3f(-1e8,0,0));
    if distance(fit(q),vec3f(0.25,0.3,0.5))>0.0001 { return 2u; }
    var sharp: Qef;
    add_plane(&sharp,vec3f(0.2,0,0),vec3f(1,0,0));
    add_plane(&sharp,vec3f(0,0.6,0),vec3f(0,1,0));
    add_plane(&sharp,vec3f(0,0,0.8),vec3f(0,0,1));
    if distance(fit(sharp),vec3f(0.2,0.6,0.8)*(1.01/1.03))>0.0001 { return 3u; }
    // x+y=0.2, y=0.8 intersect outside. At x=1/1024 minimize again in y.
    var bounded: Qef;
    add_plane(&bounded,vec3f(0.2,0,0.4),vec3f(1,1,0));
    add_plane(&bounded,vec3f(0,0.8,0.6),vec3f(0,1,0));
    let expected=vec3f(1.0/1024.0,(0.908-0.5/1024.0)/1.52,0.5);
    if distance(fit(bounded),expected)>0.0001 { return 4u; }
    // Both transverse bounds bind. Only z is free on this edge.
    var edge: Qef;
    add_plane(&edge,vec3f(0.2,0,0),vec3f(1,0,1));
    add_plane(&edge,vec3f(0,0.2,0),vec3f(0,1,1));
    add_plane(&edge,vec3f(0,0,0.8),vec3f(0,0,1));
    let lo=1.0/1024.0;
    if distance(fit(edge),vec3f(lo,lo,(1.008-lo)/2.03))>0.0001 { return 5u; }
    var upper: Qef;
    add_plane(&upper,vec3f(0.8,1,0.6),vec3f(1,1,0));
    add_plane(&upper,vec3f(1,0.2,0.4),vec3f(0,1,0));
    if distance(fit(upper),vec3f(1.0)-expected)>0.0001 { return 6u; }
    var corner: Qef;
    add_plane(&corner,vec3f(0),vec3f(1,0,0));
    add_plane(&corner,vec3f(0),vec3f(0,1,0));
    add_plane(&corner,vec3f(0),vec3f(0,0,1));
    if any(fit(corner)!=vec3f(lo)) { return 7u; }
    return 0u;
}

@expects(0u)
fn test_dual_cell() -> u32 {
    var f=Cell(array(-1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f));
    let c=contours(f,DUAL);
    if c.status!=0u || c.edges!=273u { return 1u; }
    // Each plane has normal (2,1,1) up to permutation. The symmetric
    // solution is near 1/4 along each axis, away from the 1/6 centroid.
    if distance(dual_vertex(f,c.edges),vec3f(0.249073))>0.0001 { return 2u; }
    f.values[7]=-1.0;
    if contours(f,DUAL).status!=MULTIPLE { return 3u; }
    return 0u;
}
