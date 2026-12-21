import pecania::geometry::lattice::{
    LATTICE_INVALID, LATTICE_DEGENERATE, LATTICE_READY,
    LatticeTriangle, lattice_triangle, lattice_sample, lattice_interpolate,
    lattice_weights, lattice_gradient,
};

// Check all 25 lattice sites including the four corners. A diagonal
// belongs to both closed faces for validation but has just one writer.
fn split_square(first: LatticeTriangle, second: LatticeTriangle, rising: bool) -> bool {
    for (var y = 0; y <= 4; y++) {
        for (var x = 0; x <= 4; x++) {
            let p = vec2i(x, y);
            let a = lattice_sample(first, p);
            let b = lattice_sample(second, p);
            let side = select(x + y - 4, y - x, rising);
            if a.covered != (side <= 0) || b.covered != (side >= 0) { return false; }
            // The infinitesimal x displacement dominates the y displacement.
            let first_wins_tie = select(x == 4, x < 4, rising);
            let owner = side < 0 || (side == 0 && first_wins_tie);
            if a.owned != owner || b.owned == owner { return false; }
        }
    }
    return true;
}

@expects(true)
fn test_square_shared_edges_and_corners() -> bool {
    let a = vec2i(0);
    let b = vec2i(4, 0);
    let c = vec2i(4);
    let d = vec2i(0, 4);
    return split_square(lattice_triangle(a,b,c,c), lattice_triangle(a,c,d,c), true)
        && split_square(lattice_triangle(d,b,a,c), lattice_triangle(c,b,d,c), false);
}

@expects(true)
fn test_vertex_and_horizontal_tie() -> bool {
    // Four faces meet at the middle of a rectangular grid. The upper
    // right triangle owns the shared vertex and the segment to its right.
    let p = vec2i(2, 1);
    let hi = vec2i(4, 2);
    let points = array(vec2i(4,1), vec2i(2,2), vec2i(0,1), vec2i(2,0));
    for (var i = 0u; i < 4u; i++) {
        let t = lattice_triangle(p, points[i], points[(i+1u)%4u], hi);
        let v = lattice_sample(t, p);
        let h = lattice_sample(t, vec2i(3,1));
        if !v.covered || v.owned != (i == 0u) || h.owned != (i == 0u)
            || h.covered != (i == 0u || i == 3u) { return false; }
    }
    return true;
}

@expects(true)
fn test_interpolate_either_winding() -> bool {
    // The plane 10 + 2x - 3y at (2,3), (10,3), (2,7) and (4,4).
    let a = vec2i(2,3);
    let b = vec2i(10,3);
    let c = vec2i(2,7);
    let p = vec2i(4,4);
    let t = lattice_triangle(a,b,c,vec2i(12));
    let u = lattice_triangle(c,b,a,vec2i(12));
    let s = lattice_sample(t,p);
    let r = lattice_sample(u,p);
    return t.status == LATTICE_READY && all(t.lo == a) && all(t.hi == vec2i(10,7))
        && s.owned && r.owned && t.area == 32 && u.area == 32
        && all(s.weights == vec3i(16,8,8)) && all(r.weights == vec3i(8,8,16))
        && lattice_interpolate(t,s,vec3f(5,21,-7)) == 6.0
        && lattice_interpolate(u,r,vec3f(-7,21,5)) == 6.0;
}

@expects(true)
fn test_misses_and_refusals() -> bool {
    let a = vec2i(0);
    let b = vec2i(4,0);
    let c = vec2i(0,4);
    let hi = vec2i(4);
    let t = lattice_triangle(a,b,c,hi);
    let miss = lattice_sample(t,vec2i(3));
    let flat = lattice_triangle(a,b,vec2i(2,0),hi);
    return !miss.covered && !miss.owned && all(miss.weights == vec3i())
        && !lattice_sample(t,vec2i(-1,1)).covered
        && flat.status == LATTICE_DEGENERATE && !lattice_sample(flat,a).owned
        && lattice_triangle(a,b,c,vec2i(3,4)).status == LATTICE_INVALID
        && lattice_triangle(a,b,c,vec2i(32768)).status == LATTICE_INVALID
        && lattice_triangle(vec2i(-1),b,c,hi).status == LATTICE_INVALID;
}

@expects(true)
fn test_extreme_span_and_thin_face() -> bool {
    let n = 32767;
    let hi = vec2i(n);
    let a = vec2i(0);
    let t = lattice_triangle(a,vec2i(n,0),vec2i(0,n),hi);
    let s = lattice_sample(t,vec2i(1,n-2));
    // Two products near 2^30 differ by one.
    let thin = lattice_triangle(a,vec2i(n,n-1),vec2i(n-1,n-2),hi);
    return t.area == 1073676289 && s.owned
        && all(s.weights == vec3i(32767,32767,1073610755))
        && thin.status == LATTICE_READY && thin.area == 1
        && !lattice_sample(thin,vec2i(n,0)).covered;
}

@expects(true)
fn test_normalized_weights() -> bool {
    let t = lattice_triangle(vec2i(2,3),vec2i(6,5),vec2i(4,9),vec2i(9));
    // Twice the three opposite subtriangle areas at (5,6) are 2,12,6.
    let w = lattice_weights(t,lattice_sample(t,vec2i(5,6)));
    return all(abs(w - vec3f(0.1,0.6,0.3)) < vec3f(0.000001))
        && all(lattice_weights(t,lattice_sample(t,vec2i(3,6))) == vec3f(0.5,0,0.5))
        && all(lattice_weights(t,lattice_sample(t,vec2i(6,5))) == vec3f(0,1,0))
        && all(lattice_weights(t,lattice_sample(t,vec2i(6,9))) == vec3f());
}

@expects(true)
fn test_gradient_on_oblique_face() -> bool {
    // 65536 + 2x - 3y. Both coordinates change along every edge.
    let a = vec2i(2,3);
    let b = vec2i(6,5);
    let c = vec2i(4,9);
    let t = lattice_triangle(a,b,c,vec2i(9));
    let u = lattice_triangle(c,b,a,vec2i(9));
    let h = vec3f(65531,65533,65517);
    return all(abs(lattice_gradient(t,h) - vec2f(2,-3)) < vec2f(0.000001))
        && all(abs(lattice_gradient(u,h.zyx) - vec2f(2,-3)) < vec2f(0.000001))
        && all(lattice_gradient(t,vec3f(12345)) == vec2f());
}
