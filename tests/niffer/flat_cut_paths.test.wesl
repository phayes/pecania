// Compare the open-cell shortcut to exact arrangement and winding.
import mopmesh::workgroup::arrangement::{Graph,Patch,Pieces,TurnGrid,VERTICES,arrange,emit,repair,triangulate};
import mopmesh::workgroup::rational::grid_corner;
import mopmesh::workgroup::cut_paths::{paths,repair_paths};

fn join(p: ptr<function,Patch>, a: u32, b: u32) {
    (*p).required[a] |= 1u << b;
    (*p).required[b] |= 1u << a;
}

@expects(0u)
fn test_concave_paths_preserve_the_ranked_diagonals() -> u32 {
    let points = array(vec2i(0,0),vec2i(24000,0),vec2i(0,24000),
        vec2i(6000,0),vec2i(7000,4000),vec2i(3000,5000),vec2i(7000,10000),vec2i(6000,18000),
        vec2i(16000,8000),vec2i(12000,6000),vec2i(16000,0));
    let masks = array(1u,2u,4u,3u,7u,7u,7u,6u,6u,7u,3u);
    var changed = false;
    for (var mode = 0u; mode < 4u; mode++) {
        let mirror = (mode & 1u) != 0u;
        var p: Patch;
        p.n = select(8u,11u,mode >= 2u);
        var grid: TurnGrid;
        var xyz: array<vec3f,VERTICES>;
        grid.enabled = true;
        for (var i = 0u; i < p.n; i++) {
            let xy = select(points[i],points[i].yx,mirror);
            grid.xy[i] = xy;
            grid.x[i] = f32(xy.x);
            p.exact[i] = grid_corner(vec3i(xy,0));
            xyz[i] = vec3f(vec2f(xy),0.0);
            p.masks[i] = masks[i];
        }
        for (var i = 3u; i < p.n-1u; i++) {
            if i != 7u { join(&p,i,i+1u); }
        }
        var g: Graph;
        var out: Pieces;
        if !paths(&p,&g,&grid,2u,select(1i,-1i,mirror),&out) { return 10u+mode; }
        var table: Graph;
        let expected = arrange(&p,2u,&table);
        let reference = emit(&table,p.n,expected);
        if out.count == 0u || out.count != reference.count { return 20u+mode; }
        for (var k = 0u; k < out.count; k++) {
            if any(out.triangles[k] != reference.triangles[k]) { return 30u+mode; }
        }
        repair_paths(&p,&g,&grid,&xyz,2u,select(1i,-1i,mirror),&out);
        repair(&table,p.n,&xyz);
        let revised = emit(&table,p.n,expected);
        if out.count != revised.count { return 60u+mode; }
        for (var k = 0u; k < out.count; k++) {
            if any(out.triangles[k] != revised.triangles[k]) { return 70u+mode; }
            if any(out.triangles[k] != reference.triangles[k]) { changed = true; }
        }
        if mode >= 2u {
            // Straighten the first path. The second path starts clear,
            // touches the middle of a segment, then crosses it twice.
            for (var variant = 0u; variant < 3u; variant++) {
                for (var i = 4u; i <= 9u; i++) {
                    var q = points[i];
                    if i <= 6u { q.x = 6000i; }
                    if i == 9u { q.x = array(9000i,6000i,4000i)[variant]; }
                    let xy = select(q,q.yx,mirror);
                    grid.xy[i] = xy;
                    grid.x[i] = f32(xy.x);
                    p.exact[i] = grid_corner(vec3i(xy,0));
                }
                var fresh: Graph;
                let ok = paths(&p,&fresh,&grid,2u,select(1i,-1i,mirror),&out);
                if ok != (variant == 0u) { return 80u+variant; }
                if ok {
                    let straight = triangulate(&p,2u);
                    if out.count != straight.count { return 90u; }
                    for (var k = 0u; k < out.count; k++) {
                        if any(out.triangles[k] != straight.triangles[k]) { return 91u; }
                    }
                }
            }
        }
        // Branch, then a disconnected interior cycle. Neither can
        // publish a partial subdivision.
        join(&p,4u,6u);
        if paths(&p,&g,&grid,2u,select(1i,-1i,mirror),&out) { return 40u+mode; }
        p.required[4] &= ~(1u << 3u);
        p.required[6] &= ~(1u << 7u);
        p.required[3] = 0u;
        p.required[7] = 0u;
        join(&p,3u,7u);
        if paths(&p,&g,&grid,2u,select(1i,-1i,mirror),&out) { return 50u+mode; }
    }
    return select(100u,0u,changed);
}
