// Compare the open-cell shortcut to exact arrangement and winding.
import pecania::workgroup::arrangement::{Graph,Patch,Pieces,TurnGrid,VERTICES,arrange,emit,repair,triangulate};
import pecania::workgroup::arrangement::{CutIndex,include_cut,include_indexed};
import pecania::workgroup::layout::INVALID;
import pecania::workgroup::rational::grid_corner;
import pecania::workgroup::internal::cut_paths::{paths,repair_paths};

import pecania::workgroup::internal::turn_filter::fine_turn;

@expects(0u)
fn test_fine_filter_uses_both_words_and_an_inclusive_error_bound() -> u32 {
    // D = 3*y and B = 2*(3+y)+6, so D-B = y-12.
    for (var y = 11i; y <= 13i; y++) {
        let a = vec2i(-9,7);
        let b = a+vec2i(3,0);
        let c = a+vec2i(0,y);
        let sign = i32(y > 12i);
        if fine_turn(a,b,c) != sign || fine_turn(b,a,c) != -sign { return u32(y); }
    }
    let m = 0xffffffi;
    let p = vec2i(-m);
    let q = vec2i(m,-m);
    let r = vec2i(-m,m);
    if fine_turn(p,q,r) != 1i || fine_turn(p,r,q) != -1i { return 1u; }
    // Low word zero, and a negative determinant with high word -1.
    let v = vec2i(65536,0);
    if fine_turn(vec2i(),v,v.yx) != 1i || fine_turn(vec2i(),v.yx,v) != -1i { return 2u; }
    return 0u;
}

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

// Reach the highest rank, move previews to opposite ends of their
// one-cell bounds, and compare every piece before and after repair.
fn dense_walk(mirror: bool) -> u32 {
    var p: Patch;
    p.n = VERTICES;
    var xyz: array<vec3f,VERTICES>;
    var grid: TurnGrid;
    grid.enabled = true;
    for (var i = 0u; i < VERTICES; i++) {
        var xy = vec2i();
        if i < 3u {
            xy = array(vec2i(),vec2i(24000,0),vec2i(0,24000))[i];
            p.masks[i] = 1u << i;
        } else {
            let step = i-3u;
            xy = vec2i(8000,i32(16000u*step/(VERTICES-4u)));
            p.masks[i] = 7u;
            if i == 3u { p.masks[i] = 3u; }
            else if i+1u == VERTICES { p.masks[i] = 6u; }
            else { xy.x -= i32((step*step*97u)%1800u); }
            if i > 3u { join(&p,i-1u,i); }
        }
        xy = select(xy,xy.yx,mirror);
        let delta = select(1i,-1i,(i & 1u) != 0u);
        grid.xy[i] = max(xy+vec2i(delta,-delta),vec2i());
        grid.x[i] = f32(xy.x);
        p.exact[i] = grid_corner(vec3i(xy,0));
        xyz[i] = vec3f(vec2f(xy),0.0);
    }
    var g: Graph;
    var out: Pieces;
    let sign = select(1i,-1i,mirror);
    if !paths(&p,&g,&grid,2u,sign,&out) { return 1u; }
    let initial = out;
    var changed = false;
    var table: Graph;
    let expected = arrange(&p,2u,&table);
    for (var step = 0u; step < 2u; step++) {
        if step == 1u {
            repair_paths(&p,&g,&grid,&xyz,2u,sign,&out);
            repair(&table,p.n,&xyz);
        }
        let reference = emit(&table,p.n,expected);
        if out.count == 0u || out.count != reference.count { return 2u+step; }
        for (var k = 0u; k < out.count; k++) {
            if any(out.triangles[k] != reference.triangles[k]) { return 4u+step; }
            if any(out.triangles[k] != initial.triangles[k]) { changed = true; }
        }
    }
    return select(6u,0u,changed);
}

@expects(0u)
fn test_full_width_path_and_alternating_preview_error() -> u32 {
    let result = dense_walk(false);
    if result != 0u { return result; }
    return dense_walk(true);
}

// The first chord from 0 to 4 is horizontal. Corner 6 lies on it
// in the first case. Both incident edges appear two cells clear.
// In the second case the preview gap is three and the chord is legal.
@expects(0u)
fn test_visibility_at_two_and_three_cells() -> u32 {
    for (var mode = 0u; mode < 4u; mode++) {
        let mirror = (mode & 1u) != 0u;
        let points = array(vec2i(0,10),vec2i(30,0),vec2i(30,20),vec2i(15,5),
            vec2i(20,10),vec2i(12,12),vec2i(9,10+i32(mode/2u)),vec2i(15,15));
        let masks = array(1u,2u,4u,3u,7u,7u,7u,5u);
        var p: Patch;
        p.n = 8u;
        var grid: TurnGrid;
        grid.enabled = true;
        for (var i = 0u; i < p.n; i++) {
            let q = points[i];
            let xy = select(q,vec2i(q.x,20-q.y),mirror);
            let delta = select(1i,-1i,mirror);
            grid.xy[i] = xy;
            if i == 0u || i == 4u { grid.xy[i].y -= delta; }
            if i == 6u { grid.xy[i].y += delta; }
            grid.x[i] = f32(xy.x);
            p.exact[i] = grid_corner(vec3i(xy,0));
            p.masks[i] = masks[i];
            if i > 3u { join(&p,i-1u,i); }
        }
        var g: Graph;
        var out: Pieces;
        if !paths(&p,&g,&grid,2u,select(1i,-1i,mirror),&out) { return 1u+mode; }
        let reference = triangulate(&p,2u);
        if out.count == 0u || out.count != reference.count { return 10u+mode; }
        var chord = false;
        for (var k = 0u; k < out.count; k++) {
            if any(out.triangles[k] != reference.triangles[k]) { return 20u+mode; }
            let v = out.triangles[k].xyz;
            if any(v == vec3u()) && any(v == vec3u(4u)) { chord = true; }
        }
        if chord != (mode >= 2u) { return 30u+mode; }
    }
    return 0u;
}

// Repeated events must still agree exactly. Reversing the incident
// edge can change the common scale without changing the point.
@expects(0u)
fn test_repeated_cut_key_requires_equal_coordinates() -> u32 {
    var p: Patch;
    p.n = 3u;
    let key = vec2u(27u,35u);
    let base = grid_corner(vec3i(-6,5,100));
    if include_cut(&p,key,7u,base) != 3u { return 1u; }
    if include_cut(&p,key,7u,base) != 3u { return 2u; }
    var doubled = grid_corner(vec3i(-12,10,200));
    doubled.d.words.x = 2u;
    if include_cut(&p,key,7u,doubled) != 3u { return 3u; }
    if include_cut(&p,key,3u,base) != INVALID { return 4u; }
    for (var i = 0u; i < 3u; i++) {
        var unequal = base;
        unequal.xyz[i].words.z ^= 1u;
        if include_cut(&p,key,7u,unequal) != INVALID { return 5u+i; }
        var shifted = doubled;
        shifted.xyz[i].words.x ^= 1u;
        if include_cut(&p,key,7u,shifted) != INVALID { return 8u+i; }
    }
    return u32(p.n != 4u);
}

// Fill a single hash bucket. The last legal corner, repeated keys at
// capacity and the first rejected insertion must match the linear scan.
@expects(0u)
fn test_repeated_cut_index_collisions() -> u32 {
    var p: Patch;
    var q: Patch;
    var lookup: CutIndex;
    p.n = 3u;
    q.n = 3u;
    for (var k = 3u; k <= VERTICES; k++) {
        let key = vec2u(k,k);
        let point = grid_corner(vec3i(i32(k),0,0));
        let a = include_cut(&p,key,7u,point);
        let b = include_indexed(&q,key,7u,point,&lookup);
        if a != k || a != b { return k; }
    }
    for (var k = 3u; k < VERTICES; k++) {
        let key = vec2u(k,k);
        let point = grid_corner(vec3i(i32(k),0,0));
        if include_indexed(&q,key,7u,point,&lookup) != k { return 40u+k; }
        if include_indexed(&q,key,3u,point,&lookup) != INVALID { return 80u+k; }
        if include_indexed(&q,key,7u,grid_corner(vec3i()),&lookup) != INVALID { return 120u+k; }
    }
    return u32(q.n != VERTICES);
}
