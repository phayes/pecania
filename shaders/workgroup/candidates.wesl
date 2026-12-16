// Count, scan and publish the exact-box candidates for B in A-lane order.
// One linear workgroup per pair. Never apply the self-pair ID filter.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import super::stripe::stripe;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_min_u32};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::spatial::bvh::{bvh_node_count,bvh_overlap,bvh_overlap_step};
import nibe_gpu::geom::box::{box_overlaps_3d_f32,Box_3d_f32};
import super::layout::{INVALID,attribute_rows_fit};
import super::prepared::{PreparedDesc,Prepared,Nodes,FEATURES,INDEX,triangle_bounds,prepared_status};
import super::source::{Surface,HIT,EMPTY};
import super::solid::Solids;
import super::contact::{face_units,grid_face};
import super::pair_job::PairJob;
import super::pair::{
    PairReport, admissible, CANDIDATES, STALE, NOT_SOLID, LIMIT, CAPACITY, RANGE, RESOURCE,
};

public struct PairLimits {
    capacity: u32,
    visits: u32,
}

alias Output = ptr<storage,array<vec2u>,read_write>;

// Both source IDs fit in 16 bits. Retain short walks in order
// while the group counts. A longer lane can always replay the
// same traversal from the immutable prepared operands.
@if(bench_walk_8) const SAVED = 8u;
@if(bench_walk_16) const SAVED = 16u;
@if(bench_walk_32) const SAVED = 32u;
@if(!bench_walk_8 && !bench_walk_16 && !bench_walk_32) const SAVED = 64u;
@if(!bench_walk_replay && !bench_walk_empty) var<private> pending: array<u32,SAVED>;

struct Walk {
    count: u32,
    visits: u32,
    status: u32,
}

@if((bench_walk_stack && (bench_walk_replay || bench_walk_empty)) ||
    ((bench_walk_small || bench_walk_overflow || bench_walk_required || bench_walk_audit) && !bench_walk_stack) ||
    (bench_walk_required && bench_walk_overflow))
const_assert false;

@if(bench_walk_stack && !bench_walk_small) const DEFERRED=16u;
@if(bench_walk_stack && bench_walk_small) const DEFERRED=4u;

// Visit each internal box once. A slot holds the pending right
// child and the parent ID expected if that child is internal.
// Any mismatch or stack overflow replays just this lane with the
// reference cursor. No shared slots have been written at that point.
@if(bench_walk_stack)
fn stacked(a:PreparedDesc,b:PreparedDesc,triangles:Surface,nodes:Nodes,
           lane:u32,budget:u32)->Walk {
    var r=Walk(0u,0u,CANDIDATES);
    let n=bvh_node_count(b.tree.count);
    if n==0u {return r;}
    var saved_children:array<vec2u,DEFERRED>;
    let rows=stripe(lane,a.capture.faces);
    for(var i=rows.first;i<rows.end;i+=rows.step){
        let bounds=triangle_bounds((*triangles)[a.capture.base+i]);
        var depth=0u;
        var current_child=vec2u();
        var steps=0u;
        loop {
            let id=current_child.x & 0x7fffffffu;
            if current_child.x>=0x80000000u {
                if id>=b.capture.faces {return Walk();}
                let other=(*triangles)[b.capture.base+id];
                if box_overlaps_3d_f32(bounds,triangle_bounds(other)) {
                    if r.count<SAVED {pending[r.count]=i|(id<<16u);}
                    r.count++;
                }
            } else {
                if id>=n {return Walk();}
                let node=(*nodes)[b.tree.offset+id];
                if node.parent!=current_child.y || node.left>65535u ||
                   (b.tree.count>1u && node.right>65535u) {return Walk();}
                // An ambiguous ascent in a malformed tree must see
                // the same cursor guard as the reference.
                // Nibe distinguishes equal branch and leaf IDs by flags.
                if b.tree.count>1u && node.left==node.right && (node.flags&3u)==0u {return Walk();}
                let left=box_overlaps_3d_f32(Box_3d_f32(node.left_low,node.left_high),bounds);
                let right=b.tree.count>1u && box_overlaps_3d_f32(Box_3d_f32(node.right_low,node.right_high),bounds);
                // The stackless cursor reads the node on entry and
                // again after each accepted child, leaves included.
                // Replay on exhaustion to keep fault precedence.
                let visits=1u+u32(left)+u32(right);
                steps+=visits;
                if steps>3u*n || visits>budget-r.visits {return Walk();}
                r.visits+=visits;
                if left || right {
                    let x=node.left|((node.flags&1u)<<31u);
                    let y=node.right|((node.flags&2u)<<30u);
                    if left && right {
                        @if(bench_walk_overflow) let limit=0u;
                        @if(!bench_walk_overflow) let limit=DEFERRED;
                        if depth>=limit {return Walk();}
                        saved_children[depth]=vec2u(y,id);
                        depth++;
                    }
                    current_child=vec2u(select(y,x,left),id);
                    continue;
                }
            }
            if depth==0u {break;}
            depth--;
            current_child=saved_children[depth];
        }
    }
    return r;
}

fn walk(a: PreparedDesc, b: PreparedDesc, triangles: Surface, nodes: Nodes, lane: u32,
        budget: u32, output: Output, emit: bool, first: u32, end: u32) -> Walk {
    var r = Walk(0u,0u,CANDIDATES);
    let n = bvh_node_count(b.tree.count);
    if n == 0u { return r; }
    let rows = stripe(lane,a.capture.faces);
    for (var i = rows.first; i < rows.end; i += rows.step) {
        let bounds = triangle_bounds((*triangles)[a.capture.base+i]);
        var q = bvh_overlap(b.tree,bounds);
        var steps = 0u;
        while !q.cursor.done {
            if steps >= 3u*n || q.cursor.index-b.tree.offset >= n {
                r.status = RESOURCE;
                return r;
            }
            if r.visits >= budget { r.status = LIMIT; return r; }
            r.visits++;
            steps++;
            if !bvh_overlap_step(&q,(*nodes)[q.cursor.index]) { continue; }
            if q.id >= b.capture.faces { r.status = RESOURCE; return r; }
            let other_face = (*triangles)[b.capture.base+q.id];
            if !box_overlaps_3d_f32(bounds,triangle_bounds(other_face)) { continue; }
            if emit {
                if r.count >= end-first { r.status = RESOURCE; return r; }
                (*output)[first+r.count] = vec2u(i,q.id);
            }
            @if(!bench_walk_replay && !bench_walk_empty) if !emit && r.count < SAVED {
                pending[r.count] = i | (q.id << 16u);
            }
            r.count++;
        }
    }
    return r;
}

fn ready(d: PreparedDesc,epoch: u32,triangles: Surface,nodes: Nodes) -> bool {
    let s = prepared_status(d,epoch,FEATURES|INDEX,arrayLength(triangles),arrayLength(nodes));
    return (s == HIT || s == EMPTY) && d.capture.faces <= 65536u;
}

fn bounds(d: PreparedDesc,triangles: Surface,lane: u32) -> vec3u {
    var units = vec3u(512u);
    for (var i = lane; i < d.capture.faces; i += WORKGROUP_SIZE) {
        units = min(units,face_units((*triangles)[d.capture.base+i]));
    }
    return units;
}

fn representable(d: PreparedDesc,triangles: Surface,units: vec3u,lane: u32) -> bool {
    for (var i = lane; i < d.capture.faces; i += WORKGROUP_SIZE) {
        if !grid_face((*triangles)[d.capture.base+i],units).ok { return false; }
    }
    return true;
}

public fn pair_candidates(index: u32, jobs: ptr<storage,array<PairJob>,read>,
        surfaces: Prepared, triangles: Surface, nodes: Nodes, checks: Solids,
        limits: PairLimits, output: Output, ctx: WorkgroupContext) -> PairReport {
    var r: PairReport;
    r.status = RESOURCE;
    r.first_unresolved = INVALID;
    // All lanes continue through all collectives, including failed jobs.
    var a: PreparedDesc;
    var b: PreparedDesc;
    var local = vec3u(512u);
    var w = Walk(0u,0u,CANDIDATES);
    @if(bench_walk_required || bench_walk_audit) var replayed=0u;
    // Each candidate and each counter increment costs at least one
    // visit. Limit every lane so even the total cannot overflow u32.
    let budget = min(limits.visits,INVALID/WORKGROUP_SIZE);
    if index < arrayLength(jobs) && index <= INVALID/max(1u,limits.capacity) {
        let job = (*jobs)[index];
        r.job = job;
        r.capacity = limits.capacity;
        r.base = index*limits.capacity;
        if job.a < min(arrayLength(surfaces),arrayLength(checks))
            && job.b < min(arrayLength(surfaces),arrayLength(checks))
            && attribute_rows_fit(r.base,r.capacity,arrayLength(output)) {
            a = (*surfaces)[job.a];
            b = (*surfaces)[job.b];
            r.status = NOT_SOLID;
            if job.epoch_a == 0u || job.epoch_b == 0u || a.epoch != job.epoch_a || b.epoch != job.epoch_b {
                r.status = STALE;
            } else if admissible(a,(*checks)[job.a]) && admissible(b,(*checks)[job.b]) {
                r.status = RESOURCE;
                if ready(a,job.epoch_a,triangles,nodes) && ready(b,job.epoch_b,triangles,nodes) {
                    r.status = CANDIDATES;
                    local = min(bounds(a,triangles,ctx.index),bounds(b,triangles,ctx.index));
                    @if(bench_walk_stack) {
                        w=stacked(a,b,triangles,nodes,ctx.index,budget);
                        if w.status!=CANDIDATES {
                            @if(bench_walk_required || bench_walk_audit) { replayed=1u; }
                            w=walk(a,b,triangles,nodes,ctx.index,budget,output,false,0u,0u);
                        }
                    }
                    @if(!bench_walk_stack)
                    { w = walk(a,b,triangles,nodes,ctx.index,budget,output,false,0u,0u); }
                }
            }
        }
    }
    let ux = reduce_min_u32(local.x,ctx);
    let uy = reduce_min_u32(local.y,ctx);
    let uz = reduce_min_u32(local.z,ctx);
    r.units = vec3u(ux,uy,uz);
    let bad = reduce_sum_u32(u32(w.status == RESOURCE),ctx);
    let exhausted = reduce_sum_u32(u32(w.status == LIMIT),ctx);
    let visits = reduce_sum_u32(w.visits,ctx);
    let prefix = inclusive_scan_sum_total(w.count,ctx);
    let missing = scratch_max_missing(ctx);
    var failed = 0u;
    var outside = 0u;
    if r.status == CANDIDATES {
        if missing != 0u || bad != 0u { r.status = RESOURCE; }
        else if exhausted != 0u { r.status = LIMIT; }
        else {
            r.count = prefix.total;
            r.visits = visits;
            outside = u32(!representable(a,triangles,r.units,ctx.index)
                       || !representable(b,triangles,r.units,ctx.index));
            if prefix.total > r.capacity { r.status = CAPACITY; }
            else {
                let end = r.base+prefix.through;
                @if(!bench_walk_replay && !bench_walk_empty) let replay = w.count > SAVED;
                @if(bench_walk_replay) let replay = true;
                @if(bench_walk_empty) let replay = w.count != 0u;
                if replay {
                    let second = walk(a,b,triangles,nodes,ctx.index,budget,output,true,end-w.count,end);
                    failed = u32(second.status != CANDIDATES || second.count != w.count);
                }
                @if(!bench_walk_replay && !bench_walk_empty) if !replay {
                    for (var i = 0u; i < w.count; i++) {
                        let code = pending[i];
                        (*output)[end-w.count+i] = vec2u(code & 65535u,code >> 16u);
                    }
                }
            }
        }
    }
    let faults = reduce_sum_u32(failed,ctx);
    let invalid = reduce_sum_u32(outside,ctx);
    @if(bench_walk_required || bench_walk_audit) let replays=reduce_sum_u32(replayed,ctx);
    let final_missing = scratch_max_missing(ctx);
    if faults != 0u || final_missing != 0u { r.status = RESOURCE; }
    else if invalid != 0u { r.status = RANGE; r.count = 0u; }
    // Test controls only. Keep original LIMIT and error precedence.
    @if(bench_walk_required) if r.status==CANDIDATES && replays!=0u {r.status=RESOURCE;}
    @if(bench_walk_audit) if r.status==CANDIDATES {r.visits=(WORKGROUP_SIZE<<16u)|replays;}
    return r;
}
