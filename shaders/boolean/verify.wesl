//! Check connectivity and contacts between the rounded triangle pieces before
//! selection.
//! One lane owns each fragment and writes both its edges and its twin.
//! With `reuse_contacts`, group 0 also needs read-only arrays of `SolidReport`,
//! `SourceTriangle` and `FaceFeatures` at bindings 4, 5 and 6 from the same snapshot.
import package::boolean::fragment::{
    Neighbors, Links, REVERSED, piece_id, piece_face, piece_local, Fragment, fragment, bounds,
};
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
@if(shared_boolean_scratch && local_links && deferred_quality)
import workgroup::scratch::{atomic_scratch as heads,atomic_scratch_acquire,atomic_scratch_release};
@if(shared_boolean_scratch && local_links && deferred_quality)
import workgroup::arena::allocation_ok;
import nibe_gpu::collectives::reduce::{reduce_min_u32,reduce_sum_u32,reduce_max_u32,reduce_min_f32,reduce_max_f32};
import nibe_gpu::geom::box::{Box_3d_f32,box_overlaps_3d_f32};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::spatial::bvh::{Bvh,BvhNode,bvh_node_count,bvh_overlap,bvh_overlap_step};
import package::spatial::prepared::{INDEX,prepared_status};
import package::geom::triangle_frame::point_supported;
import nibe_gpu::math::integer::wide::{I64,mul_wide_i64,cmp_i128};
import package::geom::rational::determinant;
import package::geom::contact::{GridFace,planar,face_units,grid_face};
import package::mesh::layout::{INVALID,attribute_rows_fit};
import package::spatial::prepared::{Prepared,triangle_bounds};
import package::geom::source::{SourceTriangle,source_triangle,HIT};
import package::geom::contact::{triangle_contact,DISJOINT,ADJACENT,UNRESOLVED};
import package::boolean::pair::pair_current;
@if(reuse_contacts)
import package::boolean::internal::reuse_contacts::{record,proven};
import package::boolean::corefine::{RefinementReport,Refinements,SPLIT,NO_PAIR,STALE,CAPACITY,RESOURCE,FAILED,LIMIT};
import package::boolean::split_face::{Splits,corner_key,SPLIT_OK};
@if(one_shot)
import package::boolean::internal::boundary_pages::page_row;
@if(deferred_quality)
import package::boolean::internal::splitter::predicate_triangle;
import package::boolean::arrangement::{VERTICES,PIECES};

public const VERIFIED = 8u;
/// With `linked_only`, geometric contact tests are omitted.
@if(linked_only)
public const READY = 9u;
@if(!linked_only)
public const READY = VERIFIED;
public const BAD_EDGE = 6u;
public const CRACK = 7u;
public const INTERSECTION = 8u;
public const UNKNOWN = 9u;
public const UNMATCHED = 10u;
public const DUPLICATE = 11u;
public const ORDER = 12u;
const TOO_MUCH = 13u;

// Keep the same HIT tag and positions, including invalid partners:
// source_triangle requires at least the predicate_triangle guards.
// No projection frame is needed for grid-only crossing order tests.
@if(deferred_quality && (local_links || linked_only))
fn link_partner(faces: Splits, row: u32, part: u32) -> Fragment {
    let v = (*faces)[row].pieces[part];
    let a = (*faces)[row].corners[v.x];
    let b = (*faces)[row].corners[v.y];
    let c = (*faces)[row].corners[v.z];
    let t = predicate_triangle(a.position,b.position,c.position);
    return Fragment(t,array(corner_key(a),corner_key(b),corner_key(c)),v.w);
}

struct Check {
    links: vec4u,
    along: u32,
    fault: u32,
    other: u32,
}

fn normal(f: GridFace, axis: u32) -> I64 {
    return determinant(planar(f.p[1]-f.p[0],axis),planar(f.p[2]-f.p[0],axis));
}

// One component of the cross of two normals. Each projected area
// fits i64. Compare two signed products at full width.
fn crossing(a: SourceTriangle, b: SourceTriangle, axis: u32) -> i32 {
    let units = min(face_units(a),face_units(b));
    let u = grid_face(a,units);
    let v = grid_face(b,units);
    if !u.ok || !v.ok { return 2i; }
    let x = (axis+1u)%3u;
    let y = (axis+2u)%3u;
    return cmp_i128(mul_wide_i64(normal(u,x),normal(v,y)),
                    mul_wide_i64(normal(u,y),normal(v,x)));
}

fn original(faces: Splits, row: u32) -> SourceTriangle {
    return source_triangle((*faces)[row].corners[0].position,
                           (*faces)[row].corners[1].position,
                           (*faces)[row].corners[2].position);
}

// Treat common features as shared only if the exact construction
// key agrees. A rounded coincidence of unrelated points is a fault.
fn compare(a: Fragment, b: Fragment, owner: u32, other: u32, same: bool, faces: Splits, rows: vec2u, state: ptr<function,Check>) -> u32 {
    let p = array(a.t.a,a.t.b,a.t.c);
    let q = array(b.t.a,b.t.b,b.t.c);
    var ids = vec3u(3u,4u,5u);
    var matches_count = 0u;
    for (var i = 0u; i < 3u; i++) {
        for (var j = 0u; j < 3u; j++) {
            if all(a.keys[i] == b.keys[j]) {
                if any(p[i] != q[j]) { return CRACK; }
                ids[j] = i;
                matches_count++;
            }
        }
    }
    if matches_count == 3u {
        if same || (*state).links.w != INVALID { return DUPLICATE; }
        let flip = ids[1] != (ids[0]+1u)%3u;
        for (var j = 0u; j < 3u; j++) {
            let i = select(ids[j],ids[(j+1u)%3u],flip);
            if ((a.flags >> i) & 1u) != ((b.flags >> j) & 1u) { return UNMATCHED; }
        }
        (*state).links.w = other | select(0u,REVERSED,flip);
        (*state).along = 7u;
        return 0u;
    }
    if matches_count == 2u {
        for (var j = 0u; j < 3u; j++) {
            let x = ids[j];
            let y = ids[(j+1u)%3u];
            if x >= 3u || y >= 3u { continue; }
            let reverse = x == (y+1u)%3u;
            let i = select(x,y,reverse);
            if ((a.flags >> i) & 1u) != ((b.flags >> j) & 1u) { return UNMATCHED; }
            if same {
                if !reverse || (*state).links[i] != INVALID { return BAD_EDGE; }
                (*state).links[i] = other;
            } else {
                // Distinct rounded coordinates preserve the exact order
                // along that axis. Even with a matching seam the two
                // surfaces could now be tangent or cross in reverse.
                let diff = p[x] != p[y];
                let axis = select(select(2u,1u,diff.y),0u,diff.x);
                let before = crossing(original(faces,rows.x),original(faces,rows.y),axis);
                if before == 2i { return UNKNOWN; }
                if before != 0i {
                    let after = crossing(a.t,b.t,axis);
                    if after == 2i { return UNKNOWN; }
                    if after != before { return ORDER; }
                }
                (*state).along |= 1u << i;
            }
        }
    }
    // Keep both directions for all topology, crossing and budget checks.
    // With distinct local keys the two shared-ID maps are inverses.
    // Only the smaller piece ID needs to evaluate symmetric contact.
    if owner > other { return 0u; }
    @if(reuse_contacts)
    if same && rows.x != rows.y && proven(piece_face(owner)) && proven(piece_face(other)) {
        return 0u;
    }
    @if(!linked_only)
    {
        let relation = triangle_contact(a.t,b.t,vec3u(0u,1u,2u),ids,true);
        if relation == UNRESOLVED { return UNKNOWN; }
        if relation != select(DISJOINT,ADJACENT,matches_count != 0u) { return INTERSECTION; }
    }
    return 0u;
}

// The first three corners describe the current triangle, which can
// differ from the captured one after seam motion. Establish containment
// before any lane prunes by the current box. The index also needs a guard.
fn contained(faces: Splits, row: u32, count: u32) -> bool {
    let box = bounds(faces,row,vec3u(0u,1u,2u));
    for (var i = 0u; i < count; i++) {
        let p = (*faces)[row].corners[i].position;
        if !point_supported(p) || any(p < box.low) || any(p > box.high) { return false; }
    }
    return true;
}

// A verified row may have moved beyond its original leaf during a
// seam proposal. Expand *queries*, keeping both captured trees immutable.
// Containment already covers the row's children. Certify that subtracting
// or adding E to each current row extremum reaches the source box, using
// the same expressions as the query. Monotonicity then covers every query
// touching that row, including rounded endpoints. Fall back on failure.
@if(indexed_verify)
@group(0) @binding(4) var<storage,read> verify_nodes: array<BvhNode>;
@if(indexed_verify)
@group(0) @binding(5) var<storage,read> verify_sources: array<SourceTriangle>;
@if(indexed_verify)
var<private> trees: array<Bvh,2>;
@if(indexed_verify)
var<private> radius_bits: u32;
@if(indexed_verify)
var<private> node_budget: u32;

@if(indexed_verify)
fn guard_radius(src: SourceTriangle, box: Box_3d_f32) -> u32 {
    if src.kind != HIT { return INVALID; }
    let old = triangle_bounds(src);
    if all(box.low >= old.low) && all(box.high <= old.high) { return 0u; }
    let d = max(old.low-box.low,box.high-old.high);
    // Round up one representable step. Only the containment test decides.
    let bits = bitcast<u32>(max(0.,max(d.x,max(d.y,d.z)))) + 1u;
    let e = bitcast<f32>(bits);
    if all(box.low+e >= old.low) && all(box.high-e <= old.high) { return bits; }
    return INVALID;
}

// Each lane tries one box against both trees. If at least a quarter of
// the lanes exceed the step limit, verification scans the rows.
@if(adaptive_verify)
fn costly_walk(r:RefinementReport,faces:Splits,lane_id:u32)->u32 {
    let rows=r.faces_a+r.faces_b;
    let i=lane_id*rows/WORKGROUP_SIZE;
    let box=bounds(faces,r.base+i,vec3u(0u,1u,2u));
    let e=bitcast<f32>(radius_bits);
    let region=Box_3d_f32(box.low-e,box.high+e);
    var remaining=clamp(rows/8u,128u,256u);
    for (var side=0u;side<2u;side++) {
        let tree=trees[side];
        var q=bvh_overlap(tree,region);
        while !q.cursor.done {
            if remaining==0u || q.cursor.index-tree.offset>=bvh_node_count(tree.count) {return 1u;}
            remaining--;
            _=bvh_overlap_step(&q,verify_nodes[q.cursor.index]);
        }
    }
    return 0u;
}

fn check_piece(r: RefinementReport, faces: Splits, i: u32, k: u32,
               budget: ptr<function,u32>, tests: ptr<function,u32>) -> Check {
    var result = Check(vec4u(INVALID),0u,0u,INVALID);
    let a = fragment(faces,r.base+i,k);
    if a.t.kind != HIT { result.fault = CRACK; return result; }
    let box = triangle_bounds(a.t);
    let saved = vec2u(*budget,*tests);
    let empty = result;
    var next = 0u;
    var indexed = false;
    // Any fault or limit found through the tree starts a rescan in row order,
    // so the report names the same first problem as a check without the tree.
    // A rescan discards partial links and restores both comparison counters.
    var rescan = false;
    @if(indexed_verify)
    var side = 0u;
    @if(indexed_verify)
    let e = bitcast<f32>(select(radius_bits,0u,radius_bits == INVALID));
    @if(indexed_verify)
    let region = Box_3d_f32(box.low-e,box.high+e);
    @if(indexed_verify)
    var q = bvh_overlap(trees[0],region);
    @if(indexed_verify)
    { indexed = radius_bits != INVALID; }
    loop {
        if rescan {
            rescan = false;
            indexed = false;
            next = 0u;
            result = empty;
            *budget = saved.x;
            *tests = saved.y;
        }
        var j: u32;
        @if(indexed_verify)
        if indexed {
            if q.cursor.done {
                if side == 1u { break; }
                side = 1u;
                q = bvh_overlap(trees[1],region);
                continue;
            }
            let tree = trees[side];
            if q.cursor.index-tree.offset >= bvh_node_count(tree.count) {
                result.fault = UNKNOWN;
                return result;
            }
            // The tree can visit later rows first. If we run out of steps,
            // restart at row zero so we don't skip an earlier row.
            if node_budget == 0u { rescan = true; continue; }
            node_budget--;
            if !bvh_overlap_step(&q,verify_nodes[q.cursor.index]) { continue; }
            if q.id >= tree.count { result.fault = UNKNOWN; return result; }
            j = select(0u,r.faces_a,side == 1u)+q.id;
        }
        if !indexed {
            if next >= r.faces_a+r.faces_b { break; }
            j = next;
            next++;
        }
        let row = r.base+j;
        let same = (i < r.faces_a) == (j < r.faces_a);
        let count = (*faces)[row].count;
        // Closed boxes retain shared edges and points. Count every skipped
        // child against the same visit budget as the reference schedule.
        if i != j && !box_overlaps_3d_f32(box,bounds(faces,row,vec3u(0u,1u,2u))) {
            if *budget < count {
                if indexed { rescan = true; continue; }
                result.fault = TOO_MUCH;
                return result;
            }
            *budget -= count;
            continue;
        }
        for (var l = 0u; l < count; l++) {
            if i == j && k == l { continue; }
            if *budget == 0u {
                if indexed { rescan = true; break; }
                result.fault = TOO_MUCH;
                return result;
            }
            *budget -= 1u;
            if !box_overlaps_3d_f32(box,bounds(faces,row,(*faces)[row].pieces[l].xyz)) { continue; }
            @if(linked_only && deferred_quality)
            let b = link_partner(faces,row,l);
            @if(!linked_only || !deferred_quality)
            let b = fragment(faces,row,l);
            if *tests >= min(32768u,INVALID/WORKGROUP_SIZE) {
                if indexed { rescan = true; break; }
                result.fault = TOO_MUCH;
                return result;
            }
            *tests += 1u;
            let f = compare(a,b,piece_id(i,k),piece_id(j,l),same,faces,vec2u(r.base+i,row),&result);
            if f != 0u {
                if indexed { rescan = true; break; }
                result.fault = f;
                result.other = j;
                return result;
            }
        }
    }
    result.fault = finish_links(result,a.flags);
    return result;
}

fn finish_links(result: Check, flags: u32) -> u32 {
    if any(result.links.xyz == vec3u(INVALID)) { return BAD_EDGE; }
    // Only an interior diagonal of a coincident cell can be shared
    // across operands without being marked as a barrier.
    if (result.along & flags) != flags ||
            (result.links.w == INVALID && result.along != flags) { return UNMATCHED; }
    return 0u;
}

// Only the topology pass can exclude partners by key. Even a single
// common corner matters for cracks. Index all three, then visit a pair
// at its first common owner corner. The bucket is never an identity.
@if(shared_boolean_scratch && local_links && deferred_quality)
var<private> head_base: u32;
@if(!shared_boolean_scratch)
const head_base = 0u;
@if(compact_link_heads)
const HEAD_WORDS = 1024u;
@if(!compact_link_heads)
const HEAD_WORDS = 2048u;
const TASK_COUNTER = HEAD_WORDS - 1u;

@if(!shared_boolean_scratch && local_links && deferred_quality)
var<workgroup> heads: array<atomic<u32>,HEAD_WORDS>;

@if(local_links && deferred_quality)
fn bucket(key: vec2u) -> u32 {
    let h = ((key.x*2654435761u) ^ (key.y*2246822519u)) >> countLeadingZeros(HEAD_WORDS-1u);
    return min(h,TASK_COUNTER-1u);
}

// One record per live fragment striped over the unused ends of the
// neighbor rows. xyz are next pointers, w is the original piece ID.
@if(local_links && deferred_quality)
fn spare(n: u32, ordinal: u32) -> u32 {
    return piece_id(ordinal%n,PIECES-1u-ordinal/n);
}

// The last head is a workgroup counter. Keep the jobs after the
// incident lists in spare rows. Every job is one A-to-B order test
// on a seam edge. The reverse predicate exchanges the two products
// and negates both signs, so one direction suffices.
@if(local_links && deferred_quality)
fn crossing_order(r: RefinementReport, faces: Splits, task: vec4u) -> i32 {
    var i = r.base+piece_face(task.x);
    var j = r.base+piece_face(task.y);
    @if(one_shot) {
        i=page_row(faces,i,task.x);
        j=page_row(faces,j,task.y);
    }
    let before = crossing(original(faces,i),original(faces,j),task.z);
    if before == 2i || before == 0i { return before; }
    let a = link_partner(faces,i,piece_local(task.x));
    let b = link_partner(faces,j,piece_local(task.y));
    return select(2i,before,crossing(a.t,b.t,task.z) == before);
}

/// One-shot selections have only one incident triangle per operand.
/// Require a transverse crossing with its original order.
@if(one_shot)
public fn selected_crossing(r:RefinementReport, faces:Splits, a:u32, b:u32, axis:u32)->bool {
    let order=crossing_order(r,faces,vec4u(a,b,axis,0u));
    return order==1i || order== -1i;
}

@if(local_links && deferred_quality)
fn submit_crossing(r: RefinementReport, faces: Splits, output:ptr<storage,array<Neighbors>,read_write>,
        task:vec4u, first_task:u32, capacity:u32, index:u32) -> bool {
    if index >= capacity { return crossing_order(r,faces,task) != 2i; }
    let job = spare(r.faces_a+r.faces_b,first_task+index);
    (*output)[r.base+piece_face(job)].links[piece_local(job)] = task;
    return true;
}

@if(local_links && deferred_quality)
fn pair_edge(r: RefinementReport, faces: Splits,
        output: ptr<storage,array<Neighbors>,read_write>, owner: u32,
        first_task: u32, capacity: u32, visits: ptr<function,u32>, tests: ptr<function,u32>) -> bool {
    let i = piece_face(owner);
    let k = piece_local(owner);
    let a = link_partner(faces,r.base+i,k);
    if a.t.kind != HIT { return false; }
    let p = array(a.t.a,a.t.b,a.t.c);
    var result = Check(vec4u(INVALID),0u,0u,INVALID);
    for (var x = 0u; x < 3u; x++) {
        let key = a.keys[x];
        let next = (x+1u)%3u;
        let prev = (x+2u)%3u;
        let diff = p[x] != p[next];
        let axis = select(select(2u,1u,diff.y),0u,diff.x);
        var node = atomicLoad(&heads[head_base+bucket(key)]);
        while node != INVALID {
            if *visits == 0u { return false; }
            *visits -= 1u;
            let slot = node >> 2u;
            let y = node & 3u;
            let item = (*output)[r.base+piece_face(slot)].links[piece_local(slot)];
            node = item[y];
            let other = item.w;
            if other == owner { continue; }
            let j = piece_face(other);
            let row = r.base+j;
            let v = (*faces)[row].pieces[piece_local(other)];
            let corner = (*faces)[row].corners[v[y]];
            if any(key != corner_key(corner)) { continue; }
            // Check every shared position, even a lone meeting point.
            if any(p[x] != corner.position) { return false; }
            let u = corner_key((*faces)[row].corners[v[(y+1u)%3u]]);
            let w = corner_key((*faces)[row].corners[v[(y+2u)%3u]]);
            let forward = all(u == a.keys[next]);
            let reverse = all(w == a.keys[next]);
            let outgoing = forward || reverse;
            let incoming = all(u == a.keys[prev]) || all(w == a.keys[prev]);
            // Count a directed pair once at its first common corner. At x == 1
            // the prior corner is 0. At x == 2 both others are earlier.
            if x == 0u || (!incoming && (x == 1u || !outgoing)) {
                if *tests >= min(32768u,INVALID/WORKGROUP_SIZE) { return false; }
                *tests += 1u;
            }
            if !outgoing { continue; }
            let edge = select(y,(y+2u)%3u,reverse);
            if ((v.w >> edge) & 1u) != ((a.flags >> x) & 1u) { return false; }
            if (i < r.faces_a) == (j < r.faces_a) {
                if !reverse || incoming || result.links[x] != INVALID { return false; }
                result.links[x] = other;
            } else {
                result.along |= 1u << x;
                if incoming {
                    if x == 0u {
                        if result.links.w != INVALID { return false; }
                        result.links.w = other | select(0u,REVERSED,reverse);
                    }
                } else if i < r.faces_a {
                    let code = 0u;
                    let task = vec4u(owner,other,axis,code);
                    let index = atomicAdd(&heads[head_base+TASK_COUNTER],1u);
                    if !submit_crossing(r,faces,output,task,first_task,capacity,index) { return false; }
                }
            }
        }
    }
    if finish_links(result,a.flags) != 0u { return false; }
    (*output)[r.base+i].links[k] = result.links;
    return true;
}

// Verify the embedding independently of the link table. The neighbor
// allocation is free until the topology pass starts. Reuse it for two
// vec4s per fragment, then one per unordered closed-box overlap.
@if(local_links && !linked_only && deferred_quality)
fn contact_job(r: RefinementReport, faces: Splits, pair: vec2u) -> bool {
    let a = link_partner(faces,r.base+piece_face(pair.x),piece_local(pair.x));
    let b = link_partner(faces,r.base+piece_face(pair.y),piece_local(pair.y));
    if a.t.kind != HIT || b.t.kind != HIT { return false; }
    var ids = vec3u(3u,4u,5u);
    for (var i = 0u; i < 3u; i++) {
        for (var j = 0u; j < 3u; j++) {
            if all(a.keys[i] == b.keys[j]) { ids[j] = i; }
        }
    }
    // The topology pass still has to prove all shared positions,
    // twins, barrier flags, crossing order and reverse edges.
    if all(ids < vec3u(3u)) { return true; }
    let relation = triangle_contact(a.t,b.t,vec3u(0u,1u,2u),ids,true);
    return relation == select(DISJOINT,ADJACENT,any(ids < vec3u(3u)));
}

// All coordinates have already passed containment. Use one scale for
// the entire job. This monotone map only orders intervals. No bin edge
// is a geometric decision, and a zero span is allowed.
@if(local_links && !linked_only && deferred_quality)
fn contact_bin(x: f32, base: f32, scale: f32) -> u32 {
    return u32(clamp((x-base)*scale,0.0,f32(WORKGROUP_SIZE-1u)));
}

@if(local_links && !linked_only && deferred_quality)
fn contact_pass(r: RefinementReport, faces: Splits,
        output: ptr<storage,array<Neighbors>,read_write>, enabled: bool,
        total: u32, tests: ptr<function,u32>, ctx: WorkgroupContext) -> bool {
    let n = r.faces_a+r.faces_b;
    let lane = ctx.index;
    let limit = n*PIECES;
    let begin = 2u*total;
    let ok = enabled && n != 0u && total != 0u && begin <= limit && WORKGROUP_SIZE <= min(512u,TASK_COUNTER/3u);
    var lo = 1073741824.0;
    var hi = -1073741824.0;
    if ok {
        for (var i = lane; i < n; i += WORKGROUP_SIZE) {
            let box = bounds(faces,r.base+i,vec3u(0u,1u,2u));
            lo = min(lo,box.low.x);
            hi = max(hi,box.high.x);
        }
        atomicStore(&heads[head_base+lane],0u);
        atomicStore(&heads[head_base+lane+WORKGROUP_SIZE],0u);
        if lane == 0u { atomicStore(&heads[head_base+TASK_COUNTER],0u); }
    }
    let base = reduce_min_f32(lo,ctx);
    let end = reduce_max_f32(hi,ctx);
    // Round the span up to a power of two so scaling is exact.
    // Clamp tiny spans to the minimum predicate scale (2^-30).
    let span = max(bitcast<u32>(max(0.0,end-base)),0x30800000u);
    let scale = f32(WORKGROUP_SIZE)*bitcast<f32>(0x7e800000u-(span & 0x7f800000u));
    workgroupBarrier();

    if ok {
        for (var i = lane; i < n; i += WORKGROUP_SIZE) {
            let row = r.base+i;
            for (var k = 0u; k < (*faces)[row].count; k++) {
                let box = bounds(faces,row,(*faces)[row].pieces[k].xyz);
                atomicAdd(&heads[head_base+contact_bin(box.low.x,base,scale)],1u);
                atomicAdd(&heads[head_base+WORKGROUP_SIZE+contact_bin(box.high.x,base,scale)],1u);
            }
        }
    }
    workgroupBarrier();
    var starts = 0u;
    var ends = 0u;
    if ok {
        starts = atomicLoad(&heads[head_base+lane]);
        ends = atomicLoad(&heads[head_base+lane+WORKGROUP_SIZE]);
    }
    let left = inclusive_scan_sum_total(starts,ctx);
    let right = inclusive_scan_sum_total(ends,ctx);
    let missing = scratch_max_missing(ctx);
    let ready = ok && missing == 0u && left.total == total && right.total == total;
    if ready {
        atomicStore(&heads[head_base+lane],left.through-starts);
        atomicStore(&heads[head_base+lane+WORKGROUP_SIZE],right.through-ends);
        atomicStore(&heads[head_base+lane+2u*WORKGROUP_SIZE],left.through);
    }
    workgroupBarrier();

    // Counting sort by the lower x bin. Only the order within a bin
    // is arbitrary. After insertion, each cursor is its exclusive end.
    var failed = u32(!ready);
    if ready {
        for (var i = lane; i < n; i += WORKGROUP_SIZE) {
            let row = r.base+i;
            for (var k = 0u; k < (*faces)[row].count; k++) {
                let box = bounds(faces,row,(*faces)[row].pieces[k].xyz);
                let start = contact_bin(box.low.x,base,scale);
                let stop = contact_bin(box.high.x,base,scale);
                let index = atomicAdd(&heads[head_base+start],1u);
                var upper = atomicLoad(&heads[head_base+start+2u*WORKGROUP_SIZE]);
                if index >= upper || start > stop { failed = 1u; continue; }
                let a = 2u*index;
                (*output)[r.base+a/PIECES].links[a%PIECES] = vec4u(bitcast<vec3u>(box.low),piece_id(i,k));
                (*output)[r.base+(a+1u)/PIECES].links[(a+1u)%PIECES] = vec4u(bitcast<vec3u>(box.high),start | (stop<<16u));
            }
        }
    }
    workgroupBarrier();
    storageBarrier();
    let sorted = reduce_sum_u32(failed,ctx) == 0u;
    var capacity = limit-begin;
    if sorted {
        let owned = (total+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE;
        var budget = 32768u/owned;
        for (var i = lane; i < total; i += WORKGROUP_SIZE) {
            let a = 2u*i;
            let low = (*output)[r.base+a/PIECES].links[a%PIECES];
            let high = (*output)[r.base+(a+1u)/PIECES].links[(a+1u)%PIECES];
            let box = Box_3d_f32(bitcast<vec3f>(low.xyz),bitcast<vec3f>(high.xyz));
            let last = atomicLoad(&heads[head_base+(high.w >> 16u)]);
            let before = atomicLoad(&heads[head_base+WORKGROUP_SIZE+(high.w & 65535u)]);
            // Bound the reference comparison count for any striped
            // lane by the largest possible degree times its load.
            if last <= i || last <= before || last-1u-before > budget {
                failed = 1u;
                break;
            }
            for (var j = i+1u; j < last; j++) {
                let b = 2u*j;
                let lower = (*output)[r.base+b/PIECES].links[b%PIECES];
                let upper = (*output)[r.base+(b+1u)/PIECES].links[(b+1u)%PIECES];
                let other = Box_3d_f32(bitcast<vec3f>(lower.xyz),bitcast<vec3f>(upper.xyz));
                if !box_overlaps_3d_f32(box,other) { continue; }
                let slot = begin+atomicAdd(&heads[head_base+TASK_COUNTER],1u);
                if slot-begin >= capacity { failed = 1u; break; }
                (*output)[r.base+slot/PIECES].links[slot%PIECES] =
                    vec4u(min(low.w,lower.w),max(low.w,lower.w),0u,0u);
            }
            if failed != 0u { break; }
        }
    }
    workgroupBarrier();
    storageBarrier();
    if sorted {
        let count = atomicLoad(&heads[head_base+TASK_COUNTER]);
        if count > capacity { failed = 1u; }
        else {
            for (var j = lane; j < count; j += WORKGROUP_SIZE) {
                let slot = begin+j;
                let pair = (*output)[r.base+slot/PIECES].links[slot%PIECES].xy;
                if !contact_job(r,faces,pair) { failed = 1u; break; }
                *tests += 2u;
            }
        }
    }
    storageBarrier();
    workgroupBarrier();
    return reduce_sum_u32(failed,ctx) == 0u;
}

@if(local_links && deferred_quality)
fn incident_pass(r: RefinementReport, faces: Splits,
        output: ptr<storage,array<Neighbors>,read_write>, enabled: bool,
        owned: u32, widest: u32, tests: ptr<function,u32>, ctx: WorkgroupContext) -> bool {
    let n = r.faces_a+r.faces_b;
    var width = widest;
    let range = inclusive_scan_sum_total(owned,ctx);
    let missing = scratch_max_missing(ctx);
    var ok = enabled && missing == 0u && n != 0u && range.total <= (PIECES-width)*n;
    for (var i = ctx.index; i < HEAD_WORDS; i += WORKGROUP_SIZE) {
        atomicStore(&heads[head_base+i],select(INVALID,0u,i == TASK_COUNTER));
    }
    workgroupBarrier();
    if ok {
        var cursor = range.through-owned;
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            let row = r.base+i;
            for (var k = 0u; k < (*faces)[row].count; k++) {
                let slot = spare(n,cursor);
                let v = (*faces)[row].pieces[k];
                var item = vec4u(0u,0u,0u,piece_id(i,k));
                for (var x = 0u; x < 3u; x++) {
                    let key = corner_key((*faces)[row].corners[v[x]]);
                    let h = bucket(key);
                    item[x] = atomicExchange(&heads[head_base+h],(slot << 2u) | x);
                }
                (*output)[r.base+piece_face(slot)].links[piece_local(slot)] = item;
                cursor++;
            }
        }
    }
    workgroupBarrier();
    storageBarrier();
    var failed = u32(!ok);
    var capacity = select(0u,(PIECES-width)*n-range.total,ok);
    if ok {
        var visits = 262144u;
        for (var i = ctx.index; i < range.total; i += WORKGROUP_SIZE) {
            let slot = spare(n,i);
            let owner = (*output)[r.base+piece_face(slot)].links[piece_local(slot)].w;
            if !pair_edge(r,faces,output,owner,range.total,capacity,&visits,tests) { failed = 1u; break; }
        }
    }
    workgroupBarrier();
    storageBarrier();
    // A dense row can leave space for the index alone. Any jobs
    // beyond the queue were checked in place by their A owner.
    let ticket_count = atomicLoad(&heads[head_base+TASK_COUNTER]);
    let tasks = min(capacity,ticket_count);
    if ok {
        for (var q = ctx.index; q < tasks; q += WORKGROUP_SIZE) {
            let slot = spare(n,range.total+q);
            let task = (*output)[r.base+piece_face(slot)].links[piece_local(slot)];
            let order = crossing_order(r,faces,task);
            if order == 2i { failed = 1u; break; }
        }
    }
    // Only publish success for the whole pair. Repeat the original
    // traversal on any doubt to retain its deterministic fault witness.
    storageBarrier();
    let success = reduce_sum_u32(failed,ctx) == 0u;
    return success;
}

public fn verify(index: u32, surfaces: Prepared, prior: Refinements, faces: Splits,
        output: ptr<storage,array<Neighbors>,read_write>, ctx: WorkgroupContext) -> RefinementReport {
    var r: RefinementReport;
    r.status = RESOURCE;
    r.first = INVALID;
    r.second = INVALID;
    if index < arrayLength(prior) { r = (*prior)[index]; }
    return verify_faces(index,arrayLength(prior),surfaces,r,faces,output,ctx);
}

public fn verify_faces(index: u32, jobs: u32, surfaces: Prepared, prior: RefinementReport, faces: Splits,
        output: ptr<storage,array<Neighbors>,read_write>, ctx: WorkgroupContext) -> RefinementReport {
    var r = prior;
    @if(shared_boolean_scratch && local_links && deferred_quality)
    let region = atomic_scratch_acquire(HEAD_WORDS,ctx);
    @if(shared_boolean_scratch && local_links && deferred_quality) {
        if !allocation_ok(region) {
            // Keep an earlier split refusal. No verifier workspace
            // is needed to diagnose it. No other status may certify.
            if r.status != NO_PAIR && r.status != STALE && r.status != CAPACITY &&
               r.status != FAILED && r.status != LIMIT {
                r.status = RESOURCE;
                r.first = INVALID;
                r.second = INVALID;
                r.reason = 0u;
            }
            r.pieces_a = 0u;
            r.pieces_b = 0u;
            return r;
        }
        head_base = region.first;
    }
    let capacity = arrayLength(faces)/max(1u,jobs);
    var fault = 0u;
    var escaped = INVALID;
    var na = 0u;
    var nb = 0u;
    @if(local_links && deferred_quality)
    var widest = 0u;
    if r.status == SPLIT {
        if !pair_current(r.job,surfaces) { r.status = STALE; }
        else if r.base != index*capacity || r.capacity != capacity || r.faces_a > 65536u ||
            r.faces_b > 65536u || r.faces_a+r.faces_b > capacity ||
            r.faces_a != (*surfaces)[r.job.a].capture.faces ||
            r.faces_b != (*surfaces)[r.job.b].capture.faces ||
            !attribute_rows_fit(r.base,r.faces_a+r.faces_b,arrayLength(output)) { r.status = RESOURCE; }
        else {
            @if(indexed_verify)
            for (var side = 0u; side < 2u; side++) {
                let d = (*surfaces)[select(r.job.a,r.job.b,side == 1u)];
                trees[side] = d.tree;
                if prepared_status(d,d.epoch,INDEX,arrayLength(&verify_sources),arrayLength(&verify_nodes)) != HIT
                        || d.tree.count != d.capture.faces {
                    // A sparse or unavailable index is only a reason
                    // to scan. The job and split checks still apply.
                    @if(adaptive_verify) { radius_bits = INVALID; }
                    @if(!adaptive_verify) { fault = 1u; }
                }
            }
            for (var i = ctx.index; i < r.faces_a+r.faces_b; i += WORKGROUP_SIZE) {
                let row = r.base+i;
                let n = (*faces)[row].vertices;
                let m = (*faces)[row].count;
                if (*faces)[row].status != SPLIT_OK || n < 3u || n > VERTICES ||
                    m == 0u || m > PIECES { fault = 1u; break; }
                if i < r.faces_a { na += m; } else { nb += m; }
                @if(local_links && deferred_quality)
                { widest = max(widest,m); }
                @if(reuse_contacts)
                { record(r,surfaces,faces,i); }
                if !contained(faces,row,n) { escaped = min(escaped,i); }
                @if(indexed_verify)
                {
                    let d = (*surfaces)[select(r.job.a,r.job.b,i >= r.faces_a)];
                    let f = i-select(0u,r.faces_a,i >= r.faces_a);
                    if attribute_rows_fit(d.capture.base,d.capture.faces,arrayLength(&verify_sources)) {
                        let src = verify_sources[d.capture.base+f];
                        radius_bits = max(radius_bits,guard_radius(src,bounds(faces,row,vec3u(0u,1u,2u))));
                    } else {
                        @if(adaptive_verify) { radius_bits = INVALID; }
                        @if(!adaptive_verify) { fault = 1u; }
                    }
                }
                for (var k = 0u; k < m; k++) {
                    let t = (*faces)[row].pieces[k];
                    if any(t.xyz >= vec3u(n)) || t.w > 7u { fault = 1u; break; }
                    let x = corner_key((*faces)[row].corners[t.x]);
                    let y = corner_key((*faces)[row].corners[t.y]);
                    let z = corner_key((*faces)[row].corners[t.z]);
                    if all(x == y) || all(x == z) || all(y == z) { fault = 1u; break; }
                }
            }
        }
    } else if r.status < 2u || r.status > LIMIT { r.status = RESOURCE; }
    @if(reuse_contacts)
    { workgroupBarrier(); }
    let bad = reduce_sum_u32(fault,ctx);
    let count_a = reduce_sum_u32(na,ctx);
    let count_b = reduce_sum_u32(nb,ctx);
    if r.status == SPLIT && (count_a != r.pieces_a || count_b != r.pieces_b) { r.status = RESOURCE; }
    // Each lane must visit every other piece for each of its own.
    let total = count_a+count_b;
    let cap = 262144u/(max(total,2u)-1u);
    let owned = (total+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE;
    let over = reduce_sum_u32(u32(owned > cap),ctx);
    let crack = reduce_min_u32(escaped,ctx);
    // Keep the exhaustive admission limit even with a spatial index.
    @if(indexed_verify)
    {
        radius_bits = reduce_max_u32(radius_bits,ctx);
        node_budget = 262144u;
        // One tree leaf per source row. Short scans and heavily split
        // rows tend to cost less than walking both trees per fragment.
        @if(adaptive_verify)
        if r.faces_a+r.faces_b < 1024u || total > 2u*(r.faces_a+r.faces_b) { radius_bits = INVALID; }
        @if(adaptive_verify) {
            var expensive=0u;
            if r.status==SPLIT && bad==0u && over==0u && crack==INVALID && radius_bits!=INVALID {
                expensive=costly_walk(r,faces,ctx.index);
            }
            // Avoid a divergent tail when even a quarter of sampled
            // queries exceed the limit. Include probe steps in the cap.
            if reduce_sum_u32(expensive,ctx)*4u>=WORKGROUP_SIZE {radius_bits=INVALID;}
            node_budget-=256u;
        }
    }
    if r.status == SPLIT && over != 0u { r.status = LIMIT; }
    let missing = scratch_max_missing(ctx);
    if missing != 0u || bad != 0u { r.status = RESOURCE; }

    var first = INVALID;
    var second = INVALID;
    var tests = 0u;
    @if(local_links && deferred_quality)
    let eligible = r.status == SPLIT && crack == INVALID;
    @if(local_links && deferred_quality)
    let width = reduce_max_u32(widest,ctx);
    @if(local_links && deferred_quality && !linked_only)
    var contact_tests = 0u;
    @if(local_links && deferred_quality && !linked_only)
    let embedding = contact_pass(r,faces,output,eligible &&
        total <= (PIECES-width)*(r.faces_a+r.faces_b),total,&contact_tests,ctx);
    @if(local_links && deferred_quality && linked_only)
    let embedding = true;
    @if(local_links && deferred_quality)
    let done = incident_pass(r,faces,output,eligible && embedding,na+nb,width,&tests,ctx);
    @if(local_links && deferred_quality && !linked_only)
    { tests = contact_tests; }
    @if(shared_boolean_scratch && local_links && deferred_quality) {
        if !atomic_scratch_release(region,ctx) { r.status = RESOURCE; }
    }
    @if(!local_links || !deferred_quality)
    let done = false;
    if !done { tests = 0u; }
    var budget = 262144u;
    var exhausted = 0u;
    if r.status == SPLIT && crack != INVALID {
        first = (crack << 10u) | CRACK;
    } else if r.status == SPLIT && !done {
        // Move each lane's cursor to its own next live piece before
        // entering the expensive comparison. Keeping comparisons inside
        // a shared loop over source rows serializes sparsely cut inputs.
        let end = r.faces_a+r.faces_b;
        var i = 0u;
        var k = ctx.index;
        loop {
            while i < end {
                let count = (*faces)[r.base+i].count;
                if k < count { break; }
                k -= count;
                i++;
            }
            if i >= end { break; }
            let check = check_piece(r,faces,i,k,&budget,&tests);
            if check.fault == TOO_MUCH { exhausted = 1u; break; }
            if check.fault != 0u {
                // 17 face bits, 6 local piece bits and 4 fault bits.
                first = (piece_id(i,k) << 4u) | check.fault;
                second = check.other;
                break;
            }
            (*output)[r.base+i].links[k] = check.links;
            k += WORKGROUP_SIZE;
        }
    }
    let failed = reduce_min_u32(first,ctx);
    let other = reduce_min_u32(select(INVALID,second,failed == first),ctx);
    let limit = reduce_sum_u32(exhausted,ctx);
    let checks = reduce_sum_u32(tests,ctx);
    let short = scratch_max_missing(ctx);
    if short != 0u { r.status = RESOURCE; }
    if r.status == SPLIT {
        r.checks = checks;
        if failed != INVALID {
            r.status = FAILED;
            r.first = piece_face(failed >> 4u);
            r.second = other;
            r.reason = failed & 15u;
        } else if limit != 0u { r.status = LIMIT; }
        else { r.status = READY; }
    }
    if r.status != READY {
        r.pieces_a = 0u;
        r.pieces_b = 0u;
    }
    if r.status != FAILED {
        r.first = INVALID;
        r.second = INVALID;
        r.reason = 0u;
    }
    return r;
}
