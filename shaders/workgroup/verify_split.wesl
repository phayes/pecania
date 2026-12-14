// Validate the rounded embedding before any fragment can be selected.
// One lane owns each fragment and writes both its edges and its twin.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
@if(bench_narrow_stats)
import super::local_span::visit;
import workgroup::scratch::scratch_max_missing;
@if(shared_boolean_scratch && local_links && deferred_quality)
import workgroup::scratch::{atomic_scratch as heads,atomic_scratch_acquire,atomic_scratch_release};
@if(shared_boolean_scratch && local_links && deferred_quality)
import workgroup::arena::allocation_ok;
import nibe_gpu::collectives::reduce::{reduce_min_u32,reduce_sum_u32,reduce_max_u32,reduce_min_f32,reduce_max_f32};
import nibe_gpu::geom::box::{Box_3d_f32,box_overlaps_3d_f32};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
@if(bench_group_requests)
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::spatial::bvh::{Bvh,BvhNode,bvh_node_count,bvh_overlap,bvh_overlap_step};
import super::prepared::{INDEX,prepared_status};
import super::triangle::point_supported;
import nibe_gpu::math::integer::wide::{I64,mul_wide_i64,cmp_i128};
import super::rational::determinant;
import super::contact::{GridFace,planar,face_units,grid_face};
import super::layout::{INVALID,attribute_rows_fit};
import super::prepared::{Prepared,triangle_bounds};
import super::projection::{SourceTriangle,source_triangle,HIT};
import super::contact::{triangle_contact,DISJOINT,ADJACENT,UNRESOLVED};
import super::pair::pair_current;
@if(reuse_contacts)
import super::reuse_contacts::{record,proven};
import super::corefine::{RefinementReport,Refinements,SPLIT,NO_PAIR,STALE,CAPACITY,RESOURCE,FAILED,LIMIT};
import super::split_face::{Splits,corner_key,SPLIT_OK};
@if(one_shot && !bench_cells)
import super::boundary_pages::page_row;
@if(deferred_quality)
import super::split_face::predicate_triangle;
import super::arrangement::{VERTICES,PIECES};
@if(bench_packed_heads)
import super::packed_heads::{EMPTY_HALF,fits,head_half,replace_half};

@if(bench_packed_heads && (!compact_link_heads || !local_links || !deferred_quality || bench_corner_scan))
const_assert false;

@if(bench_group_requests && (!subgroups || !local_links || !deferred_quality || bench_corner_scan))
const_assert false;
@if((bench_group_disabled || bench_group_counts || bench_group_empty || bench_group_single || bench_group_probe || bench_group_reject || bench_group_lost || bench_group_mixed) && !bench_group_requests)
const_assert false;

public const VERIFIED = 8u;
@if(bench_links || linked_only)
public const READY = 9u; // linked, geometric contact tests omitted
@if(!bench_links && !linked_only)
public const READY = VERIFIED;
public const BAD_EDGE = 6u;
public const CRACK = 7u;
public const INTERSECTION = 8u;
public const UNKNOWN = 9u;
public const UNMATCHED = 10u;
public const DUPLICATE = 11u;
public const ORDER = 12u;
// Count actual skips only in the untimed proof control.
@if(bench_proof_probe)
var<workgroup> proof_count: atomic<u32>;
@if(bench_proof_probe)
public fn skipped_contacts() -> u32 { return atomicLoad(&proof_count); }
const TOO_MUCH = 13u;

// Replays of an already verified, immutable split. All three measurements
// run in one compiled pipeline. Reduced passes must never certify a split.
@if(bench_fragment_probe)
var<private> probe_stage: u32;
@if(bench_fragment_probe)
var<private> probe_counts: vec4u;
@if(bench_fragment_probe)
public fn probe_begin(stage: u32) { probe_stage = stage; }
@if(bench_fragment_probe)
public fn probe_read() -> vec4u { return probe_counts; }

// xyz identify the unique neighbor across each directed edge on
// this operand. w names the coincident piece on the other operand
// or INVALID. The top bit of a coincident ID marks opposite winding.
public struct Neighbors {
    links: array<vec4u,PIECES>,
}

@if(!fused_boolean)
public alias Links = ptr<storage,array<Neighbors>,read>;
@if(fused_boolean)
public alias Links = ptr<storage,array<Neighbors>,read_write>;
public const REVERSED = 0x80000000u;

public fn piece_id(face: u32, piece: u32) -> u32 { return (face << 6u) | piece; }
// The maximum of 65,536 faces per operand fits 17 bits. Direct
// boundaries use bits 23..30 to locate sparse donor pages.
public fn piece_face(id: u32) -> u32 { return (id >> 6u) & 0x1ffffu; }
public fn piece_local(id: u32) -> u32 { return id & 63u; }

public struct Fragment {
    t: SourceTriangle,
    keys: array<vec2u,3>,
    flags: u32,
}

public fn fragment(faces: Splits, row: u32, part: u32) -> Fragment {
    let v = (*faces)[row].pieces[part];
    let a = (*faces)[row].corners[v.x];
    let b = (*faces)[row].corners[v.y];
    let c = (*faces)[row].corners[v.z];
    var t = source_triangle(a.position,b.position,c.position);
    @if(deferred_quality)
    if t.kind != HIT { t = predicate_triangle(a.position,b.position,c.position); }
    return Fragment(t,
        array(corner_key(a),corner_key(b),corner_key(c)),v.w);
}

// Keep the same HIT tag and positions, including invalid partners:
// source_triangle requires at least the predicate_triangle guards.
// No projection frame is needed for grid-only crossing order tests.
@if(deferred_quality && (local_links || (linked_only && !bench_floor && !bench_full_partner)))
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

// The benchmark kernel alone sets these per-invocation values. An epoch
// stamp proves identity only with the original row and owning allocation.
@if(bench_contact_reuse)
var<private> epochs: vec2u;
@if(bench_contact_reuse)
var<private> split_b: u32;
@if(bench_contact_reuse)
var<private> eligible: u32;
@if(bench_contact_reuse)
@id(1004) override SKIP: bool = false;

@if(bench_contact_reuse)
public fn enable_reuse(r: RefinementReport) {
    epochs = vec2u(r.job.epoch_a,r.job.epoch_b);
    split_b = r.base+r.faces_a;
}

@if(bench_contact_reuse)
public fn eligible_contacts() -> u32 { return eligible; }

@if(bench_contact_reuse)
fn unchanged(faces: Splits, row: u32) -> bool {
    let side = u32(row >= split_b);
    if epochs[side] == 0u || (*faces)[row].reserved != epochs[side]
            || (*faces)[row].vertices != 3u || (*faces)[row].count != 1u
            || any((*faces)[row].pieces[0] != vec4u(0u,1u,2u,0u)) { return false; }
    for (var k = 0u; k < 3u; k++) {
        if corner_key((*faces)[row].corners[k])[1u-side] != INVALID { return false; }
    }
    return true;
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
    @if(!bench_directed_contact)
    if owner > other { return 0u; }
    @if(reuse_contacts)
    if same && rows.x != rows.y && proven(piece_face(owner)) && proven(piece_face(other)) {
        @if(bench_proof_probe)
        { atomicAdd(&proof_count,1u); }
        return 0u;
    }
    @if(bench_contact_reuse)
    if same && rows.x != rows.y && unchanged(faces,rows.x) && unchanged(faces,rows.y) {
        eligible++;
        if SKIP { return 0u; }
    }
    @if(bench_fragment_probe)
    {
        if probe_stage < 2u { return 0u; }
        probe_counts.z++;
    }
    @if(bench_fragment_trace)
    {
        contact_calls++;
        trace[trace_slot].y |= 0x80000000u;
    }
    @if(!bench_links && !linked_only)
    {
        let relation = triangle_contact(a.t,b.t,vec3u(0u,1u,2u),ids,true);
        if relation == UNRESOLVED { return UNKNOWN; }
        if relation != select(DISJOINT,ADJACENT,matches_count != 0u) { return INTERSECTION; }
    }
    return 0u;
}

public fn bounds(faces: Splits, row: u32, indices: vec3u) -> Box_3d_f32 {
    let a = (*faces)[row].corners[indices.x].position;
    let b = (*faces)[row].corners[indices.y].position;
    let c = (*faces)[row].corners[indices.z].position;
    return Box_3d_f32(min(a,min(b,c)),max(a,max(b,c)));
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

// Cost probe only. Original leaf order can be unrelated to spatial
// locality. Sample one source box per lane and give each sample a
// bounded walk of both trees. The ordinary check always starts fresh.
@if(adaptive_verify && !bench_counts_only)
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

@if(bench_fragment_trace)
@group(0) @binding(7) var<storage,read_write> trace: array<vec2u>;
@if(bench_fragment_trace)
var<private> lane: u32;
@if(bench_fragment_trace)
var<private> contact_calls: u32;
@if(bench_fragment_trace)
var<private> trace_slot: u32;
@if(bench_fragment_trace)
@id(1008) override TRACE_STEPS: u32 = 262144u;
@if(bench_fragment_trace && indexed_verify)
var<private> trace_start: u32;

fn check_piece(r: RefinementReport, faces: Splits, i: u32, k: u32, early: bool,
               budget: ptr<function,u32>, tests: ptr<function,u32>) -> Check {
    var result = Check(vec4u(INVALID),0u,0u,INVALID);
    let a = fragment(faces,r.base+i,k);
    if a.t.kind != HIT { result.fault = CRACK; return result; }
    let box = triangle_bounds(a.t);
    var next = 0u;
    var indexed = false;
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
            // Bound the extra traversal. If exhausted, continue in row
            // order after the last leaf, without failing a feasible scan.
            if node_budget == 0u { indexed = false; continue; }
            node_budget--;
            // The historical 3.6j comparison charges node steps and
            // leaf children together, without exhaustive pre-admission.
            @if(bench_legacy_index_budget)
            {
                if *budget == 0u { result.fault = TOO_MUCH; return result; }
                *budget -= 1u;
            }
            if !bvh_overlap_step(&q,verify_nodes[q.cursor.index]) { continue; }
            if q.id >= tree.count { result.fault = UNKNOWN; return result; }
            // Prepared trees have equal keys in live face order. Nibe
            // walks left before right. This also preserves fault witnesses.
            j = select(0u,r.faces_a,side == 1u)+q.id;
            if j < next { result.fault = UNKNOWN; return result; }
            next = j+1u;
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
        if early && i != j && !box_overlaps_3d_f32(box,bounds(faces,row,vec3u(0u,1u,2u))) {
            if *budget < count { result.fault = TOO_MUCH; return result; }
            *budget -= count;
            continue;
        }
        for (var l = 0u; l < count; l++) {
            if i == j && k == l { continue; }
            if *budget == 0u { result.fault = TOO_MUCH; return result; }
            *budget -= 1u;
            if early && !box_overlaps_3d_f32(box,bounds(faces,row,(*faces)[row].pieces[l].xyz)) { continue; }
            @if(bench_fragment_probe)
            {
                // The probe always uses early boxes. Stop before loading
                // the partner's keys or constructing its local frame.
                probe_counts.w += (piece_id(i,k)*2654435761u) ^ (piece_id(j,l)*2246822519u);
                if probe_stage == 0u {
                    if *tests >= min(32768u,INVALID/WORKGROUP_SIZE) { result.fault = TOO_MUCH; return result; }
                    *tests += 1u;
                    continue;
                }
            }
            @if(linked_only && deferred_quality && !bench_floor && !bench_full_partner)
            let b = link_partner(faces,row,l);
            @if(!linked_only || !deferred_quality || bench_floor || bench_full_partner)
            let b = fragment(faces,row,l);
            if !early && !box_overlaps_3d_f32(box,triangle_bounds(b.t)) { continue; }
            if *tests >= min(32768u,INVALID/WORKGROUP_SIZE) { result.fault = TOO_MUCH; return result; }
            @if(bench_fragment_trace)
            {
                let slot = 2u*WORKGROUP_SIZE + *tests*WORKGROUP_SIZE + lane;
                if slot >= arrayLength(&trace) { result.fault = TOO_MUCH; return result; }
                trace_slot = slot;
                trace[slot] = vec2u(piece_id(i,k),piece_id(j,l));
            }
            *tests += 1u;
            let f = compare(a,b,piece_id(i,k),piece_id(j,l),same,faces,vec2u(r.base+i,row),&result);
            if f != 0u {
                result.fault = f;
                result.other = j;
                return result;
            }
        }
    }
    @if(bench_fragment_probe)
    if probe_stage == 0u { return result; }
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

// Untimed tests put every key in one chain, then reduce one resource
// at a time. Never change the scan used for recovery.
@if(bench_link_limits || bench_contact_limits)
@id(1004) override LIMIT_CASE: u32 = 0u;

@if(local_links && deferred_quality)
fn bucket(key: vec2u) -> u32 {
    @if(bench_link_limits) { return 0u; }
    @if(!bench_link_limits) {
        let h = ((key.x*2654435761u) ^ (key.y*2246822519u)) >> countLeadingZeros(HEAD_WORDS-1u);
        @if(bench_corner_scan) return h;
        @if(!bench_corner_scan) return min(h,TASK_COUNTER-1u);
    }
}

// One record per live fragment striped over the unused ends of the
// neighbor rows. xyz are next pointers, w is the original piece ID.
@if(local_links && deferred_quality)
fn spare(n: u32, ordinal: u32) -> u32 {
    return piece_id(ordinal%n,PIECES-1u-ordinal/n);
}

// In the packed experiment first_task is also the number of
// fragments, including when no queue slots remain.
@if(bench_packed_heads)
fn packed_bucket(key:vec2u) -> u32 {
    @if(bench_link_limits) { return (key.x ^ key.y)&1u; }
    @if(!bench_link_limits) {
        let h = ((key.x*2654435761u) ^ (key.y*2246822519u)) >> 21u;
        return min(h,2u*TASK_COUNTER-1u);
    }
}

@if(bench_packed_heads)
fn expand_head(n:u32, h:u32) -> u32 {
    if h == EMPTY_HALF { return INVALID; }
    return (spare(n,h>>2u)<<2u) | (h&3u);
}

@if(bench_packed_heads)
fn first_head(n:u32,count:u32,key:vec2u) -> u32 {
    if !fits(count) { return atomicLoad(&heads[head_base+bucket(key)]); }
    let h = packed_bucket(key);
    return expand_head(n,head_half(atomicLoad(&heads[head_base+h/2u]),h));
}

@if(bench_packed_heads)
fn add_head(n:u32, count:u32, cursor:u32, slot:u32, x:u32, key:vec2u,
        incomplete:ptr<function,u32>) -> u32 {
    if !fits(count) {
        return atomicExchange(&heads[head_base+bucket(key)],(slot<<2u)|x);
    }
    let h = packed_bucket(key);
    // Allow one attempt per potentially contending invocation at
    // the supported widths. This is a work cap, not a fairness claim.
    var bound = clamp(WORKGROUP_SIZE,64u,256u);
    @if(bench_link_limits)
    if LIMIT_CASE == 6u || (LIMIT_CASE == 7u && cursor == 0u && x == 2u) { bound = 0u; }
    let old = replace_half(&heads[head_base+h/2u],h,cursor,x,bound,incomplete);
    return expand_head(n,old);
}

// Use the same complete insert and lookup functions on either side
// of the encoding limit, including the last possible real handle.
// One result per insertion, one workgroup, no geometry required.
@if(bench_head_probe && bench_packed_heads && !shared_boolean_scratch)
public fn head_probe(index:u32, count:u32, out:ptr<storage,array<vec4u>,read_write>) {
    let n = 4096u;
    for (var i=index;i<HEAD_WORDS;i+=WORKGROUP_SIZE) { atomicStore(&heads[i],INVALID); }
    workgroupBarrier();
    for (var i=index;i<count;i+=WORKGROUP_SIZE) {
        let key = vec2u(i,37u);
        let slot = spare(n,i);
        var failed = 0u;
        let corner=select(i%3u,2u,i+1u==count);
        let old = add_head(n,count,i,slot,corner,key,&failed);
        (*out)[i] = vec4u(old,0u,failed,u32(fits(count)));
    }
    workgroupBarrier();
    for (var i=index;i<count;i+=WORKGROUP_SIZE) {
        (*out)[i].y = first_head(n,count,vec2u(i,37u));
    }
}

// Only the fused benchmark reads this private handoff. Each lane
// overwrites its own count on every call. A failed index or any inline
// work disables the entire queue. The row contents stay in storage.
@if(bench_seeds)
var<private> usable_tasks: u32;
@if(bench_seeds)
public fn seed_count() -> u32 { return usable_tasks; }
@if(bench_seeds)
public fn seed_task(r: RefinementReport, links: Links, index: u32) -> vec4u {
    let slot = spare(r.faces_a+r.faces_b,index);
    return (*links)[r.base+piece_face(slot)].links[piece_local(slot)];
}

// On a common directed edge e the A normal is e cross a, where a
// points to its third vertex. Hence nA cross nB = -e * dot(a,nB).
// Comparing signs on a nonzero axis determines which side a is on.
// Reversing the operand order negates that cross product. B may
// traverse e in either direction. Store one vote per side in a
// two-bit counter for this edge. Zero means no information.
@if(bench_seeds)
fn seed_votes(code: u32, order: i32) -> u32 {
    if order == 0i || (code & 64u) == 0u { return 0u; }
    let a = (order > 0i) == ((code & 16u) != 0u);
    let b = a == ((code & 32u) != 0u);
    let x = code & 3u;
    let y = (code >> 2u) & 3u;
    return (1u << (4u*x+select(2u,0u,a))) | (1u << (12u+4u*y+select(2u,0u,b)));
}

// The last head is a workgroup counter. Keep the jobs after the
// incident lists in spare rows. Every job is one A-to-B order test
// on a seam edge. The reverse predicate exchanges the two products
// and negates both signs, so one direction suffices.
@if((local_links && deferred_quality && !bench_corner_scan) || bench_one_seams)
fn crossing_order(r: RefinementReport, faces: Splits, task: vec4u) -> i32 {
    var i = r.base+piece_face(task.x);
    var j = r.base+piece_face(task.y);
    @if(one_shot && !bench_cells) {
        i=page_row(faces,i,task.x);
        j=page_row(faces,j,task.y);
    }
    let before = crossing(original(faces,i),original(faces,j),task.z);
    if before == 2i || before == 0i { return before; }
    let a = link_partner(faces,i,piece_local(task.x));
    let b = link_partner(faces,j,piece_local(task.y));
    return select(2i,before,crossing(a.t,b.t,task.z) == before);
}

// One-shot selections have only one incident triangle per operand.
// Require a transverse crossing with its original order.
@if(one_shot || bench_one_seams)
public fn selected_crossing(r:RefinementReport, faces:Splits, a:u32, b:u32, axis:u32)->bool {
    let order=crossing_order(r,faces,vec4u(a,b,axis,0u));
    return order==1i || order== -1i;
}

// An A fragment can request multiple crossing proofs. Cache the
// first two for one ballot per position. Excess requests (and all
// requests on other layouts) take the ordinary atomic path, with
// the same immediate exact check when the storage queue is full.
@if(bench_group_requests)
var<private> waiting: array<vec4u,2>;
@if(bench_group_requests)
var<private> staged: u32;
@if(bench_group_requests)
var<private> together: bool;
@if(bench_group_counts)
var<private> reservations: u32;
@if(bench_group_requests)
var<private> requests_issued: u32;
@if(bench_group_probe)
var<private> grouped_total:u32;

@if(local_links && deferred_quality && !bench_corner_scan)
fn submit_crossing(r: RefinementReport, faces: Splits, output:ptr<storage,array<Neighbors>,read_write>,
        task:vec4u, first_task:u32, capacity:u32, index:u32) -> bool {
    if index >= capacity { return crossing_order(r,faces,task) != 2i; }
    let job = spare(r.faces_a+r.faces_b,first_task+index);
    (*output)[r.base+piece_face(job)].links[piece_local(job)] = task;
    return true;
}

@if(bench_group_requests)
fn submit_group(r:RefinementReport,faces:Splits,output:ptr<storage,array<Neighbors>,read_write>,
        first:u32,capacity:u32,ctx:WorkgroupContext) -> bool {
    // Reconverge after the data-dependent incident walks, then take
    // a fresh census. Never write a ticket if participation changed.
    workgroupBarrier();
    var present = subgroupBallot(true);
    @if(bench_group_reject) { present.x &= 0xfffffffeu; }
    let full = ctx.subgroup_size==32u && all(present==vec4u(INVALID,0u,0u,0u));
    let rank = subgroupExclusiveAdd(1u);
    let leader = subgroupBroadcastFirst(ctx.index);
    let a = subgroupBallot(staged>0u).x;
    let b = subgroupBallot(staged>1u).x;
    let n = countOneBits(a);
    let count = n+countOneBits(b);
    // One-based, so a missing leader cannot be mistaken for the
    // first ticket. The 262144 visits per lane bound precludes wrap.
    var base = 0u;
    if full && ctx.index==leader && count > 0u {
        base = 1u+atomicAdd(&heads[head_base+TASK_COUNTER],count);
        @if(bench_group_counts) { reservations++; }
    }
    workgroupBarrier();
    var claim = subgroupBroadcastFirst(base);
    @if(bench_group_lost) { claim=0u; }
    @if(bench_group_probe) { grouped_total+=staged; }
    if !full || claim==0u { return staged==0u; }
    let start = claim-1u;
    let earlier = (1u << (rank&31u))-1u;
    var ok = true;
    if staged>0u {
        let i = start+countOneBits(a&earlier);
        if !submit_crossing(r,faces,output,waiting[0],first,capacity,i) { ok=false; }
    }
    if staged>1u {
        let i = start+n+countOneBits(b&earlier);
        if !submit_crossing(r,faces,output,waiting[1],first,capacity,i) { ok=false; }
    }
    return ok;
}

@if(local_links && deferred_quality && !bench_corner_scan)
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
        @if(bench_packed_heads)
        var node = first_head(r.faces_a+r.faces_b,first_task,key);
        @if(!bench_packed_heads)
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
                @if(bench_link_limits)
                if LIMIT_CASE == 3u && *tests >= 1u { return false; }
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
                    @if(bench_seeds)
                    let code = x | (edge << 2u) | (u32(p[next][axis] > p[x][axis]) << 4u) |
                               (u32(reverse) << 5u) | (((a.flags >> x) & 1u) << 6u);
                    @if(!bench_seeds) let code = 0u;
                    let task = vec4u(owner,other,axis,code);
                    @if(bench_group_requests) { requests_issued++; }
                    @if(bench_group_requests && !bench_group_mixed) let slots=2u;
                    @if(bench_group_requests && bench_group_mixed) let slots=1u;
                    @if(bench_group_requests) if together && staged<slots {
                        waiting[staged]=task;
                        staged++;
                        continue;
                    }
                    let index = atomicAdd(&heads[head_base+TASK_COUNTER],1u);
                    @if(bench_group_counts) { reservations++; }
                    if !submit_crossing(r,faces,output,task,first_task,capacity,index) { return false; }
                }
            }
        }
    }
    if finish_links(result,a.flags) != 0u { return false; }
    (*output)[r.base+i].links[k] = result.links;
    return true;
}

@if(local_links && deferred_quality && bench_corner_scan)
fn link_incident(r: RefinementReport, faces: Splits,
        output: ptr<storage,array<Neighbors>,read_write>, owner: u32,
        visits: ptr<function,u32>, tests: ptr<function,u32>) -> bool {
    let i = piece_face(owner);
    let k = piece_local(owner);
    let a = fragment(faces,r.base+i,k);
    if a.t.kind != HIT { return false; }
    let p = array(a.t.a,a.t.b,a.t.c);
    var result = Check(vec4u(INVALID),0u,0u,INVALID);
    for (var x = 0u; x < 3u; x++) {
        let key = a.keys[x];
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
            if any(p[x] != corner.position) { return false; }
            let u = corner_key((*faces)[row].corners[v[(y+1u)%3u]]);
            let w = corner_key((*faces)[row].corners[v[(y+2u)%3u]]);
            let first = all(u == a.keys[0]) || all(w == a.keys[0]);
            let second = all(u == a.keys[1]) || all(w == a.keys[1]);
            if (x > 0u && first) || (x > 1u && second) { continue; }
            @if(bench_link_limits)
            if LIMIT_CASE == 3u && *tests >= 1u { return false; }
            if *tests >= min(32768u,INVALID/WORKGROUP_SIZE) { return false; }
            *tests += 1u;
            // A lone shared corner has no edge or winding constraint.
            if !second && any(u != a.keys[2]) && any(w != a.keys[2]) { continue; }
            let b = link_partner(faces,row,piece_local(other));
            let same = (i < r.faces_a) == (j < r.faces_a);
            if compare(a,b,owner,other,same,faces,vec2u(r.base+i,row),&result) != 0u {
                return false;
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
    @if(bench_contact_limits)
    if LIMIT_CASE == 3u { return 0u; }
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
                @if(bench_contact_limits)
                if LIMIT_CASE == 4u { upper = 0u; }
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
    @if(bench_contact_limits)
    if LIMIT_CASE == 1u { capacity = 0u; }
    if sorted {
        let owned = (total+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE;
        var budget = 32768u/owned;
        @if(bench_contact_limits)
        if LIMIT_CASE == 2u { budget = 0u; }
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
                @if(bench_narrow_stats) {visit(16u+j/WORKGROUP_SIZE,5u);}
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
    @if(bench_link_limits)
    if LIMIT_CASE == 1u { width = PIECES; }
    let range = inclusive_scan_sum_total(owned,ctx);
    let missing = scratch_max_missing(ctx);
    var ok = enabled && missing == 0u && n != 0u && range.total <= (PIECES-width)*n;
    @if(bench_packed_heads) var incomplete = 0u;
    for (var i = ctx.index; i < HEAD_WORDS; i += WORKGROUP_SIZE) {
        @if(bench_corner_scan) { atomicStore(&heads[head_base+i],INVALID); }
        @if(!bench_corner_scan) { atomicStore(&heads[head_base+i],select(INVALID,0u,i == TASK_COUNTER)); }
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
                    @if(bench_packed_heads) {
                        item[x] = add_head(n,range.total,cursor,slot,x,key,&incomplete);
                    }
                    @if(!bench_packed_heads) {
                        let h = bucket(key);
                        item[x] = atomicExchange(&heads[head_base+h],(slot << 2u) | x);
                    }
                }
                (*output)[r.base+piece_face(slot)].links[piece_local(slot)] = item;
                cursor++;
            }
        }
    }
    workgroupBarrier();
    storageBarrier();
    @if(bench_packed_heads) {
        let failed_writes = reduce_sum_u32(incomplete,ctx);
        let short = scratch_max_missing(ctx);
        ok = ok && failed_writes == 0u && short == 0u;
    }
    var failed = u32(!ok);
    @if(!bench_corner_scan)
    var capacity = select(0u,(PIECES-width)*n-range.total,ok);
    @if(!bench_corner_scan && bench_link_limits)
    if LIMIT_CASE >= 4u { capacity = min(capacity,LIMIT_CASE-4u); }
    @if(bench_seeds && bench_seed_inline) { capacity = 0u; }
    @if(bench_group_requests) {
        @if(bench_group_empty) { capacity=0u; }
        @if(bench_group_single) { capacity=min(capacity,1u); }
        // Keep every invocation in these collectives, including idle
        // tail lanes and lanes that have already failed. Only full
        // 32-lane groups may use the low word of a ballot as a rank.
        let occupied = subgroupBallot(true);
        together = ctx.subgroup_size == 32u && all(occupied == vec4u(INVALID,0u,0u,0u));
        @if(bench_group_disabled) { together = false; }
        requests_issued = 0u;
        @if(bench_group_counts) { reservations = 0u; }
        @if(bench_group_probe) { grouped_total = 0u; }
        let count = broadcast_u32(select(0u,range.total,ok),0u,ctx);
        var visits = 262144u;
        @if(bench_link_limits)
        if LIMIT_CASE == 2u { visits = 1u; }
        for (var first=0u;first<count;first+=WORKGROUP_SIZE) {
            let i=first+ctx.index;
            staged=0u;
            if i<count && failed==0u {
                let slot=spare(n,i);
                let owner=(*output)[r.base+piece_face(slot)].links[piece_local(slot)].w;
                if !pair_edge(r,faces,output,owner,range.total,capacity,&visits,tests) { failed=1u; }
            }
            if !submit_group(r,faces,output,range.total,capacity,ctx) { failed=1u; }
        }
    }
    @if(!bench_group_requests)
    if ok {
        var visits = 262144u;
        @if(bench_link_limits)
        if LIMIT_CASE == 2u { visits = 1u; }
        for (var i = ctx.index; i < range.total; i += WORKGROUP_SIZE) {
            let slot = spare(n,i);
            let owner = (*output)[r.base+piece_face(slot)].links[piece_local(slot)].w;
            @if(bench_corner_scan)
            if !link_incident(r,faces,output,owner,&visits,tests) { failed = 1u; break; }
            @if(!bench_corner_scan)
            if !pair_edge(r,faces,output,owner,range.total,capacity,&visits,tests) { failed = 1u; break; }
        }
    }
    @if(!bench_corner_scan) {
        workgroupBarrier();
        storageBarrier();
        // A dense row can leave space for the index alone. Any jobs
        // beyond the queue were checked in place by their A owner.
        let ticket_count = atomicLoad(&heads[head_base+TASK_COUNTER]);
        @if(bench_group_requests) {
            // Failure after reservation can leave holes even when
            // counts agree. Never read the queue in that case.
            let issued = reduce_sum_u32(requests_issued,ctx);
            let incomplete_tasks = reduce_sum_u32(failed,ctx);
            let unavailable = scratch_max_missing(ctx);
            if incomplete_tasks!=0u || issued!=ticket_count || unavailable!=0u {
                ok=false;
                failed=1u;
            }
        }
        let tasks = min(capacity,ticket_count);
        if ok {
            for (var q = ctx.index; q < tasks; q += WORKGROUP_SIZE) {
                let slot = spare(n,range.total+q);
                let task = (*output)[r.base+piece_face(slot)].links[piece_local(slot)];
                let order = crossing_order(r,faces,task);
                if order == 2i { failed = 1u; break; }
                @if(bench_seeds) {
                    (*output)[r.base+piece_face(slot)].links[piece_local(slot)].w = seed_votes(task.w,order);
                }
            }
        }
    }
    // Only publish success for the whole pair. Repeat the original
    // traversal on any doubt to retain its deterministic fault witness.
    storageBarrier();
    let success = reduce_sum_u32(failed,ctx) == 0u;
    @if(bench_seeds) {
        let requests = atomicLoad(&heads[head_base+TASK_COUNTER]);
        usable_tasks = select(0u,requests,success && requests <= capacity);
    }
    return success;
}

// Test a shared row offset table on the measured inputs only. Larger
// jobs fall back to the cursor without changing their acceptance limits.
@if(bench_piece_prefix)
var<workgroup> ends: array<u32,1024>;

public fn verify(index: u32, surfaces: Prepared, prior: Refinements, faces: Splits,
        output: ptr<storage,array<Neighbors>,read_write>, ctx: WorkgroupContext) -> RefinementReport {
    return verify_scheduled(index,surfaces,prior,faces,output,true,true,ctx);
}

public fn verify_scheduled(index: u32, surfaces: Prepared, prior: Refinements, faces: Splits,
        output: ptr<storage,array<Neighbors>,read_write>, striped: bool, early: bool,
        ctx: WorkgroupContext) -> RefinementReport {
    var r: RefinementReport;
    r.status = RESOURCE;
    r.first = INVALID;
    r.second = INVALID;
    if index < arrayLength(prior) { r = (*prior)[index]; }
    return verify_faces(index,arrayLength(prior),surfaces,r,faces,output,striped,early,ctx);
}

public fn verify_faces(index: u32, jobs: u32, surfaces: Prepared, prior: RefinementReport, faces: Splits,
        output: ptr<storage,array<Neighbors>,read_write>, striped: bool, early: bool,
        ctx: WorkgroupContext) -> RefinementReport {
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
                    @if(!bench_directed_contact || (local_links && deferred_quality))
                    {
                        let x = corner_key((*faces)[row].corners[t.x]);
                        let y = corner_key((*faces)[row].corners[t.y]);
                        let z = corner_key((*faces)[row].corners[t.z]);
                        if all(x == y) || all(x == z) || all(y == z) { fault = 1u; break; }
                    }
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
    let owned = select(na+nb,(total+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE,striped);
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
        @if(adaptive_verify && !bench_counts_only) {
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
    @if(bench_fragment_trace)
    {
        lane = ctx.index;
        @if(indexed_verify)
        {
            node_budget = min(node_budget,TRACE_STEPS);
            trace_start = node_budget;
        }
    }
    @if(!bench_legacy_index_budget)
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
    let embedding = contact_pass(r,faces,output,eligible && striped && early &&
        total <= (PIECES-width)*(r.faces_a+r.faces_b),total,&contact_tests,ctx);
    @if(local_links && deferred_quality && linked_only)
    let embedding = true;
    @if(local_links && deferred_quality)
    let done = incident_pass(r,faces,output,eligible && embedding,na+nb,width,&tests,ctx);
    @if(bench_group_probe) { r.reserved=reduce_sum_u32(grouped_total,ctx); }
    @if(bench_group_counts) {
        let added = reduce_sum_u32(reservations,ctx);
        let requested = reduce_sum_u32(requests_issued,ctx);
        if done && requested == atomicLoad(&heads[head_base+TASK_COUNTER]) && requested<65536u {
            r.reserved = (added<<16u) | requested;
        }
    }
    @if(local_links && deferred_quality && !linked_only)
    { tests = contact_tests; }
    @if(shared_boolean_scratch && local_links && deferred_quality) {
        if !atomic_scratch_release(region,ctx) { r.status = RESOURCE; }
    }
    @if(!local_links || !deferred_quality)
    let done = false;
    if !done { tests = 0u; }
    @if(bench_piece_prefix)
    var ordinal = ctx.index;
    @if(bench_piece_prefix)
    let indexed = striped && r.status == SPLIT && r.faces_a+r.faces_b <= 1024u;
    @if(bench_piece_prefix)
    {
        var offset = 0u;
        for (var block = 0u; block < 1024u; block += WORKGROUP_SIZE) {
            let row = block+ctx.index;
            var value = 0u;
            if indexed && row < r.faces_a+r.faces_b { value = (*faces)[r.base+row].count; }
            let scan = inclusive_scan_sum_total(value,ctx);
            if row < 1024u { ends[row] = offset+scan.through; }
            offset += scan.total;
        }
        workgroupBarrier();
    }
    var budget = 262144u;
    var exhausted = 0u;
    if r.status == SPLIT && crack != INVALID {
        first = (crack << 10u) | CRACK;
    } else if r.status == SPLIT && !done {
        // Move each lane's cursor to its own next live piece before
        // entering the expensive comparison. Keeping comparisons inside
        // a shared loop over source rows serializes sparsely cut inputs.
        let end = r.faces_a+r.faces_b;
        var i = select(ctx.index,0u,striped);
        var k = select(0u,ctx.index,striped);
        loop {
            @if(bench_piece_prefix)
            if indexed {
                if ordinal >= total { break; }
                i = 0u;
                var hi = end;
                while i < hi {
                    let mid = (i+hi)/2u;
                    if ends[mid] <= ordinal { i = mid+1u; } else { hi = mid; }
                }
                k = ordinal;
                if i > 0u { k -= ends[i-1u]; }
                ordinal += WORKGROUP_SIZE;
            }
            while i < end {
                let count = (*faces)[r.base+i].count;
                if k < count { break; }
                k -= count;
                i += select(WORKGROUP_SIZE,1u,striped);
            }
            if i >= end { break; }
            let check = check_piece(r,faces,i,k,early,&budget,&tests);
            if check.fault == TOO_MUCH { exhausted = 1u; break; }
            if check.fault != 0u {
                // 17 face bits, 6 local piece bits and 4 fault bits.
                first = (piece_id(i,k) << 4u) | check.fault;
                second = check.other;
                break;
            }
            (*output)[r.base+i].links[k] = check.links;
            k += select(1u,WORKGROUP_SIZE,striped);
        }
    }
    @if(bench_fragment_trace)
    {
        trace[ctx.index] = vec2u(tests,contact_calls);
        @if(indexed_verify)
        { trace[WORKGROUP_SIZE+ctx.index] = vec2u(radius_bits,trace_start-node_budget); }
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
    @if(bench_fragment_probe)
    {
        probe_counts.x = 262144u - budget;
        probe_counts.y = tests;
        if r.status == VERIFIED && probe_stage < 2u { r.status = 0u; }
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
