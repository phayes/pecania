//! Split both meshes along their intersections. Write one face split per
//! source triangle. Never write either input.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
@if(!shared_boolean_scratch)
import package::boolean::internal::cut_ranges::buckets;
@if(fine_cut_ranges)
import package::boolean::internal::cut_ranges::{bank,mark,detail};
@if(shared_boolean_scratch)
import workgroup::scratch::{atomic_scratch as buckets,atomic_scratch_acquire,atomic_scratch_release};
@if(shared_boolean_scratch)
import workgroup::arena::allocation_ok;
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_min_u32};
import package::mesh::layout::{INVALID,attribute_rows_fit};
import package::spatial::prepared::{Prepared,FaceFeatures};
import package::geom::source::Surface;
import package::boolean::pair_job::PairJob;
import package::boolean::pair::{PairReport, Reports, Candidates, pair_current, INTERSECTIONS};
import package::boolean::cuts::Cuts;
@if(compact_first)
import package::boolean::arrangement::WIDE_VERTICES;
import package::boolean::split_face::{FaceSplit,SPLIT_OK,split_face};
@if(compact_first || retry_dense)
import package::boolean::split_face::{TOO_DENSE,BAD_CONSTRAINT};
import package::boolean::internal::splitter::{block_stride,split_blocks,RETRY_DENSE};
@if(packed_split)
import package::boolean::internal::splitter::original_row;
@if(packed_split)
import package::geom::intersection::NO_CUT;

// The mixed-width retry relies on the original lane's successful
// prefix. Keep its scheduling independent of the packed splitter.
@if(packed_split && (compact_first || retry_dense))
const_assert false;

// Each bit covers a contiguous range of candidate rows. Aliasing
// between source faces adds false positives only. Packed splitting
// explicitly clears all words, even with reused caller scratch. An
// unpacked static table can only add extra scans on repeated calls.
@if(shared_boolean_scratch && !packed_split)
const_assert false;

@if(shared_boolean_scratch)
var<private> split_base: u32;
@if(!shared_boolean_scratch)
const split_base = 0u;

// The upper 512 words can mark up to 16,384 faces exactly. Keep
// the lower 512 for candidate ranges, where aliasing is harmless.
@if(packed_split)
fn mark_face(i: u32, bit: u32) {
    atomicOr(&buckets[split_base+512u+i/32u],1u << (i%32u));
    atomicOr(&buckets[split_base+i%512u],bit);
}

// Select the lane's next set bit, in source order. At every step
// skip is relative to the beginning of block. Each lane walks the
// bitmap once, independent of the number of queued faces.
@if(packed_split)
fn next_cut(n: u32, block: ptr<function,u32>, skip: ptr<function,u32>) -> u32 {
    while *block*32u < n {
        var bits = atomicLoad(&buckets[split_base+512u+*block]);
        let count = countOneBits(bits);
        if *skip < count {
            for (var j = 0u; j < *skip; j++) { bits &= bits-1u; }
            *skip += WORKGROUP_SIZE;
            return *block*32u+firstTrailingBit(bits);
        }
        *skip -= count;
        *block += 1u;
    }
    return n;
}

public const SPLIT = 1u;
public const NO_PAIR = 2u;
public const STALE = 3u;
public const CAPACITY = 4u;
public const RESOURCE = 5u;
public const FAILED = 6u;
public const LIMIT = 7u;

/// A faces followed by B faces starting at base. first and second
/// are face indices relative to base, or INVALID.
public struct RefinementReport {
    job: PairJob,
    status: u32,
    base: u32,
    capacity: u32,
    faces_a: u32,
    faces_b: u32,
    pieces_a: u32,
    pieces_b: u32,
    first: u32,
    reason: u32,
    second: u32,
    checks: u32,
    reserved: u32,
}

public alias Refinements = ptr<storage,array<RefinementReport>,read>;

public fn start(index: u32, jobs: u32, surfaces: Prepared, p: PairReport, rows: u32, slots: u32,
         capacity: u32) -> RefinementReport {
    var r: RefinementReport;
    r.first = INVALID;
    r.second = INVALID;
    r.status = RESOURCE;
    if index >= jobs { return r; }
    r.job = p.job;
    r.base = index*capacity;
    r.capacity = capacity;
    if p.status != INTERSECTIONS { r.status = NO_PAIR; return r; }
    if !pair_current(p.job,surfaces) { r.status = STALE; return r; }
    let a = (*surfaces)[p.job.a].capture;
    let b = (*surfaces)[p.job.b].capture;
    if a.faces > 65536u || b.faces > 65536u || !attribute_rows_fit(a.base,a.faces,rows)
        || !attribute_rows_fit(b.base,b.faces,rows) || p.count > p.capacity
        || !attribute_rows_fit(p.base,p.count,slots) { return r; }
    r.faces_a = a.faces;
    r.faces_b = b.faces;
    if a.faces+b.faces > capacity { r.status = CAPACITY; return r; }
    // Count the work of the strided lookup, even for faces with no cuts.
    let per_lane = (a.faces+b.faces+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE;
    if per_lane > 256u || p.count > 262144u/max(per_lane,1u) { r.status = LIMIT; return r; }
    r.status = SPLIT;
    return r;
}

// Only inspect a lane's first failed face. Count the same distinct
// non-corner keys as include_cut, without recomputing rational points.
// A veto saves a speculative retry. It never certifies a subdivision.
@if(compact_first && wide_split) const_assert false;
@if(retry_dense && !wide_split) const_assert false;
@if(compact_first)
fn over_width(side:u32,face:u32,r:PairReport,ids:Candidates,cuts:Cuts)->bool {
    var extra:array<vec2u,WIDE_VERTICES - 3u>;
    var used=0u;
    for (var k=0u;k<r.count;k++) {
        let row=r.base+k;
        if (*ids)[row][side]!=face {continue;}
        let count=(*cuts)[row].count;
        if count>6u {return true;}
        for (var i=0u;i<count;i++) {
            let v=(*cuts)[row].vertices[i];
            let mask=select(v.on_a,v.on_b,side==1u);
            if mask==0u || mask>7u || any(v.key==vec2u(INVALID)) {return true;}
            if countOneBits(mask)==1u {continue;}
            var j=0u;
            while j<used && any(extra[j]!=v.key) {j++;}
            if j<used {continue;}
            if used==WIDE_VERTICES-3u {return true;}
            extra[used]=v.key;
            used++;
        }
    }
    return false;
}

public fn corefine(index: u32, surfaces: Prepared, triangles: Surface,
        features: ptr<storage,array<FaceFeatures>,read>, prior: Reports,
        ids: Candidates, cuts: Cuts, output: ptr<storage,array<FaceSplit>,read_write>,
        ctx: WorkgroupContext) -> RefinementReport {
    var pair: PairReport;
    if index < arrayLength(prior) { pair = (*prior)[index]; }
    return split_intersections(index,arrayLength(prior),surfaces,triangles,features,pair,ids,cuts,output,ctx);
}

public fn split_intersections(index: u32, jobs: u32, surfaces: Prepared, triangles: Surface,
        features: ptr<storage,array<FaceFeatures>,read>, pair: PairReport,
        ids: Candidates, cuts: Cuts, output: ptr<storage,array<FaceSplit>,read_write>,
        ctx: WorkgroupContext) -> RefinementReport {
    let capacity = arrayLength(output)/max(1u,jobs);
    let rows = min(arrayLength(triangles),arrayLength(features));
    var out = start(index,jobs,surfaces,pair,rows,min(arrayLength(ids),arrayLength(cuts)),capacity);
    @if(shared_boolean_scratch)
    let region = atomic_scratch_acquire(1024u,ctx);
    @if(shared_boolean_scratch) {
        if !allocation_ok(region) {
            if out.status == SPLIT { out.status = RESOURCE; }
            return out;
        }
        split_base = region.first;
    }
    @if(packed_split)
    let queued = out.faces_a+out.faces_b <= 16384u;
    @if(fine_cut_ranges)
    let detailed = out.faces_a+out.faces_b <= 4096u && pair.count <= 1024u;
    @if(packed_split) {
        // Unlike range hints, the active set must have no stale bits.
        for (var i = ctx.index; i < 1024u; i += WORKGROUP_SIZE) {
            atomicStore(&buckets[split_base+i],0u);
        }
        workgroupBarrier();
    }
    {
        if out.status == SPLIT {
            let job = pair;
            // start bounded count by 262144. The bit index is <32.
            let stride = block_stride(job.count);
            for (var k = ctx.index; k < job.count; k += WORKGROUP_SIZE) {
                let pair = (*ids)[job.base+k];
                let bit = 1u << (k/stride);
                @if(packed_split)
                if queued {
                    let row = job.base+k;
                    if (*cuts)[row].kind == NO_CUT && (*cuts)[row].count == 0u { continue; }
                    @if(fine_cut_ranges)
                    if detailed {
                        if pair.x < out.faces_a { mark(split_base,pair.x,k,stride); }
                        if pair.y < out.faces_b { mark(split_base,out.faces_a+pair.y,k,stride); }
                    }
                    if pair.x < out.faces_a { mark_face(pair.x,bit); }
                    if pair.y < out.faces_b { mark_face(out.faces_a+pair.y,bit); }
                    continue;
                }
                atomicOr(&buckets[split_base+pair.x%1024u],bit);
                atomicOr(&buckets[split_base+(out.faces_a+pair.y)%1024u],bit);
            }
        }
        workgroupBarrier();
    }
    let packed_lane = ctx.index;
    var first = INVALID;
    @if(compact_first) var veto=0u;
    @if(retry_dense) var prefix = true;
    if out.status == SPLIT {
        let r = pair;
        let a = (*surfaces)[r.job.a].capture;
        let b = (*surfaces)[r.job.b].capture;
        let n = a.faces+b.faces;
        @if(packed_split)
        if queued {
            for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
                let bits = atomicLoad(&buckets[split_base+512u+i/32u]);
                if (bits & (1u << (i%32u))) != 0u { continue; }
                let side = u32(i >= a.faces);
                let row = select(a.base+i,b.base+(i-a.faces),side != 0u);
                let status = original_row(side,(*triangles)[row],(*features)[row],r.units,output,out.base+i);
                if status != SPLIT_OK { first = min(first,8u*i+status); }
                if side == 0u { out.pieces_a++; } else { out.pieces_b++; }
            }
        }
        @if(packed_split) var block = 0u;
        @if(packed_split) var skip = packed_lane;
        @if(packed_split) let bins = select(1024u,512u,queued);
        @if(!packed_split) let bins = 1024u;
        for (var ordinal = packed_lane; ordinal < n; ordinal += WORKGROUP_SIZE) {
            var i = ordinal;
            @if(packed_split)
            if queued {
                i = next_cut(n,&block,&skip);
                if i >= n { break; }
            }
            let side = u32(i >= a.faces);
            // Both passes have the same lane count. Only rows before
            // this lane's first failure are valid. Recompute the entire
            // suffix, even when old bytes there look successful.
            @if(retry_dense) if prefix {
                let status = (*output)[out.base+i].status;
                if status == SPLIT_OK {
                    let count = (*output)[out.base+i].count;
                    if side == 0u { out.pieces_a += count; }
                    else { out.pieces_b += count; }
                    continue;
                }
                if status != TOO_DENSE { first = 8u*i+BAD_CONSTRAINT; break; }
                prefix = false;
            }
            let face = select(i,i-a.faces,side != 0u);
            let row = select(a.base,b.base,side != 0u)+face;
            @if(fine_cut_ranges)
            { detail = select(0u,bank(split_base,i),detailed); }
            let f = split_blocks(side,face,(*triangles)[row],(*features)[row],r,ids,cuts,
                                 atomicLoad(&buckets[split_base+i%bins]));
            @if(fine_cut_ranges) { detail=0u; }
            (*output)[out.base+i] = f;
            if f.status != SPLIT_OK {
                @if(compact_first) {
                    // Two 16-bit counters survive a workgroup sum.
                    // Non-width failures cannot be repaired by widening.
                    if f.status!=TOO_DENSE {veto=1u;}
                    else if over_width(side,face,r,ids,cuts) {veto=65536u;}
                }
                first = min(first,8u*i+f.status);
                break;
            }
            if side == 0u { out.pieces_a += f.count; }
            else { out.pieces_b += f.count; }
        }
    }
    // Even the last split_blocks lookup must finish before the
    // verifier can overwrite the hints. Release includes a barrier.
    @if(shared_boolean_scratch) {
        if !atomic_scratch_release(region,ctx) { out.status = RESOURCE; }
    }
    @if(compact_first) let vetoes=reduce_sum_u32(veto,ctx);
    let failed = reduce_min_u32(first,ctx);
    let na = reduce_sum_u32(out.pieces_a,ctx);
    let nb = reduce_sum_u32(out.pieces_b,ctx);
    let missing = scratch_max_missing(ctx);
    out.pieces_a = 0u;
    out.pieces_b = 0u;
    if missing != 0u { out.status = RESOURCE; }
    else if failed != INVALID {
        out.status = FAILED;
        out.first = failed/8u;
        out.reason = failed%8u;
        @if(compact_first) if out.reason==TOO_DENSE && vetoes==0u {
            out.reserved=RETRY_DENSE;
        }
    } else if out.status == SPLIT {
        out.pieces_a = na;
        out.pieces_b = nb;
    }
    return out;
}
