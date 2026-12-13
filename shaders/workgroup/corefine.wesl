// One face split per source triangle. Never write either input.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_min_u32};
import super::layout::{INVALID,attribute_rows_fit};
import super::prepared::{Prepared,FaceFeatures};
import super::projection::Surface;
import super::pair::{PairJob,PairReport,Reports,Candidates,pair_current,INTERSECTIONS};
import super::cuts::Cuts;
@if(bench_width_hint || compact_first)
import super::arrangement::WIDE_VERTICES;
import super::split_face::{FaceSplit,SPLIT_OK,split_face};
@if(bench_width_hint || compact_first || retry_dense)
import super::split_face::{TOO_DENSE,BAD_CONSTRAINT};
@if(!bench_linear_scan)
import super::split_face::{block_stride,split_blocks};

// Each bit covers a contiguous range of candidate rows. Aliasing
// between source faces adds false positives only. Workgroup storage
// starts at zero. Even if the caller reuses the group, OR only adds
// extra scans. Keep the existing worst-case work bound in start().
@if(!bench_linear_scan)
var<workgroup> buckets: array<atomic<u32>,1024>;

public const SPLIT = 1u;
public const NO_PAIR = 2u;
public const STALE = 3u;
public const CAPACITY = 4u;
public const RESOURCE = 5u;
public const FAILED = 6u;
public const LIMIT = 7u;

// A faces followed by B faces starting at base. first and second
// are face indices relative to base, or INVALID.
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

fn start(index: u32, surfaces: Prepared, prior: Reports, rows: u32, slots: u32,
         capacity: u32) -> RefinementReport {
    var r: RefinementReport;
    r.first = INVALID;
    r.second = INVALID;
    r.status = RESOURCE;
    if index >= arrayLength(prior) { return r; }
    let p = (*prior)[index];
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
@if((bench_width_hint || compact_first) && (wide_split || bench_split_trace)) const_assert false;
@if(retry_dense && !wide_split) const_assert false;
// Private between the two corefine dispatches. The first pass still
// reports failure, so skipping the retry cannot publish a partial split.
public const RETRY_DENSE = 1u;
@if(bench_width_hint || compact_first)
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
    let capacity = arrayLength(output)/max(1u,arrayLength(prior));
    let rows = min(arrayLength(triangles),arrayLength(features));
    var out = start(index,surfaces,prior,rows,min(arrayLength(ids),arrayLength(cuts)),capacity);
    @if(!bench_linear_scan) {
        if out.status == SPLIT {
            let job = (*prior)[index];
            // start bounded count by 262144. The bit index is <32.
            let stride = block_stride(job.count);
            for (var k = ctx.index; k < job.count; k += WORKGROUP_SIZE) {
                let pair = (*ids)[job.base+k];
                let bit = 1u << (k/stride);
                atomicOr(&buckets[pair.x%1024u],bit);
                atomicOr(&buckets[(out.faces_a+pair.y)%1024u],bit);
            }
        }
        workgroupBarrier();
    }
    var first = INVALID;
    @if(bench_width_hint || compact_first) var veto=0u;
    @if(retry_dense) var prefix = true;
    if out.status == SPLIT {
        let r = (*prior)[index];
        let a = (*surfaces)[r.job.a].capture;
        let b = (*surfaces)[r.job.b].capture;
        for (var i = ctx.index; i < a.faces+b.faces; i += WORKGROUP_SIZE) {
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
            @if(bench_linear_scan)
            let f = split_face(side,face,(*triangles)[row],(*features)[row],r,ids,cuts);
            @if(!bench_linear_scan)
            let f = split_blocks(side,face,(*triangles)[row],(*features)[row],r,ids,cuts,
                                 atomicLoad(&buckets[i%1024u]));
            (*output)[out.base+i] = f;
            if f.status != SPLIT_OK {
                @if(bench_split_trace)
                { first = min(first,8u*i+f.status); }
                @if(!bench_split_trace)
                {
                    @if(bench_width_hint || compact_first) {
                        // Two 16-bit counters survive a workgroup sum.
                        // Non-width failures cannot be repaired by widening.
                        if f.status!=TOO_DENSE {veto=1u;}
                        else if over_width(side,face,r,ids,cuts) {veto=65536u;}
                    }
                    first = 8u*i+f.status;
                    break;
                }
            }
            if side == 0u { out.pieces_a += f.count; }
            else { out.pieces_b += f.count; }
        }
    }
    @if(bench_width_hint || compact_first) let vetoes=reduce_sum_u32(veto,ctx);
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
        // In this private experiment only, checks is free on a dense
        // failure before verification. No reserved bytes or ABI change.
        @if(bench_width_hint) if out.reason==TOO_DENSE {
            out.checks=u32((vetoes&65535u)!=0u) | (u32(vetoes>=65536u)<<1u);
        }
    } else if out.status == SPLIT {
        out.pieces_a = na;
        out.pieces_b = nb;
    }
    return out;
}
