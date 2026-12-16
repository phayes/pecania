@if(bench_device_table)
import super::graph_table::open_table;
// One face split per source triangle. Never write either input.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
@if(!bench_linear_scan && !shared_boolean_scratch)
import super::cut_ranges::buckets;
@if(fine_cut_ranges)
import super::cut_ranges::{bank,mark,detail};
@if(shared_boolean_scratch)
import workgroup::scratch::{atomic_scratch as buckets,atomic_scratch_acquire,atomic_scratch_release};
@if(shared_boolean_scratch)
import workgroup::arena::allocation_ok;
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_min_u32};
import super::layout::{INVALID,attribute_rows_fit};
import super::prepared::{Prepared,FaceFeatures};
import super::source::Surface;
import super::pair_job::PairJob;
import super::pair::{PairReport, Reports, Candidates, pair_current, INTERSECTIONS};
import super::cuts::Cuts;
@if(bench_team_ears)
import super::team_slots::{begin,identify,submitted,lookup,PENDING};
@if(bench_team_ears)
import super::team_ears::finish;
@if(bench_width_hint || compact_first)
import super::arrangement::WIDE_VERTICES;
import super::split_face::{FaceSplit,SPLIT_OK,split_face};
@if(bench_width_hint || compact_first || retry_dense || bench_four_fault || bench_edge_fault)
import super::split_face::{TOO_DENSE,BAD_CONSTRAINT};
@if(!bench_linear_scan)
import super::split_face::{block_stride,split_cells};
@if(bench_team_ears)
import super::split_face::split_blocks;
@if(packed_split)
import super::split_face::original_row;
@if(packed_split)
import super::intersection::NO_CUT;

// Diagnostic only. A disposable visit field selects one row, its
// complement, the whole job or just queue setup. A partial split must
// never be passed to verification.
@if(bench_split_subset)
fn skip_row(i: u32, request: u32) -> bool {
    @if(bench_ranked_cost) let subset=request & 0x87ffffffu;
    @if(!bench_ranked_cost) let subset=request;
    return subset != 0u && ((i+1u == (subset & 0x7fffffffu)) == ((subset >> 31u) != 0u));
}

// The mixed-width retry relies on the original lane's successful
// prefix. Keep its scheduling, and the stamp experiment, independent.
@if(packed_split && (compact_first || retry_dense || bench_width_hint || bench_linear_scan || bench_contact_reuse))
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

// Pack similar rows into consecutive invocations. At most 4,096
// source rows fit four disjoint bitmaps. With more rows use the
// original bitmap and row order. This changes scheduling only.
@if(bench_face_bands && !packed_split)
const_assert false;

@if(bench_band_ballot && (!subgroups || !bench_face_bands))
const_assert false;

@if(bench_face_bands)
fn band_for(i: u32, a: u32, r: PairReport, ids: Candidates, cuts: Cuts) -> u32 {
    let blocks = atomicLoad(&buckets[split_base+i%512u]);
    @if(!bench_band_count) let n = countOneBits(blocks);
    @if(bench_band_count) var n = 0u;
    @if(bench_band_count) {
        let side = u32(i >= a);
        let face = select(i,i-a,side != 0u);
        let stride = block_stride(r.count);
        var bits = blocks;
        while bits != 0u && n < 13u {
            let k = stride*firstTrailingBit(bits);
            bits &= bits-1u;
            let end = min(k+stride,r.count);
            for (var j = k; j < end && n < 13u; j++) {
                let row = r.base+j;
                if (*ids)[row][side] == face && (*cuts)[row].count != 0u { n++; }
            }
        }
    }
    return u32(n<13u)+u32(n<7u)+u32(n<3u);
}

@if(bench_face_bands)
fn next_band(n: u32, block: ptr<function,u32>, skip: ptr<function,u32>) -> u32 {
    let words = max(1u,(n+31u)/32u);
    let count = select(words,4u*words,n<=4096u);
    while *block < count {
        var bits = atomicLoad(&buckets[split_base+512u+*block]);
        // Keep the original active set immutable for all readers.
        // The most expensive rows are those in none of the three
        // smaller bands, including every row above the size limit.
        if *block < words && n <= 4096u {
            let base = 512u+*block;
            bits &= ~(atomicLoad(&buckets[split_base+base+words]) | atomicLoad(&buckets[split_base+base+2u*words])
                   | atomicLoad(&buckets[split_base+base+3u*words]));
        }
        let hits = countOneBits(bits);
        if *skip < hits {
            for (var j=0u;j<*skip;j++) { bits &= bits-1u; }
            *skip += WORKGROUP_SIZE;
            return (*block%words)*32u+firstTrailingBit(bits);
        }
        *skip -= hits;
        *block += 1u;
    }
    return n;
}

@if(bench_band_ballot)
var<workgroup> band_rows: atomic<u32>;

@if(bench_face_bands)
fn distribute_faces(a: u32, rows_in: u32, r: PairReport, ids: Candidates, cuts: Cuts, ctx: WorkgroupContext) -> u32 {
    // A count pass can cost an entire second scan of the pair.
    // Where this would exceed the existing per-lane row limit, keep
    // the three extra masks empty. next_band then walks source order.
    @if(bench_band_count)
    let scans = max(1u,(rows_in+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE);
    @if(bench_band_count)
    let n = select(0u,rows_in,r.count <= 131072u/scans);
    @if(!bench_band_count) let n = rows_in;
    let words = (n+31u)/32u;
    var lane = ctx.index;
    var portable = true;
    @if(bench_band_ballot) {
        // Require every subgroup to be full. In this layout active
        // rank coincides with the ballot bit. The local invocation
        // index is never assumed to be a subgroup index.
        let rank = subgroupExclusiveAdd(1u);
        if ctx.index == 0u { atomicStore(&band_rows,select(0u,n,n<=4096u)); }
        workgroupBarrier();
        // Follow Nibe's layout check. One mismatching lane switches
        // the entire workgroup to the portable mask builder.
        @if(bench_force_band_layout) let mismatch = ctx.index == 1u;
        @if(!bench_force_band_layout) let mismatch = false;
        if mismatch || ctx.subgroup_size != 32u || ctx.num_subgroups*32u != WORKGROUP_SIZE ||
                ctx.index != ctx.subgroup_id*32u+rank {
            atomicStore(&band_rows,0u);
        }
        let rows = workgroupUniformLoad(&band_rows);
        if rows != 0u {
            portable = false;
            lane = ctx.subgroup_id*32u + rank;
            for (var first = 0u; first < rows; first += WORKGROUP_SIZE) {
                let i = first+lane;
                var band = 4u;
                if i < rows && (atomicLoad(&buckets[split_base+512u+i/32u]) & (1u << (i%32u))) != 0u {
                    band = band_for(i,a,r,ids,cuts);
                }
                for (var j=1u;j<4u;j++) {
                    let mask = subgroupBallot(band == j).x;
                    if rank == 0u && i < rows {
                        atomicStore(&buckets[split_base+512u+i/32u+j*words],mask);
                    }
                }
            }
        }
    }
    if portable && n <= 4096u {
        // Mark the three smaller bands beside the active set.
        for (var i=lane;i<n;i+=WORKGROUP_SIZE) {
            let index = 512u+i/32u;
            let bit = 1u << (i%32u);
            if (atomicLoad(&buckets[split_base+index]) & bit) == 0u { continue; }
            let band = band_for(i,a,r,ids,cuts);
            if band != 0u {
                atomicOr(&buckets[split_base+index+band*words],bit);
            }
        }
    }
    workgroupBarrier();
    return lane;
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
    var pair: PairReport;
    if index < arrayLength(prior) { pair = (*prior)[index]; }
    return split_intersections(index,arrayLength(prior),surfaces,triangles,features,pair,ids,cuts,output,ctx);
}

public fn split_intersections(index: u32, jobs: u32, surfaces: Prepared, triangles: Surface,
        features: ptr<storage,array<FaceFeatures>,read>, pair: PairReport,
        ids: Candidates, cuts: Cuts, output: ptr<storage,array<FaceSplit>,read_write>,
        ctx: WorkgroupContext) -> RefinementReport {
    return split_for_operation(index,jobs,surfaces,triangles,features,pair,ids,cuts,output,0u,ctx);
}

// Internal handoff only. A selected result must never authorize
// verification, classification or another choice on a partial split.
public const SELECTED_CELLS = 0x53454c31u;

public fn split_for_operation(index: u32, jobs: u32, surfaces: Prepared, triangles: Surface,
        features: ptr<storage,array<FaceFeatures>,read>, pair: PairReport,
        ids: Candidates, cuts: Cuts, output: ptr<storage,array<FaceSplit>,read_write>,
        operation: u32, ctx: WorkgroupContext) -> RefinementReport {
    let capacity = arrayLength(output)/max(1u,jobs);
    let rows = min(arrayLength(triangles),arrayLength(features));
    var out = start(index,jobs,surfaces,pair,rows,min(arrayLength(ids),arrayLength(cuts)),capacity);
    @if(bench_device_table) {
        let valid=open_table(index,out.base,capacity,ctx.index);
        if out.status==SPLIT && !valid {out.status=RESOURCE;}
    }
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
    @if(!bench_linear_scan) {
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
    @if(bench_face_bands)
    let packed_lane = distribute_faces(out.faces_a,select(0u,out.faces_a+out.faces_b,out.status==SPLIT),pair,ids,cuts,ctx);
    @if(!bench_face_bands) let packed_lane = ctx.index;
    @if(bench_team_ears) {begin(ctx);}
    var first = INVALID;
    @if(bench_four_audit || bench_edge_audit) var rank_failure=INVALID;
    @if(bench_width_hint || compact_first) var veto=0u;
    @if(retry_dense) var prefix = true;
    if out.status == SPLIT {
        let r = pair;
        let a = (*surfaces)[r.job.a].capture;
        let b = (*surfaces)[r.job.b].capture;
        let n = a.faces+b.faces;
        @if(packed_split)
        if queued {
            for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
                @if(bench_split_subset)
                if skip_row(i,r.visits) { continue; }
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
                @if(bench_face_bands) { i = next_band(n,&block,&skip); }
                @if(!bench_face_bands) { i = next_cut(n,&block,&skip); }
                if i >= n { break; }
            }
            @if(bench_split_subset)
            if skip_row(i,r.visits) { continue; }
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
            @if(bench_team_ears) {identify(i);}
            @if(bench_linear_scan)
            let f = split_face(side,face,(*triangles)[row],(*features)[row],r,ids,cuts);
            @if(fine_cut_ranges)
            { detail = select(0u,bank(split_base,i),detailed); }
            @if(!bench_linear_scan)
            let f = split_cells(side,face,(*triangles)[row],(*features)[row],r,ids,cuts,
                                 atomicLoad(&buckets[split_base+i%bins]),operation);
            @if(fine_cut_ranges) { detail=0u; }
            (*output)[out.base+i] = f;
            @if(bench_team_ears) if f.status==PENDING {continue;}
            if f.status != SPLIT_OK {
                @if(bench_four_audit || bench_edge_audit)
                if f.status==7u { rank_failure=min(rank_failure,i); }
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
                    first = min(first,8u*i+f.status);
                    // A later band can have an earlier source row.
                    @if(bench_face_bands) { continue; }
                    @if(!bench_face_bands) { break; }
                }
            }
            if side == 0u { out.pieces_a += f.count; }
            else { out.pieces_b += f.count; }
        }
    }
    @if(bench_team_ears) {
        let entered=submitted(ctx.index);
        if entered!=0u {
            // All teams consume disjoint, uncommitted ring records.
            // Any decline replays just that row on a single lane.
            storageBarrier();
            finish(out.base,output,entered,ctx);
            let i=lookup(ctx.index);
            if i!=INVALID {
                let slot=out.base+i;
                let side=u32(i>=out.faces_a);
                if (*output)[slot].status==PENDING {
                    let a=(*surfaces)[pair.job.a].capture;
                    let b=(*surfaces)[pair.job.b].capture;
                    let face=select(i,i-out.faces_a,side!=0u);
                    let row=select(a.base,b.base,side!=0u)+face;
                    let bins=select(1024u,512u,queued);
                    detail=select(0u,bank(split_base,i),detailed);
                    let restored=split_blocks(side,face,(*triangles)[row],(*features)[row],
                        pair,ids,cuts,atomicLoad(&buckets[split_base+i%bins]));
                    detail=0u;
                    @if(bench_team_trace) let stats=(*output)[slot].reserved;
                    (*output)[slot]=restored;
                    @if(bench_team_trace) {(*output)[slot].reserved=stats;}
                }
                let status=(*output)[slot].status;
                if status!=SPLIT_OK {first=min(first,8u*i+status);}
                else if side==0u {out.pieces_a+=(*output)[slot].count;}
                else {out.pieces_b+=(*output)[slot].count;}
            }
        }
    }
    // Even the last split_blocks lookup must finish before the
    // verifier can overwrite the hints. Release includes a barrier.
    @if(shared_boolean_scratch) {
        if !atomic_scratch_release(region,ctx) { out.status = RESOURCE; }
    }
    @if(bench_width_hint || compact_first) let vetoes=reduce_sum_u32(veto,ctx);
    // Force an ordinary failure in opposition to a real audit error.
    @if(bench_four_fault || bench_edge_fault) if ctx.index==0u {first=BAD_CONSTRAINT;}
    @if(!bench_four_audit && !bench_edge_audit)
    let failed = reduce_min_u32(first,ctx);
    @if(bench_four_audit || bench_edge_audit)
    var failed = reduce_min_u32(first,ctx);
    @if(bench_four_audit || bench_edge_audit) {
        // Surface a diagnostic even if another lane refused earlier.
        let mismatch=reduce_min_u32(rank_failure,ctx);
        if mismatch!=INVALID { failed=8u*mismatch+7u; }
    }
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
    // Stage timings use the visit count as a stop code. Even a full
    // execution of this instrumented pipeline publishes no split.
    // A survivors trial omits cells and cannot serve as a subdivision.
    // Echo a tagged request only after all participating rows finish.
    @if(bench_survivors) if out.status == SPLIT &&
        pair.visits >= 0x53454c01u && pair.visits <= 0x53454c04u {
        out.reserved = pair.visits;
    }
    @if(bench_first_only && (!bench_survivors || !fused_boolean || !packed_split))
    { out.status = RESOURCE; }
    @if(bench_first_only && !one_shot) if out.status == SPLIT { out.status = SELECTED_CELLS; }
    @if(one_shot) if out.status == SPLIT && operation != 0u {
        out.status = SELECTED_CELLS;
        out.reserved = operation;
    }
    @if(bench_split_cost || bench_split_subset || (bench_survivors && !bench_first_only)) {
        out.status = RESOURCE;
        out.pieces_a = 0u;
        out.pieces_b = 0u;
    }
    return out;
}
