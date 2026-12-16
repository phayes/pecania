// Compact corner identities to dense vertex IDs, keeping source attributes
// per corner. Hash integer keys, never floating coordinates.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import super::stripe::stripe;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::hash::integer::hash_combine;
import super::layout::{attribute_rows_fit,INVALID};
import super::split_face::{Splits,Corner,corner_key};
import super::construction::{
    BooleanReport, Reports, Origins, SELECTED, INDEXED, RESOURCE, WORK_LIMIT, STITCH_MISMATCH,
};
import super::boolean::corner;

alias Scratch = ptr<storage,array<atomic<u32>>,read_write>;

// A key used exactly once never compares with another occurrence.
// Also reject nonfinite input on that path, before publishing a mesh.
fn nonfinite(p: vec3f) -> bool {
    return any((bitcast<vec3u>(p) & vec3u(0x7f800000u)) == vec3u(0x7f800000u));
}

fn at(faces: Splits, origins: Origins, start: u32, base: u32, i: u32) -> Corner {
    return corner(faces,start,(*origins)[base+i/3u],i%3u);
}

// Original vertex IDs occupy two disjoint ranges. Reserve only
// unused words beyond the live heads and links. Sparse IDs and
// seam pairs still take the full-key collision path.
@if(bench_direct_index)
fn original_slot(key: vec2u, half_slots: u32) -> u32 {
    if key.y == INVALID && key.x < half_slots { return key.x; }
    if key.x == INVALID && key.y < half_slots { return half_slots+key.y; }
    return INVALID;
}

// The open table occupies four words per live face. The fallback
// reinitializes this range as heads and links. Both reuse the final
// three words per reserved face for mapping representatives to IDs.
public fn index_faces(index: u32, prior: Reports, faces: Splits, origins: Origins, temp: Scratch,
    positions: ptr<storage,array<vec4f>,read_write>, indices: ptr<storage,array<u32>,read_write>,
    counts: ptr<storage,array<vec2u>,read_write>, ctx: WorkgroupContext) -> BooleanReport {
    var input_report: BooleanReport;
    if index < arrayLength(prior) { input_report = (*prior)[index]; }
    return index_selection(index,arrayLength(prior),input_report,faces,origins,temp,positions,indices,counts,ctx);
}

public fn index_selection(index: u32, jobs: u32, prior: BooleanReport, faces: Splits, origins: Origins,
    temp: Scratch, positions: ptr<storage,array<vec4f>,read_write>, indices: ptr<storage,array<u32>,read_write>,
    counts: ptr<storage,array<vec2u>,read_write>, ctx: WorkgroupContext) -> BooleanReport {
    var r: BooleanReport;
    r.status = RESOURCE;
    let cap = arrayLength(origins)/max(1u,jobs);
    let first = index*cap;
    var n = 0u;
    if index < jobs {
        r = prior;
        if index >= arrayLength(counts) { r.status = RESOURCE; }
        else if r.status == SELECTED {
            if r.capacity != cap || r.faces > cap || cap == 0u ||
                !attribute_rows_fit(first,cap,arrayLength(temp)/4u) ||
                !attribute_rows_fit(first,cap,arrayLength(positions)/3u) ||
                !attribute_rows_fit(first,cap,arrayLength(indices)/3u) ||
                !attribute_rows_fit(r.source_base,r.faces_a+r.faces_b,arrayLength(faces)) {
                r.status = RESOURCE;
            } else { n = 3u*r.faces; }
        } else if r.status < 4u || r.status > WORK_LIMIT { r.status = RESOURCE; }
    }
    let base = first*4u;
    var own = 0u;
    var exhausted = 0u;
    var budget = 262144u;
    var bad = 0u;
    let rows = stripe(ctx.index,n);
    @if(bench_short_index) { budget = 0u; }
    @if(bench_direct_index) let links = base+4u*cap-n;
    @if(!bench_direct_index) let links = base+cap;
    var retry = true;
    @if(!bench_chain_index && !bench_direct_index) {
        // Each occupied slot holds one immutable key's least corner.
        // Claim an empty slot once and never replace it with a different
        // key. The first pass saves that slot for each emitted corner.
        let slots = 4u*r.faces;
        for (var i = ctx.index; i < slots && n != 0u; i += WORKGROUP_SIZE) {
            atomicStore(&(*temp)[base+i],INVALID);
        }
        storageBarrier();
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            let a = at(faces,origins,r.source_base,first,i);
            let key = corner_key(a);
            if nonfinite(a.position) { bad = 1u; }
            var slot = hash_combine(key.x,key.y)%slots;
            @if(bench_index_collision) { slot = slots-1u; }
            var found = INVALID;
            // Only a short probe is worth doing. A weak claim may
            // also fail spuriously, in which case retry the SAME slot.
            for (var probe = 0u; probe < 32u && budget != 0u; probe++) {
                budget--;
                @if(bench_probe_retry) if i == 0u { break; }
                let claim = atomicCompareExchangeWeak(&(*temp)[base+slot],INVALID,i);
                if claim.exchanged { found = slot; break; }
                let other = claim.old_value;
                if other == INVALID { continue; }
                if other >= n { bad = 1u; break; }
                let b = at(faces,origins,r.source_base,first,other);
                if all(corner_key(b) == key) {
                    if any(a.position != b.position) { bad = 1u; }
                    atomicMin(&(*temp)[base+slot],i);
                    found = slot;
                    break;
                }
                slot = select(slot+1u,0u,slot+1u == slots);
            }
            if found == INVALID { exhausted = 1u; }
            (*indices)[first*3u+i] = found;
        }
        storageBarrier();
        for (var i = rows.first; i < rows.end; i += rows.step) {
            let slot = (*indices)[first*3u+i];
            if slot < slots {
                let owner = atomicLoad(&(*temp)[base+slot]);
                (*indices)[first*3u+i] = owner;
                own += u32(owner == i);
            }
        }
        // A failed insert invalidates this trial for the entire group.
        // Do not recycle the table until all lookup readers are done.
        storageBarrier();
        // Nibe publishes the reduction uniformly, including a zero
        // result on scratch failure. The final shortfall check below
        // rejects the operation before consuming a partial mapping.
        retry = reduce_sum_u32(exhausted,ctx) != 0u;
    }
    if retry {
        own = 0u;
        exhausted = 0u;
        budget = 262144u;
        @if(bench_short_index) { budget = 0u; }
        @if(bench_direct_index) let half_slots = min(2u*(cap-r.faces),3u*max(r.faces_a,r.faces_b));
        @if(!bench_direct_index) let half_slots = 0u;
        let heads = r.faces+2u*half_slots;
        for (var i = ctx.index; i < heads && n != 0u; i += WORKGROUP_SIZE) {
            atomicStore(&(*temp)[base+i],INVALID);
        }
        storageBarrier();
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            let key = corner_key(at(faces,origins,r.source_base,first,i));
            let bucket = hash_combine(key.x,key.y)%r.faces;
            @if(bench_direct_index) {
                let slot = original_slot(key,half_slots);
                if slot != INVALID {
                    atomicMin(&(*temp)[base+r.faces+slot],i);
                    continue;
                }
            }
            let next = atomicExchange(&(*temp)[base+bucket],i);
            atomicStore(&(*temp)[links+i],next);
        }
        storageBarrier();
        for (var i = rows.first; i < rows.end; i += rows.step) {
            let a = at(faces,origins,r.source_base,first,i);
            let key = corner_key(a);
            if nonfinite(a.position) { bad = 1u; }
            let bucket = hash_combine(key.x,key.y)%r.faces;
            @if(bench_direct_index) {
                let slot = original_slot(key,half_slots);
                if slot != INVALID {
                    let found = atomicLoad(&(*temp)[base+r.faces+slot]);
                    if found >= n { bad = 1u; continue; }
                    let b = at(faces,origins,r.source_base,first,found);
                    if any(key != corner_key(b)) || any(a.position != b.position) { bad = 1u; }
                    (*indices)[first*3u+i] = found;
                    own += u32(found == i);
                    continue;
                }
            }
            var owner = i;
            var other = atomicLoad(&(*temp)[base+bucket]);
            while other != INVALID {
                if budget == 0u { exhausted = 1u; break; }
                budget--;
                if other >= n { bad = 1u; break; }
                let b = at(faces,origins,r.source_base,first,other);
                if all(corner_key(b) == key) {
                    if any(a.position != b.position) { bad = 1u; }
                    owner = min(owner,other);
                }
                other = atomicLoad(&(*temp)[links+other]);
            }
            (*indices)[first*3u+i] = owner;
            own += u32(owner == i);
        }
    }
    storageBarrier();
    let plan = inclusive_scan_sum_total(own,ctx);
    let failed = reduce_sum_u32(bad,ctx);
    let over = reduce_sum_u32(exhausted,ctx);
    let missing = scratch_max_missing(ctx);
    if missing != 0u { r.status = RESOURCE; }
    else if failed != 0u { r.status = STITCH_MISMATCH; }
    else if over != 0u { r.status = WORK_LIMIT; }
    if r.status != SELECTED { n = 0u; }
    var vertex = plan.through-own;
    for (var i = rows.first; i < rows.end && n != 0u; i += rows.step) {
        if (*indices)[first*3u+i] == i {
            let a = at(faces,origins,r.source_base,first,i);
            (*positions)[first*3u+vertex] = vec4f(a.position,1.0);
            atomicStore(&(*temp)[links+i],vertex);
            vertex++;
        }
    }
    storageBarrier();
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let id = first*3u+i;
        let owner = (*indices)[id];
        (*indices)[id] = atomicLoad(&(*temp)[links+owner]);
    }
    var sizes = vec2u();
    if r.status == SELECTED {
        r.status = INDEXED;
        r.vertices = plan.total;
        sizes = vec2u(r.vertices,r.faces);
    }
    if ctx.index == 0u && index < arrayLength(counts) { (*counts)[index] = sizes; }
    return r;
}
