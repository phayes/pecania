// Compact corner identities to dense vertex IDs, keeping source attributes
// per corner. Buckets hold immutable corner references, never floating keys.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import super::stripe::stripe;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import nibe_gpu::hash::integer::hash_combine;
import super::layout::{attribute_rows_fit,INVALID};
import super::split_face::{Splits,Corner,corner_key};
import super::boolean::{BooleanReport,Reports,Origins,corner,SELECTED,INDEXED,RESOURCE,WORK_LIMIT,STITCH_MISMATCH};

alias Scratch = ptr<storage,array<atomic<u32>>,read_write>;

fn at(faces: Splits, origins: Origins, start: u32, base: u32, i: u32) -> Corner {
    return corner(faces,start,(*origins)[base+i/3u],i%3u);
}

// The scratch range has capacity bucket heads followed by 3*capacity
// links, reused for mapping each representative corner to a vertex ID.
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
    let links = base+cap;
    for (var i = ctx.index; i < r.faces && n != 0u; i += WORKGROUP_SIZE) {
        atomicStore(&(*temp)[base+i],INVALID);
    }
    storageBarrier();
    for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
        let key = corner_key(at(faces,origins,r.source_base,first,i));
        let bucket = hash_combine(key.x,key.y)%r.faces;
        let next = atomicExchange(&(*temp)[base+bucket],i);
        atomicStore(&(*temp)[links+i],next);
    }
    storageBarrier();
    var own = 0u;
    var exhausted = 0u;
    var budget = 262144u;
    var bad = 0u;
    let rows = stripe(ctx.index,n);
    for (var i = rows.first; i < rows.end; i += rows.step) {
        let a = at(faces,origins,r.source_base,first,i);
        let key = corner_key(a);
        let bucket = hash_combine(key.x,key.y)%r.faces;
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
