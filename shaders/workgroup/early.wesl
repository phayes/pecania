// Benchmark only, one selection from transverse cut cells.
// Union only original vertices on uncut faces. Cut faces already
// have all their original boundary intervals labelled.
import workgroup::context::{WorkgroupContext,WORKGROUP_SIZE};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import super::classification::{CLASSIFIED,ClassificationReport,Sides,INSIDE,OUTSIDE};
import super::split_face::{Splits,corner_key};
import super::arrangement::PIECES;
import super::corefine::RefinementReport;
import super::layout::{INVALID,attribute_rows_fit};
import super::boolean::{INTERSECTION,DIFFERENCE,REVERSE_DIFFERENCE};
alias Scratch = ptr<storage,array<atomic<u32>>,read_write>;

@if((bench_row_sides && (!bench_first_only || !fused_boolean)) || (bench_row_sizes && !bench_row_sides))
const_assert false;

@if(bench_row_sizes)
const_assert PIECES < 64u;

// Parents strictly decrease. The compare-exchange on an observed
// root alone allows other lanes to link it concurrently. Any failure
// to converge invalidates this trial and requires a fresh full split.
fn root(temp: Scratch, base: u32, start: u32) -> u32 {
    var v = start;
    for (var step = 0u; step < 128u; step++) {
        let next = atomicLoad(&(*temp)[base+v]);
        if next == v { return v; }
        if next >= v { return INVALID; }
        v = next;
    }
    return INVALID;
}

fn unite(temp: Scratch, base: u32, a: u32, b: u32) -> bool {
    var x = a;
    var y = b;
    for (var step = 0u; step < 32u; step++) {
        x = root(temp,base,x);
        y = root(temp,base,y);
        let upper = max(x,y);
        if upper == INVALID { return false; }
        if x == y { return true; }
        if atomicCompareExchangeWeak(&(*temp)[base+upper],upper,min(x,y)).exchanged {
            return true;
        }
    }
    return false;
}

fn keys(r: RefinementReport, f: u32, faces: Splits) -> vec3u {
    var ids: vec3u;
    let b = f >= r.faces_a;
    for (var k = 0u; k < 3u; k++) {
        let key = corner_key((*faces)[r.base+f].corners[k]);
        let id = key[u32(b)];
        if key[u32(!b)] != INVALID || id >= 3u*select(r.faces_a,r.faces_b,b) {
            return vec3u(INVALID);
        }
        ids[k] = id+select(0u,3u*r.faces_a,b);
    }
    return ids;
}

// The temporary layout uses 3N atomic parents followed by 3N
// votes. Each slot is disjoint from every other pair. An untouched
// component with no seam seeds (such as a nested shell) cannot be
// classified by this method.
@if(bench_first_only && fused_boolean)
public fn mark_originals(r: RefinementReport, faces: Splits, temp: Scratch, sides: Sides,
        op: u32, ctx: WorkgroupContext) -> ClassificationReport {
    var c: ClassificationReport;
    c.job = r.job;
    c.capacity = r.capacity;
    c.base = r.base;
    c.status = 2u;
    var n = 0u;
    @if(bench_row_sides) let side_stride=1u;
    @if(!bench_row_sides) let side_stride=PIECES;
    if r.status == 0x53454c31u && r.reserved == (0x53454c00u | op) && r.faces_a <= 65536u && r.faces_b <= 65536u &&
            r.faces_a+r.faces_b <= r.capacity && op >= 1u && op <= 4u &&
            attribute_rows_fit(r.base,r.faces_a+r.faces_b,
                min(arrayLength(faces), min(arrayLength(temp)/6u, arrayLength(sides)/side_stride))) {
        n = r.faces_a+r.faces_b;
    }
    let base = 6u*r.base;
    let votes = base+3u*n;
    let lane = ctx.index;
    var bad = 0u;
    for (var v = lane; v < 3u*n; v += WORKGROUP_SIZE) {
        atomicStore(&(*temp)[base+v],v);
        atomicStore(&(*temp)[votes+v],0u);
    }
    storageBarrier();
    for (var i = lane; i < n; i += WORKGROUP_SIZE) {
        let ids = keys(r,i,faces);
        let row = r.base+i;
        if ids.x == INVALID { bad = 1u; continue; }
        if (*faces)[row].reserved == 0u {
            if (*faces)[row].vertices != 3u || (*faces)[row].count != 1u ||
               !unite(temp,base,ids.x,ids.y) || !unite(temp,base,ids.x,ids.z) { bad = 1u; }
        }
    }
    storageBarrier();
    for (var i = lane; i < n; i += WORKGROUP_SIZE) {
        @if(bench_ear_witness) let mask = (*faces)[r.base+i].reserved & ~192u;
        @if(!bench_ear_witness) let mask = (*faces)[r.base+i].reserved;
        if mask == 0u { continue; }
        let ids = keys(r,i,faces);
        if ids.x == INVALID || mask >> 3u != 7u { bad = 1u; continue; }
        for (var j = 0u; j < 3u; j++) {
            let v = root(temp,base,ids[j]);
            if v == INVALID { bad = 1u; continue; }
            atomicOr(&(*temp)[votes+v],1u+((mask >> j)&1u));
        }
    }
    storageBarrier();
    for (var i = lane; i < n; i += WORKGROUP_SIZE) {
        let row = r.base+i;
        let changed = (*faces)[row].reserved != 0u;
        let ids = keys(r,i,faces);
        if ids.x == INVALID { bad = 1u; continue; }
        var keep = true;
        for (var j = 0u; j < select(1u,3u,changed); j++) {
            let v = root(temp,base,ids[j]);
            if v == INVALID { bad = 1u; continue; }
            let verdict = atomicLoad(&(*temp)[votes+v]);
            if verdict != 1u && verdict != 2u { bad = 1u; }
            if !changed { keep = verdict == 2u; }
        }
        let b = i >= r.faces_a;
        let want = op == INTERSECTION || (op == DIFFERENCE && b) || (op == REVERSE_DIFFERENCE && !b);
        // A one-shot cut cell has already discarded all pieces on
        // the other side. Only the chosen operation may use this.
        @if(bench_row_sides) {
            let side=select(OUTSIDE,INSIDE,keep==want);
            @if(bench_row_sizes) { (*sides)[row]=side | ((*faces)[row].count<<2u); }
            @if(!bench_row_sizes) { (*sides)[row]=side; }
        }
        @if(!bench_row_sides) for (var p = 0u; p < (*faces)[row].count; p++) {
            (*sides)[row*PIECES+p] = select(OUTSIDE,INSIDE,keep == want);
        }
    }
    let failed = reduce_sum_u32(bad,ctx);
    let missing = scratch_max_missing(ctx);
    if n != 0u && failed == 0u && missing == 0u {
        c.status = CLASSIFIED;
        // Private handoff to one matching selector in this dispatch.
        @if(bench_row_sides && !bench_row_sizes) { c.rounds=0x53494400u | op; }
        @if(bench_row_sizes) { c.rounds=0x53495a00u | op; }
        c.faces_a = r.faces_a;
        c.faces_b = r.faces_b;
        c.pieces = r.pieces_a+r.pieces_b;
    }
    return c;
}
