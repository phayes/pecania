// Dispatch once per output mesh. XOR has two slots for each job.
// Both workgroups make the same whole-job decision about joining.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
@if(fused_boolean)
import super::stripe::stripe;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import super::layout::{INVALID,attribute_rows_fit};
import super::prepared::Prepared;
import super::pair::pair_current;
import super::classification::{ClassificationReport,Classifications,Sides,CLASSIFIED};
import super::arrangement::PIECES;
import super::split_face::{Splits,corner_key};
import super::fragment::{Links,piece_face,piece_local,piece_id};
import super::construction::{
    BooleanReport, UNION, DIFFERENCE, REVERSE_DIFFERENCE, XOR, SELECTED, NO_PAIR, STALE,
    CAPACITY, RESOURCE, WORK_LIMIT,
};
import super::boolean::orientation;

public const JOINED = 1u;
public const SPLIT = 2u;

public struct Selection {
    operation: u32,
    capacity: u32,
}

alias Output = ptr<storage,array<u32>,read_write>;

fn twin(links: Links, base: u32, id: u32) -> bool {
    return (*links)[base+piece_face(id)].links[piece_local(id)].w != INVALID;
}

// Walk A's oriented fan at a shared corner. A joined XOR drops both
// copies of each coincident cell. Keep one connected arc on each
// operand at its border. A pure point contact has no such border.
fn arc(faces: Splits, links: Links, base: u32, first: u32, index: u32,
       key: vec2u, visits: ptr<function,u32>) -> bool {
    var id = first;
    var corner = index;
    var transitions = 0u;
    var previous = false;
    loop {
        *visits += 1u;
        if *visits > 262144u { return false; }
        id = (*links)[base+piece_face(id)].links[piece_local(id)][corner];
        let same = twin(links,base,id);
        transitions += u32(previous != same);
        if id == first { break; }
        previous = same;
        let row = base+piece_face(id);
        let piece = (*faces)[row].pieces[piece_local(id)];
        corner = 3u;
        for (var j = 0u; j < 3u; j++) {
            if all(corner_key((*faces)[row].corners[piece[j]]) == key) { corner = j; break; }
        }
        if corner == 3u { return false; }
    }
    return transitions == 2u;
}

fn needs_split(r: ClassificationReport, faces: Splits, links: Links, lane: u32,
               visits: ptr<function,u32>) -> bool {
    for (var i = lane; i < r.faces_a; i += WORKGROUP_SIZE) {
        let row = r.base+i;
        for (var k = 0u; k < (*faces)[row].count; k++) {
            let edge = (*links)[row].links[k];
            if edge.w != INVALID { continue; }
            let t = (*faces)[row].pieces[k];
            for (var l = 0u; l < 3u; l++) {
                // With neither A triangle cancelled on a cut, all
                // four incident pieces survive around this edge.
                if (t.w & (1u<<l)) != 0u && !twin(links,r.base,edge[l]) { return true; }
                let key = corner_key((*faces)[row].corners[t[l]]);
                if key.y != INVALID && !arc(faces,links,r.base,piece_id(i,k),l,key,visits) { return true; }
            }
        }
    }
    return false;
}

@if(bench_row_sides && (!bench_first_only || !fused_boolean))
const_assert false;

fn choose(r: ClassificationReport, faces: Splits, sides: Sides, op: u32, lane: u32,
          ids: Output, emit: bool, start: u32) -> u32 {
    var n = 0u;
    @if(fused_boolean) let rows = stripe(lane,r.faces_a+r.faces_b);
    @if(fused_boolean) let range = vec3u(rows.first,rows.end,rows.step);
    @if(!fused_boolean) let range = vec3u(lane,r.faces_a+r.faces_b,WORKGROUP_SIZE);
    for (var i = range.x; i < range.y; i += range.z) {
        let row = r.base+i;
        @if(bench_row_sides) {
            let word=(*sides)[row];
            let flip=orientation(op,i>=r.faces_a,word & 3u);
            if flip==INVALID {continue;}
            @if(bench_row_sizes) let size=(word >> 2u) & 63u;
            @if(!bench_row_sizes) let size=(*faces)[row].count;
            if emit {
                for (var k=0u;k<size;k++){(*ids)[start+n+k]=piece_id(i,k)|flip;}
            }
            n+=size;
        }
        @if(!bench_row_sides)
        for (var k = 0u; k < (*faces)[row].count; k++) {
            let s = (*sides)[row*PIECES+k];
            let flip = orientation(op,i >= r.faces_a,s);
            if flip == INVALID { continue; }
            if emit { (*ids)[start+n] = piece_id(i,k) | flip; }
            n++;
        }
    }
    return n;
}

@if(!bench_row_sides)
public fn select_faces(index: u32, surfaces: Prepared, prior: Classifications, faces: Splits,
    links: Links, sides: Sides, params: Selection, ids: Output, ctx: WorkgroupContext) -> BooleanReport {
    let job = select(index,index/2u,params.operation == XOR);
    var r: ClassificationReport;
    if job < arrayLength(prior) { r = (*prior)[job]; }
    let rows = min(arrayLength(faces),min(arrayLength(links),arrayLength(sides)/PIECES));
    let out = check_selection(index,job,arrayLength(prior),surfaces,r,rows,params,ids);
    var split = 0u;
    var visits = 0u;
    if out.status == SELECTED && params.operation == XOR {
        split = u32(needs_split(r,faces,links,ctx.index,&visits));
    }
    let divide = reduce_sum_u32(split,ctx);
    let over = reduce_sum_u32(u32(visits > 262144u),ctx);
    return emit_selection(index,out,r,faces,sides,ids,divide,over,ctx);
}

// Single-slot selections no longer need neighbors after classification.
@if(fused_boolean)
public fn select_classified(index: u32, jobs: u32, surfaces: Prepared, r: ClassificationReport,
    faces: Splits, sides: Sides, params: Selection, ids: Output, ctx: WorkgroupContext) -> BooleanReport {
    @if(bench_row_sides) let rows=min(arrayLength(faces),arrayLength(sides));
    @if(!bench_row_sides)
    let rows = min(arrayLength(faces),arrayLength(sides)/PIECES);
    let out = check_selection(index,index,select(0u,jobs,params.operation < XOR),surfaces,r,rows,params,ids);
    return emit_selection(index,out,r,faces,sides,ids,0u,0u,ctx);
}

fn check_selection(index: u32, job: u32, jobs: u32, surfaces: Prepared, r: ClassificationReport,
        rows: u32, params: Selection, ids: Output) -> BooleanReport {
    var out: BooleanReport;
    out.status = RESOURCE;
    out.capacity = params.capacity;
    out.operation = params.operation;
    let cap = params.capacity;
    let first = index*cap;
    if job < jobs && params.operation >= UNION && params.operation <= XOR &&
        cap != 0u && index <= INVALID/cap && attribute_rows_fit(first,cap,arrayLength(ids)) {
        out.job = r.job;
        @if(bench_row_sides && !bench_row_sizes) let layout_ok=r.rounds==(0x53494400u | params.operation);
        @if(bench_row_sizes) let layout_ok=r.rounds==(0x53495a00u | params.operation);
        @if(!bench_row_sides) let layout_ok=true;
        if r.status != CLASSIFIED || !layout_ok { out.status = NO_PAIR; }
        else if !pair_current(r.job,surfaces) { out.status = STALE; }
        else if attribute_rows_fit(r.base,r.faces_a+r.faces_b,rows) {
            out.status = SELECTED;
            out.source_base = r.base;
            out.faces_a = r.faces_a;
            out.faces_b = r.faces_b;
        }
    }
    return out;
}

fn emit_selection(index: u32, request: BooleanReport, r: ClassificationReport, faces: Splits,
    sides: Sides, ids: Output, divide: u32, over: u32, ctx: WorkgroupContext) -> BooleanReport {
    var out = request;
    let cap = out.capacity;
    let first = index*cap;
    let both = out.operation == XOR;
    let second = both && (index & 1u) != 0u;
    var op = out.operation;
    if both && divide != 0u { op = select(DIFFERENCE,REVERSE_DIFFERENCE,second); }
    let active_slot = !second || divide != 0u;
    var n = 0u;
    if out.status == SELECTED && active_slot && over == 0u {
        n = choose(r,faces,sides,op,ctx.index,ids,false,0u);
    }
    let plan = inclusive_scan_sum_total(n,ctx);
    let missing = scratch_max_missing(ctx);
    if missing != 0u { out.status = RESOURCE; }
    else if over != 0u { out.status = WORK_LIMIT; }
    else if out.status == SELECTED {
        out.form = select(JOINED,SPLIT,divide != 0u);
        out.faces = plan.total;
        if plan.total > cap { out.status = CAPACITY; }
        else if active_slot {
            let emitted = choose(r,faces,sides,op,ctx.index,ids,true,first+plan.through-n);
            if emitted != n { out.status = RESOURCE; }
        }
    }
    return out;
}
