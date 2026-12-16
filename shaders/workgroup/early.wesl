// One Fast selection from transverse cut cells.
// Union only original vertices on uncut faces. Cut faces already
// have all their original boundary intervals labelled.
import workgroup::context::{WorkgroupContext,WORKGROUP_SIZE};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import super::classification::{CLASSIFIED,ClassificationReport,Sides,INSIDE,OUTSIDE};
import super::split_face::{Splits,corner_key};
@if(one_shot && !bench_cells)
import super::boundary_pages::{SPILLED,PER_PAGE,PAGE_SHIFT,page_row};
import super::arrangement::PIECES;
import super::corefine::{RefinementReport,SELECTED_CELLS};
import super::layout::{INVALID,attribute_rows_fit};
import super::construction::{INTERSECTION,DIFFERENCE,REVERSE_DIFFERENCE};
import super::prepared::{Prepared,Nodes};
import super::source::Surface;
import super::pair::PairReport;
@if(one_shot || bench_unseeded)
import super::component_probe::{Budget,probe,separated,clearance};
@if(one_shot || bench_one_seams)
import super::pair::Candidates;
@if(one_shot || bench_one_seams)
import super::cuts::Cuts;
@if(one_shot || bench_one_seams)
import super::intersection::CUT_SEGMENT;
@if(one_shot || bench_one_seams)
import super::fragment::piece_id;
@if(one_shot || bench_one_seams)
import super::verify_split::selected_crossing;
alias Scratch = ptr<storage,array<atomic<u32>>,read_write>;

@if((bench_gap_labels || bench_no_queries || bench_no_tests || bench_short_clearance) && !bench_unseeded)
const_assert false;

@if((bench_row_sides && (!bench_first_only || !fused_boolean)) || (bench_row_sizes && !bench_row_sides))
const_assert false;

@if(bench_row_sizes)
const_assert PIECES < 64u;

// Parents strictly decrease. The compare-exchange on an observed
// root alone allows other lanes to link it concurrently. Any failure
// to converge invalidates this attempt and requires a fresh full split.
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
// votes. Each slot is disjoint from every other pair. Components
// with no seam seeds need separate probes or a full rebuild.
@if((one_shot || bench_first_only) && fused_boolean)
public fn mark_originals(r: RefinementReport, faces: Splits, temp: Scratch, sides: Sides,
        op: u32, surfaces:Prepared, triangles:Surface, nodes:Nodes, cuts:PairReport,
        ctx: WorkgroupContext) -> ClassificationReport {
    var c: ClassificationReport;
    c.job = r.job;
    c.capacity = r.capacity;
    c.base = r.base;
    c.status = 2u;
    var n = 0u;
    // Jobs can be on different attempts concurrently. A retry uses
    // PIECES words per source row. Even a six-word direct attempt
    // must start inside that same job's full allocation.
    @if(one_shot) let temp_stride=PIECES;
    @if(!one_shot) let temp_stride=6u;
    @if(bench_row_sides) let side_stride=1u;
    @if(!bench_row_sides) let side_stride=PIECES;
    @if(one_shot) let expected = op;
    @if(!one_shot) let expected = 0x53454c00u | op;
    if r.status == SELECTED_CELLS && r.reserved == expected && r.faces_a <= 65536u && r.faces_b <= 65536u &&
            r.faces_a+r.faces_b <= r.capacity && op >= 1u && op <= 4u &&
            attribute_rows_fit(r.base,r.faces_a+r.faces_b,
                min(arrayLength(faces), min(arrayLength(temp)/temp_stride, arrayLength(sides)/side_stride))) {
        n = r.faces_a+r.faces_b;
    }
    let rows=n;
    @if(one_shot || bench_gap_labels)
    if n!=0u && cuts.segments==0u && cuts.points==0u && cuts.areas==0u &&
            separated((*surfaces)[r.job.a],(*surfaces)[r.job.b],nodes){
        // Every original is outside the other solid. Bypass all
        // unions only on a strict whole-surface gap. Never infer
        // this from an empty intersection curve.
        n=0u;
    }
    let base = temp_stride*r.base;
    let votes = base+3u*n;
    let lane = ctx.index;
    var bad = 0u;
    @if(one_shot || bench_gap_labels) if rows!=n {
        for(var i=lane;i<rows;i+=WORKGROUP_SIZE){
            let row=r.base+i;
            if keys(r,i,faces).x==INVALID || (*faces)[row].reserved!=0u ||
                    (*faces)[row].vertices!=3u || (*faces)[row].count!=1u {
                bad=1u;
                continue;
            }
            @if(bench_row_sizes) { (*sides)[row]=OUTSIDE | 4u; }
            @if(!bench_row_sizes) { (*sides)[row*side_stride]=OUTSIDE; }
        }
    }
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
    @if(one_shot || bench_unseeded) {
        // The low two bits contain all votes. Only roots without
        // votes ever receive a face. All candidates propose a real
        // untouched face on the same component. Pick the last.
        var budget=Budget(262144u,262144u,0u);
        @if(bench_no_queries) {budget.visits=0u;}
        @if(bench_no_tests) {budget.tests=0u;}
        let tests=budget.tests;
        @if(!bench_short_clearance) var comparisons=262144u;
        @if(bench_short_clearance) var comparisons=select(0u,n-1u,n>0u);
        for (var i=lane;i<n;i+=WORKGROUP_SIZE) {
            if (*faces)[r.base+i].reserved!=0u {continue;}
            let ids=keys(r,i,faces);
            if ids.x==INVALID {bad=1u;continue;}
            let v=root(temp,base,ids.x);
            if v==INVALID {bad=1u;continue;}
            if (atomicLoad(&(*temp)[votes+v])&3u)==0u{
                // An untouched face must stay away from any moving
                // boundary on either operand. Pay this conservative
                // test only for unseeded components of mixed jobs.
                if cuts.points!=0u || cuts.areas!=0u ||
                        (cuts.segments!=0u && !clearance(faces,r.base,i,n,&comparisons)) {
                    bad=1u;
                    continue;
                }
                atomicMax(&(*temp)[votes+v],(i+1u)<<2u);
            }
        }
        storageBarrier();
        for(var v=lane;v<3u*n;v+=WORKGROUP_SIZE){
            let packed=atomicLoad(&(*temp)[votes+v]);
            if packed<4u {continue;}
            let i=(packed>>2u)-1u;
            if i>=n {bad=1u;continue;}
            let b=i>=r.faces_a;
            let local=select(i,i-r.faces_a,b);
            let owner=(*surfaces)[select(r.job.a,r.job.b,b)];
            let other=(*surfaces)[select(r.job.b,r.job.a,b)];
            let side=probe((*triangles)[owner.capture.base+local],other,nodes,triangles,&budget);
            if side==0u {bad=1u;continue;}
            let want=op==INTERSECTION || (op==DIFFERENCE && b) || (op==REVERSE_DIFFERENCE && !b);
            atomicStore(&(*temp)[votes+v],1u+u32((side==INSIDE)==want));
        }
        storageBarrier();
        c.queries=reduce_sum_u32(budget.queries,ctx);
        c.tests=reduce_sum_u32(tests-budget.tests,ctx);
    }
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
    if rows != 0u && failed == 0u && missing == 0u {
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

// Only the retained half of each transverse seam is available.
// Look for exactly one marked edge with the two construction keys.
// Return its piece, corner IDs in cut order, and direction.
@if(one_shot || bench_one_seams)
fn halfedge(faces:Splits, source:u32, key_a:vec2u, key_b:vec2u) -> vec4u {
    var found=vec4u(INVALID);
    @if(one_shot && !bench_cells) let spill=(*faces)[source].status==SPILLED;
    for (var i=0u;i<(*faces)[source].count;i++){
        var row=source;
        var local=i;
        var page=0u;
        @if(one_shot && !bench_cells) if spill {
            page=(i/PER_PAGE+1u)<<PAGE_SHIFT;
            row=page_row(faces,source,page);
            local=i%PER_PAGE;
        }
        let t=(*faces)[row].pieces[local];
        var bits=t.w & 7u;
        while bits!=0u {
            let k=firstTrailingBit(bits);
            bits&=bits-1u;
            let x=t[k];
            let y=t[(k+1u)%3u];
            let a=corner_key((*faces)[row].corners[x]);
            let b=corner_key((*faces)[row].corners[y]);
            let forward=all(a==key_a) && all(b==key_b);
            if !forward && !(all(a==key_b) && all(b==key_a)) {continue;}
            if found.x!=INVALID {return vec4u(INVALID);}
            found=vec4u(page|local,select(y,x,forward),select(x,y,forward),u32(forward));
        }
    }
    return found;
}

// Exactly two retained incident pieces, one on either operand.
// Compare on the original grid and after rounding. This is weaker
// than linking both halves and never authorizes a complete pair.
@if(one_shot || bench_one_seams)
public fn seam_ok(r:RefinementReport, faces:Splits, ids:Candidates, cuts:Cuts, at:u32, op:u32)->bool {
    let job=(*ids)[at];
    if job.x>=r.faces_a || job.y>=r.faces_b {return false;}
    let a=r.base+job.x;
    let b=r.base+r.faces_a+job.y;
    var first=(*cuts)[at].vertices[0].key;
    let last=(*cuts)[at].vertices[1].key;
    var direction=(*cuts)[at].vertices[2].on_a;
    @if(bench_one_fault) if r.base!=0u {
        // An absent key, distinct from either real endpoint. Exercise
        // the halfedge lookup rather than the zero-length check.
        if op==INTERSECTION {first=vec2u(INVALID);}
        if op==DIFFERENCE {direction=3u-direction;}
    }
    if all(first==last) || direction<1u || direction>2u {return false;}
    let left=halfedge(faces,a,first,last);
    let right=halfedge(faces,b,first,last);
    if left.x==INVALID || right.x==INVALID {return false;}
    let inside=direction==2u;
    if (left.w!=0u)!=(inside==(op==INTERSECTION || op==REVERSE_DIFFERENCE)) ||
        (right.w!=0u)!=(!inside==(op==INTERSECTION || op==DIFFERENCE)) {return false;}
    var left_row=a;
    var right_row=b;
    @if(one_shot && !bench_cells) {
        left_row=page_row(faces,a,left.x);
        right_row=page_row(faces,b,right.x);
    }
    var start=(*faces)[left_row].corners[left.y].position;
    let end=(*faces)[left_row].corners[left.z].position;
    // Both boxes lie in [0,3]. Keep the edge nondegenerate and
    // force its first endpoint to disagree across operands.
    @if(bench_one_fault) if r.base!=0u && op==REVERSE_DIFFERENCE {start.x+=8.0;}
    if all(start==end) || any(start!=(*faces)[right_row].corners[right.y].position) ||
        any(end!=(*faces)[right_row].corners[right.z].position) {return false;}
    let axis=select(select(2u,1u,start.y!=end.y),0u,start.x!=end.x);
    return selected_crossing(r,faces,piece_id(job.x,left.x),piece_id(r.faces_a+job.y,right.x),axis);
}

@if(one_shot || bench_one_seams)
public fn check_seams(r:RefinementReport, faces:Splits, ids:Candidates, cuts:Cuts, pair:PairReport,
        op:u32, ctx:WorkgroupContext) -> bool {
    var bad=0u;
    var visits=262144u;
    if r.status==SELECTED_CELLS {
        for(var i=ctx.index; i<pair.count; i+=WORKGROUP_SIZE){
            let at=pair.base+i;
            if (*cuts)[at].count==0u {continue;}
            if (*cuts)[at].kind!=CUT_SEGMENT || (*cuts)[at].count!=2u ||
                    (*cuts)[at].coplanar!=0u || visits<2u*PIECES {
                bad=1u;
                break;
            }
            visits-=2u*PIECES;
            if !seam_ok(r,faces,ids,cuts,at,op){bad=1u;break;}
        }
    }
    return reduce_sum_u32(bad,ctx)==0u;
}
