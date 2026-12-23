// One label per input vertex and one output slot per directed crossing.
// Storage is already reserved for the complete retry. All offsets below
// are absolute within the job's PIECES * capacity words per binding.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import package::mesh::layout::INVALID;
import package::boolean::arrangement::PIECES;
import package::boolean::internal::boundary_pages::LIMIT;
import package::boolean::pair::{PairReport,Candidates};
import package::spatial::prepared::{Prepared,PreparedDesc,FaceFeatures,Nodes};
import package::geom::source::{SourceTriangle,Surface};
import package::boolean::classification::{INSIDE,OUTSIDE};
import nibe_gpu::geom::box::Box_3d_f32;
import package::geom::internal::dyadic::grid_point;
import nibe_gpu::spatial::bvh::{bvh_cursor,bvh_node_count};
import package::boolean::internal::box_walk::box_step;
import nibe_gpu::geom::predicates::{orient2d_grid,orient3d_grid};
import package::boolean::construction::{DIFFERENCE,INTERSECTION,REVERSE_DIFFERENCE};
import package::boolean::cuts::{Cuts,departing};
import package::geom::intersection::CUT_SEGMENT;
import package::boolean::corefine::RefinementReport;
import package::boolean::internal::stripe::stripe;

public alias Words=ptr<storage,array<u32>,read_write>;
public alias Scratch=ptr<storage,array<atomic<u32>>,read_write>;
public alias Positions=ptr<storage,array<vec4f>,read_write>;
public alias Features=ptr<storage,array<FaceFeatures>,read>;

// temp: 3N representative corners, N list heads, N cut rows, then one
// dense candidate ID per segment for pairing and seam checks.
// After that list, 3N parents fit even with a slot per candidate C.
// Preflight requires `3N + 4C <= PIECES*N` and `PIECES >= 43`, so
// `8N + C <= PIECES*N`. The grid uses 9N coordinates, 3N pending
// rays and 3N representatives before the mapping pass reclaims it.
// labels: 3N original IDs, then four words per candidate. For a segment
// the words are next A, next B, vertex 0 and vertex 1.
public struct Table {
    first:u32,
    head:u32,
    event:u32,
    segments:u32,
    count:u32,
    a:u32,
    b:u32,
}

public fn table(r:RefinementReport,surfaces:Prepared)->Table {
    let n=r.faces_a+r.faces_b;
    let start=r.base*PIECES;
    return Table(start,start+3u*n,start+3u*n,start+5u*n,n,
        (*surfaces)[r.job.a].capture.base,(*surfaces)[r.job.b].capture.base);
}

public fn source(t:Table,a:u32,row:u32)->u32 {
    return select(t.a+row,t.b+row-a,row>=a);
}

public fn inside_wanted(op:u32,b:bool)->bool {
    return op==INTERSECTION || (b && op==DIFFERENCE) || (!b && op==REVERSE_DIFFERENCE);
}

// The candidate pass has already proved that every source triangle fits
// the common dyadic frame. Cache it once in the future corner-ID table.
// After the rays finish, no grid entry is read again.
fn store_grid(grid:Words,start:u32,row:u32,face:SourceTriangle,units:vec3u) {
    let v=array(face.a,face.b,face.c);
    for(var j=0u;j<3u;j++){
        let p=bitcast<vec3u>(grid_point(v[j],units).xyz);
        let k=start+9u*row+3u*j;
        (*grid)[k]=p.x;
        (*grid)[k+1u]=p.y;
        (*grid)[k+2u]=p.z;
    }
}

fn point(grid:Words,k:u32)->vec3i {
    return bitcast<vec3i>(vec3u((*grid)[k],(*grid)[k+1u],(*grid)[k+2u]));
}

// Exactly orient the edge against p + (epsilon, epsilon^2) in XY. The
// coefficients in order are det, -dy, dx. Adjacent faces therefore
// agree on ties, including a ray through a projected vertex.
fn edge_sign(a:vec2i,b:vec2i,p:vec2i)->i32 {
    let s=orient2d_grid(a,b,p);
    if s!=0i {return s;}
    if a.y!=b.y {return select(-1i,1i,a.y>b.y);}
    return i32(b.x>a.x)-i32(b.x<a.x);
}

fn crossing(p:vec3i,a:vec3i,b:vec3i,c:vec3i)->i32 {
    let lo=min(a,min(b,c));
    let hi=max(a,max(b,c));
    if any(p.xy<lo.xy) || any(p>hi) {return 0i;}
    // XY is in the face bounds. The Z difference is needed only if
    // p.z is also in bounds. The pair pass proved both spans fit.
    let s=edge_sign(a.xy,b.xy,p.xy);
    if s==0i || edge_sign(b.xy,c.xy,p.xy)!=s || edge_sign(c.xy,a.xy,p.xy)!=s {return 0i;}
    if p.z<lo.z {return 1i;}
    let side=orient3d_grid(a,b,c,p);
    if side==0i {return -1i;}
    return i32(side!=s);
}

fn bounds(other:PreparedDesc,nodes:Nodes)->Box_3d_f32 {
    if other.tree.count==0u {return Box_3d_f32(vec3f(1.0),vec3f());}
    let root=(*nodes)[other.tree.offset];
    if other.tree.count==1u {return Box_3d_f32(root.left_low,root.left_high);}
    return Box_3d_f32(min(root.left_low,root.right_low),max(root.left_high,root.right_high));
}

// Map any of the six rays to +Z. A grid magnitude is at most 2^31-1.
fn frame(v:vec3i,axis:u32,negative:bool)->vec3i {
    var p=v;
    if axis==0u {p=v.yzx;}
    if axis==1u {p=v.zxy;}
    p.z=select(p.z,-p.z,negative);
    return p;
}

// A transverse pair has no original vertex on the other surface. A
// symbolic perturbation can break a ray tie without changing its side.
// Distances choose only the traversal axis. Every test stays exact.
fn probe(origin:vec3f,v:vec3i,extent:Box_3d_f32,other:PreparedDesc,nodes:Nodes,grid:Words,
         first:u32,budget:ptr<function,u32>)->u32 {
    let low=origin-extent.low;
    let high=extent.high-origin;
    let d=min(low,high);
    var axis=select(0u,1u,d.y<d.x);
    if d.z<d[axis] {axis=2u;}
    let negative=low[axis]<high[axis];
    var ray=Box_3d_f32(origin,origin);
    if negative {ray.low[axis]=extent.low[axis];}
    else {ray.high[axis]=extent.high[axis];}
    let p=frame(v,axis,negative);
    var q=bvh_cursor(other.tree);
    let n=bvh_node_count(other.tree.count);
    var parity=0u;
    for(var steps=0u;!q.done;steps++){
        if steps>=3u*n || q.index-other.tree.offset>=n || *budget==0u {return 0u;}
        (*budget)--;
        if !box_step(&q,(*nodes)[q.index],ray) {continue;}
        if q.id>=other.capture.faces {return 0u;}
        let k=first+9u*q.id;
        let hit=crossing(p,frame(point(grid,k),axis,negative),
            frame(point(grid,k+3u),axis,negative),frame(point(grid,k+6u),axis,negative));
        if hit<0i {return 0u;}
        parity^=u32(hit);
    }
    return select(OUTSIDE,INSIDE,parity!=0u);
}

fn corner(face:SourceTriangle,j:u32)->vec3f {
    return array(face.a,face.b,face.c)[j];
}

// Each cut endpoint is interior to exactly one source triangle. Its
// two incident segment records therefore share a list on that operand.
// The oriented intersection curve has one departing segment per key.
fn outgoing(cuts:Cuts,at:u32)->u32 {
    return departing((*cuts)[at].vertices[2].on_a);
}

fn partner(t:Table,a:u32,r:PairReport,k:u32,ids:Candidates,cuts:Cuts,
           temp:Scratch,labels:Words)->u32 {
    let at=r.base+k;
    let e=1u-outgoing(cuts,at);
    let v=(*cuts)[at].vertices[e];
    let side=u32(v.on_b==7u);
    let row=(*ids)[at][side]+side*a;
    var other=atomicLoad(&(*temp)[t.head+row]);
    var match_id=INVALID;
    for(var i=0u;other!=INVALID;i++){
        if i>=LIMIT || other>=r.count {return INVALID;}
        let m=r.base+other;
        let h=outgoing(cuts,m);
        if all((*cuts)[m].vertices[h].key==v.key) {
            // Both records occur together on this face. include_indexed
            // checks the exact rational equality when assembling the row.
            if match_id!=INVALID || other==k {return INVALID;}
            // The same edge pierces the same face from the reverse
            // direction. edge_crossing swaps the two integer products
            // and preserves their sum and denominator. Only this lane
            // writes the arriving slot. The departing slots are immutable.
            (*cuts)[at].vertices[3u+e].point.xyz[0].words=(*cuts)[m].vertices[3u+h].point.xyz[0].words;
            match_id=(*labels)[t.event+4u*other+2u+h];
        }
        other=(*labels)[t.event+4u*other+side];
    }
    return match_id;
}

public fn failed(bad:bool,ctx:WorkgroupContext)->bool {
    let errors=reduce_sum_u32(u32(bad),ctx);
    let missing=scratch_max_missing(ctx);
    return errors!=0u || missing!=0u;
}

// An untouched triangle lies on one side of the other solid. This is
// only used after excluding point, area and unsupported segment events.
// Link its corners to the least ID. A strict decrease prevents cycles,
// and atomicMin makes the forest independent of insertion order.
fn link_uncut(t:Table,a:u32,parents:u32,features:Features,temp:Scratch,lane:u32) {
    for(var i=lane;i<t.count;i+=WORKGROUP_SIZE){
        if atomicLoad(&(*temp)[t.head+i])!=INVALID {continue;}
        let face=source(t,a,i);
        let ids=(*features)[face].vertices+vec3u(select(0u,3u*a,i>=a));
        let low=min(ids.x,min(ids.y,ids.z));
        for(var j=0u;j<3u;j++){
            atomicMin(&(*temp)[parents+ids[j]],low);
        }
    }
}

// Partial contraction suffices. If the walk is long, classify this
// vertex independently. Only a self-parent can be read by other lanes.
fn representative(temp:Scratch,parents:u32,i:u32)->u32 {
    var v=i;
    for(var step=0u;step<12u;step++){
        let next=atomicLoad(&(*temp)[parents+v]);
        if next==v {return v;}
        v=next;
    }
    return i;
}

// Preflight has checked the allocation, epochs and operation. Return
// INVALID on any conflict. No topology or output counts are published.
public fn vertices(t:Table,r:RefinementReport,p:PairReport,surfaces:Prepared,
        triangles:Surface,features:Features,nodes:Nodes,ids:Candidates,cuts:Cuts,
        temp:Scratch,labels:Words,grid:Words,positions:Positions,begin:u32,cap:u32,op:u32,
        ctx:WorkgroupContext)->u32 {
    let lane=ctx.index;
    let a=r.faces_a;
    let orig=3u*t.count;
    let parents=t.segments+p.count;
    for(var i=lane;i<4u*t.count;i+=WORKGROUP_SIZE){
        atomicStore(&(*temp)[t.first+i],INVALID);
        if i<orig {atomicStore(&(*temp)[parents+i],i);}
    }
    storageBarrier();
    var bad=false;
    for(var i=lane;i<t.count;i+=WORKGROUP_SIZE){
        let face=source(t,a,i);
        let f=(*features)[face];
        store_grid(grid,t.first,i,(*triangles)[face],p.units);
        let offset=select(0u,3u*a,i>=a);
        let bound=3u*select(a,r.faces_b,i>=a);
        for(var j=0u;j<3u;j++){
            let id=f.vertices[j];
            if id>=bound {bad=true;continue;}
            atomicMin(&(*temp)[t.first+offset+id],3u*i+j);
        }
    }
    // Assign each crossing a stable ordinal, before selection. Reuse
    // the dense ID list wherever processing the endpoints is expensive.
    let candidates=stripe(lane,p.count);
    var hits=0u;
    for(var k=candidates.first;k<candidates.end;k+=candidates.step){
        hits+=u32((*cuts)[p.base+k].count!=0u);
    }
    let offsets=inclusive_scan_sum_total(hits,ctx);
    if failed(bad || offsets.total!=p.segments || offsets.total>cap,ctx) {return INVALID;}
    var next=offsets.through-hits;
    for(var k=candidates.first;k<candidates.end;k+=candidates.step){
        if (*cuts)[p.base+k].count!=0u {
            atomicStore(&(*temp)[t.segments+next],k);
            next++;
        }
    }
    storageBarrier();
    for(var j=lane;j<p.segments;j+=WORKGROUP_SIZE){
        let k=atomicLoad(&(*temp)[t.segments+j]);
        let at=p.base+k;
        if (*cuts)[at].kind!=CUT_SEGMENT || (*cuts)[at].count!=2u ||
           (*cuts)[at].coplanar!=0u || (*cuts)[at].vertices[2].on_a<1u ||
           (*cuts)[at].vertices[2].on_a>2u {bad=true;continue;}
        let pair=(*ids)[at];
        for(var j=0u;j<2u;j++){
            let v=(*cuts)[at].vertices[j];
            let b=vec2u(countOneBits(v.on_a),countOneBits(v.on_b));
            if !((b.x==2u && v.on_b==7u)||(b.y==2u && v.on_a==7u)) {bad=true;}
            (*labels)[t.event+4u*k+j]=atomicExchange(&(*temp)[t.head+pair[j]+j*a],k);
        }
    }
    storageBarrier();
    if failed(bad,ctx) {return INVALID;}
    link_uncut(t,a,parents,features,temp,lane);
    storageBarrier();
    let left=(*surfaces)[r.job.a];
    let right=(*surfaces)[r.job.b];
    let box_a=bounds(left,nodes);
    let box_b=bounds(right,nodes);
    // Compact only vertices inside the opposite bounds. The otherwise
    // unused tail of the grid holds at most 3N query IDs.
    let pending=t.first+9u*t.count;
    let roots=pending+orig;
    var rays=0u;
    for(var i=lane;i<orig;i+=WORKGROUP_SIZE){
        let root=representative(temp,parents,i);
        (*grid)[roots+i]=root;
        (*labels)[t.first+i]=INVALID;
        if root!=i {continue;}
        let owner=atomicLoad(&(*temp)[t.first+i]);
        if owner==INVALID {continue;}
        let f=owner/3u;
        var extent=box_a;
        if f<a {extent=box_b;}
        let v=corner((*triangles)[source(t,a,f)],owner%3u);
        if any(v<extent.low) || any(v>extent.high) {
            if !inside_wanted(op,f>=a) {(*labels)[t.first+i]=owner;}
        } else {
            // No valid corner has index orig.
            (*labels)[t.first+i]=orig;
            rays++;
        }
    }
    let span=inclusive_scan_sum_total(rays,ctx);
    if failed(span.total>orig,ctx) {return INVALID;}
    var cursor=span.through-rays;
    for(var i=lane;i<orig;i+=WORKGROUP_SIZE){
        if (*labels)[t.first+i]==orig {
            (*grid)[pending+cursor]=i;
            cursor++;
        }
    }
    storageBarrier();
    var budget=262144u;
    for(var j=lane;j<span.total;j+=WORKGROUP_SIZE){
        let i=(*grid)[pending+j];
        let owner=atomicLoad(&(*temp)[t.first+i]);
        let f=owner/3u;
        let origin=corner((*triangles)[source(t,a,f)],owner%3u);
        let v=point(grid,t.first+3u*owner);
        var other=left;
        var extent=box_a;
        if f<a {other=right;extent=box_b;}
        let side=probe(origin,v,extent,other,nodes,grid,t.first+select(0u,9u*a,f<a),&budget);
        if side!=INSIDE && side!=OUTSIDE {bad=true;continue;}
        (*labels)[t.first+i]=select(INVALID,owner,(side==INSIDE)==inside_wanted(op,f>=a));
    }
    storageBarrier();
    // Copy only the selection decision. Each surviving input vertex
    // keeps its own corner, position and place in the output ordering.
    for(var i=lane;i<orig;i+=WORKGROUP_SIZE){
        let root=(*grid)[roots+i];
        if root!=i && (*labels)[t.first+root]!=INVALID {
            (*labels)[t.first+i]=atomicLoad(&(*temp)[t.first+i]);
        }
    }
    storageBarrier();
    let rows=stripe(lane,orig);
    var total=0u;
    for(var i=rows.first;i<rows.end;i+=rows.step){
        total+=u32((*labels)[t.first+i]!=INVALID);
    }
    let plan=inclusive_scan_sum_total(total,ctx);
    let nv=plan.total+p.segments;
    if failed(bad || nv>cap,ctx) {return INVALID;}
    var id=plan.through-total;
    for(var i=rows.first;i<rows.end;i+=rows.step){
        let owner=(*labels)[t.first+i];
        if owner==INVALID {continue;}
        let tri=(*triangles)[source(t,a,owner/3u)];
        (*positions)[begin+id]=vec4f(corner(tri,owner%3u),1.0);
        (*labels)[t.first+i]=id;
        id++;
    }
    for(var j=lane;j<p.segments;j+=WORKGROUP_SIZE){
        let k=atomicLoad(&(*temp)[t.segments+j]);
        let at=p.base+k;
        let e=outgoing(cuts,at);
        let cached=(*cuts)[at].vertices[3u+e].point.xyz[0].words;
        if cached.w!=1u {bad=true;}
        (*labels)[t.event+4u*k+2u+e]=plan.total+j;
        (*positions)[begin+plan.total+j]=vec4f(bitcast<vec3f>(cached.xyz),1.0);
    }
    storageBarrier();
    for(var j=lane;j<p.segments;j+=WORKGROUP_SIZE){
        let k=atomicLoad(&(*temp)[t.segments+j]);
        let at=p.base+k;
        let other=partner(t,a,p,k,ids,cuts,temp,labels);
        if other>=nv {bad=true;}
        // Only read departing entries while populating incoming entries.
        (*labels)[t.event+4u*k+3u-outgoing(cuts,at)]=other;
    }
    storageBarrier();
    if failed(bad || id!=plan.through,ctx) {return INVALID;}
    return nv;
}
