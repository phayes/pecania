// A one-operation alternative to per-child classification and post-hoc
// vertex hashing. The complete split owns all these buffers on retry.
import workgroup::context::{WorkgroupContext,WORKGROUP_SIZE};
@if(subgroups)
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_max_u32};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;
import package::boolean::internal::boundary_rows::{originals,build_row};
import package::boolean::internal::boundary_vertices::{Words,Scratch,Features,Positions,table,vertices,failed};
import package::boolean::arrangement::{VERTICES,PIECES};
import package::boolean::internal::boundary_pages::{SPILLED,PER_PAGE,PAGE_SHIFT};
import package::boolean::internal::boundary_overflow::{build as overflow,width,page_count};
@if(subgroups)
import package::boolean::internal::boundary_overflow::{cooperative,recover};
import package::boolean::fragment::Links;
import package::boolean::construction::{BooleanReport,Origins,INDEXED,DIFFERENCE,REVERSE_DIFFERENCE};
import package::boolean::selection::{Selection,JOINED};
import package::boolean::corefine::RefinementReport;
import package::boolean::fragment::{piece_id,REVERSED};
import package::mesh::layout::{INVALID,attribute_rows_fit};
import package::boolean::pair::{PairReport,Candidates};
import package::spatial::prepared::{Prepared,Nodes};
import package::geom::source::Surface;
import package::boolean::cuts::Cuts;
import package::boolean::split_face::Splits;
import package::boolean::internal::stripe::stripe;
import package::boolean::internal::early::seam_ok;
import package::boolean::internal::one_shot_topology::check_fans;

alias Counts=ptr<storage,array<vec2u>,read_write>;

// Caller has validated the source rows with corefine::start. All active
// outputs must fit their own slot. A short input sets up a complete retry
// before any writes to a neighboring job or provisional output counts.
public fn construct(index:u32,jobs:u32,r:RefinementReport,p:PairReport,
        surfaces:Prepared,triangles:Surface,features:Features,nodes:Nodes,
        ids:Candidates,cuts:Cuts,faces:Splits,links:Links,labels:Words,temp:Scratch,mapping:Words,
        selection:Selection,origins:Origins,scratch:Scratch,positions:Positions,
        indices:Words,counts:Counts,weights:bool,wide_rows:bool,ctx:WorkgroupContext)->BooleanReport {
    var mesh:BooleanReport;
    let cap=selection.capacity;
    let first=index*cap;
    let op=selection.operation;
    let n=r.faces_a+r.faces_b;
    let words=min(arrayLength(temp),min(arrayLength(labels),arrayLength(mapping)));
    let slots=min(arrayLength(scratch)/4u,min(arrayLength(positions),arrayLength(indices))/3u);
    if n==0u || cap==0u || cap>65536u || index>=arrayLength(counts) || arrayLength(origins)/jobs!=cap ||
       !attribute_rows_fit(first,cap,slots) || !attribute_rows_fit(r.base,n,words/PIECES) ||
       3u*n+4u*p.count>PIECES*n {return mesh;}
    let t=table(r,surfaces);
    let nv=vertices(t,r,p,surfaces,triangles,features,nodes,ids,cuts,temp,
                    labels,mapping,positions,3u*first,cap,op,ctx);
    if failed(nv==INVALID,ctx) {return mesh;}
    // Reuse the now dead source representative table for a prefix
    // allocation of dense rows. Only the job's unused suffix is eligible.
    // The width hint covers at most 4096 rows. Check larger jobs here.
    @if(subgroups) var team=false;
    @if(subgroups) var tasks=0u;
    @if(subgroups) var effort=0u;
    if wide_rows {
        var pages=0u;
        @if(subgroups) var dense=0u;
        var invalid=false;
        for(var i=ctx.index;i<n;i+=WORKGROUP_SIZE){
            let head=atomicLoad(&(*temp)[t.head+i]);
            var size=3u;
            if head!=INVALID {size=width(t,p,u32(i>=r.faces_a),head,cuts,labels);}
            if size==INVALID {invalid=true;}
            else if size>VERTICES {
                pages+=page_count(size);
                @if(subgroups) {dense++;effort=max(effort,size);}
            }
            atomicStore(&(*temp)[t.first+i],pages);
            atomicStore(&(*temp)[t.first+n+i],size);
        }
        let scan=inclusive_scan_sum_total(pages,ctx);
        let base=r.base+n;
        if failed(invalid || scan.total>r.capacity-n || !attribute_rows_fit(base,scan.total,
                  min(arrayLength(links),arrayLength(mapping)/PIECES)),ctx) {return mesh;}
        @if(subgroups) {
            // Only full 32-lane groups enter the cooperative pass. Rank
            // within a subgroup is independent of local invocation order.
            team=!failed(ctx.subgroup_size!=32u || ctx.num_subgroups*32u!=WORKGROUP_SIZE,ctx);
        }
        @if(subgroups) let list=inclusive_scan_sum_total(dense,ctx);
        @if(subgroups) var pos=list.through-dense;
        @if(subgroups) {
            // Broadcast the loop bounds through workgroup-uniform loads.
            // The per-lane scan result also includes a nonuniform prefix.
            tasks=reduce_sum_u32(dense,ctx);
            effort=2u*reduce_max_u32(effort,ctx);
        }
        for(var i=ctx.index;i<n;i+=WORKGROUP_SIZE){
            let size=atomicLoad(&(*temp)[t.first+n+i]);
            if size<=VERTICES {continue;}
            @if(subgroups) {
                atomicStore(&(*temp)[t.first+2u*n+pos],i);
                pos++;
            }
            let end=atomicLoad(&(*temp)[t.first+i]);
            atomicStore(&(*temp)[t.first+i],base+scan.through-pages+end-page_count(size));
        }
        storageBarrier();
    }
    // Pack the expensive work. A single cut in a wave of otherwise
    // untouched faces would serialize a whole polygon walk for that wave.
    var bad=false;
    var active_rows=0u;
    for(var i=ctx.index;i<n;i+=WORKGROUP_SIZE){
        let cut=atomicLoad(&(*temp)[t.head+i])!=INVALID;
        active_rows+=u32(cut);
        if !originals(t,r.faces_a,i,r.base+i,cut,weights,triangles,features,labels,mapping,faces) {
            bad=true;
        }
    }
    let queue=inclusive_scan_sum_total(active_rows,ctx);
    if failed(bad,ctx) {return mesh;}
    var cursor=queue.through-active_rows;
    for(var i=ctx.index;i<n;i+=WORKGROUP_SIZE){
        if atomicLoad(&(*temp)[t.head+i])!=INVALID {
            atomicStore(&(*temp)[t.head+n+cursor],i);
            cursor++;
        }
    }
    storageBarrier();
    for(var j=ctx.index;j<queue.total;j+=WORKGROUP_SIZE){
        let i=atomicLoad(&(*temp)[t.head+n+j]);
        if wide_rows {
            let size=atomicLoad(&(*temp)[t.first+n+i]);
            if size>VERTICES {
                let first_page=atomicLoad(&(*temp)[t.first+i]);
                if !overflow(t,p,r.faces_a,i,r.base+i,op,weights,triangles,features,
                        cuts,temp,labels,mapping,faces,links,first_page,size) {bad=true;break;}
                continue;
            }
        }
        if !build_row(t,p,r.faces_a,i,r.base+i,op,weights,triangles,features,
                      cuts,temp,labels,mapping,faces) {bad=true;break;}
    }
    storageBarrier();
    if failed(bad,ctx) {return mesh;}
    @if(subgroups) if wide_rows {
        if team {
            let lane=subgroupExclusiveAdd(1u);
            for(var base=0u;base<tasks;base+=WORKGROUP_SIZE/32u){
                let j=base+ctx.subgroup_id;
                // Padded groups may read the final immutable graph but
                // never write its output or publish its count.
                let i=atomicLoad(&(*temp)[t.first+2u*n+min(j,tasks-1u)]);
                cooperative(t,p,r.faces_a,i,r.base+i,triangles,cuts,temp,mapping,faces,links,
                            lane,effort,j<tasks);
            }
            storageBarrier();
        }
        for(var j=ctx.index;j<tasks;j+=WORKGROUP_SIZE){
            let i=atomicLoad(&(*temp)[t.first+2u*n+j]);
            if !recover(t,p,r.faces_a,i,r.base+i,triangles,cuts,temp,mapping,faces,links) {bad=true;}
        }
        storageBarrier();
        if failed(bad,ctx) {return mesh;}
    }
    // The dense list contains only checked transverse segments.
    var visits=262144u;
    for(var j=ctx.index;j<p.segments;j+=WORKGROUP_SIZE){
        let at=p.base+atomicLoad(&(*temp)[t.segments+j]);
        let pair=(*ids)[at];
        if pair.x>=r.faces_a || pair.y>=r.faces_b {bad=true;break;}
        let cost=(*faces)[r.base+pair.x].count+(*faces)[r.base+r.faces_a+pair.y].count;
        if visits<cost || !seam_ok(r,faces,ids,cuts,at,op) {bad=true;break;}
        visits-=cost;
    }
    let rows=stripe(ctx.index,n);
    var live=0u;
    for(var i=rows.first;i<rows.end;i+=rows.step){
        live+=(*faces)[r.base+i].count;
    }
    let plan=inclusive_scan_sum_total(live,ctx);
    if failed(bad || plan.total>cap || nv>plan.total,ctx) {return mesh;}
    var dst=first+plan.through-live;
    for(var i=rows.first;i<rows.end;i+=rows.step){
        let header=r.base+i;
        let flip=select(op==REVERSE_DIFFERENCE,op==DIFFERENCE,i>=r.faces_a);
        let spilled=wide_rows && (*faces)[header].status==SPILLED;
        for(var j=0u;j<(*faces)[header].count;j++){
            var row=header;
            var local_piece=j;
            var origin=piece_id(i,j);
            if spilled {
                row=header+(*faces)[header].pieces[0].x+j/PER_PAGE;
                local_piece=j%PER_PAGE;
                origin=piece_id(i,local_piece)|((1u+j/PER_PAGE)<<PAGE_SHIFT);
            }
            let tri=(*faces)[row].pieces[local_piece];
            (*origins)[dst]=origin|select(0u,REVERSED,flip);
            for(var k=0u;k<3u;k++){
                let local=tri[select(k,3u-k,k!=0u && flip)];
                let id=(*mapping)[row*PIECES+local];
                if id>=nv || any((*positions)[3u*first+id].xyz!=(*faces)[row].corners[local].position) {
                    bad=true;
                }
                (*indices)[3u*dst+k]=id;
            }
            dst++;
        }
    }
    storageBarrier();
    if failed(bad || dst!=first+plan.through,ctx) {return mesh;}
    mesh.job=p.job;
    mesh.operation=op;
    mesh.capacity=cap;
    mesh.status=INDEXED;
    mesh.faces=plan.total;
    mesh.vertices=nv;
    mesh.source_base=r.base;
    mesh.faces_a=r.faces_a;
    mesh.faces_b=r.faces_b;
    mesh.form=JOINED;
    let checked=check_fans(index,mesh,faces,origins,indices,scratch,counts,ctx);
    if ctx.index==0u && checked.status==INDEXED {
        (*counts)[index]=vec2u(nv,plan.total);
    }
    storageBarrier();
    return checked;
}
