// Assemble just the selected boundary of each source triangle, directly
// from directed seam segments and the selected intervals of its edges.
import package::boolean::internal::boundary_vertices::{Table,Words,Scratch,inside_wanted,source,Features};
import package::boolean::arrangement::{Patch,TurnGrid,CutIndex,Pieces,VERTICES,PIECES,include_indexed};
import package::mesh::layout::INVALID;
import package::boolean::internal::cut_paths::fill_selected;
import package::boolean::internal::boundary_repair::retry;
import package::boolean::internal::boundary_holes::with_holes;
import package::boolean::pair::PairReport;
import package::geom::contact::grid_face;
import package::boolean::cuts::Cuts;
import package::geom::source::Surface;
import package::geom::rational::grid_corner;
import package::boolean::split_face::{FaceSplit,Splits,SPLIT_OK};
import package::boolean::internal::splitter::{store_original,materialize,turn_grid,orientation,checked_cells};

fn connect(p:ptr<function,Patch>,i:u32,j:u32)->bool {
    if i==j || (*p).selected[i]!=0u {return false;}
    (*p).selected[i]=1u<<j;
    return true;
}

// The dominant stored coordinate is monotone on an exact edge. A tie
// after rounding or a crossing at an endpoint goes to the full splitter.
// Zero starts is valid only on a retained island. Use INVALID for a
// failed walk. A crossing toggles ownership, so not every bit can start
// a retained parent interval, even on a full 32-corner row.
fn intervals(p:ptr<function,Patch>,out:ptr<function,FaceSplit>,keep:u32)->u32 {
    var starts=0u;
    for(var i=0u;i<3u;i++){
        let j=(i+1u)%3u;
        let mask=(1u<<i)|(1u<<j);
        let u=(*out).corners[i].position;
        let v=(*out).corners[j].position;
        let span=abs(v-u);
        var axis=select(0u,1u,span.y>span.x);
        if span.z>span[axis] {axis=2u;}
        let direction=select(-1.0,1.0,v[axis]>u[axis]);
        var pending=0u;
        for(var k=3u;k<(*p).n;k++){
            if (*p).masks[k]==mask {pending|=1u<<k;}
        }
        var a=i;
        var live=(keep&(1u<<i))!=0u;
        loop {
            var b=j;
            var min_value=direction*v[axis];
            var bits=pending;
            while bits!=0u {
                let k=firstTrailingBit(bits);
                bits&=bits-1u;
                let value=direction*(*out).corners[k].position[axis];
                if value<min_value {b=k;min_value=value;}
            }
            if min_value<=direction*(*out).corners[a].position[axis] {return INVALID;}
            if live {
                if !connect(p,a,b) {return INVALID;}
                starts|=1u<<a;
            }
            if b==j {break;}
            pending&=~(1u<<b);
            live=!live;
            a=b;
        }
        if pending!=0u || live!=((keep&(1u<<j))!=0u) {return INVALID;}
    }
    return starts;
}

// The list is built in parallel. Restore candidate order so tied ears,
// donor corners and the first rational representation are reproducible.
fn cut_face(p:ptr<function,Patch>,first:u32,side:u32,t:Table,pair:PairReport,
            cuts:Cuts,labels:Words,mapping:Words,slot:u32,op:u32)->bool {
    var list:array<u32,VERTICES>;
    var count=0u;
    var k=first;
    while k!=INVALID {
        if count>=VERTICES || k>=pair.count {return false;}
        var i=count;
        while i>0u && list[i-1u]>k {
            list[i]=list[i-1u];
            i--;
        }
        list[i]=k;
        count++;
        k=(*labels)[t.event+4u*k+side];
    }
    var lookup:CutIndex;
    for(var i=0u;i<count;i++){
        let at=pair.base+list[i];
        var ends=vec2u();
        for(var e=0u;e<2u;e++){
            let v=(*cuts)[at].vertices[e];
            let n=(*p).n;
            let local=include_indexed(p,v.key,select(v.on_a,v.on_b,side!=0u),v.point,&lookup);
            if local<3u || local>=VERTICES {return false;}
            let id=(*labels)[t.event+4u*list[i]+2u+e];
            if local==n {
                (*p).endpoint[local]=2u*list[i]+1u+e;
                (*mapping)[slot+local]=id;
            } else if (*mapping)[slot+local]!=id {return false;}
            ends[e]=local;
        }
        let inside=((*cuts)[at].vertices[2].on_a==2u)!=(side==1u);
        let forward=inside==inside_wanted(op,side!=0u);
        let a=select(ends.y,ends.x,forward);
        let b=select(ends.x,ends.y,forward);
        if ((*p).required[a]&(1u<<b))!=0u || !connect(p,a,b) {return false;}
        (*p).required[a]|=1u<<b;
        (*p).required[b]|=1u<<a;
    }
    return true;
}

// Set original IDs for every face, before the cut rows are compacted.
public fn originals(t:Table,faces_a:u32,i:u32,row:u32,cut:bool,weights:bool,
        triangles:Surface,features:Features,labels:Words,mapping:Words,faces:Splits)->bool {
    let index=source(t,faces_a,i);
    let f=(*features)[index];
    let side=u32(i>=faces_a);
    let slot=row*PIECES;
    var keep=0u;
    for(var j=0u;j<3u;j++){
        let v=(*labels)[t.first+3u*side*faces_a+f.vertices[j]];
        (*mapping)[slot+j]=v;
        if v!=INVALID {keep|=1u<<j;}
    }
    if cut {return true;}
    if keep==0u {
        (*faces)[row].count=0u;
        return true;
    }
    if keep!=7u {return false;}
    // Candidate generation proved the grid conversion. The vertex pass
    // checked all three feature IDs against the smaller per-mesh bound.
    store_original(side,(*triangles)[index],f,faces,row,weights);
    return true;
}

public fn build_row(t:Table,pair:PairReport,faces_a:u32,i:u32,row:u32,op:u32,weights:bool,
       triangles:Surface,features:Features,cuts:Cuts,temp:Scratch,labels:Words,
       mapping:Words,faces:Splits)->bool {
    let index=source(t,faces_a,i);
    let f=(*features)[index];
    let side=u32(i>=faces_a);
    let slot=row*PIECES;
    var keep=0u;
    for(var j=0u;j<3u;j++){
        if (*mapping)[slot+j]!=INVALID {keep|=1u<<j;}
    }
    let first=atomicLoad(&(*temp)[t.head+i]);
    let tri=(*triangles)[index];
    let grid=grid_face(tri,pair.units);
    if !grid.ok {return false;}
    var p:Patch;
    p.n=3u;
    for(var j=0u;j<3u;j++){
        p.key[j]=vec2u(INVALID);
        p.key[j][side]=f.vertices[j];
        p.exact[j]=grid_corner(grid.p[j]);
        p.masks[j]=1u<<j;
    }
    if !cut_face(&p,first,side,t,pair,cuts,labels,mapping,slot,op) {return false;}
    var out:FaceSplit;
    if materialize(&out,&p,pair.units,tri,cuts,pair.base,side,true,weights)!=SPLIT_OK {return false;}
    out.vertices=p.n;
    let starts=intervals(&p,&out,keep);
    if starts==INVALID {return false;}
    let live=(0xffffffffu>>(32u-p.n)) & (keep|0xfffffff8u);
    let area=abs(tri.area);
    var axis=select(0u,1u,area.y>area.x);
    if area.z>area[axis] {axis=2u;}
    let sign=orientation(grid,axis);
    if sign==0i {return false;}
    var turns:TurnGrid;
    turn_grid(&out,axis,&turns);
    var pieces:Pieces;
    if !fill_selected(&p,&turns,axis,sign,live,starts,&pieces) {
        if !with_holes(&p,&turns,&out,axis,sign) {return false;}
    } else if !checked_cells(&out,&pieces,axis,sign,false) {
        // Keep the ranked pieces intact if even one ring cannot be
        // repaired. Interpolation used the validated parent above.
        // The child only needs to preserve its stored orientation.
        let repaired=retry(&p,&turns,&out,axis,sign,live,starts,&pieces,false);
        if !checked_cells(&out,&pieces,axis,sign,!repaired) {
            // A wrong stored turn still needs a different diagonal.
            // Search again with the projection guard deferred.
            if !retry(&p,&turns,&out,axis,sign,live,starts,&pieces,true) ||
               !checked_cells(&out,&pieces,axis,sign,true) {return false;}
        }
    }
    out.status=SPLIT_OK;
    (*faces)[row]=out;
    return true;
}
