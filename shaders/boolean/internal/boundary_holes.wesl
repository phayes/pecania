// A hole cannot be filled independently of its enclosing component.
// Keep the constrained subdivision local to this source face. Consume
// the directed boundary of the selected domain, including inner rings.
// This avoids introducing bridge vertices or classifying discarded faces.
import package::boolean::arrangement::{Patch,TurnGrid,Graph,Pieces,VERTICES,arrange_grid,repair,emit};
import package::boolean::split_face::FaceSplit;
import package::boolean::internal::splitter::checked_cells;
import package::mesh::layout::INVALID;

fn retain(p:ptr<function,Patch>,all_cells:ptr<function,Pieces>,kept:ptr<function,Pieces>)->bool {
    var front=(*p).selected;
    // Each step removes the triangle on the material side of a directed
    // frontier edge. Cancel its other boundary edges or expose a reverse
    // edge for the next cell. A cut must never become a new frontier.
    for(var sweep=0u;sweep<(*all_cells).count;sweep++){
        var changed=false;
        for(var i=0u;i<(*all_cells).count;i++){
            let t=(*all_cells).triangles[i];
            if t.w==INVALID {continue;}
            if (((front[t.x]>>t.y) | (front[t.y]>>t.z) | (front[t.z]>>t.x))&1u)==0u {continue;}
            for(var k=0u;k<3u;k++){
                let a=t[k];
                let b=t[(k+1u)%3u];
                if (front[a]&(1u<<b))!=0u {
                    front[a]&=~(1u<<b);
                } else {
                    if (t.w&(1u<<k))!=0u || (front[b]&(1u<<a))!=0u {return false;}
                    front[b]|=1u<<a;
                }
            }
            (*kept).triangles[(*kept).count]=t;
            (*kept).count++;
            (*all_cells).triangles[i].w=INVALID;
            changed=true;
        }
        if !changed {break;}
    }
    for(var i=0u;i<(*p).n;i++){if front[i]!=0u {return false;}}
    return (*kept).count!=0u;
}

public fn with_holes(p:ptr<function,Patch>,grid:ptr<function,TurnGrid>,
        face:ptr<function,FaceSplit>,axis:u32,sign:i32)->bool {
    var graph:Graph;
    let count=arrange_grid(p,axis,&graph,grid);
    if count==0u {return false;}
    var xyz:array<vec3f,VERTICES>;
    for(var i=0u;i<(*p).n;i++){xyz[i]=(*face).corners[i].position;}
    repair(&graph,(*p).n,&xyz);
    var cells=emit(&graph,(*p).n,count);
    var kept:Pieces;
    return retain(p,&cells,&kept) && checked_cells(face,&kept,axis,sign,true);
}
