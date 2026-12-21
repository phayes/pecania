// A failed ranked row may still have a triangulation with usable
// projection frames. Search only that row, leaving its boundary and
// stored coordinates untouched. No new vertex or shared scratch.
import package::boolean::arrangement::{Patch,TurnGrid,Pieces,VERTICES};
import package::boolean::internal::cut_paths::{Cell,turn,append,next_ring,write_pieces};
import package::geom::source::{source_triangle,HIT};
import package::boolean::split_face::FaceSplit;
import package::boolean::internal::splitter::{child_turn,predicate_triangle};

// Test triangles in the cyclic order write_pieces will actually store.
// Each candidate must have positive exact turn before rounding, preserve
// its orientation on the stored grid and pass the f32 frame test
// unless a final retry has deferred projection quality.
fn pivot(p:ptr<function,Patch>,grid:ptr<function,TurnGrid>,face:ptr<function,FaceSplit>,
         cell:ptr<function,Cell>,u:u32,v:u32,choices:u32,defer:bool)->u32 {
    let i=(*cell).ring[u];
    let k=(*cell).ring[v];
    var bits=choices;
    while bits!=0u {
        let mid=firstTrailingBit(bits);
        bits&=bits-1u;
        let j=(*cell).ring[mid];
        if turn(p,grid,cell,i,j,k)<=0i {continue;}
        let a=min(i,min(j,k));
        let b=select(select(i,k,a==j),j,a==i);
        let c=i+j+k-a-b;
        let pa=(*face).corners[a].position;
        let pb=(*face).corners[b].position;
        let pc=(*face).corners[c].position;
        var child=source_triangle(pa,pb,pc);
        if defer && child.kind!=HIT {child=predicate_triangle(pa,pb,pc);}
        if child.kind==HIT && child_turn(child,(*cell).axis)==(*cell).sign {return mid;}
    }
    // A pivot strictly between u and v is never zero.
    return 0u;
}

// The interval [u,v] is feasible if [u,m] and [m,v] are feasible and
// (u,m,v) is a valid triangle. Store just the reachable ends and starts
// as bitsets. Recompute the winning splits during emission to avoid a
// private VERTICES by VERTICES table in each lane.
fn repair_ring(p:ptr<function,Patch>,grid:ptr<function,TurnGrid>,
        face:ptr<function,FaceSplit>,cell:ptr<function,Cell>,size:u32,defer:bool)->bool {
    var ends:array<u32,VERTICES>;
    var starts:array<u32,VERTICES>;
    for(var v=1u;v<size;v++){
        ends[v-1u]|=1u<<v;
        starts[v]=1u<<(v-1u);
        var u=v-1u;
        while u>0u {
            u--;
            let choices=ends[u]&starts[v];
            if choices!=0u && pivot(p,grid,face,cell,u,v,choices,defer)!=0u {
                ends[u]|=1u<<v;
                starts[v]|=1u<<u;
            }
        }
    }
    if (ends[0]&(1u<<(size-1u)))==0u {return false;}
    // Pending intervals have disjoint interiors. Each entry accounts
    // for at least one triangle, so at most size - 2 are ever live.
    var pending:array<vec2u,VERTICES>;
    pending[0]=vec2u(0u,size-1u);
    var count=1u;
    while count>0u {
        count--;
        let uv=pending[count];
        let m=pivot(p,grid,face,cell,uv.x,uv.y,ends[uv.x]&starts[uv.y],defer);
        if m==0u || !append(cell,(*cell).ring[uv.x],(*cell).ring[m],(*cell).ring[uv.y]) {
            return false;
        }
        if m>uv.x+1u {pending[count]=vec2u(uv.x,m);count++;}
        if uv.y>m+1u {pending[count]=vec2u(m,uv.y);count++;}
    }
    return true;
}

public fn retry(p:ptr<function,Patch>,grid:ptr<function,TurnGrid>,
        face:ptr<function,FaceSplit>,axis:u32,sign:i32,live:u32,starts:u32,
        pieces:ptr<function,Pieces>,defer:bool)->bool {
    var cell:Cell;
    cell.axis=axis;
    cell.sign=sign;
    var remaining=live;
    while remaining!=0u {
        let size=next_ring(p,&cell,&remaining,starts);
        if size<3u || !repair_ring(p,grid,face,&cell,size,defer) {return false;}
    }
    if cell.count!=(*pieces).count {return false;}
    write_pieces(p,&cell,pieces);
    return (*pieces).count==cell.count;
}
