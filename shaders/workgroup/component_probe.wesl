// Test only. Fill missing component labels on an immutable prepared
// operand. A component without votes contains no incident cut face.
// Classify on the original surface, before rounding and with zero
// cleanup. Any ambiguity or budget failure invalidates this selection.
import nibe_gpu::spatial::bvh::{bvh_overlap,bvh_overlap_step,bvh_node_count};
import super::prepared::{PreparedDesc,Nodes};
import super::projection::{SourceTriangle,HIT,Surface};
import super::contact::{grid_face,face_units,face_axis};
import super::orientation::{crosses_probe,axis_box};
import super::classification::{INSIDE,OUTSIDE};
import super::split_face::Splits;

public struct Budget {visits:u32,tests:u32,queries:u32}

public fn probe(source:SourceTriangle,other:PreparedDesc,nodes:Nodes,triangles:Surface,
                budget:ptr<function,Budget>)->u32 {
    (*budget).queries++;
    let g=grid_face(source,face_units(source));
    if source.kind!=HIT || !g.ok {return 0u;}
    let axis=face_axis(g.p[0],g.p[1],g.p[2]);
    var parity=0u;
    var q=bvh_overlap(other.tree,axis_box(source.a,axis));
    let n=bvh_node_count(other.tree.count);
    var steps=0u;
    while !q.cursor.done {
        if steps>=3u*n || q.cursor.index-other.tree.offset>=n || (*budget).visits==0u {return 0u;}
        (*budget).visits--;
        steps++;
        if !bvh_overlap_step(&q,(*nodes)[q.cursor.index]) {continue;}
        if q.id>=other.capture.faces || (*budget).tests==0u {return 0u;}
        (*budget).tests--;
        let b=(*triangles)[other.capture.base+q.id];
        if b.kind!=HIT {return 0u;}
        let crossing=crosses_probe(source,b,axis);
        if crossing<0i {return 0u;}
        parity^=u32(crossing);
    }
    return select(OUTSIDE,INSIDE,parity!=0u);
}

// Require a gap even after eight representable steps outward on
// each side. The exact-only trial has no motion permission. This
// rule is insufficient for callers that grant extra displacement.
fn ordered(v:vec3f)->vec3u {
    let bits=bitcast<vec3u>(v);
    let mag=bits&vec3u(0x7fffffffu);
    return select(vec3u(0x80000000u)+mag,vec3u(0x80000000u)-mag,(bits>>vec3u(31u))!=vec3u());
}

fn apart(high:vec3f,low:vec3f)->bool {
    let a=ordered(high);
    let b=ordered(low);
    return any((high<low)&((b-a)>vec3u(16u)));
}

public fn separated(a:PreparedDesc,b:PreparedDesc,nodes:Nodes)->bool {
    if a.tree.count<2u || b.tree.count<2u {return false;}
    let x=(*nodes)[a.tree.offset];
    let y=(*nodes)[b.tree.offset];
    return apart(max(x.left_high,x.right_high),min(y.left_low,y.right_low)) ||
           apart(max(y.left_high,y.right_high),min(x.left_low,x.right_low));
}

// Both the source triangle and its children lie in the box of
// their three original corners. A cut point is in the parent and
// rounding to the nearest representable coordinate is monotone.
// Keep the same extra margin as for the entire solid. Test every
// face of a disconnected shell, including faces other than the
// parity probe. If clearance is inconclusive decline the job.
public fn clearance(faces:Splits,base:u32,i:u32,n:u32,left:ptr<function,u32>)->bool {
    if n>(*left) {return false;}
    (*left)-=n;
    let a=(*faces)[base+i].corners[0].position;
    let b=(*faces)[base+i].corners[1].position;
    let c=(*faces)[base+i].corners[2].position;
    let low=min(a,min(b,c));
    let high=max(a,max(b,c));
    for(var j=0u;j<n;j++){
        if (*faces)[base+j].reserved==0u {continue;}
        let x=(*faces)[base+j].corners[0].position;
        let y=(*faces)[base+j].corners[1].position;
        let z=(*faces)[base+j].corners[2].position;
        if !apart(high,min(x,min(y,z))) && !apart(max(x,max(y,z)),low){return false;}
    }
    return true;
}
