// Match each transverse segment to its two retained directed sides.
import package::boolean::split_face::{Splits,corner_key};
import package::boolean::internal::boundary_pages::{SPILLED,PER_PAGE,PAGE_SHIFT,page_row};
import package::boolean::corefine::RefinementReport;
import package::mesh::layout::INVALID;
import package::boolean::construction::{INTERSECTION,DIFFERENCE,REVERSE_DIFFERENCE};
import package::boolean::pair::Candidates;
import package::boolean::cuts::Cuts;
import package::boolean::fragment::piece_id;
import package::boolean::verify::selected_crossing;

fn halfedge(faces:Splits, source:u32, key_a:vec2u, key_b:vec2u) -> vec4u {
    var found=vec4u(INVALID);
    let spill=(*faces)[source].status==SPILLED;
    for (var i=0u;i<(*faces)[source].count;i++){
        var row=source;
        var local=i;
        var page=0u;
        if spill {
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
public fn seam_ok(r:RefinementReport, faces:Splits, ids:Candidates, cuts:Cuts, at:u32, op:u32)->bool {
    let job=(*ids)[at];
    if job.x>=r.faces_a || job.y>=r.faces_b {return false;}
    let a=r.base+job.x;
    let b=r.base+r.faces_a+job.y;
    let first=(*cuts)[at].vertices[0].key;
    let last=(*cuts)[at].vertices[1].key;
    let direction=(*cuts)[at].vertices[2].on_a;
    if all(first==last) || direction<1u || direction>2u {return false;}
    let left=halfedge(faces,a,first,last);
    let right=halfedge(faces,b,first,last);
    if left.x==INVALID || right.x==INVALID {return false;}
    let inside=direction==2u;
    if (left.w!=0u)!=(inside==(op==INTERSECTION || op==REVERSE_DIFFERENCE)) ||
        (right.w!=0u)!=(!inside==(op==INTERSECTION || op==DIFFERENCE)) {return false;}
    let left_row=page_row(faces,a,left.x);
    let right_row=page_row(faces,b,right.x);
    let start=(*faces)[left_row].corners[left.y].position;
    let end=(*faces)[left_row].corners[left.z].position;
    if all(start==end) || any(start!=(*faces)[right_row].corners[right.y].position) ||
        any(end!=(*faces)[right_row].corners[right.z].position) {return false;}
    let axis=select(select(2u,1u,start.y!=end.y),0u,start.x!=end.x);
    return selected_crossing(r,faces,piece_id(job.x,left.x),piece_id(r.faces_a+job.y,right.x),axis);
}
