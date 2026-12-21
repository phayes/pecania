// Extract the two contact rings from the sides elected by each strip.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import package::mesh::layout::INVALID;
import package::geom::source::SourceTriangle;
import package::geom::contact::{triangle_contact,DISJOINT,CONTACT};
import package::boolean::internal::seam::{following,previous};
import package::boolean::seam::{Slot,INCOMPLETE,PENDING};

alias Work=ptr<storage,array<Slot>,read_write>;
var<private> base:u32;
var<private> border:u32;
var<private> spare:u32;

public fn begin_boundary(start:u32,na:u32,n:u32) {
    base=start;
    border=3u*na;
    spare=3u*n;
}

// Classify corners against ALL incident crossing planes before extracting
// edges. At a crease a corner can lie inside one plane and outside the
// next. Treat it as exterior. Concave or branching strips can refuse.
fn mark(w:Work,i:u32,a:SourceTriangle,b:SourceTriangle) {
    let d=vec3f(dot(b.area,a.a-b.a),dot(b.area,a.b-b.a),dot(b.area,a.c-b.a));
    for (var k=0u;k<3u;k++) {
        if d[k]>=0. {
            let v=(*w)[base+3u*i+k].id;
            atomicStore(&(*w)[base+v].start,1u);
        }
    }
}
fn selected(w:Work,c:u32)->bool {
    let v=(*w)[base+c].id;
    let choice=(*w)[base+spare+c/3u].mapped;
    return atomicLoad(&(*w)[base+v].start)==choice;
}

public fn observe(w:Work,ids:vec2u,a:SourceTriangle,b:SourceTriangle)->u32 {
    {
        let relation=triangle_contact(a,b,vec3u(),vec3u(),false);
        if relation==DISJOINT {return 0u;}
        if relation!=CONTACT {return 2u;}
    }
    let j=border/3u+ids.y;
    atomicStore(&(*w)[base+ids.x].touched,1u);
    atomicStore(&(*w)[base+j].touched,1u);
    mark(w,ids.x,a,b);
    mark(w,j,b,a);
    return 1u;
}

// Local status and sample count. All votes must be visible before
// extraction. The direct matcher consumes the sparse rings as-is.
public fn select_rings(w:Work,ctx:WorkgroupContext)->vec2u {
    var error=PENDING;
    var local=0u;
    for (var v=ctx.index;v<spare;v+=WORKGROUP_SIZE) {
        let s=base+v;
        let head=atomicLoad(&(*w)[s].head);
        (*w)[s].live=0u;
        if head==INVALID {continue;}
        var a=INVALID;
        var b=INVALID;
        for (var c=head;c!=INVALID;c=(*w)[base+c].next) {
            if atomicLoad(&(*w)[base+c/3u].touched)==0u || !selected(w,c) {continue;}
            if selected(w,following(c)) && !selected(w,previous(c)) {
                if b!=INVALID {error=INCOMPLETE;}
                b=(*w)[base+following(c)].id;
            }
            if selected(w,previous(c)) && !selected(w,following(c)) {
                if a!=INVALID {error=INCOMPLETE;}
                a=(*w)[base+previous(c)].id;
            }
        }
        if a==INVALID && b==INVALID {continue;}
        if a==INVALID || b==INVALID || a==b {error=INCOMPLETE;}
        (*w)[s].mapped=a;
        (*w)[s].successor=b;
        (*w)[s].live=1u;
        local++;
    }
    return vec2u(error,local);
}
