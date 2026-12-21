// Only rows exceeding VERTICES use this store. Reserve complete pages
// inside this job's unused face capacity and use the matching neighbor
// words for the temporary directed graph. No added binding or private
// per-lane array proportional to the overflow limit.
import package::boolean::arrangement::{VERTICES,PIECES};
import package::boolean::internal::boundary_vertices::{Words,Scratch,Table,Features,source,inside_wanted};
import package::geom::contact::{GridFace,grid_face};
import package::boolean::cuts::Cuts;
import package::mesh::layout::INVALID;
import package::boolean::pair::PairReport;
import package::geom::source::{Surface,SourceTriangle,source_triangle,HIT};
import package::geom::rational::{RationalPoint,compare_points,projected_turn,grid_corner};
import package::boolean::split_face::{Corner,Splits,SPLIT_OK};
import package::boolean::internal::splitter::{orientation,predicate_triangle,child_turn,donor};
import package::boolean::internal::turn_filter::{exponent,truncate_point,fine_turn};
import package::boolean::fragment::Links;
import package::boolean::internal::boundary_pages::{LIMIT,PER_PAGE,SPILLED};

// Count distinct keys without a set. An interior point appears twice on
// the incident face, a point on the source edge only once. Validate the
// resulting size against the actual unique vertices at insertion.
public fn width(t:Table,p:PairReport,side:u32,first:u32,cuts:Cuts,labels:Words)->u32 {
    var k=first;
    var twice=6u;
    while k!=INVALID {
        if k>=p.count || twice>=2u*LIMIT {return INVALID;}
        for(var j=0u;j<2u;j++){
            let v=(*cuts)[p.base+k].vertices[j];
            twice+=1u+u32(select(v.on_a,v.on_b,side==1u)!=7u);
        }
        k=(*labels)[t.event+4u*k+side];
    }
    if (twice&1u)!=0u || twice>2u*LIMIT {return INVALID;}
    return twice/2u;
}

// Even a complete triangulation inside the source has at most 2n-5
// children. Each page can hold the parent plus three corners per child.
public fn page_count(n:u32)->u32 {
    return (2u*n-5u+PER_PAGE-1u)/PER_PAGE;
}

struct Row {
    first:u32,
    n:u32,
    axis:u32,
    sign:i32,
    parent:GridFace,
}

// Ten vec4 words per unique corner. Keep the exact point in the
// immutable cut buffer. Reuse the sorted segment list for recovery.
fn read_slot(s:Row,data:Links,block:u32,i:u32)->vec4u {
    let k=block*s.n+i;
    return (*data)[s.first+k/PIECES].links[k%PIECES];
}
fn write_slot(s:Row,data:Links,block:u32,i:u32,value:vec4u) {
    let k=block*s.n+i;
    (*data)[s.first+k/PIECES].links[k%PIECES]=value;
}
fn store_corner(s:Row,data:Links,i:u32,c:Corner,id:u32,mask:u32,endpoint:u32) {
    write_slot(s,data,0u,i,vec4u(id,mask,endpoint,INVALID));
    write_slot(s,data,1u,i,vec4u(bitcast<vec3u>(c.position),c.a));
    write_slot(s,data,2u,i,vec4u(bitcast<vec3u>(c.weights),c.b));
    write_slot(s,data,4u,i,vec4u(i,INVALID,INVALID,0u));
}
fn corner(s:Row,data:Links,i:u32)->Corner {
    let p=read_slot(s,data,1u,i);
    let w=read_slot(s,data,2u,i);
    return Corner(bitcast<vec3f>(p.xyz),p.w,bitcast<vec3f>(w.xyz),w.w);
}
fn position(s:Row,data:Links,i:u32)->vec3f {
    return bitcast<vec3f>(read_slot(s,data,1u,i).xyz);
}
fn exact(s:Row,data:Links,cuts:Cuts,i:u32)->RationalPoint {
    if i<3u {return grid_corner(s.parent.p[i]);}
    let id=read_slot(s,data,0u,i).z;
    return (*cuts)[id/2u].vertices[id%2u].point;
}
fn connect(s:Row,data:Links,a:u32,b:u32,cut:bool)->bool {
    var u=read_slot(s,data,4u,a);
    var v=read_slot(s,data,4u,b);
    if a==b || u.z!=INVALID || v.y!=INVALID {return false;}
    u.z=b;
    v.y=a;
    write_slot(s,data,4u,a,u);
    write_slot(s,data,4u,b,v);
    if cut {
        var m=read_slot(s,data,0u,a);
        m.w=b;
        write_slot(s,data,0u,a,m);
    }
    return true;
}

fn insert(s:Row,data:Links,cuts:Cuts,tri:SourceTriangle,weights:bool,side:u32,
          at:u32,e:u32,id:u32,n:ptr<function,u32>)->u32 {
    let v=(*cuts)[at].vertices[e];
    let mask=select(v.on_a,v.on_b,side==1u);
    let cached=(*cuts)[at].vertices[3u+e].point.xyz[0].words;
    let point=bitcast<vec3f>(cached.xyz);
    if cached.w!=1u || any(v.key==vec2u(INVALID)) || mask>7u {return INVALID;}
    for(var i=0u;i<*n;i++){
        let m=read_slot(s,data,0u,i);
        let other=corner(s,data,i);
        if all(vec2u(other.a,other.b)==v.key) {
            if i<3u || m.x!=id || m.y!=mask || any(other.position!=point) ||
               compare_points(exact(s,data,cuts,i),v.point)!=0i {return INVALID;}
            return i;
        }
        if all(other.position==point) || m.x==id {return INVALID;}
    }
    if *n>=s.n {return INVALID;}
    var w=vec3f();
    if weights {
        w=donor(tri,point,mask);
        if all(w==vec3f()) {return INVALID;}
    }
    let local=*n;
    store_corner(s,data,local,Corner(point,v.key.x,w,v.key.y),id,mask,2u*at+e);
    (*n)++;
    return local;
}

fn gather(s:Row,data:Links,tri:SourceTriangle,weights:bool,t:Table,p:PairReport,
          side:u32,op:u32,first:u32,cuts:Cuts,labels:Words)->bool {
    var k=first;
    var count=0u;
    while k!=INVALID {
        if count>=s.n || k>=p.count {return false;}
        var i=count;
        while i>0u && read_slot(s,data,6u,i-1u).x>k {
            write_slot(s,data,6u,i,read_slot(s,data,6u,i-1u));
            i--;
        }
        write_slot(s,data,6u,i,vec4u(k));
        count++;
        k=(*labels)[t.event+4u*k+side];
    }
    var n=3u;
    for(var i=0u;i<count;i++){
        let index=read_slot(s,data,6u,i).x;
        let at=p.base+index;
        var ends=vec2u();
        for(var e=0u;e<2u;e++){
            let id=(*labels)[t.event+4u*index+2u+e];
            if id==INVALID {return false;}
            ends[e]=insert(s,data,cuts,tri,weights,side,at,e,id,&n);
            if ends[e]>=s.n {return false;}
        }
        let inside=((*cuts)[at].vertices[2].on_a==2u)!=(side==1u);
        let forward=inside==inside_wanted(op,side!=0u);
        if !connect(s,data,select(ends.y,ends.x,forward),select(ends.x,ends.y,forward),true) {
            return false;
        }
    }
    return n==s.n;
}

// Walk each original interval exactly once in stored dominant-axis
// order, rejecting all ties and all vertex membership disagreements.
fn intervals(s:Row,data:Links)->bool {
    for(var i=0u;i<3u;i++){
        let j=(i+1u)%3u;
        let mask=(1u<<i)|(1u<<j);
        let u=position(s,data,i);
        let v=position(s,data,j);
        let span=abs(v-u);
        var axis=select(0u,1u,span.y>span.x);
        if span.z>span[axis] {axis=2u;}
        let d=select(-1.0,1.0,v[axis]>u[axis]);
        var a=i;
        var live=read_slot(s,data,0u,i).x!=INVALID;
        var seen=0u;
        var total=0u;
        loop {
            var b=j;
            var high=d*v[axis];
            let low=d*position(s,data,a)[axis];
            for(var k=3u;k<s.n;k++){
                if read_slot(s,data,0u,k).y!=mask {continue;}
                if a==i {total++;}
                let q=d*position(s,data,k)[axis];
                if q>low && q<high {high=q;b=k;}
            }
            if !(low<high) || (live && !connect(s,data,a,b,false)) {return false;}
            if b==j {break;}
            seen++;
            if seen>total {return false;}
            live=!live;
            a=b;
        }
        if seen!=total || live!=(read_slot(s,data,0u,j).x!=INVALID) {return false;}
    }
    return true;
}

// The filter uses the same dyadic preview bound as the ordinary
// splitter. Only an inconclusive sign needs full rational arithmetic.
fn point(s:Row,data:Links,i:u32)->vec2i {
    return bitcast<vec2i>(read_slot(s,data,3u,i).xy);
}
fn turn(s:Row,data:Links,cuts:Cuts,a:u32,b:u32,c:u32)->i32 {
    let quick=fine_turn(point(s,data,a),point(s,data,b),point(s,data,c));
    if quick!=0i {return quick*s.sign;}
    if (read_slot(s,data,0u,a).y|read_slot(s,data,0u,b).y|read_slot(s,data,0u,c).y)!=7u {return 0i;}
    return projected_turn(exact(s,data,cuts,a),exact(s,data,cuts,b),exact(s,data,cuts,c),s.axis)*s.sign;
}

fn init(s:Row,data:Links)->u32 {
    let x=(s.axis+1u)%3u;
    let y=(s.axis+2u)%3u;
    var scale=vec2u();
    for(var i=0u;i<s.n;i++){
        let p=position(s,data,i);
        scale=max(scale,exponent(vec2f(p[x],p[y])));
    }
    var active_count=0u;
    for(var i=0u;i<s.n;i++){
        let p=position(s,data,i);
        let q=truncate_point(vec2f(p[x],p[y]),scale);
        write_slot(s,data,3u,i,vec4u(bitcast<vec2u>(q),0u,0u));
        let node=read_slot(s,data,4u,i);
        let live=read_slot(s,data,0u,i).x!=INVALID;
        if live!=(node.y<s.n) || live!=(node.z<s.n) {return 0u;}
        active_count+=u32(live);
    }
    return active_count;
}

// Skip twins of the bridge endpoints. Every other live vertex on the
// closed ear triangle blocks that ear, including a collinear hit.
fn blocker(s:Row,data:Links,cuts:Cuts,size:u32,a:u32,b:u32,c:u32)->u32 {
    let x=point(s,data,a);
    let y=point(s,data,b);
    let z=point(s,data,c);
    let low=min(x,min(y,z))-vec2i(2i);
    let high=max(x,max(y,z))+vec2i(2i);
    for(var i=0u;i<size;i++){
        let node=read_slot(s,data,4u,i);
        let v=node.x;
        if node.y==INVALID || v==a || v==b || v==c {continue;}
        let q=point(s,data,v);
        if any(q<low) || any(q>high) {continue;}
        if turn(s,data,cuts,c,a,v)>=0i && turn(s,data,cuts,a,b,v)>=0i &&
           turn(s,data,cuts,b,c,v)>=0i {return i;}
    }
    return INVALID;
}

// Rank by altitude relative to the longest edge. Reject invalid
// exact turns and recheck the orientation of the stored triangle.
// Child projection quality is independent of the donor weights.
fn score(s:Row,data:Links,cuts:Cuts,a:u32,b:u32,c:u32,strict:bool)->f32 {
    if a==b || b==c || c==a || turn(s,data,cuts,a,b,c)<=0i {return -1.0;}
    let pa=position(s,data,a);
    let pb=position(s,data,b);
    let pc=position(s,data,c);
    var t=source_triangle(pa,pb,pc);
    if !strict && t.kind!=HIT {t=predicate_triangle(pa,pb,pc);}
    if t.kind!=HIT || child_turn(t,s.axis)!=s.sign {return -1.0;}
    let u=pb-pa;
    let v=pc-pa;
    let scale=max(dot(u,u),max(dot(v,v),dot(v-u,v-u)));
    let area=cross(u,v)/scale;
    return dot(area,area);
}

// A score changes only if a neighbor changes. Slots 7 and 8 are
// available until the dynamic search starts. Keep the blocker index
// too. Removing an unrelated vertex cannot invalidate a legal ear.
fn ear(s:Row,data:Links,cuts:Cuts,size:u32,strict:bool)->u32 {
    var best=INVALID;
    var quality= -1.0;
    for(var i=0u;i<size;i++){
        let node=read_slot(s,data,4u,i);
        if node.y==INVALID {continue;}
        let a=read_slot(s,data,4u,node.y).x;
        let b=node.x;
        let c=read_slot(s,data,4u,node.z).x;
        var cache=read_slot(s,data,7u,i);
        if cache.x!=a || cache.y!=c {
            let value=score(s,data,cuts,a,b,c,strict);
            cache=vec4u(a,c,bitcast<u32>(value),INVALID);
            write_slot(s,data,7u,i,cache);
        }
        let value=bitcast<f32>(cache.z);
        if !(value>quality) {continue;}
        if cache.w==2u*s.n {best=i;quality=value;continue;}
        if cache.w!=INVALID && read_slot(s,data,4u,cache.w).y!=INVALID {continue;}
        // A blocker removed by an earlier ear may expose this diagonal.
        let stop=blocker(s,data,cuts,size,a,b,c);
        if stop!=INVALID {
            cache.w=stop;
            write_slot(s,data,7u,i,cache);
            continue;
        }
        cache.w=2u*s.n;
        write_slot(s,data,7u,i,cache);
        best=i;
        quality=value;
    }
    return best;
}

fn inside_cone(s:Row,data:Links,cuts:Cuts,node:vec4u,v:u32)->bool {
    let a=read_slot(s,data,4u,node.y).x;
    let b=node.x;
    let c=read_slot(s,data,4u,node.z).x;
    let left=turn(s,data,cuts,a,b,v);
    let right=turn(s,data,cuts,b,c,v);
    if left==0i || right==0i {return false;}
    if turn(s,data,cuts,a,b,c)<0i {return left>0i || right>0i;}
    return left>0i && right>0i;
}

// Reject ties unless the projected boxes are strictly separated. The
// bridge may meet its two incident vertices but no other active edge.
fn visible(s:Row,data:Links,cuts:Cuts,size:u32,a:u32,b:u32)->bool {
    let lo=min(point(s,data,a),point(s,data,b))-vec2i(2i);
    let hi=max(point(s,data,a),point(s,data,b))+vec2i(2i);
    for(var i=0u;i<size;i++){
        let node=read_slot(s,data,4u,i);
        if node.y==INVALID {continue;}
        let c=node.x;
        let d=read_slot(s,data,4u,node.z).x;
        if c==a || c==b || d==a || d==b {continue;}
        let p=point(s,data,c);
        let q=point(s,data,d);
        if any(max(p,q)<lo) || any(min(p,q)>hi) {continue;}
        if turn(s,data,cuts,a,b,c)*turn(s,data,cuts,a,b,d)>0i {continue;}
        if turn(s,data,cuts,c,d,a)*turn(s,data,cuts,c,d,b)>0i {continue;}
        return false;
    }
    return true;
}

// Join two distinct rings when no ordinary ear is available. Duplicate
// only list nodes, never vertices or attributes. Both copies of a bridge
// must disappear into triangles with opposite traversals.
fn bridge(s:Row,data:Links,cuts:Cuts,size:u32)->bool {
    if size+2u>2u*s.n {return false;}
    for(var k=0u;k<size;k++){
        var node=read_slot(s,data,4u,k);
        node.w=0u;
        write_slot(s,data,4u,k,node);
    }
    for(var i=0u;i<size;i++){
        var a=read_slot(s,data,4u,i);
        if a.y==INVALID {continue;}
        var j=i;
        for(var steps=0u;steps<size;steps++){
            var v=read_slot(s,data,4u,j);
            v.w=i+1u;
            write_slot(s,data,4u,j,v);
            j=v.z;
            if j==i {break;}
        }
        if j!=i {return false;}
        for(j=i+1u;j<size;j++){
            var b=read_slot(s,data,4u,j);
            if b.y==INVALID || b.w==i+1u || a.x==b.x {continue;}
            if !inside_cone(s,data,cuts,a,b.x) || !inside_cone(s,data,cuts,b,a.x) ||
               !visible(s,data,cuts,size,a.x,b.x) {continue;}
            // ... a -> b -> ... -> b' -> a' -> ...
            var next=read_slot(s,data,4u,a.z);
            var prev=read_slot(s,data,4u,b.y);
            next.y=size+1u;
            prev.z=size;
            write_slot(s,data,4u,a.z,next);
            write_slot(s,data,4u,b.y,prev);
            write_slot(s,data,4u,size,vec4u(b.x,b.y,size+1u,0u));
            write_slot(s,data,4u,size+1u,vec4u(a.x,size,a.z,0u));
            a.z=j;
            b.y=i;
            write_slot(s,data,4u,i,a);
            write_slot(s,data,4u,j,b);
            return true;
        }
    }
    return false;
}

// Preserve the original three corners on every page for crossing_order.
// Each emitted corner carries its own source key and donor weight.
fn write_child(s:Row,data:Links,faces:Splits,mapping:Words,v:vec3u,k:u32) {
    let row=s.first+k/PER_PAGE;
    let piece=k%PER_PAGE;
    if piece==0u {
        for(var j=0u;j<3u;j++){(*faces)[row].corners[j]=corner(s,data,j);}
        (*faces)[row].status=SPLIT_OK;
        (*faces)[row].reserved=0u;
    }
    let start=3u+3u*piece;
    var flags=0u;
    for(var j=0u;j<3u;j++){
        let m=read_slot(s,data,0u,v[j]);
        flags|=u32(m.w==v[(j+1u)%3u])<<j;
        (*faces)[row].corners[start+j]=corner(s,data,v[j]);
        (*mapping)[row*PIECES+start+j]=m.x;
    }
    (*faces)[row].pieces[piece]=vec4u(start,start+1u,start+2u,flags);
    (*faces)[row].count=piece+1u;
    (*faces)[row].vertices=start+3u;
}

fn triangulate(s:Row,data:Links,cuts:Cuts,faces:Splits,mapping:Words,weights:bool,initial:u32)->u32 {
    for(var i=0u;i<s.n;i++){write_slot(s,data,7u,i,vec4u(INVALID));}
    var live=initial;
    var size=s.n;
    var emitted=0u;
    for(var step=0u;live!=0u;step++){
        if live<3u || step>=3u*s.n || emitted>=2u*s.n-5u {return 0u;}
        let tip=ear(s,data,cuts,size,weights);
        if tip==INVALID {
            if !bridge(s,data,cuts,size) {return 0u;}
            write_slot(s,data,7u,size,vec4u(INVALID));
            write_slot(s,data,7u,size+1u,vec4u(INVALID));
            live+=2u;
            size+=2u;
            continue;
        }
        let b=read_slot(s,data,4u,tip);
        var a=read_slot(s,data,4u,b.y);
        var c=read_slot(s,data,4u,b.z);
        write_child(s,data,faces,mapping,vec3u(a.x,b.x,c.x),emitted);
        emitted++;
        write_slot(s,data,4u,tip,vec4u(INVALID));
        live--;
        if a.y==b.z {
            if c.z!=b.y {return 0u;}
            write_slot(s,data,4u,b.y,vec4u(INVALID));
            write_slot(s,data,4u,b.z,vec4u(INVALID));
            live-=2u;
        } else {
            a.z=b.z;
            c.y=b.y;
            write_slot(s,data,4u,b.y,a);
            write_slot(s,data,4u,b.z,c);
        }
    }
    return emitted;
}

// Some narrow polygons have a legal triangulation even when clipping
// the best available ear eventually forces a reversed stored triangle.
// Retry from the original successor lists. Dynamic programming needs
// two 128-bit reachability masks per vertex, regardless of ring size.
// A pivot must give two feasible subchains and a legal stored triangle.
fn pivot(s:Row,data:Links,cuts:Cuts,weights:bool,u:u32,v:u32)->u32 {
    let a=read_slot(s,data,7u,u).x;
    let c=read_slot(s,data,7u,v).x;
    let choices=read_slot(s,data,8u,u)&read_slot(s,data,9u,v);
    for(var w=u>>5u;w<=(v>>5u);w++){
        var bits=choices[w];
        while bits!=0u {
            let m=32u*w+firstTrailingBit(bits);
            bits&=bits-1u;
            let b=read_slot(s,data,7u,m).x;
            if turn(s,data,cuts,a,b,c)<=0i {continue;}
            let pa=position(s,data,a);
            let pb=position(s,data,b);
            let pc=position(s,data,c);
            var t=source_triangle(pa,pb,pc);
            if !weights && t.kind!=HIT {t=predicate_triangle(pa,pb,pc);}
            if t.kind==HIT && child_turn(t,s.axis)==s.sign {return m;}
        }
    }
    return INVALID;
}

fn reachable(s:Row,data:Links,u:u32,v:u32) {
    var ends=read_slot(s,data,8u,u);
    var starts=read_slot(s,data,9u,v);
    ends[v>>5u]|=1u<<(v&31u);
    starts[u>>5u]|=1u<<(u&31u);
    write_slot(s,data,8u,u,ends);
    write_slot(s,data,9u,v,starts);
}

// The x field holds a vertex of the current ring. Reuse yz for a
// bounded stack of pending intervals when reconstructing the split.
fn push(s:Row,data:Links,i:u32,u:u32,v:u32){
    let a=read_slot(s,data,7u,i).x;
    write_slot(s,data,7u,i,vec4u(a,u,v,0u));
}

fn retry(s:Row,data:Links,cuts:Cuts,faces:Splits,mapping:Words,weights:bool)->u32 {
    var emitted=0u;
    for(var i=0u;i<s.n;i++){
        let seed=read_slot(s,data,6u,i);
        if seed.y==INVALID || seed.w!=0u {continue;}
        var size=0u;
        var k=i;
        loop {
            if k>=s.n || size>=s.n {return 0u;}
            var v=read_slot(s,data,6u,k);
            if v.y==INVALID || v.w!=0u {return 0u;}
            v.w=1u;
            write_slot(s,data,6u,k,v);
            write_slot(s,data,7u,size,vec4u(k));
            write_slot(s,data,8u,size,vec4u());
            write_slot(s,data,9u,size,vec4u());
            size++;
            k=v.z;
            if k==i {break;}
        }
        if size<3u {return 0u;}
        for(var v=1u;v<size;v++){
            reachable(s,data,v-1u,v);
            var u=v-1u;
            while u>0u {
                u--;
                if pivot(s,data,cuts,weights,u,v)!=INVALID {reachable(s,data,u,v);}
            }
        }
        push(s,data,0u,0u,size-1u);
        var pending=1u;
        while pending!=0u {
            pending--;
            let node=read_slot(s,data,7u,pending);
            let u=node.y;
            let v=node.z;
            let m=pivot(s,data,cuts,weights,u,v);
            if m==INVALID || emitted>=2u*s.n-5u {return 0u;}
            let tri=vec3u(read_slot(s,data,7u,u).x,read_slot(s,data,7u,m).x,read_slot(s,data,7u,v).x);
            write_child(s,data,faces,mapping,tri,emitted);
            emitted++;
            if m>u+1u {push(s,data,pending,u,m);pending++;}
            if v>m+1u {push(s,data,pending,m,v);pending++;}
        }
    }
    return emitted;
}

fn setup(tri:SourceTriangle,p:PairReport,first:u32,n:u32)->Row {
    let grid=grid_face(tri,p.units);
    let area=abs(tri.area);
    var axis=select(0u,1u,area.y>area.x);
    if area.z>area[axis] {axis=2u;}
    return Row(first,n,axis,orientation(grid,axis),grid);
}

fn publish(s:Row,faces:Splits,row:u32,count:u32) {
    (*faces)[row].pieces[0]=vec4u(s.first-row,0u,0u,0u);
    (*faces)[row].vertices=0u;
    (*faces)[row].count=count;
    (*faces)[row].status=SPILLED;
    (*faces)[row].reserved=0u;
}

fn finish(s:Row,row:u32,live:u32,data:Links,cuts:Cuts,faces:Splits,mapping:Words)->bool {
    // Interpolation on the parent has already succeeded. Prefer strong
    // child frames, then retry with only the stored turn required.
    var count=0u;
    for(var attempt=0u;attempt<2u;attempt++){
        let strict=attempt==0u;
        for(var j=0u;j<s.n;j++){
            var node=read_slot(s,data,select(6u,4u,strict),j);
            node.w=0u;
            write_slot(s,data,6u,j,node);
            if !strict {write_slot(s,data,4u,j,node);}
        }
        count=triangulate(s,data,cuts,faces,mapping,strict,live);
        if count==0u {count=retry(s,data,cuts,faces,mapping,strict);}
        if count!=0u {break;}
    }
    if count==0u {return false;}
    publish(s,faces,row,count);
    return true;
}

public fn build(t:Table,p:PairReport,faces_a:u32,i:u32,row:u32,op:u32,weights:bool,
        triangles:Surface,features:Features,cuts:Cuts,temp:Scratch,labels:Words,
        mapping:Words,faces:Splits,data:Links,first:u32,n:u32)->bool {
    if n<=VERTICES || n>LIMIT || 10u*n>page_count(n)*PIECES {return false;}
    let index=source(t,faces_a,i);
    let side=u32(i>=faces_a);
    let tri=(*triangles)[index];
    let s=setup(tri,p,first,n);
    if s.sign==0i {return false;}
    for(var j=0u;j<3u;j++){
        var key=vec2u(INVALID);
        key[side]=(*features)[index].vertices[j];
        var w=vec3f();
        w[j]=1.0;
        let point=array(tri.a,tri.b,tri.c)[j];
        let c=Corner(point,key.x,w,key.y);
        store_corner(s,data,j,c,(*mapping)[row*PIECES+j],1u<<j,INVALID);
    }
    let start=atomicLoad(&(*temp)[t.head+i]);
    if !gather(s,data,tri,weights,t,p,side,op,start,cuts,labels) || !intervals(s,data) {return false;}
    // Validate every successor and predecessor and populate the entire
    // predicate grid before either traversal, including the retry.
    let live=init(s,data);
    if live<3u {return false;}
    @if(subgroups) {
        (*faces)[row].count=live;
        (*faces)[row].status=0u;
        return true;
    }
    @if(!subgroups) return finish(s,row,live,data,cuts,faces,mapping);
}

// One ordered set of proposals for a whole face. A lane owns at most
// four vertices, even on the largest supported contour. Read the graph
// only after the workgroup storage barrier. The live links and scores
// are private and the only writer to a donor page is lane zero.
@if(subgroups)
fn clip32(s:Row,data:Links,cuts:Cuts,faces:Splits,mapping:Words,lane:u32,effort:u32,owns:bool)->u32 {
    var ring:array<vec2u,4>;
    var priority=vec4f(-1.0);
    var dirty=0u;
    var count=0u;
    for(var i=lane;i<s.n;i+=32u){
        let k=i>>5u;
        let node=read_slot(s,data,4u,i);
        ring[k]=node.yz;
        if node.y!=INVALID {dirty|=1u<<k;count++;}
    }
    var remaining=select(0u,subgroupAdd(count),owns);
    var emitted=0u;
    var skipped=0u;
    // Only a failed proposal costs an extra iteration. If no ordinary
    // ear remains, the owner can try bridges or the bounded exact search.
    for(var attempt=0u;attempt<effort;attempt++){
        var best= -1.0;
        var candidate=INVALID;
        for(var i=lane;i<s.n && remaining>=3u;i+=32u){
            let k=i>>5u;
            let edge=ring[k];
            if edge.x==INVALID {continue;}
            if (dirty&(1u<<k))!=0u {
                priority[k]=score(s,data,cuts,edge.x,i,edge.y,true);
            }
            if (skipped&(1u<<k))==0u && priority[k]>best {
                best=priority[k];
                candidate=i;
            }
        }
        dirty=0u;
        let highest=subgroupMax(best);
        let tip=subgroupMin(select(INVALID,candidate,best==highest));
        let b=select(0u,tip,tip<s.n);
        let neighbors=subgroupShuffle(ring[b>>5u],b&31u);
        let a=neighbors.x;
        let c=neighbors.y;
        let finish=subgroupShuffle(ring[(c>>5u)&3u].y,c&31u)==a;
        var hit=false;
        if tip!=INVALID {
            let x=point(s,data,a);
            let y=point(s,data,b);
            let z=point(s,data,c);
            let low=min(x,min(y,z))-vec2i(2i);
            let high=max(x,max(y,z))+vec2i(2i);
            for(var i=lane;i<s.n;i+=32u){
                if ring[i>>5u].x==INVALID || i==a || i==b || i==c {continue;}
                let q=point(s,data,i);
                if any(q<low) || any(q>high) {continue;}
                if turn(s,data,cuts,c,a,i)>=0i && turn(s,data,cuts,a,b,i)>=0i &&
                   turn(s,data,cuts,b,c,i)>=0i {hit=true;break;}
            }
        }
        let obstructed=subgroupAny(hit);
        if tip==INVALID {
            // Inactive lanes still execute every collective. A nonempty
            // contour without a legal tip will use exact recovery.
            remaining=min(remaining,1u);
        } else if obstructed {
            if lane==(b&31u) {skipped|=1u<<(b>>5u);}
        } else {
            if lane==0u {write_child(s,data,faces,mapping,vec3u(a,b,c),emitted);}
            emitted++;
            skipped=0u;
            if lane==(b&31u) {ring[b>>5u]=vec2u(INVALID);}
            if lane==(a&31u) {
                if finish {ring[a>>5u]=vec2u(INVALID);}
                else {ring[a>>5u].y=c;dirty|=1u<<(a>>5u);}
            }
            if lane==(c&31u) {
                if finish {ring[c>>5u]=vec2u(INVALID);}
                else {ring[c>>5u].x=a;dirty|=1u<<(c>>5u);}
            }
            remaining-=select(1u,3u,finish);
        }
    }
    return select(0u,emitted,remaining==0u);
}

@if(subgroups)
public fn cooperative(t:Table,p:PairReport,faces_a:u32,i:u32,row:u32,triangles:Surface,
        cuts:Cuts,temp:Scratch,mapping:Words,faces:Splits,data:Links,lane:u32,effort:u32,owns:bool) {
    let tri=(*triangles)[source(t,faces_a,i)];
    let s=setup(tri,p,atomicLoad(&(*temp)[t.first+i]),atomicLoad(&(*temp)[t.first+t.count+i]));
    let count=clip32(s,data,cuts,faces,mapping,lane,effort,owns);
    if lane==0u && count!=0u {
        publish(s,faces,row,count);
        (*faces)[row].reserved=32u;
    }
}

// A barrier separates all graph readers from the recovery walk, which
// may join holes or overwrite the working list and the partial pages.
@if(subgroups)
public fn recover(t:Table,p:PairReport,faces_a:u32,i:u32,row:u32,triangles:Surface,
        cuts:Cuts,temp:Scratch,mapping:Words,faces:Splits,data:Links)->bool {
    if (*faces)[row].status==SPILLED {return true;}
    let tri=(*triangles)[source(t,faces_a,i)];
    let s=setup(tri,p,atomicLoad(&(*temp)[t.first+i]),atomicLoad(&(*temp)[t.first+t.count+i]));
    let live=(*faces)[row].count;
    return finish(s,row,live,data,cuts,faces,mapping);
}
