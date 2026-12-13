// Propose one edit per generated cut point. Work on the selected
// boundary before the first topology build. One group owns both sides.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::reduce::{reduce_sum_u32,reduce_min_u32,reduce_max_f32};
import nibe_gpu::geom::predicates::{orient3d_grid,orient2d_grid};
import super::super::workgroup::cleanup::{Row,CleanupReport,following,previous,CUT,NEW,OPEN,SNAP_VERTEX,SNAP_EDGE,SHORT,SIMPLIFY};
import super::super::workgroup::layout::INVALID;
import super::super::workgroup::split_face::{FaceSplit,Corner,corner_key};
import super::super::workgroup::verify_split::{piece_face,piece_local,REVERSED};
import super::super::workgroup::cuts::{EDGE_ID,FACE_ID};
import super::super::workgroup::projection::{source_triangle,SourceTriangle,HIT};
import super::super::workgroup::contact::{grid_face,face_units,planar};
import super::super::workgroup::dyadic::span_fits;
import super::super::workgroup::boolean::{BooleanReport,corner,INDEXED};
import super::super::workgroup::selection::SPLIT;

struct Attributes { words: array<u32,16> }
struct Options {
    snap: f32, short_limit: f32, simplify: f32, flat: f32,
    turn: f32, uv: f32, normal: f32, protect: u32,
    data: array<Attributes>,
}

@group(0) @binding(0) var<storage,read> prior: array<BooleanReport>;
@group(0) @binding(1) var<storage,read> faces: array<FaceSplit>;
@group(0) @binding(2) var<storage,read> origins: array<u32>;
@group(0) @binding(3) var<storage,read> points: array<vec4f>;
@group(0) @binding(4) var<storage,read> indices: array<u32>;
@group(0) @binding(5) var<storage,read> options: Options;
@group(0) @binding(6) var<storage,read_write> work: array<Row>;
@group(0) @binding(7) var<storage,read_write> reports: array<CleanupReport>;

const MAX_FAN = 32u;
var<private> r: BooleanReport;
var<private> base: u32;

fn head(v: u32) -> u32 { return atomicLoad(&work[base+v].head); }
fn degree(v: u32) -> u32 { return atomicLoad(&work[base+v].degree); }
fn next(c: u32) -> u32 { return work[base+c].next; }
fn pos(v: u32) -> vec3f { return points[base+v].xyz; }
fn id(c: u32) -> u32 { return indices[base+c]; }
fn origin(c: u32) -> u32 { return origins[(base+c)/3u]; }
fn row(c: u32) -> u32 { return r.source_base+piece_face(origin(c)); }
fn side(c: u32) -> u32 { return u32(piece_face(origin(c)) >= r.faces_a); }
fn donor(c: u32) -> Corner { return corner(&faces,r.source_base,origin(c),c%3u); }
fn tri(c: u32) -> SourceTriangle {
    return source_triangle(pos(id(c)),pos(id(following(c))),pos(id(previous(c))));
}

fn flags(c: u32) -> u32 {
    let o = origin(c);
    let t = faces[row(c)].pieces[piece_local(o)];
    let j = select(c%3u,2u-c%3u,(o & REVERSED) != 0u);
    return ((t.w >> j) & 1u) | select(0u,NEW,t[j]>=3u || t[(j+1u)%3u]>=3u);
}

// The same per-operand feature can be referenced by many triangles.
// Resolve equal distances by stable corner ID, never insertion order.
struct Offer {
    kind: u32,
    d2: f32,
    at: u32,
    keep: u32,
    p: vec3f,
    weights: vec3f,
}

fn offer(current: ptr<function,Offer>, kind: u32, c: u32, p: vec3f,
         w: vec3f, limit: f32, keep: u32) {
    if limit == 0. || (*current).kind < kind { return; }
    let delta = p-pos(id(c));
    let d2 = dot(delta,delta);
    if !(d2 > 0. && d2 <= limit*limit) { return; }
    if kind == (*current).kind && (d2 > (*current).d2 ||
            (d2 == (*current).d2 && c >= (*current).at)) { return; }
    *current = Offer(kind,d2,c,keep,p,w);
}

fn nearest(c: u32, best: ptr<function,Offer>) {
    let f = row(c);
    let p = pos(id(c));
    let key = corner_key(donor(c))[side(c)];
    for (var j=0u; j<3u; j++) {
        let a = faces[f].corners[j].position;
        var w = vec3f();
        w[j] = 1.;
        offer(best,SNAP_VERTEX,c,a,w,options.snap,INVALID);
        // Project only a point interior to this source triangle. Exact
        // source-edge hits must not chase rounding error along their edge.
        if key < FACE_ID { continue; }
        let k = (j+1u)%3u;
        let d = faces[f].corners[k].position-a;
        let len2 = dot(d,d);
        if !(len2 > 0.) { continue; }
        let t = dot(p-a,d)/len2;
        if !(t > 0. && t < 1.) { continue; }
        w[j] = 1.-t;
        w[k] = t;
        offer(best,SNAP_EDGE,c,a+t*d,w,options.snap,INVALID);
    }
}

fn propose(v: u32, phase: u32) -> Offer {
    var o: Offer;
    o.kind = INVALID;
    let key = corner_key(donor(head(v)));
    if any(key == vec2u(INVALID)) || any(key < vec2u(EDGE_ID)) { return o; }
    var barriers = 0u;
    for (var c=head(v); c!=INVALID; c=next(c)) {
        let mask = work[base+c].flags;
        if (mask & CUT)!=0u { barriers++; }
        if phase==0u { nearest(c,&o); }
    }
    // Skip junctions and point contact. Allow planar interior samples
    // on newly triangulated coincident cells.
    if barriers!=2u && !(barriers==0u && options.simplify>0.) { o.kind=INVALID; return o; }
    if barriers==0u { o.kind=INVALID; }
    for (var c=head(v); c!=INVALID; c=next(c)) {
        let u = id(following(c));
        if o.kind<=SNAP_EDGE && all(o.p==pos(u)) { o.keep=min(u,o.keep); }
        let mask = work[base+c].flags;
        if phase==0u { continue; }
        if phase==1u {
            // If perpendicular projection would invert a triangle, the
            // exact intersection often already contains a nearby hit on
            // that source edge. Weld to it instead of creating a sliver.
            if (mask & CUT)!=0u {
                let q=corner_key(donor(following(c)));
                if any(q<vec2u(EDGE_ID)) {
                    offer(&o,SNAP_VERTEX,c,pos(u),vec3f(),options.snap,u);
                } else if any((key>=vec2u(FACE_ID)) & (q<vec2u(FACE_ID))) {
                    offer(&o,SNAP_EDGE,c,pos(u),vec3f(),options.snap,u);
                }
            }
            continue;
        }
        if (mask & CUT)!=0u {
            offer(&o,SHORT,c,pos(u),vec3f(),options.short_limit,u);
        }
        if (mask & select(CUT,NEW,barriers==0u))!=0u {
            offer(&o,SIMPLIFY,c,pos(u),vec3f(),options.simplify,u);
        }
    }
    return o;
}

fn linked(a: u32,b: u32) -> bool {
    var count = 0u;
    for (var c=head(a); c!=INVALID; c=next(c)) {
        count += u32(id(following(c))==b);
    }
    return count==1u;
}

// Unique reverse edges alone would also allow two fans touching at
// just a vertex. Require one cycle before modifying either endpoint.
fn single_fan(v: u32) -> bool {
    let start = head(v);
    var c = start;
    let n = degree(v);
    for (var i=0u; i<n; i++) {
        let u = id(previous(c));
        var j = start;
        while j!=INVALID && id(following(j))!=u { j=next(j); }
        if j==INVALID { return false; }
        if j==start { return i+1u==n; }
        c=j;
    }
    return false;
}

// The intersection of the two links must be exactly the two opposite
// vertices, no edge.
fn link_ok(v: u32, u: u32) -> bool {
    if degree(u)>MAX_FAN || degree(u)<3u || !single_fan(u) { return false; }
    var a = INVALID;
    var b = INVALID;
    var shared_count = 0u;
    for (var c=head(v); c!=INVALID; c=next(c)) {
        let w = id(following(c));
        if w==u { a=id(previous(c)); }
        if id(previous(c))==u { b=w; }
        shared_count += u32(linked(u,w));
    }
    if a==b || max(a,b)==INVALID || shared_count!=2u ||
            !linked(u,a) || !linked(u,b) { return false; }
    for (var c=head(v); c!=INVALID; c=next(c)) {
        if min(id(following(c)),id(previous(c)))!=min(a,b) ||
            max(id(following(c)),id(previous(c)))!=max(a,b) { continue; }
        for (var k=head(u); k!=INVALID; k=next(k)) {
            if min(id(following(k)),id(previous(k)))==min(a,b) &&
               max(id(following(k)),id(previous(k)))==max(a,b) { return false; }
        }
    }
    return true;
}

fn aligned(a: SourceTriangle, b: SourceTriangle, cosine: f32) -> bool {
    if a.kind!=HIT || b.kind!=HIT { return false; }
    if cosine < 1. { return dot(normalize(a.area),normalize(b.area))>=cosine; }
    // Exact zero-angle policy. A dot product can round to one.
    let units = min(face_units(a),face_units(b));
    let x = grid_face(a,units);
    let y = grid_face(b,units);
    if !x.ok || !y.ok || dot(a.area,b.area)<=0. { return false; }
    let lo = min(x.p[0],min(x.p[1],x.p[2]));
    let hi = max(x.p[0],max(x.p[1],x.p[2]));
    for (var i=0u; i<3u; i++) {
        if !span_fits(min(lo,y.p[i]),max(hi,y.p[i])) ||
            orient3d_grid(x.p[0],x.p[1],x.p[2],y.p[i])!=0i { return false; }
    }
    return true;
}

fn sign_on(t: SourceTriangle, axis: u32) -> i32 {
    let g = grid_face(t,face_units(t));
    if !g.ok { return 0i; }
    return orient2d_grid(planar(g.p[0],axis),planar(g.p[1],axis),planar(g.p[2],axis));
}

fn safe(v: u32,o: Offer) -> bool {
    if o.keep!=INVALID && !link_ok(v,o.keep) { return false; }
    for (var c=head(v); c!=INVALID; c=next(c)) {
        let a = tri(c);
        // Compare within an operand, never across the Boolean crease.
        if o.kind==SIMPLIFY {
            for (var j=head(v); j!=INVALID; j=next(j)) {
                if j<c && side(c)==side(j) && !aligned(a,tri(j),options.flat) { return false; }
            }
        }
        if id(following(c))==o.keep || id(previous(c))==o.keep { continue; }
        let b = source_triangle(o.p,a.b,a.c);
        if !aligned(a,b,options.turn) { return false; }
        let n = abs(a.area);
        let axis = select(select(2u,1u,n.y>=n.z),0u,n.x>=max(n.y,n.z));
        let sign = sign_on(a,axis);
        if sign==0i || sign!=sign_on(b,axis) { return false; }
        if o.kind==SIMPLIFY && !aligned(a,b,options.flat) {return false;}
    }
    return true;
}

struct Sample {
    group: u32,
    uv: vec2f,
    normal: vec3f,
}
fn attr(c: u32,w: vec3f) -> Sample {
    let a = options.data[row(c)];
    var s: Sample;
    s.group = a.words[0];
    for (var j=0u; j<3u; j++) {
        let k = 7u+3u*j;
        s.uv += w[j]*bitcast<vec2f>(vec2u(a.words[1u+2u*j],a.words[2u+2u*j]));
        s.normal += w[j]*bitcast<vec3f>(vec3u(a.words[k],a.words[k+1u],a.words[k+2u]));
    }
    if (origin(c)&REVERSED)!=0u { s.normal = -s.normal; }
    return s;
}
fn compatible(a: Sample,b: Sample) -> bool {
    let d = a.uv-b.uv;
    // Distinct UVs may have a squared distance that underflows to zero.
    let same_uv = select(dot(d,d)<=options.uv*options.uv,all(a.uv==b.uv),options.uv==0.);
    if a.group!=b.group || !same_uv ||
       dot(a.normal,a.normal)<1e-20 || dot(b.normal,b.normal)<1e-20 { return false; }
    if all(a.normal==b.normal) { return true; }
    return options.normal < 1. && dot(normalize(a.normal),normalize(b.normal))>=options.normal;
}

// The survivor may have distinct material, texture and shading on A
// and B. Keep separate source corners even though geometry is welded.
struct Transfer { c: u32, w: vec3f }
fn replacement(c: u32,o: Offer) -> Transfer {
    if o.keep!=INVALID {
        var best = INVALID;
        for (var j=head(o.keep); j!=INVALID; j=next(j)) {
            if side(j)==side(c) { best=min(best,j); }
        }
        if best!=INVALID { return Transfer(best,donor(best).weights); }
        return Transfer(c,donor(c).weights);
    }
    if o.kind<=SNAP_EDGE && row(c)==row(o.at) { return Transfer(c,o.weights); }
    return Transfer(c,donor(c).weights);
}

fn attributes_ok(v: u32,o: Offer) -> bool {
    if options.protect==0u { return true; }
    for (var c=head(v); c!=INVALID; c=next(c)) {
        let a = attr(c,donor(c).weights);
        let survivor = replacement(c,o);
        if !compatible(a,attr(survivor.c,survivor.w)) { return false; }
        for (var k=head(v); k!=INVALID; k=next(k)) {
            if k<c && side(c)==side(k) && !compatible(a,attr(k,donor(k).weights)) { return false; }
        }
        if o.keep!=INVALID {
            for (var k=head(o.keep); k!=INVALID; k=next(k)) {
                if side(c)==side(k) && !compatible(a,attr(k,donor(k).weights)) { return false; }
            }
        }
    }
    return true;
}

// Claim closed stars in a deterministic order. No chain of moves or
// two edits of the same triangle can be accepted in this single round.
fn claim(v: u32, token: u32, check: bool) -> bool {
    if check {
        if atomicLoad(&work[base+v].claim)!=token { return false; }
    } else { atomicMin(&work[base+v].claim,token); }
    for (var c=head(v); c!=INVALID; c=next(c)) {
        let u = id(following(c));
        if check {
            if atomicLoad(&work[base+u].claim)!=token { return false; }
        } else { atomicMin(&work[base+u].claim,token); }
    }
    return true;
}

fn plan(m: u32,ctx: WorkgroupContext) {
    r=prior[m];
    base=3u*m*r.capacity;
    var lane: CleanupReport;
    lane.first_unmatched=INVALID;
    let live = r.status==INDEXED;
    let n = select(0u,r.faces*3u,live);
    let vertices = select(0u,r.vertices,live);
    for (var v=ctx.index; v<vertices; v+=WORKGROUP_SIZE) {
        atomicStore(&work[base+v].head,INVALID);
        atomicStore(&work[base+v].claim,INVALID);
        atomicStore(&work[base+v].degree,0u);
        work[base+v].position=pos(v);
        work[base+v].survivor=v;
        work[base+v].kind=0u;
        work[base+v].priority=INVALID;
    }
    storageBarrier();
    for (var c=ctx.index; c<n; c+=WORKGROUP_SIZE) {
        let v = id(c);
        let bits = flags(c);
        let i = base+c;
        work[i].next=atomicExchange(&work[base+v].head,c);
        atomicAdd(&work[base+v].degree,1u);
        work[i].vertex=v;
        work[i].origin=origin(c);
        work[i].flags=bits;
        work[i].source=origin(c);
        work[i].weights=donor(c).weights;
        lane.cut_edges+=u32((bits&CUT)!=0u);
        lane.new_edges+=u32((bits&NEW)!=0u);
    }
    storageBarrier();
    // Refuse to operate on an ambiguous weld. For high valence skip
    // editing this output and leave its certification to the builder.
    var large=0u;
    for (var v=ctx.index; v<vertices; v+=WORKGROUP_SIZE) {
        if degree(v)>MAX_FAN { large=1u; }
    }
    let high = reduce_sum_u32(large,ctx);
    if high==0u {
        for (var c=ctx.index; c<n; c+=WORKGROUP_SIZE) {
            if !linked(id(following(c)),id(c)) {
                lane.unmatched++;
                lane.first_unmatched=min(lane.first_unmatched,c);
                work[base+c].flags |= OPEN;
            }
        }
    }
    let unmatched=reduce_sum_u32(lane.unmatched,ctx);
    storageBarrier();
    let allow = high==0u && unmatched==0u && r.form!=SPLIT;
    for (var v=ctx.index; v<vertices; v+=WORKGROUP_SIZE) {
        if !allow || degree(v)<3u { lane.locked++; continue; }
        var o: Offer;
        var found=false;
        var phase=select(2u,0u,options.snap>0.);
        for (; phase<=2u; phase++) {
            o=propose(v,phase);
            if o.kind==INVALID { continue; }
            found=true;
            if single_fan(v) && safe(v,o) { break; }
        }
        if !found { continue; }
        lane.attempted++;
        if phase>2u { lane.geometry_rejections++; continue; }
        if !attributes_ok(v,o) { lane.attribute_rejections++; continue; }
        // 18 bits for at most 3*65536 vertex IDs. Prefer smaller moves
        // within each kind, then the stable ID for equal distance bins.
        let limit=select(options.snap,select(options.short_limit,options.simplify,
                         o.kind==SIMPLIFY),o.kind>=SHORT);
        let bin=u32(min(1.,o.d2/(limit*limit))*1023.);
        let token=(o.kind<<28u) | (bin<<18u) | v;
        work[base+v].phase=phase;
        work[base+v].priority=token;
        _ = claim(v,token,false);
        if o.keep!=INVALID { _ = claim(o.keep,token,false); }
    }
    storageBarrier();
    for (var v=ctx.index; v<vertices; v+=WORKGROUP_SIZE) {
        let token=work[base+v].priority;
        if token==INVALID { continue; }
        // All reads of geometry and attributes still see the original
        // indexed boundary. Recomputing the choice is order independent.
        let o=propose(v,work[base+v].phase);
        if !claim(v,token,true) || (o.keep!=INVALID && !claim(o.keep,token,true)) {
            lane.conflicts++;
            continue;
        }
        work[base+v].survivor=select(o.keep,v,o.keep==INVALID);
        work[base+v].position=o.p;
        work[base+v].kind=o.kind;
        lane.max_move=max(lane.max_move,sqrt(o.d2));
        lane.vertex_snaps+=u32(o.kind==SNAP_VERTEX);
        lane.edge_snaps+=u32(o.kind==SNAP_EDGE);
        lane.short_collapses+=u32(o.kind==SHORT);
        lane.simplifications+=u32(o.kind==SIMPLIFY);
        for (var c=head(v); c!=INVALID; c=next(c)) {
            let t=replacement(c,o);
            work[base+c].source=origin(t.c);
            work[base+c].weights=t.w;
        }
    }
    var out: CleanupReport;
    out.faces=n/3u;
    out.vertices=vertices;
    out.cut_edges=reduce_sum_u32(lane.cut_edges,ctx);
    out.new_edges=reduce_sum_u32(lane.new_edges,ctx);
    out.unmatched=unmatched;
    out.first_unmatched=reduce_min_u32(lane.first_unmatched,ctx);
    out.locked=reduce_sum_u32(lane.locked,ctx);
    out.attempted=reduce_sum_u32(lane.attempted,ctx);
    out.vertex_snaps=reduce_sum_u32(lane.vertex_snaps,ctx);
    out.edge_snaps=reduce_sum_u32(lane.edge_snaps,ctx);
    out.short_collapses=reduce_sum_u32(lane.short_collapses,ctx);
    out.simplifications=reduce_sum_u32(lane.simplifications,ctx);
    out.geometry_rejections=reduce_sum_u32(lane.geometry_rejections,ctx);
    out.attribute_rejections=reduce_sum_u32(lane.attribute_rejections,ctx);
    out.conflicts=reduce_sum_u32(lane.conflicts,ctx);
    out.max_move=reduce_max_f32(lane.max_move,ctx);
    if ctx.index==0u { reports[m]=out; }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_cleanup(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
                    @builtin(num_workgroups) groups: vec3u) {
    let slots=arrayLength(&prior)/max(1u,groups.x);
    for (var j=0u; j<slots; j++) { plan(group.x*slots+j,ctx); }
}
