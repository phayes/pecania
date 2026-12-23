//! Check indexed triangles for faults such as open edges and
//! self-intersections. These checks are read-only. Use one group per slot.
//! Incidence is by vertex ID. A descriptor never authorizes solid use.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::bits::float::ordered::{decode_ordered_f32,encode_ordered_f32};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::geom::box::{Box_3d_f32,box_empty_3d_f32,box_overlaps_3d_f32};
import nibe_gpu::spatial::morton::morton_code_3d;
import package::boolean::construction::{Reports,mesh_ready};
import package::mesh::layout::{EditWords,INVALID};
import package::geom::triangle_frame::{point_supported,triangle_frame};
import package::geom::contact::{face_axis,grid_coordinates,face_units,triangle_contact,ADJACENT,DISJOINT,UNRESOLVED};
import package::geom::source::{SourceTriangle,HIT};
import package::spatial::box_tree::{
    BoxTree,box_tree_words,box_tree_plan,box_tree_set_key,box_tree_sort,box_tree_item,box_tree_set_box,
    box_tree_join,box_tree_search,box_tree_search_after,box_tree_step,
};
import package::spatial::internal::orientation::{axis_box,turn,crosses_probe};
import package::spatial::prepared::triangle_bounds;

public const MANIFOLD = 1u;
public const CLOSED = 2u;
public const NONDEGENERATE = 4u;
public const SELF_INTERSECTION = 8u;
public const WINDING = 16u;
public const ORIENTATION = 32u;
public const QUALITY = 64u;
public const ALL = 127u;
const TOPOLOGY = MANIFOLD | CLOSED | WINDING;
const GEOMETRY = SELF_INTERSECTION | NONDEGENERATE | QUALITY;
const REQUIRED = TOPOLOGY | NONDEGENERATE | SELF_INTERSECTION;
public const SOLID = REQUIRED | ORIENTATION;

public const UNAVAILABLE = 1u;
public const BAD_INDEX = 2u;
public const UNSUPPORTED = 4u;
public const WORK_LIMIT = 8u;
public const PREREQUISITE = 16u;
public const EMPTY = 32u;

public struct CheckOptions {
    flags: u32,
    vertex_stride: u32,
    face_stride: u32,
    boolean_source: u32,
    generation: u32,
}

public struct MeshCheckReport {
    requested: u32,
    failed: u32,
    unresolved: u32,
    issues: u32,
    vertices: u32,
    faces: u32,
    slot: u32,
    generation: u32,
    bad_face: u32,
    other_face: u32,
    shortest_edge: u32,
    min_altitude_ratio: u32,
    witnesses: array<u32,7>,
    violations: array<u32,7>,
}

public fn passed(r: MeshCheckReport, flags: u32) -> bool {
    return flags != 0u && (flags & r.requested) == flags &&
        (flags & (r.failed | r.unresolved)) == 0u;
}

// Each lane gets separate limits for box visits and exact triangle tests.
// Contact and orientation checks each start with the full allowance.
// Running out leaves the check unresolved unless a failure is already known.
const BOX_TESTS = 262144u;
const EXACT_TESTS = 16384u;
// Maximum face count for comparing face bounding boxes directly.
const DIRECT_FACES = 768u;
// Use a search tree above that limit or when a direct scan could exceed
// the box test limit for a single lane.
fn wants_tree(faces:u32) -> bool {
    let per_lane=(faces+WORKGROUP_SIZE-1u)/WORKGROUP_SIZE;
    return faces>DIRECT_FACES || per_lane*faces>BOX_TESTS;
}

alias Points = ptr<storage,array<vec4f>,read>;
alias Indices = ptr<storage,array<u32>,read>;
alias Lists = ptr<storage,array<atomic<u32>>,read_write>;

struct State {
    failed: atomic<u32>,
    unknown: atomic<u32>,
    issues: atomic<u32>,
    bad_face: atomic<u32>,
    shortest: atomic<u32>,
    ratio: atomic<u32>,
    first: array<atomic<u32>,7>,
    counts: array<atomic<u32>,7>,
    // Bounds of all supported faces. Encoding coordinates in numerical order
    // lets lanes update each minimum and maximum with integer atomics.
    low: array<atomic<u32>,3>,
    high: array<atomic<u32>,3>,
}
var<workgroup> state: State;

fn fail(flag: u32, id: u32) {
    let i = countTrailingZeros(flag);
    atomicOr(&state.failed,flag);
    atomicMin(&state.first[i],id);
    atomicAdd(&state.counts[i],1u);
}
fn uncertain(flags:u32, why:u32) {
    atomicOr(&state.unknown,flags);
    atomicOr(&state.issues,why);
}

struct Slot {
    points: u32,
    indices: u32,
    heads: u32,
    next: u32,
    vertices: u32,
    faces: u32,
}
fn ids(t:Indices,s:Slot,i:u32) -> vec3u {
    let j = s.indices+3u*i;
    return vec3u((*t)[j],(*t)[j+1u],(*t)[j+2u]);
}
fn face(p:Points,s:Slot,u:vec3u) -> SourceTriangle {
    // This record is only for predicates. A thin triangle needs no
    // projection frame to participate in a contact or winding test.
    return SourceTriangle((*p)[s.points+u.x].xyz,0.,(*p)[s.points+u.y].xyz,HIT,
                          (*p)[s.points+u.z].xyz,vec3f());
}
fn ends(t:Indices,s:Slot,c:u32) -> vec2u {
    let tri = ids(t,s,c/3u);
    return vec2u(tri[(c+1u)%3u],tri[(c+2u)%3u]);
}

// Each incident triangle is an undirected edge in the vertex link.
// Inspect its endpoints for degree, direction and duplicate simplices.
// Walk the resulting path or cycle once to catch disconnected fans.
fn fan(t:Indices, lists:Lists, s:Slot, v:u32, flags:u32, limit:ptr<function,u32>, walk:ptr<function,u32>) {
    let head=atomicLoad(&(*lists)[s.heads+v]);
    if head==INVALID {
        if (flags & MANIFOLD)!=0u { fail(MANIFOLD,v); }
        return;
    }
    var start=head;
    var entry=ends(t,s,head).x;
    var count=0u;
    var open=0u;
    var duplicate=false;
    var over=false;
    var reversed=false;
    var c=head;
    while c!=INVALID {
        let e=ends(t,s,c);
        if e.x==e.y || any(e==vec2u(v)) {
            if (flags & MANIFOLD)!=0u { fail(MANIFOLD,v); }
            if (flags & (CLOSED | WINDING))!=0u { uncertain(flags & (CLOSED | WINDING),PREREQUISITE); }
            return;
        }
        var degree=vec2u();
        var same_direction=vec2<bool>();
        var d=head;
        while d!=INVALID {
            if *limit==0u { uncertain(flags & TOPOLOGY,WORK_LIMIT); return; }
            *limit-=1u;
            if d!=c {
                let other=ends(t,s,d);
                let a=any(other==vec2u(e.x));
                let b=any(other==vec2u(e.y));
                degree+=vec2u(u32(a),u32(b));
                duplicate=duplicate || (a && b);
                same_direction=vec2<bool>(same_direction.x || e.x==other.x,same_direction.y || e.y==other.y);
            }
            d=atomicLoad(&(*lists)[s.next+d]);
        }
        for(var k=0u;k<2u;k++) {
            if degree[k]==0u { open++; start=c; entry=e[k]; }
            if degree[k]>1u { over=true; }
            if degree[k]==1u && same_direction[k] { reversed=true; }
        }
        count++;
        c=atomicLoad(&(*lists)[s.next+c]);
    }
    if (flags & CLOSED)!=0u && (open!=0u || over) { fail(CLOSED,v); }
    if (flags & WINDING)!=0u {
        if over { uncertain(WINDING,PREREQUISITE); }
        if reversed { fail(WINDING,v); }
    }
    if (flags & MANIFOLD)==0u { return; }
    if duplicate || over || (open!=0u && open!=2u) { fail(MANIFOLD,v); return; }
    c=start;
    var seen=0u;
    while seen<count {
        let e=ends(t,s,c);
        entry=select(e.x,e.y,e.x==entry);
        var d=head;
        while d!=INVALID {
            if *walk==0u { uncertain(MANIFOLD,WORK_LIMIT); return; }
            *walk-=1u;
            if d!=c && any(ends(t,s,d)==vec2u(entry)) { break; }
            d=atomicLoad(&(*lists)[s.next+d]);
        }
        c=d;
        seen++;
        if c==INVALID || c==start { break; }
    }
    if seen!=count || c!=select(start,INVALID,open==2u) { fail(MANIFOLD,v); }
}

// Collect minima independently from the actual frame decision. Rescale
// before products so large triangles do not overflow the squared area.
fn edge_length(a:vec3f) -> f32 {
    let u=abs(a);
    let scale=max(u.x,max(u.y,u.z));
    if scale==0. { return 0.; }
    return scale*length(a/scale);
}
fn quality(a:SourceTriangle,i:u32) {
    let frame = triangle_frame(a.a,a.b,a.c);
    if frame.unit==0. { fail(QUALITY,i); }
    let ab=a.b-a.a;
    let ac=a.c-a.a;
    let bc=a.c-a.b;
    let span=max(abs(ab),max(abs(ac),abs(bc)));
    let extent=max(span.x,max(span.y,span.z));
    var ratio=0.;
    if extent>0. {
        let x=ab/extent;
        let y=ac/extent;
        let z=bc/extent;
        let longest=max(dot(x,x),max(dot(y,y),dot(z,z)));
        ratio=length(cross(x,y))/longest;
    }
    atomicMin(&state.shortest,bitcast<u32>(min(edge_length(ab),min(edge_length(ac),edge_length(bc)))));
    atomicMin(&state.ratio,bitcast<u32>(ratio));
}

fn inspect_face(t:Indices,p:Points,s:Slot,i:u32,flags:u32) {
    let u=ids(t,s,i);
    let a=face(p,s,u);
    if !point_supported(a.a) || !point_supported(a.b) || !point_supported(a.c) {
        uncertain(flags & GEOMETRY,UNSUPPORTED);
        return;
    }
    if (flags & QUALITY)!=0u { quality(a,i); }
    if (flags & (NONDEGENERATE | SELF_INTERSECTION))!=0u {
        let g=grid_coordinates(a,face_units(a));
        if !g.ok {
            uncertain(flags & (NONDEGENERATE | SELF_INTERSECTION),UNSUPPORTED);
        } else if face_axis(g.p[0],g.p[1],g.p[2])==3u {
            if (flags & NONDEGENERATE)!=0u { fail(NONDEGENERATE,i); }
            if (flags & SELF_INTERSECTION)!=0u { uncertain(SELF_INTERSECTION,PREREQUISITE); }
        }
    }
}

fn supported(a:SourceTriangle) -> bool {
    return point_supported(a.a) && point_supported(a.b) && point_supported(a.c);
}

// Build a searchable tree using box centers to group nearby faces.
// Empty boxes keep unsupported faces out of the results.
// All lanes call in uniform control flow with the same plan and
// box_tree_words(s.faces) reserved words. No extra scratch is needed.
// The call synchronizes bounds and storage writes and ends with storageBarrier().
fn face_tree(t:Indices,p:Points,s:Slot,words:EditWords,plan:BoxTree,ctx:WorkgroupContext) -> BoxTree {
    for(var i=ctx.index;i<s.faces;i+=WORKGROUP_SIZE) {
        let a=face(p,s,ids(t,s,i));
        if !supported(a) { continue; }
        let box=triangle_bounds(a);
        for(var k=0u;k<3u;k++) {
            atomicMin(&state.low[k],encode_ordered_f32(box.low[k]));
            atomicMax(&state.high[k],encode_ordered_f32(box.high[k]));
        }
    }
    workgroupBarrier();

    // Without supported faces, no key calculation needs these bounds.
    var low:vec3f;
    var high:vec3f;
    for(var k=0u;k<3u;k++) {
        let first=atomicLoad(&state.low[k]);
        let last=atomicLoad(&state.high[k]);
        if first>last { continue; }
        low[k]=decode_ordered_f32(first);
        high[k]=decode_ordered_f32(last);
    }
    for(var i=ctx.index;i<s.faces;i+=WORKGROUP_SIZE) {
        let a=face(p,s,ids(t,s,i));
        var key=INVALID;
        if supported(a) {
            let box=triangle_bounds(a);
            key=morton_code_3d(0.5*box.low+0.5*box.high,low,high);
        }
        box_tree_set_key(words,plan,i,key);
    }
    storageBarrier();

    let tree=box_tree_sort(words,plan,ctx);
    for(var place=ctx.index;place<s.faces;place+=WORKGROUP_SIZE) {
        let a=face(p,s,ids(t,s,box_tree_item(words,tree,place)));
        var box=box_empty_3d_f32();
        if supported(a) { box=triangle_bounds(a); }
        box_tree_set_box(words,tree,place,box);
    }
    storageBarrier();
    box_tree_join(words,tree,ctx);
    return tree;
}

// Count one box test (0) or triangle test (1) for this lane.
// If the lane has no tests of that kind left, report WORK_LIMIT and return false.
fn spend(budget:ptr<function,vec2u>,kind:u32,flag:u32) -> bool {
    if (*budget)[kind]==0u { uncertain(flag,WORK_LIMIT); return false; }
    (*budget)[kind]--;
    return true;
}

fn contact(a:SourceTriangle,b:SourceTriangle,u:vec3u,v:vec3u,i:u32,j:u32) {
    let relation=triangle_contact(a,b,u,v,true);
    if relation==UNRESOLVED { uncertain(SELF_INTERSECTION,UNSUPPORTED); }
    else if relation!=DISJOINT && relation!=ADJACENT {
        // Put the smaller face ID in the high 16 bits so the lowest pair
        // wins regardless of which intersection we find first.
        fail(SELF_INTERSECTION,(min(i,j)<<16u)|max(i,j));
    }
}

// Check this face against later faces only, so each pair counts once.
// Triangles can touch only if their bounding boxes overlap.
fn contacts(t:Indices,p:Points,s:Slot,words:EditWords,tree:BoxTree,place:u32,budget:ptr<function,vec2u>) {
    var i=place;
    if tree.count!=0u { i=box_tree_item(words,tree,place); }
    let u=ids(t,s,i);
    let a=face(p,s,u);
    if !supported(a) { return; }
    let box=triangle_bounds(a);

    // Without a tree, faces are already in ID order.
    if tree.count==0u {
        for(var j=i+1u;j<s.faces;j++) {
            if !spend(budget,0u,SELF_INTERSECTION) { return; }
            let v=ids(t,s,j);
            let b=face(p,s,v);
            if !supported(b) || !box_overlaps_3d_f32(triangle_bounds(b),box) { continue; }
            if !spend(budget,1u,SELF_INTERSECTION) { return; }
            contact(a,b,u,v,i,j);
        }
        return;
    }

    // Search later positions in the tree, where face IDs may be out of order.
    var search=box_tree_search_after(tree,place);
    while !search.done {
        if !spend(budget,0u,SELF_INTERSECTION) { return; }
        let found=box_tree_step(words,tree,&search,box);
        if found==INVALID { continue; }
        if !spend(budget,1u,SELF_INTERSECTION) { return; }
        let j=box_tree_item(words,tree,found);
        let v=ids(t,s,j);
        contact(a,face(p,s,v),u,v,i,j);
    }
}

// Same symbolic ray and parity rule as prepared solids, over raw corners.
fn direction(t:Indices,p:Points,s:Slot,words:EditWords,tree:BoxTree,i:u32,budget:ptr<function,vec2u>) {
    let a=face(p,s,ids(t,s,i));
    let g=grid_coordinates(a,face_units(a));
    let axis=face_axis(g.p[0],g.p[1],g.p[2]);
    if !g.ok || axis==3u { uncertain(ORIENTATION,UNSUPPORTED); return; }
    var parity=0u;
    let ray=axis_box(a.a,axis);
    if tree.count==0u {
        // Earlier checks confirmed that we can test every face against the ray.
        for(var j=0u;j<s.faces;j++) {
            if j==i { continue; }
            if !spend(budget,0u,ORIENTATION) { return; }
            let b=face(p,s,ids(t,s,j));
            if !box_overlaps_3d_f32(triangle_bounds(b),ray) { continue; }
            if !spend(budget,1u,ORIENTATION) { return; }
            let above=crosses_probe(a,b,axis);
            if above<0i { uncertain(ORIENTATION,UNSUPPORTED); return; }
            parity^=u32(above);
        }
    } else {
        // Skip whole groups of faces whose boxes miss the ray.
        var search=box_tree_search(tree);
        while !search.done {
            if !spend(budget,0u,ORIENTATION) { return; }
            let found=box_tree_step(words,tree,&search,ray);
            if found==INVALID { continue; }
            let j=box_tree_item(words,tree,found);
            if j==i { continue; }
            if !spend(budget,1u,ORIENTATION) { return; }
            let above=crosses_probe(a,face(p,s,ids(t,s,j)),axis);
            if above<0i { uncertain(ORIENTATION,UNSUPPORTED); return; }
            parity^=u32(above);
        }
    }
    if (turn(g,axis)>0i)!=(parity==0u) { fail(ORIENTATION,i); }
}

fn fits(slot:u32,stride:u32,length:u32) -> bool {
    return stride!=0u && slot<length/stride;
}

/// Returns a report on the mesh in `slot`. Use positive strides
/// of at most 196,608 vertices and 65,536 faces. Counts must fit those strides.
///
/// Reserve storage per slot according to the checks requested.
///
/// - `MANIFOLD`, `CLOSED`, `WINDING` and `ORIENTATION` need
///   `vertex_stride + 3 * face_stride` words in `lists`.
/// - `SELF_INTERSECTION` and `ORIENTATION` need `box_tree_words(face_stride)`
///   words in `words`.
///
/// Other checks leave these buffers unused. Neither needs initialization.
/// If a required buffer is too small, all requested checks are unresolved
/// with `UNAVAILABLE`.
///
/// Every lane must call this collective in uniform control flow for the same
/// slot and options. It needs no extra scratch words and finishes with
/// `workgroupBarrier()`. Call `storageBarrier()` before reusing either buffer
/// in the same dispatch.
public fn validate(slot:u32,options:CheckOptions,counts:ptr<storage,array<vec2u>,read>,
                   p:Points,t:Indices,source:Reports,lists:Lists,words:EditWords,
                   ctx:WorkgroupContext)->MeshCheckReport {
    var out:MeshCheckReport;
    out.requested=options.flags;
    out.slot=slot;
    out.generation=options.generation;
    let vc=options.vertex_stride;
    let fc=options.face_stride;
    let stride=vc+3u*fc;
    let orient=(options.flags & ORIENTATION)!=0u;
    let flags=options.flags | select(0u,REQUIRED,orient);
    let topology=(flags & TOPOLOGY)!=0u;
    let pairs=(flags & SELF_INTERSECTION)!=0u;
    var ready=slot<arrayLength(counts) && vc<=196608u && fc<=65536u &&
        fits(slot,vc,arrayLength(p)) && fits(slot,3u*fc,arrayLength(t)) &&
        (!topology || fits(slot,stride,arrayLength(lists))) && options.flags<=ALL;
    // Check the face limit before computing the tree size.
    var room=0u;
    if ready && pairs {
        room=box_tree_words(fc);
        ready=fits(slot,room,arrayLength(words));
    }
    if ready {
        let n=(*counts)[slot];
        out.vertices=n.x;
        out.faces=n.y;
        ready=n.x<=vc && n.y<=fc;
        if options.boolean_source!=0u {
            ready=ready && mesh_ready(source,slot);
            if ready {
                let r=(*source)[slot];
                ready=r.capacity==fc && vc==3u*fc && r.vertices==n.x && r.faces==n.y;
            }
        }
    }
    let s=Slot(slot*vc,3u*slot*fc,slot*stride,slot*stride+vc,out.vertices,out.faces);
    if ctx.index==0u {
        atomicStore(&state.failed,0u);
        atomicStore(&state.unknown,0u);
        atomicStore(&state.issues,0u);
        atomicStore(&state.bad_face,INVALID);
        atomicStore(&state.shortest,INVALID);
        atomicStore(&state.ratio,INVALID);
        for(var i=0u;i<7u;i++) {
            atomicStore(&state.first[i],INVALID);
            atomicStore(&state.counts[i],0u);
        }
        for(var i=0u;i<3u;i++) {
            atomicStore(&state.low[i],INVALID);
            atomicStore(&state.high[i],0u);
        }
    }
    workgroupBarrier();
    if !ready { uncertain(flags,UNAVAILABLE); }
    else if s.faces==0u {
        uncertain(flags & (ORIENTATION|QUALITY),select(PREREQUISITE,EMPTY,s.vertices==0u));
    } else if flags!=0u {
        for(var i=ctx.index;i<s.faces;i+=WORKGROUP_SIZE) {
            let u=ids(t,s,i);
            if any(u>=vec3u(s.vertices)) {
                atomicMin(&state.bad_face,i);
                uncertain(flags,BAD_INDEX);
            }
        }
    }
    workgroupBarrier();
    let safe=ready && atomicLoad(&state.bad_face)==INVALID;
    if safe && topology {
        for(var v=ctx.index;v<s.vertices;v+=WORKGROUP_SIZE) {
            atomicStore(&(*lists)[s.heads+v],INVALID);
        }
    }
    storageBarrier();
    if safe && topology {
        for(var c=ctx.index;c<3u*s.faces;c+=WORKGROUP_SIZE) {
            let v=(*t)[s.indices+c];
            atomicStore(&(*lists)[s.next+c],atomicExchange(&(*lists)[s.heads+v],c));
        }
    }
    storageBarrier();
    if safe && topology {
        // A connectivity walk must never consume the edge incidence budget.
        var limit=262144u;
        var walk=262144u;
        for(var v=ctx.index;v<s.vertices;v+=WORKGROUP_SIZE) {
            fan(t,lists,s,v,flags,&limit,&walk);
        }
    }
    if safe && (flags & GEOMETRY)!=0u {
        for(var i=ctx.index;i<s.faces;i+=WORKGROUP_SIZE) { inspect_face(t,p,s,i,flags); }
    }
    workgroupBarrier();
    // A flat or unsupported face makes coverage incomplete. Still find
    // definite contacts elsewhere. The narrow test checks both grids.
    let searched=broadcast_u32(select(0u,s.faces,safe && pairs),0u,ctx);
    var tree:BoxTree;
    if wants_tree(searched) { tree=face_tree(t,p,s,words,box_tree_plan(slot*room,searched),ctx); }
    if searched!=0u {
        var budget=vec2u(BOX_TESTS,EXACT_TESTS);
        for(var i=ctx.index;i<searched;i+=WORKGROUP_SIZE) { contacts(t,p,s,words,tree,i,&budget); }
    }
    workgroupBarrier();
    if safe && orient && s.faces>0u {
        if ((atomicLoad(&state.failed)|atomicLoad(&state.unknown)) & REQUIRED)!=0u {
            uncertain(ORIENTATION,PREREQUISITE);
        } else {
            var budget=vec2u(BOX_TESTS,EXACT_TESTS);
            for(var i=ctx.index;i<s.faces;i+=WORKGROUP_SIZE) { direction(t,p,s,words,tree,i,&budget); }
        }
    }
    workgroupBarrier();
    out.failed=options.flags & atomicLoad(&state.failed);
    out.unresolved=options.flags & atomicLoad(&state.unknown) & ~out.failed;
    out.issues=atomicLoad(&state.issues);
    out.bad_face=atomicLoad(&state.bad_face);
    out.shortest_edge=atomicLoad(&state.shortest);
    out.min_altitude_ratio=atomicLoad(&state.ratio);
    out.other_face=INVALID;
    for(var i=0u;i<7u;i++) {
        out.witnesses[i]=INVALID;
        if (out.failed & (1u<<i))!=0u {
            out.witnesses[i]=atomicLoad(&state.first[i]);
            out.violations[i]=atomicLoad(&state.counts[i]);
        }
    }
    if (out.failed & SELF_INTERSECTION)!=0u {
        out.other_face=out.witnesses[3]&65535u;
        out.witnesses[3]>>=16u;
    }
    // Wait for all lanes to copy their reports before the next call clears state.
    workgroupBarrier();
    return out;
}
