// One active workgroup per mesh. A bounded outer schedule repeatedly
// legalizes free diagonals, then inserts a worst sample if necessary.
// Each entry point uses at most eight storage bindings.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::workgroup::layout::{
    INVALID, MeshDesc, mesh_desc_checked, mesh_desc_checked_rows,
    set_mesh_revision, set_mesh_growth, face_edges, packed_edge,
};
import mopmesh::workgroup::validate::{ValidationReport, VALIDATION_OK};
import mopmesh::workgroup::segment::{SegmentResult, SEGMENT_OK};
import mopmesh::workgroup::grid::{delaunay_grid, GRID_SPAN, GRID_DEGENERATE, GRID_WINDING};
import mopmesh::workgroup::query::face_corners;
import mopmesh::workgroup::height::{
    HeightError, height_error_grid, height_error_cmp, height_error_over,
    HEIGHT_SPAN, HEIGHT_DEGENERATE, HEIGHT_VERTEX, HEIGHT_EDGE, HEIGHT_FACE,
};
import mopmesh::workgroup::dirty::{
    DirtyFaces, dirty_faces, dirty_reset, mark_face, dirty_count, dirty_face_at, dirty_clear,
};
import mopmesh::workgroup::select::{FlipState, flip_scratch, flip_select};
import mopmesh::workgroup::batch::{
    flip_begin, flip_offer, flip_request, flip_candidate_count, flip_selected,
    flip_apply_one, flip_applied, flip_end, FLIP_RESULT_FLIPPED, FLIP_RESULT_INVALID,
};
import mopmesh::workgroup::growth::{GrowthRows, GrowthRoom, growth_limit};
import mopmesh::workgroup::insert::{INSERT_COST, insert_offer, insert_delta, insert_initialize, insert_commit};
import mopmesh::workgroup::split::{split_offer, split_cost, split_delta, split_initialize, split_commit};

const RUN = 0u;
const MEASURE = 1u;
const DONE = 2u;
const FULL = 3u;
const BAD_INPUT = 4u;
const BAD_FLIP = 5u;
const BAD_CACHE = 6u;
const PARENT_NOT_READY = 7u;
const PARENT_EDGE = 0x80000000u;

struct Sample {
    point: vec3i, // projected coordinates, elevation
    id: u32, // stable across input permutations
}
struct Vertex {
    value: Sample,
    parents: vec3u, // creation stencil, INVALID third ID on an edge
    level: u32,
}
struct Cached {
    error: HeightError,
    index: u32, // sample buffer index, INVALID for no sample
    parent: u32, // immutable coarse face ID after promotion
    material: u32, // inherited from that face, independent of the error cache
}
struct ChildRequest {
    tolerance: u32,
    cutoff: i32, // level-specific material classification
}
struct State {
    status: u32,
    first: u32,
    samples: u32,
    tolerance: u32,
    base: u32,
    capacity: u32, // dirty list provisioned through the last growth
    passes: u32,
    flips: u32,
    evaluated: u32,
    full_work: u32,
    splits: u32,
    inserted: u32,
    peak: HeightError, // last completed measurement, before any subsequent edit
    winner: u32, // stable sample ID
    pauses: u32,
    measurements: u32,
    full_mode: u32, // compare to a full recomputation
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read_write> labels: array<u32>;
@group(0) @binding(3) var<storage, read_write> dirty: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> states: array<State>;
// First three words double as indirect arguments. Copy them into the
// INDIRECT buffer for a bounded set of rounds. IDs start at offset three.
@group(0) @binding(5) var<storage, read_write> jobs: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> edits: array<u32>;
@group(0) @binding(8) var<storage, read_write> cache: array<Cached>;
@group(0) @binding(9) var<storage, read> samples: array<Sample>;
@group(0) @binding(10) var<storage, read> segments: array<SegmentResult>;
@group(0) @binding(11) var<storage, read> checks: array<ValidationReport>;
@group(0) @binding(12) var<storage, read> child_requests: array<ChildRequest>;

fn list(m: u32) -> DirtyFaces {
    return dirty_faces(&dirty, states[m].base, states[m].capacity);
}

// The host preflights the per-mesh records and the grid domain.
// Segment recovery uses an earlier pass and its output must be current.
@compute @workgroup_size(WORKGROUP_SIZE)
fn begin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh,m);
    let q = list(m);
    let ok = checked.ok && q.ok && q.capacity >= checked.desc.face_capacity
        && checked.desc.face_base + checked.desc.face_capacity <= arrayLength(&cache)
        && segments[m].status == SEGMENT_OK && checks[m].status == VALIDATION_OK;
    if broadcast_u32(select(0u,1u,ok),0u,ctx) == 0u {
        if ctx.index == 0u { states[m].status = BAD_INPUT; }
        return;
    }
    dirty_reset(&dirty,q,ctx);
    for (var f = ctx.index; f < checked.desc.face_count; f += WORKGROUP_SIZE) {
        cache[checked.desc.face_base+f].parent = INVALID;
        cache[checked.desc.face_base+f].material = 0u;
        _ = mark_face(&dirty,q,f);
    }
}

// Run on a fresh GPU copy of the settled level. Existing labels keep
// their meaning. Every formerly free coarse edge becomes a support for
// a collinear chain of protected children. Free edges introduced later
// therefore have the same parent on both sides.
@compute @workgroup_size(WORKGROUP_SIZE)
fn begin_child(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh,m);
    let d = checked.desc;
    let request = child_requests[m];
    let ready = checked.ok && checks[m].status == VALIDATION_OK
        && states[m].status == DONE && request.tolerance <= states[m].tolerance
        && d.vertex_base+d.vertex_capacity <= arrayLength(&vertices)
        && d.edge_base+d.edge_capacity <= arrayLength(&labels)
        && d.face_base+d.face_capacity <= arrayLength(&cache);
    storageBarrier();
    // The parent snapshot owns its diagnostics. Count only work done
    // at this level, including zero work for a refused promotion.
    if ctx.index == 0u {
        states[m].passes = 0u;
        states[m].flips = 0u;
        states[m].evaluated = 0u;
        states[m].full_work = 0u;
        states[m].splits = 0u;
        states[m].inserted = 0u;
        states[m].pauses = 0u;
        states[m].measurements = 0u;
        states[m].winner = INVALID;
        states[m].peak = HeightError();
    }
    if broadcast_u32(select(0u,1u,ready),0u,ctx) == 0u {
        if ctx.index == 0u { states[m].status = PARENT_NOT_READY; }
        return;
    }
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let at = d.edge_base+e;
        if labels[at] == 0u { labels[at] = PARENT_EDGE | e; }
    }
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        let ids = d.vertex_base+face_corners(&mesh,d,f);
        let high = max(vertices[ids.x].value.point.z,
            max(vertices[ids.y].value.point.z,vertices[ids.z].value.point.z));
        cache[d.face_base+f].parent = f;
        cache[d.face_base+f].material = select(1u,2u,high >= request.cutoff);
    }
    // Geometry and samples are unchanged. Keep the settled error cache,
    // including any candidates below the previous tolerance.
    storageBarrier();
    if ctx.index == 0u {
        states[m].status = RUN;
        states[m].tolerance = request.tolerance;
    }
}

@compute @workgroup_size(1)
fn resume(@builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if states[m].status == FULL { states[m].status = RUN; }
}

@compute @workgroup_size(1)
fn schedule(@builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if states[m].status == RUN {
        let slot = atomicAdd(&jobs[0],1u);
        atomicStore(&jobs[3u+slot],m);
    }
}

var<workgroup> flips: FlipState;
var<workgroup> failed: atomic<u32>;

// Only lane zero reads or writes this mutable status in either edit
// dispatch. An ID can outlive its active state in the current list.
fn tile_status(m: u32, ctx: WorkgroupContext) -> u32 {
    var status = 0u;
    if ctx.index == 0u { status = states[m].status; }
    return broadcast_u32(status,0u,ctx);
}

// One parallel batch of disjoint flips. Measure only when no unconstrained
// edge wants a flip. A failed request must not look like convergence.
@compute @workgroup_size(WORKGROUP_SIZE)
fn legalize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = atomicLoad(&jobs[3u+group.x]);
    if tile_status(m,ctx) != RUN { return; }
    let checked = mesh_desc_checked(&mesh,m,arrayLength(&claims),arrayLength(&edits));
    let d = checked.desc;
    let q = list(m);
    let ok = checked.ok && q.ok && q.capacity >= d.face_capacity
        && d.vertex_base+d.vertex_capacity <= arrayLength(&vertices)
        && d.edge_base+d.edge_capacity <= arrayLength(&labels);
    if broadcast_u32(select(0u,1u,ok),0u,ctx) == 0u {
        if ctx.index == 0u { states[m].status = BAD_INPUT; }
        return;
    }
    let s = flip_scratch(d);
    flip_begin(&claims,&edits,d,s,0u,&flips,ctx);
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let quad = flip_offer(&mesh,d,e);
        var wanted = false;
        if quad.ok && labels[d.edge_base+e] == 0u {
            let a = vertices[d.vertex_base+quad.a].value.point.xy;
            let b = vertices[d.vertex_base+quad.b].value.point.xy;
            let c = vertices[d.vertex_base+quad.c].value.point.xy;
            let p = vertices[d.vertex_base+quad.d].value.point.xy;
            let choice = delaunay_grid(a,b,c,p);
            if choice.status == GRID_SPAN || choice.status == GRID_WINDING || choice.status == GRID_DEGENERATE {
                atomicStore(&failed,1u);
            }
            wanted = choice.wanted;
        }
        flip_request(&edits,s,quad,wanted,&flips);
    }
    flip_select(&mesh,&claims,&edits,d,s,4u,42u,d.edge_count,&flips,ctx);
    let count = flip_candidate_count(&flips);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let selected_quad = flip_selected(&mesh,&edits,d,s,i);
        if selected_quad.ok {
            let delta = flip_apply_one(&mesh,&edits,d,s,selected_quad);
            let x = mark_face(&dirty,q,delta.faces.x);
            let y = mark_face(&dirty,q,delta.faces.y);
            if !x || !y { atomicStore(&failed,1u); }
        }
    }
    flip_applied(&flips,ctx);
    flip_end(&edits,s,&flips,ctx);
    if ctx.index == 0u {
        let changed = edits[s.results+FLIP_RESULT_FLIPPED];
        states[m].passes++;
        states[m].flips += changed;
        if changed != 0u { set_mesh_revision(&mesh,m,d.revision+1u); }
        if atomicLoad(&failed) != 0u || edits[s.results+FLIP_RESULT_INVALID] != 0u
            || (count != 0u && changed == 0u) {
            states[m].status = BAD_FLIP;
        } else if count == 0u {
            states[m].status = MEASURE;
        }
    }
}

// A total order independent of sample array order and dirty append order.
// On a shared edge both faces compute the same rational error.
fn prefer(a: Cached, fa: u32, b: Cached, fb: u32) -> bool {
    if a.index == INVALID { return false; }
    if b.index == INVALID { return true; }
    let order = height_error_cmp(a.error,b.error);
    if order != 0 { return order > 0; }
    let p = samples[a.index].point;
    let r = samples[b.index].point;
    if p.x != r.x { return p.x < r.x; }
    if p.y != r.y { return p.y < r.y; }
    return fa < fb;
}

fn evaluate(d: MeshDesc, f: u32, first: u32, n: u32) -> Cached {
    var best: Cached;
    best.index = INVALID;
    let ids = face_corners(&mesh,d,f);
    if any(ids >= vec3(d.vertex_count)) { atomicStore(&failed,1u); return best; }
    let a = vertices[d.vertex_base+ids.x].value.point;
    let b = vertices[d.vertex_base+ids.y].value.point;
    let c = vertices[d.vertex_base+ids.z].value.point;
    for (var i = 0u; i < n; i++) {
        let index = first+i;
        let err = height_error_grid(a,b,c,samples[index].point);
        if err.site == HEIGHT_SPAN || err.site == HEIGHT_DEGENERATE
            || (err.site == HEIGHT_VERTEX && height_error_over(err,0u)) {
            atomicStore(&failed,1u);
        }
        if err.site == HEIGHT_EDGE || err.site == HEIGHT_FACE {
            let candidate = Cached(err,index,INVALID,0u);
            if prefer(candidate,f,best,f) { best = candidate; }
        }
    }
    return best;
}

fn better_face(d: MeshDesc, a: u32, b: u32) -> u32 {
    if a == INVALID { return b; }
    if b == INVALID { return a; }
    return select(b,a,prefer(cache[d.face_base+a],a,cache[d.face_base+b],b));
}

// Non-power-of-two workgroups keep the unpaired middle lane in each round.
var<workgroup> winners: array<u32,256>;
fn best_face(d: MeshDesc, ctx: WorkgroupContext) -> u32 {
    var best = INVALID;
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        if cache[d.face_base+f].index != INVALID { best = better_face(d,f,best); }
    }
    winners[ctx.index] = best;
    workgroupBarrier();
    var n = WORKGROUP_SIZE;
    while n > 1u {
        let half = (n+1u)/2u;
        if ctx.index < n-half {
            winners[ctx.index] = better_face(d,winners[ctx.index],winners[ctx.index+half]);
        }
        workgroupBarrier();
        n = half;
    }
    return workgroupUniformLoad(&winners[0]);
}

fn remember(d: MeshDesc, sample: Sample, parents: vec3u) {
    var level = 0u;
    for (var i = 0u; i < 3u; i++) {
        if parents[i] != INVALID { level = max(level,vertices[d.vertex_base+parents[i]].level); }
    }
    vertices[d.vertex_base+d.vertex_count] = Vertex(sample,parents,level+1u);
}

fn inherit(d: MeshDesc, source: u32, child: u32) {
    cache[d.face_base+child].parent = cache[d.face_base+source].parent;
    cache[d.face_base+child].material = cache[d.face_base+source].material;
}

fn note(q: DirtyFaces, f: u32) {
    if !mark_face(&dirty,q,f) { atomicStore(&failed,1u); }
}

// The argmax admits at most one point. One lane owns the complete edit.
// Checked topology, every application array and the dirty list all have
// space for the same capacity. On FULL leave the winner in the cache.
fn commit(m: u32, d: MeshDesc, q: DirtyFaces, f: u32) -> GrowthRows {
    let no_edit = GrowthRows();
    states[m].winner = INVALID;
    states[m].peak = HeightError();
    if f == INVALID { states[m].status = DONE; return no_edit; }
    let choice = cache[d.face_base+f];
    let p = samples[choice.index];
    states[m].winner = p.id;
    states[m].peak = choice.error;
    if !height_error_over(choice.error, states[m].tolerance) {
        states[m].status = DONE;
        return no_edit;
    }
    let unbounded = GrowthRoom(GrowthRows(INVALID,INVALID,INVALID),INVALID);
    var cost = INSERT_COST;
    if choice.error.site == HEIGHT_EDGE {
        let e = packed_edge(face_edges(&mesh,d,f)[choice.error.slot]);
        let site = split_offer(&mesh,d,e);
        if !site.ok { states[m].status = BAD_INPUT; return no_edit; }
        cost = split_cost(site.boundary);
        if growth_limit(d,cost,unbounded) != 0u {
            let delta = split_delta(d,site,0u);
            remember(d,p,vec3(site.ends,INVALID));
            split_initialize(&mesh,d,site,0u);
            labels[d.edge_base+delta.other] = labels[d.edge_base+e];
            for (var i = 0u; i < 2u; i++) {
                if site.faces[i] == INVALID { continue; }
                labels[d.edge_base+delta.spokes[i]] = 0u;
                inherit(d,site.faces[i],delta.children[i]);
                note(q,site.faces[i]);
                note(q,delta.children[i]);
            }
            split_commit(&mesh,d,site,0u);
            states[m].splits++;
            states[m].status = RUN;
            return cost;
        }
    } else if growth_limit(d,cost,unbounded) != 0u {
        let site = insert_offer(&mesh,d,f);
        if !site.ok { states[m].status = BAD_INPUT; return no_edit; }
        let delta = insert_delta(d,f,0u);
        remember(d,p,site.vertices);
        insert_initialize(&mesh,d,site,0u);
        for (var i = 0u; i < 3u; i++) {
            labels[d.edge_base+delta.spokes[i]] = 0u;
            if i != 0u { inherit(d,f,delta.faces[i]); }
            note(q,delta.faces[i]);
        }
        insert_commit(&mesh,d,f,0u);
        states[m].inserted++;
        states[m].status = RUN;
        return cost;
    }
    states[m].pauses++;
    states[m].status = FULL;
    return no_edit;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn refine(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = atomicLoad(&jobs[3u+group.x]);
    if tile_status(m,ctx) != MEASURE { return; }
    // The preceding legalization checked vertex and label bindings.
    let checked = mesh_desc_checked_rows(&mesh,m);
    let d = checked.desc;
    let q = list(m);
    let n = dirty_count(&dirty,q,ctx);
    let first = states[m].first;
    let count = states[m].samples;
    let ok = checked.ok && n <= d.face_count && q.capacity >= d.face_capacity
        && d.face_base+d.face_capacity <= arrayLength(&cache)
        && first <= arrayLength(&samples) && count <= arrayLength(&samples)-first;
    if broadcast_u32(select(0u,1u,ok),0u,ctx) == 0u {
        if ctx.index == 0u { states[m].status = BAD_CACHE; }
        return;
    }
    let full = states[m].full_mode != 0u;
    let work = select(n,d.face_count,full);
    for (var i = ctx.index; i < work; i += WORKGROUP_SIZE) {
        var f = i;
        if !full { f = dirty_face_at(&dirty,q,i); }
        if f >= d.face_count { atomicStore(&failed,1u); continue; }
        let value = evaluate(d,f,first,count);
        cache[d.face_base+f].index = value.index;
        cache[d.face_base+f].error = value.error;
    }
    dirty_clear(&dirty,q,ctx);
    workgroupBarrier();
    if broadcast_u32(atomicLoad(&failed),0u,ctx) != 0u {
        if ctx.index == 0u { states[m].status = BAD_CACHE; }
        return;
    }
    let winner = best_face(d,ctx);
    storageBarrier();
    var added = GrowthRows();
    if ctx.index == 0u {
        states[m].evaluated += work;
        states[m].full_work += d.face_count;
        states[m].measurements++;
        added = commit(m,d,q,winner);
    }
    storageBarrier();
    if ctx.index == 0u && added.vertices != 0u {
        set_mesh_growth(&mesh,m,vec3(d.vertex_count+added.vertices,
            d.edge_count+added.edges,d.face_count+added.faces),d.revision+1u);
        if atomicLoad(&failed) != 0u { states[m].status = BAD_CACHE; }
    }
}
