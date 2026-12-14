import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::layout::{mesh_desc, INVALID, face_vertices};
import mopmesh::workgroup::validate::{
    ValidationRules, ValidationState, validate_mesh_with_rules, VALIDATION_OK,
};
import mopmesh::workgroup::simplify::{
    Job, Vertex, Face, simplification, start_simplification, simplify_one, simplify_batch,
    concurrent, simplification_words, REACHED, CONSTRAINED, STALE, RESOURCE,
};
import mopmesh::workgroup::remesh::{choose_edit, split_long, SELECTED, NO_EDIT, BAD_INPUT};
import mopmesh::workgroup::legalize::{
    GridState, legalize_mesh, GRID_BUDGET, GRID_CONVERGED, REFUSED_DEGENERATE,
};
import package::flat_support::{build_mesh, find_edge};

@group(1) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage,read_write> tris: array<u32>;
@group(1) @binding(2) var<storage,read_write> claims: array<atomic<u32>>;
@group(1) @binding(3) var<storage,read_write> scratch: array<u32>;
@group(1) @binding(4) var<storage,read_write> input: array<vec4f>;
@group(1) @binding(5) var<storage,read> points: array<vec4f>;
@group(1) @binding(6) var<storage,read> pins: array<u32>;
@group(1) @binding(7) var<storage,read_write> faces: array<Face>;
@group(1) @binding(8) var<storage,read_write> verts: array<Vertex>;
@group(1) @binding(9) var<storage,read_write> jobs: array<Job>;
@group(1) @binding(10) var<storage,read_write> history: array<vec4u>;
@group(1) @binding(11) var<storage,read> segments: array<u32>;
@group(1) @binding(12) var<storage,read> ids: array<u32>;
@group(1) @binding(13) var<storage,read> grid: array<vec2i>;
@group(1) @binding(14) var<storage,read> locked: array<u32>;

var<workgroup> check: ValidationState;
var<workgroup> state: GridState;

fn fan(lane: u32) {
    if lane != 0u { return; }
    build_mesh(&mesh,&tris,4u,5u);
    input[0] = vec4f(0,0,0,0);
    input[1] = vec4f(1,0,0,0);
    input[2] = vec4f(0,1,0,0);
    input[3] = vec4f(-1,0,0,0);
    input[4] = vec4f(0,-1,0,0);
    for (var i = 0u; i < 4u; i++) {
        faces[i].material = 17u;
        faces[i].original = i;
        for (var j = 0u; j < 3u; j++) {
            faces[i].uv[j] = input[tris[3u*i+j]].xy;
        }
    }
    let d = mesh_desc(&mesh,0u);
    jobs[0] = concurrent(simplification(2u,1u,0.0,0u),0u,simplification_words(d),1u);
}

fn start(ctx: WorkgroupContext) {
    let valid = validate_mesh_with_rules(&mesh,0u,&claims,&check,ValidationRules(false),ctx);
    start_simplification(&mesh,&points,&pins,&faces,&verts,&jobs,valid,5u,0u,ctx);
}

fn collapsed(ctx: WorkgroupContext) -> bool {
    storageBarrier();
    let valid = validate_mesh_with_rules(&mesh,0u,&claims,&check,ValidationRules(false),ctx);
    let d = mesh_desc(&mesh,0u);
    let j = jobs[0];
    if valid.status != VALIDATION_OK || j.status != REACHED || j.steps != 1u
        || j.revision != 1u || d.revision != 1u || d.vertex_count != 4u || d.face_count != 2u
        || d.edge_count != 5u || history[0].x != 0u || history[0].w != 1u { return false; }
    for (var i = 0u; i < 2u; i++) {
        if faces[i].material != 17u || faces[i].original >= 4u { return false; }
        let corners = face_vertices(&mesh,d,i);
        for (var k = 0u; k < 3u; k++) {
            if any(faces[i].uv[k] != verts[corners[k]].q.sample.xy) { return false; }
        }
    }
    return faces[0].original != faces[1].original;
}

@buffer(mesh,89u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(claims,6u,0xdeadbeefu)
@buffer(input,20u,0u)
@buffer_view(points,input)
@buffer(pins,5u,0u)
@buffer(faces,32u,0u)
@buffer(verts,120u,0u)
@buffer(jobs,12u,0u)
@buffer(history,20u,0xffffffffu)
@setup(fan)
@setup(start)
@expects(true)
fn test_simplify_greedy(ctx: WorkgroupContext) -> bool {
    simplify_one(&mesh,&claims,&faces,&verts,&jobs,&history,0u,ctx);
    return collapsed(ctx);
}

@buffer(mesh,89u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(claims,6u,0xdeadbeefu)
@buffer(input,20u,0u)
@buffer_view(points,input)
@buffer(pins,5u,0u)
@buffer(faces,32u,0u)
@buffer(verts,120u,0u)
@buffer(jobs,12u,0u)
@buffer(history,20u,0xffffffffu)
@buffer(scratch,87u,0xffffffffu)
@setup(fan)
@setup(start)
@expects(true)
fn test_simplify_batch(ctx: WorkgroupContext) -> bool {
    simplify_batch(&mesh,&claims,&faces,&verts,&jobs,&history,&scratch,0u,ctx);
    return collapsed(ctx);
}

@buffer(mesh,89u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(claims,6u,0xdeadbeefu)
@buffer(input,20u,0u)
@buffer_view(points,input)
@buffer(pins,5u,1u)
@buffer(faces,32u,0u)
@buffer(verts,120u,0u)
@buffer(jobs,12u,0u)
@buffer(history,20u,0xffffffffu)
@setup(fan)
@setup(start)
@expects(true)
fn test_simplify_pinned(ctx: WorkgroupContext) -> bool {
    simplify_one(&mesh,&claims,&faces,&verts,&jobs,&history,0u,ctx);
    storageBarrier();
    let d = mesh_desc(&mesh,0u);
    return jobs[0].status == CONSTRAINED && jobs[0].steps == 0u && d.revision == 0u
        && d.vertex_count == 5u && d.face_count == 4u && history[0].x == INVALID;
}

@buffer(mesh,89u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(claims,6u,0xdeadbeefu)
@buffer(input,20u,0u)
@buffer_view(points,input)
@buffer(pins,5u,0u)
@buffer(faces,32u,0u)
@buffer(verts,120u,0u)
@buffer(jobs,12u,0u)
@buffer(history,20u,0xffffffffu)
@buffer(scratch,86u,0xffffffffu)
@setup(fan)
@setup(start)
@expects(true)
fn test_simplify_short_scratch(ctx: WorkgroupContext) -> bool {
    simplify_batch(&mesh,&claims,&faces,&verts,&jobs,&history,&scratch,0u,ctx);
    storageBarrier();
    let d = mesh_desc(&mesh,0u);
    return jobs[0].status == RESOURCE && jobs[0].steps == 0u && d.revision == 0u
        && d.vertex_count == 5u && d.face_count == 4u && history[0].x == INVALID;
}

@buffer(mesh,89u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(claims,6u,0xdeadbeefu)
@buffer(input,20u,0u)
@buffer_view(points,input)
@buffer(pins,5u,0u)
@buffer(faces,32u,0u)
@buffer(verts,120u,0u)
@buffer(jobs,12u,0u)
@buffer(history,20u,0xffffffffu)
@setup(fan)
@setup(start)
@setup(start)
@expects(true)
fn test_simplify_replay(ctx: WorkgroupContext) -> bool {
    simplify_one(&mesh,&claims,&faces,&verts,&jobs,&history,0u,ctx);
    storageBarrier();
    let d = mesh_desc(&mesh,0u);
    return jobs[0].status == STALE && jobs[0].steps == 0u && d.revision == 0u
        && d.vertex_count == 5u && d.face_count == 4u && history[0].x == INVALID;
}

fn quad(lane: u32) {
    if lane == 0u { build_mesh(&mesh,&tris,2u,4u); }
}

fn square(lane: u32) {
    quad(lane);
    if lane != 0u { return; }
    input[0] = vec4f();
    input[1] = vec4f(1,0,0,0);
    input[2] = vec4f(1,1,0,0);
    input[3] = vec4f(0,1,0,0);
}

@buffer(mesh,58u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u))
@buffer(input,16u,0u)
@buffer_view(points,input)
@buffer(pins,4u,0u)
@buffer(ids,array(6u,1u,4u,2u))
@buffer(segments,6u,0u)
@buffer(locked,6u,1u)
@setup(square)
@expects(true)
fn test_remesh_respects_segments_and_length_window(ctx: WorkgroupContext) -> bool {
    let selected = choose_edit(&mesh,0u,&points,&ids,&pins,&segments,split_long(1.0),ctx);
    let pinned = choose_edit(&mesh,0u,&points,&ids,&pins,&locked,split_long(1.0),ctx);
    let small = choose_edit(&mesh,0u,&points,&ids,&pins,&segments,split_long(2.0),ctx);
    let invalid = choose_edit(&mesh,0u,&points,&ids,&pins,&segments,split_long(0.0),ctx);
    return selected.status == SELECTED && selected.edge == find_edge(&mesh,0u,2u)
        && pinned.status == NO_EDIT && small.status == NO_EDIT && invalid.status == BAD_INPUT;
}

@buffer(mesh,58u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u))
@buffer(claims,5u,0xdeadbeefu)
@buffer(scratch,52u,0xdeadbeefu)
@buffer(grid,array(0u,0u,2u,0u,3u,2u,0u,1u))
@buffer(segments,6u,0u)
@buffer(locked,6u,1u)
@setup(quad)
@expects(true)
fn test_legalize_protection_budget_and_revision(ctx: WorkgroupContext) -> bool {
    let skip = legalize_mesh(&mesh,&claims,&scratch,&grid,&locked,0u,2u,&state,ctx);
    let scan = legalize_mesh(&mesh,&claims,&scratch,&grid,&segments,0u,0u,&state,ctx);
    let changed = legalize_mesh(&mesh,&claims,&scratch,&grid,&segments,0u,1u,&state,ctx);
    let again = legalize_mesh(&mesh,&claims,&scratch,&grid,&segments,0u,2u,&state,ctx);
    return skip.status == GRID_CONVERGED && skip.flips == 0u && scan.status == GRID_BUDGET
        && scan.remaining == 1u && scan.revision == 0u && changed.status == GRID_CONVERGED
        && changed.flips == 1u && changed.revision == 1u && again.revision == 1u
        && again.flips == 0u && find_edge(&mesh,1u,3u) != INVALID;
}

@buffer(mesh,58u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u))
@buffer(claims,5u,0u)
@buffer(scratch,52u,0u)
@buffer(grid,array(0u,0u,1u,0u,2u,0u,0u,1u))
@buffer(segments,6u,0u)
@setup(quad)
@expects(true)
fn test_degenerate_projection_does_not_publish(ctx: WorkgroupContext) -> bool {
    let r = legalize_mesh(&mesh,&claims,&scratch,&grid,&segments,0u,1u,&state,ctx);
    return r.status == REFUSED_DEGENERATE && mesh_desc(&mesh,0u).revision == 0u
        && find_edge(&mesh,0u,2u) != INVALID;
}
