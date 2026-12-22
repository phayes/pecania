import workgroup::context::WorkgroupContext;
import pecania::mesh::layout::{mesh_desc, INVALID};
import pecania::remeshing::select::{choose_edit, split_long, SELECTED, NO_EDIT, BAD_INPUT};
import pecania::edit::legalize::{
    GridState, legalize_mesh, GRID_BUDGET, GRID_CONVERGED, REFUSED_DEGENERATE,
};
import package::support::mesh::{build_mesh, find_edge};

@group(1) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage,read_write> tris: array<u32>;
@group(1) @binding(2) var<storage,read_write> claims: array<atomic<u32>>;
@group(1) @binding(3) var<storage,read_write> scratch: array<u32>;
@group(1) @binding(4) var<storage,read_write> input: array<vec4f>;
@group(1) @binding(5) var<storage,read> points: array<vec4f>;
@group(1) @binding(6) var<storage,read> pins: array<u32>;
@group(1) @binding(11) var<storage,read> segments: array<u32>;
@group(1) @binding(12) var<storage,read> ids: array<u32>;
@group(1) @binding(13) var<storage,read> grid: array<vec2i>;
@group(1) @binding(14) var<storage,read> locked: array<u32>;

var<workgroup> state: GridState;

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
