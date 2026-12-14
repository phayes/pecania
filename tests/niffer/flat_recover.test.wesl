import package::flat_support::{build_mesh, find_edge};
import workgroup::context::WorkgroupContext;
import pecania::workgroup::layout::{mesh_desc, INVALID};
import pecania::workgroup::segment::{
    SegmentState, recover_segment_grid, SEGMENT_MORE, SEGMENT_OK, SEGMENT_LOCKED, SEGMENT_TARGET,
};

@group(1) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage,read_write> tris: array<u32>;
@group(1) @binding(2) var<storage,read> grid: array<vec2i>;
@group(1) @binding(3) var<storage,read_write> labels: array<u32>;
var<workgroup> state: SegmentState;

fn square(lane: u32) {
    if lane == 0u { build_mesh(&mesh,&tris,2u,4u); }
}

@buffer(mesh,58u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u))
@buffer(grid,array(0u,0u,4u,0u,4u,4u,0u,4u))
@buffer(labels,6u,0u)
@setup(square)
@expects(true)
fn test_breakline_recovery_retry_idempotence_and_locked_crossing(ctx: WorkgroupContext) -> bool {
    let d = mesh_desc(&mesh,0u);
    let diagonal = vec2u(1u,3u);
    let other = vec2u(0u,2u);
    let invalid = recover_segment_grid(&mesh,d,&grid,&labels,diagonal,0u,4u,&state,ctx);
    let paused = recover_segment_grid(&mesh,d,&grid,&labels,diagonal,7u,0u,&state,ctx);
    let done = recover_segment_grid(&mesh,d,&grid,&labels,diagonal,7u,1u,&state,ctx);
    let replay = recover_segment_grid(&mesh,d,&grid,&labels,diagonal.yx,7u,0u,&state,ctx);
    let conflict = recover_segment_grid(&mesh,d,&grid,&labels,other,3u,2u,&state,ctx);
    return invalid.status == SEGMENT_TARGET && paused.status == SEGMENT_MORE && paused.flips == 0u
        && done.status == SEGMENT_OK && done.flips == 1u && done.edge == find_edge(&mesh,1u,3u)
        && replay.status == SEGMENT_OK && replay.edge == done.edge && replay.flips == 0u
        && conflict.status == SEGMENT_LOCKED && conflict.flips == 0u && conflict.edge == INVALID
        && labels[done.edge] == 7u && find_edge(&mesh,0u,2u) == INVALID;
}
