// One prioritized pass. The host requests all eligible edges, optionally
// listing them in reverse order. Store the table check in a spare result word.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::workgroup::layout::mesh_desc_checked;
import mopmesh::workgroup::select::{FlipState, flip_scratch, flip_select_ranked};
import mopmesh::workgroup::batch::{flip_begin, flip_offer, flip_request, flip_apply, flip_end};

struct Params {
    mesh_count: u32,
    rule: u32,
    reverse: u32,
    rounds: u32,
    fan_limit: u32,
}
@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> keys: array<vec2u>;
@group(0) @binding(5) var<uniform> params: Params;
var<workgroup> state: FlipState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn flip(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= params.mesh_count { return; }
    let checked = mesh_desc_checked(&mesh, group.x, arrayLength(&claims), arrayLength(&edits));
    if broadcast_u32(select(0u, 1u, checked.ok), 0u, ctx) == 0u { return; }
    let d = checked.desc;
    let s = flip_scratch(d);
    flip_begin(&claims, &edits, d, s, 0u, &state, ctx);
    for (var i = ctx.index; i < d.edge_count; i += WORKGROUP_SIZE) {
        let e = select(i, d.edge_count - i - 1u, params.reverse != 0u);
        let offer = flip_offer(&mesh, d, e);
        flip_request(&edits, s, offer, offer.ok, &state);
    }
    let ready = flip_select_ranked(&mesh, &claims, &edits, d, s, &keys,
        params.rounds, params.fan_limit, &state, ctx);
    flip_apply(&mesh, &edits, d, s, &state, ctx);
    flip_end(&edits, s, &state, ctx);
    if ctx.index == 0u { edits[s.results + 14u] = select(0u, 1u, ready); }
}
