// Test kernel: `flat_flip` with the all-edges rule and one pass, applying
// through `flip_selected` and `flip_apply_one` as a caller with attributes
// would. When `fault` is 1, every flip then writes its first face into the
// flipped edge's forward EF slot, which should hold the second face, so the
// tests can show that the checks catch a flip that misses one relation.
// Same bindings as `flat_flip`; dispatch exactly `mesh_count` workgroups.
public import nibe_gpu::workgroup::context::WORKGROUP_SIZE;
import nibe_gpu::workgroup::context::WorkgroupContext;
import package::shaders::flat::layout::mesh_desc;
import package::shaders::flat::select::{FlipState, flip_scratch, flip_select};
import package::shaders::flat::batch::{
    flip_begin, flip_offer, flip_request, flip_candidate_count, flip_selected, flip_apply_one,
    flip_applied, flip_end,
};

struct Params {
    mesh_count: u32,
    rule: u32,
    seed: u32,
    rounds: u32,
    fan_limit: u32,
    passes: u32,
    fault: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> positions: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> valence: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> state: FlipState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn flip(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    // Offer every edge; request every one that can flip.
    let d = mesh_desc(&mesh, group.x);
    let s = flip_scratch(d);
    flip_begin(&claims, &edits, d, s, 0u, &state, ctx);
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let offer = flip_offer(&mesh, d, e);
        flip_request(&edits, s, offer, offer.ok, &state);
    }
    flip_select(&mesh, &claims, &edits, d, s, params.rounds, params.seed, params.fan_limit, &state, ctx);

    // Apply one flip at a time, as a caller with attributes would.
    let count = flip_candidate_count(&state);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let q = flip_selected(&mesh, &edits, d, s, i);
        if q.ok {
            let delta = flip_apply_one(&mesh, &edits, d, s, q);
            if params.fault == 1u {
                mesh[d.ef + 2u * delta.edge] = delta.faces.x;
            }
        }
    }
    flip_applied(&state, ctx);
    flip_end(&edits, s, &state, ctx);
}
