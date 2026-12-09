// The crate's flip kernel on the packed flat layout: one workgroup per mesh,
// up to `passes` passes of offer, select and apply in one dispatch, stopping
// early once a pass settles. Dispatch at least `mesh_count` workgroups along
// x; workgroups past `mesh_count` do nothing. A mesh whose descriptor fails
// `mesh_desc_checked`, or which the header does not hold, is left alone:
// nothing is written for it, its result block included.
//
// Rules: 0 requests every edge; 1 the Delaunay example's angle test; 2
// balances valence, requesting an edge when its ends have at least three more
// edges between them than c and d (exact integer arithmetic, for comparing
// with the CPU model).
public import nibe_gpu::workgroup::context::WORKGROUP_SIZE;
import nibe_gpu::workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import package::shaders::flat::layout::{MeshDesc, mesh_desc_checked, edge_vertices};
import package::shaders::flat::quad::Quad;
import package::shaders::flat::select::{FlipState, flip_scratch, flip_select};
import package::shaders::flat::batch::{
    flip_begin, flip_offer, flip_request, flip_apply, flip_settled, flip_end,
};

struct Params {
    mesh_count: u32,
    rule: u32,
    seed: u32,
    rounds: u32,
    fan_limit: u32,
    passes: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> positions: array<vec4f>;
// Edges per vertex at each mesh's vertex base, for the valence rule.
@group(0) @binding(4) var<storage, read_write> valence: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> state: FlipState;

const PI: f32 = 3.14159265;
// Extra angle, in radians, required beyond 180 degrees.
const TOLERANCE: f32 = 1e-3;

fn angle_at(corner: vec3f, p: vec3f, q: vec3f) -> f32 {
    let u = normalize(p - corner);
    let v = normalize(q - corner);
    return acos(clamp(dot(u, v), -1.0, 1.0));
}

// Whether the rule asks to flip the edge of `q`, which is ok.
fn wanted(d: MeshDesc, q: Quad) -> bool {
    if params.rule == 0u {
        return true;
    }
    if params.rule == 1u {
        let a = positions[d.vertex_base + q.a].xyz;
        let b = positions[d.vertex_base + q.b].xyz;
        let c = positions[d.vertex_base + q.c].xyz;
        let e = positions[d.vertex_base + q.d].xyz;
        return angle_at(c, a, b) + angle_at(e, a, b) > PI + TOLERANCE;
    }
    let ends = atomicLoad(&valence[d.vertex_base + q.a]) + atomicLoad(&valence[d.vertex_base + q.b]);
    let others = atomicLoad(&valence[d.vertex_base + q.c]) + atomicLoad(&valence[d.vertex_base + q.d]);
    return ends > others + 2u;
}

// Counts each vertex's edges. Every lane calls it. An end at or above the
// vertex count is not counted.
fn count_valence(d: MeshDesc, ctx: WorkgroupContext) {
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        atomicStore(&valence[d.vertex_base + v], 0u);
    }
    storageBarrier();
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let ends = edge_vertices(&mesh, d, e);
        if ends.x < d.vertex_count {
            atomicAdd(&valence[d.vertex_base + ends.x], 1u);
        }
        if ends.y < d.vertex_count {
            atomicAdd(&valence[d.vertex_base + ends.y], 1u);
        }
    }
    storageBarrier();
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn flip(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    // A workgroup with no mesh does nothing, and neither does one whose
    // descriptor lane 0 refuses.
    if group.x >= params.mesh_count {
        return;
    }
    let checked = mesh_desc_checked(&mesh, group.x, arrayLength(&claims), arrayLength(&edits));
    if broadcast_u32(select(0u, 1u, checked.ok), 0u, ctx) == 0u {
        return;
    }
    let d = checked.desc;
    let s = flip_scratch(d);
    for (var pass_index = 0u; pass_index < params.passes; pass_index++) {
        // Offer every edge to the rule.
        flip_begin(&claims, &edits, d, s, pass_index, &state, ctx);
        if params.rule == 2u {
            count_valence(d, ctx);
        }
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            let offer = flip_offer(&mesh, d, e);
            flip_request(&edits, s, offer, offer.ok && wanted(d, offer), &state);
        }

        // Select and apply; stop once a pass changes nothing.
        flip_select(&mesh, &claims, &edits, d, s, params.rounds, params.seed, params.fan_limit, &state, ctx);
        flip_apply(&mesh, &edits, d, s, &state, ctx);
        if flip_settled(&state) {
            break;
        }
    }
    flip_end(&edits, s, &state, ctx);
}
