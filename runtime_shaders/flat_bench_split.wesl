// Benchmark variant of `flat_flip` (P1.7): relations in three separate
// storage buffers (`runtime_shaders/flat_split/layout.wesl`, bindings 6, 7
// and 8) instead of the packed buffer, which here holds only the header and
// descriptors. The rest of this file is `flat_flip.wesl` with its imports
// pointed at the copies in `flat_split`, so for the same input and
// parameters its relations, statuses and results must equal `flat_flip`'s.
public import nibe_gpu::workgroup::context::WORKGROUP_SIZE;
import nibe_gpu::workgroup::context::WorkgroupContext;
import package::runtime_shaders::flat_split::layout::{MeshDesc, mesh_desc, edge_vertices};
import package::runtime_shaders::flat_split::quad::Quad;
import package::runtime_shaders::flat_split::select::{FlipState, flip_scratch, flip_select};
import package::runtime_shaders::flat_split::batch::{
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
@group(0) @binding(4) var<storage, read_write> valence: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> params: Params;

var<workgroup> state: FlipState;

const PI: f32 = 3.14159265;
const TOLERANCE: f32 = 1e-3;

fn angle_at(corner: vec3f, p: vec3f, q: vec3f) -> f32 {
    let u = normalize(p - corner);
    let v = normalize(q - corner);
    return acos(clamp(dot(u, v), -1.0, 1.0));
}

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

fn count_valence(d: MeshDesc, ctx: WorkgroupContext) {
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        atomicStore(&valence[d.vertex_base + v], 0u);
    }
    storageBarrier();
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let ends = edge_vertices(&mesh, d, e);
        atomicAdd(&valence[d.vertex_base + ends.x], 1u);
        atomicAdd(&valence[d.vertex_base + ends.y], 1u);
    }
    storageBarrier();
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn flip(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= params.mesh_count {
        return;
    }
    let d = mesh_desc(&mesh, group.x);
    let s = flip_scratch(d);
    for (var pass_index = 0u; pass_index < params.passes; pass_index++) {
        flip_begin(&claims, &edits, d, s, pass_index, &state, ctx);
        if params.rule == 2u {
            count_valence(d, ctx);
        }
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            let offer = flip_offer(&mesh, d, e);
            flip_request(&edits, s, offer, offer.ok && wanted(d, offer), &state);
        }
        flip_select(&mesh, &claims, &edits, d, s, params.rounds, params.seed, params.fan_limit, &state, ctx);
        flip_apply(&mesh, &edits, d, s, &state, ctx);
        if flip_settled(&state) {
            break;
        }
    }
    flip_end(&edits, s, &state, ctx);
}
