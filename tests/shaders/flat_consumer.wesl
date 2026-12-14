// A downstream kernel that flips edges of Pecania flat meshes with its own
// rule and keeps its own attributes up to date. It declares every binding
// itself, all in group 0, and passes the three library buffers by pointer:
// eight storage buffers, WebGPU's default limit, and a uniform.
//
// - Rule: flip an edge when its bit is set in `requests`, one bit per edge
//   at the mesh's edge base, unless the new edge would touch a vertex
//   locked by a zero `w` in `positions`.
// - `corner_uv`: one value per face corner at `3 * (face_base + f) + slot`,
//   moved to the corners' new slots on each flip.
// - `flips`: how many times each edge has been flipped.
// - `valence`: edges per vertex, kept up to date from each flip.
//
// Dispatch one workgroup per mesh. A workgroup past the header's mesh
// count, or whose mesh's descriptor `mesh_desc_checked` refuses, writes
// nothing.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import pecania::workgroup::layout::{MeshDesc, mesh_desc_checked};
import pecania::workgroup::quad::Quad;
import pecania::workgroup::select::{FlipState, flip_scratch, flip_select};
import pecania::workgroup::batch::{
    FLIP_FAN_LIMIT, flip_begin, flip_offer, flip_request, flip_candidate_count, flip_selected,
    flip_apply_one, flip_applied, flip_end,
};

struct Settings {
    seed: u32,
    rounds: u32,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> positions: array<vec4f>;
@group(0) @binding(4) var<storage, read> requests: array<u32>;
@group(0) @binding(5) var<storage, read_write> corner_uv: array<vec2f>;
@group(0) @binding(6) var<storage, read_write> flips: array<u32>;
@group(0) @binding(7) var<storage, read_write> valence: array<u32>;
@group(0) @binding(8) var<uniform> settings: Settings;

var<workgroup> state: FlipState;

// The caller's rule: the edge's request bit is set, and neither c nor d is
// locked by a zero `w` in its position.
fn requested(d: MeshDesc, q: Quad) -> bool {
    let bit = d.edge_base + q.edge;
    let unlocked = positions[d.vertex_base + q.c].w != 0.0 && positions[d.vertex_base + q.d].w != 0.0;
    return unlocked && (requests[bit / 32u] & (1u << (bit % 32u))) != 0u;
}

// Returns the old value at vertex `v` among a face's corners by slot.
fn value_at(corners: vec3u, values: array<vec2f, 3>, v: u32) -> vec2f {
    return select(select(values[2], values[1], corners.y == v), values[0], corners.x == v);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn flip(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    // Refuse a bad descriptor before writing anything, with every lane
    // taking lane 0's answer.
    let checked = mesh_desc_checked(&mesh, group.x, arrayLength(&claims), arrayLength(&edits));
    if broadcast_u32(select(0u, 1u, checked.ok), 0u, ctx) == 0u {
        return;
    }
    let d = checked.desc;

    // Offer every edge to the caller's rule.
    let s = flip_scratch(d);
    flip_begin(&claims, &edits, d, s, 0u, &state, ctx);
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let offer = flip_offer(&mesh, d, e);
        flip_request(&edits, s, offer, offer.ok && requested(d, offer), &state);
    }
    flip_select(&mesh, &claims, &edits, d, s, settings.rounds, settings.seed, FLIP_FAN_LIMIT, &state, ctx);

    // Apply each selected flip, reading old values before it and writing
    // new ones after.
    let count = flip_candidate_count(&state);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let q = flip_selected(&mesh, &edits, d, s, i);
        if !q.ok {
            continue;
        }
        let first = 3u * (d.face_base + q.first);
        let second = 3u * (d.face_base + q.second);
        let old_first = array(corner_uv[first], corner_uv[first + 1u], corner_uv[first + 2u]);
        let old_second = array(corner_uv[second], corner_uv[second + 1u], corner_uv[second + 2u]);

        let delta = flip_apply_one(&mesh, &edits, d, s, q);

        // Corner values follow their vertex into the new slots: d's comes
        // from the second face, the others from the first.
        for (var k = 0u; k < 3u; k++) {
            let v = delta.first_new[k];
            corner_uv[first + k] = select(
                value_at(delta.first_old, old_first, v), value_at(delta.second_old, old_second, v),
                v == delta.new_ends.y,
            );
            let w = delta.second_new[k];
            corner_uv[second + k] = select(
                value_at(delta.first_old, old_first, w), value_at(delta.second_old, old_second, w),
                w == delta.new_ends.y,
            );
        }

        // The edge's flip count, and the four vertices' valences.
        flips[d.edge_base + delta.edge] += 1u;
        valence[d.vertex_base + delta.old_ends.x] -= 1u;
        valence[d.vertex_base + delta.old_ends.y] -= 1u;
        valence[d.vertex_base + delta.new_ends.x] += 1u;
        valence[d.vertex_base + delta.new_ends.y] += 1u;
    }
    flip_applied(&state, ctx);
    flip_end(&edits, s, &state, ctx);
}
