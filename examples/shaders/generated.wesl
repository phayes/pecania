// Eight independent tiles. The application preflights fixed capacities
// (4 vertices, 6 edges, 2 faces), one report and one draw slot per tile.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::workgroup::layout::{MeshDesc, mesh_desc_checked, mesh_desc_checked_rows, set_mesh_revision};
import mopmesh::workgroup::build::{BuildReport, BUILD_OK};
import mopmesh::workgroup::validate::{ValidationReport, VALIDATION_OK};
import mopmesh::workgroup::grid::delaunay_grid;
import mopmesh::workgroup::select::{FlipState, flip_scratch, flip_select};
import mopmesh::workgroup::batch::{
    flip_begin, flip_offer, flip_request, flip_apply, flip_end, FLIP_RESULT_REQUESTED, FLIP_RESULT_FLIPPED,
};
import mopmesh::workgroup::draw::{DrawIndexed, write_draw_indices};

struct Outcome {
    attempted: u32,
    ready: u32,
    flips: u32,
    revision: u32,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read_write> counts: array<vec2u>;
// Reuse the original index buffer for rendering after the build.
@group(0) @binding(4) var<storage, read_write> indices: array<u32>;
@group(0) @binding(5) var<storage, read_write> xy: array<vec2i>;
@group(0) @binding(6) var<storage, read> built: array<BuildReport>;
// First three words are indirect dispatch dimensions, then mesh IDs.
@group(0) @binding(7) var<storage, read_write> jobs: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> results: array<Outcome>;
@group(0) @binding(9) var<storage, read> checks: array<ValidationReport>;
@group(0) @binding(10) var<storage, read_write> draws: array<DrawIndexed>;

// Include an empty tile, an out-of-range corner and a capacity failure.
@compute @workgroup_size(1)
fn generate(@builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let d = mesh_desc_checked_rows(&mesh, m).desc;
    let offset = vec2i(i32(8u * m), 0);
    xy[d.vertex_base] = offset + vec2i(1, 1);
    xy[d.vertex_base + 1u] = offset + vec2i(5, 1);
    xy[d.vertex_base + 2u] = offset + vec2i(7, 7);
    xy[d.vertex_base + 3u] = offset + vec2i(1, 5);
    var ids = array(0u, 1u, 2u, 0u, 2u, 3u);
    var size = vec2u(4u, 2u);
    if m == 1u { size = vec2u(); }
    if m == 2u { ids[4] = 9u; }
    if m == 4u { size = vec2u(3u, 1u); }
    if m == 5u { ids = array(0u, 1u, 3u, 1u, 2u, 3u); }
    if m == 6u { size.x = 5u; }
    for (var i = 0u; i < 6u; i++) {
        indices[3u * d.face_base + i] = ids[i];
    }
    counts[m] = size;
    if m == 0u {
        atomicStore(&jobs[0], 0u);
        atomicStore(&jobs[1], 1u);
        atomicStore(&jobs[2], 1u);
    }
}

// The append order does not matter. Each success owns an independent mesh.
@compute @workgroup_size(1)
fn enqueue(@builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    results[m] = Outcome();
    if built[m].status == BUILD_OK && built[m].faces > 0u {
        let slot = atomicAdd(&jobs[0], 1u);
        atomicStore(&jobs[3u + slot], m);
    }
}

var<workgroup> state: FlipState;

// One requested flip at most per tile. Deliberately give tile 3 zero
// selection rounds to demonstrate a retryable failure.
@compute @workgroup_size(WORKGROUP_SIZE)
fn edit(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = broadcast_u32(atomicLoad(&jobs[3u + group.x]), 0u, ctx);
    let checked = mesh_desc_checked(&mesh, m, arrayLength(&claims), arrayLength(&edits));
    let d = checked.desc;
    let ok = checked.ok && built[m].status == BUILD_OK && built[m].revision == d.revision;
    if broadcast_u32(u32(ok), 0u, ctx) == 0u { return; }
    let s = flip_scratch(d);
    flip_begin(&claims, &edits, d, s, 0u, &state, ctx);
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let q = flip_offer(&mesh, d, e);
        var wanted = false;
        if q.ok {
            let v = d.vertex_base + vec4u(q.a, q.b, q.c, q.d);
            wanted = delaunay_grid(xy[v.x], xy[v.y], xy[v.z], xy[v.w]).wanted;
        }
        flip_request(&edits, s, q, wanted, &state);
    }
    flip_select(&mesh, &claims, &edits, d, s, select(1u, 0u, m == 3u), 0u, 32u, &state, ctx);
    flip_apply(&mesh, &edits, d, s, &state, ctx);
    flip_end(&edits, s, &state, ctx);
    if ctx.index == 0u {
        let n = edits[s.results + FLIP_RESULT_FLIPPED];
        let done = n == edits[s.results + FLIP_RESULT_REQUESTED];
        let revision = d.revision + u32(n > 0u);
        if n > 0u { set_mesh_revision(&mesh, m, revision); }
        results[m] = Outcome(1u, u32(done), n, revision);
    }
}

// Run over ALL draw slots, so a rejected job cannot leave stale commands.
@compute @workgroup_size(WORKGROUP_SIZE)
fn emit(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let checked = mesh_desc_checked_rows(&mesh, m);
    let d = checked.desc;
    let ok = checked.ok && built[m].status == BUILD_OK
        && results[m].ready == 1u && results[m].revision == d.revision
        && checks[m].status == VALIDATION_OK;
    var command: DrawIndexed;
    if broadcast_u32(u32(ok), 0u, ctx) == 1u {
        command = write_draw_indices(&mesh, d, arrayLength(&xy), &indices, ctx).args;
    }
    if ctx.index == 0u { draws[m] = command; }
}

@vertex
fn project(@location(0) position: vec2i) -> @builtin(position) vec4f {
    return vec4f(vec2f(position) / vec2f(32., 4.) - 1., 0., 1.);
}

@fragment
fn shade() -> @location(0) vec4f {
    return vec4f(0.1, 0.8, 0.6, 1.);
}
