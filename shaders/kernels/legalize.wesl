// Topology-only constrained Delaunay legalization in an integer projection.
// The caller supplies a planar embedding and checks disjoint layout ranges.
// One group per mesh. A nonzero edge flag preserves that edge. This pass
// has no corner attributes. Use the lower-level functions for chart transfer.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::geom::predicates::orient2d_grid;
import super::super::workgroup::layout::{MeshDesc, mesh_desc_checked, set_mesh_revision};
import super::super::workgroup::validate::{ValidationState, VALIDATION_OK, validate_mesh};
import super::super::workgroup::face::checked_face;
import super::super::workgroup::grid::delaunay_grid;
import super::super::workgroup::quad::Quad;
import super::super::workgroup::select::{FlipState, flip_scratch, flip_select};
import super::super::workgroup::batch::{
    flip_begin, flip_offer, flip_request, flip_candidate_count, flip_apply, flip_end,
};

// Zero inspects only. A final scan is included even at the budget.
@id(1000) override PASS_LIMIT: u32 = 16u;

public const GRID_CONVERGED = 1u;
public const GRID_BUDGET = 2u;
public const GRID_BLOCKED = 3u;
public const REFUSED_LAYOUT = 4u;
public const REFUSED_BINDINGS = 5u;
public const REFUSED_TOPOLOGY = 6u;
public const REFUSED_SPAN = 7u;
public const REFUSED_DEGENERATE = 8u;
public const REFUSED_WINDING = 9u;

public struct LegalizationReport {
    status: u32,
    revision: u32,
    passes: u32, // passes that changed the mesh
    flips: u32,
    saturated: u32, // 1 iff the true total exceeded u32::MAX
    remaining: u32, // unlocked requests on the final topology
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> points: array<vec2i>;
@group(0) @binding(4) var<storage, read> protected_edges: array<u32>;
@group(0) @binding(5) var<storage, read_write> reports: array<LegalizationReport>;

struct Projection {
    min_x: atomic<i32>,
    min_y: atomic<i32>,
    max_x: atomic<i32>,
    max_y: atomic<i32>,
    signs: atomic<u32>,
    pending: atomic<u32>,
}
var<workgroup> bounds: Projection;
var<workgroup> validation: ValidationState;
var<workgroup> state: FlipState;

// A guard for exact predicates, including pairs created by later passes.
// Require a single winding across all components. This does not prove
// that non-neighboring faces do not overlap in the projection.
fn check_projection(d: MeshDesc, ctx: WorkgroupContext) -> u32 {
    var lo = vec2i(2147483647);
    var hi = vec2i(-2147483648);
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let p = points[d.vertex_base + v];
        lo = min(lo, p);
        hi = max(hi, p);
    }
    if ctx.index == 0u {
        atomicStore(&bounds.min_x, lo.x);
        atomicStore(&bounds.min_y, lo.y);
        atomicStore(&bounds.max_x, hi.x);
        atomicStore(&bounds.max_y, hi.y);
        atomicStore(&bounds.signs, 0u);
    }
    workgroupBarrier();
    atomicMin(&bounds.min_x, lo.x);
    atomicMin(&bounds.min_y, lo.y);
    atomicMax(&bounds.max_x, hi.x);
    atomicMax(&bounds.max_y, hi.y);
    workgroupBarrier();
    let low = vec2i(atomicLoad(&bounds.min_x), atomicLoad(&bounds.min_y));
    let high = vec2i(atomicLoad(&bounds.max_x), atomicLoad(&bounds.max_y));
    let wide = d.vertex_count != 0u && any(vec2u(high) - vec2u(low) > vec2u(0x7fffffffu));
    if broadcast_u32(select(0u, 1u, wide), 0u, ctx) != 0u { return REFUSED_SPAN; }

    var mask = 0u;
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        let v = d.vertex_base + checked_face(&mesh, d, f).vertices;
        let sign = orient2d_grid(points[v.x], points[v.y], points[v.z]);
        mask |= select(select(1u, 2u, sign > 0), 4u, sign == 0);
    }
    atomicOr(&bounds.signs, mask);
    let signs = workgroupUniformLoad(&bounds.signs);
    if (signs & 4u) != 0u { return REFUSED_DEGENERATE; }
    if signs == 3u { return REFUSED_WINDING; }
    return 0u;
}

fn wanted(d: MeshDesc, q: Quad) -> bool {
    if !q.ok || protected_edges[d.edge_base + q.edge] != 0u { return false; }
    let v = d.vertex_base + vec4u(q.a, q.b, q.c, q.d);
    return delaunay_grid(points[v.x], points[v.y], points[v.z], points[v.w]).wanted;
}

// A budget is a bound on mutating passes, not a convergence test.
fn remaining(d: MeshDesc, ctx: WorkgroupContext) -> u32 {
    if ctx.index == 0u { atomicStore(&bounds.pending, 0u); }
    workgroupBarrier();
    var count = 0u;
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        count += u32(wanted(d, flip_offer(&mesh, d, e)));
    }
    atomicAdd(&bounds.pending, count);
    return workgroupUniformLoad(&bounds.pending);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn legalize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    var result: LegalizationReport;
    let checked = mesh_desc_checked(&mesh, m, arrayLength(&claims), arrayLength(&edits));
    let d = checked.desc;
    var problem = 0u;
    if !checked.ok {
        problem = REFUSED_LAYOUT;
    } else if d.vertex_base + d.vertex_count > arrayLength(&points)
        || d.edge_base + d.edge_count > arrayLength(&protected_edges) {
        problem = REFUSED_BINDINGS;
    }
    result.status = broadcast_u32(problem, 0u, ctx);
    if result.status == 0u {
        let check = validate_mesh(&mesh, m, &claims, &validation, ctx);
        storageBarrier();
        if broadcast_u32(check.status, 0u, ctx) != VALIDATION_OK {
            result.status = REFUSED_TOPOLOGY;
        } else {
            result.status = check_projection(d, ctx);
        }
    }
    if broadcast_u32(result.status, 0u, ctx) != 0u {
        if ctx.index == 0u { reports[m] = result; }
        return;
    }

    let s = flip_scratch(d);
    result.revision = d.revision;
    var passes = 0u;
    loop {
        if passes == PASS_LIMIT {
            result.remaining = remaining(d, ctx);
            result.status = select(GRID_BUDGET, GRID_CONVERGED, result.remaining == 0u);
            break;
        }
        // Scratch describes just this pass. Saturate the reported total on overflow.
        flip_begin(&claims, &edits, d, s, 0u, &state, ctx);
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            let q = flip_offer(&mesh, d, e);
            flip_request(&edits, s, q, wanted(d, q), &state);
        }
        flip_select(&mesh, &claims, &edits, d, s, 4u, 0u, d.edge_count, &state, ctx);
        flip_apply(&mesh, &edits, d, s, &state, ctx);
        flip_end(&edits, s, &state, ctx);
        let count = workgroupUniformLoad(&state.selected);
        if count == 0u {
            result.remaining = flip_candidate_count(&state);
            result.status = select(GRID_BLOCKED, GRID_CONVERGED, result.remaining == 0u);
            break;
        }
        passes++;
        if count > 0xffffffffu - result.flips {
            result.flips = 0xffffffffu;
            result.saturated = 1u;
        } else {
            result.flips += count;
        }
    }
    storageBarrier();
    if ctx.index == 0u {
        result.passes = passes;
        if passes > 0u {
            result.revision++;
            set_mesh_revision(&mesh, m, result.revision);
        }
        reports[m] = result;
    }
}
