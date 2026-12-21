//! Flip edges to work toward a Delaunay triangulation in a 2D integer
//! projection. The pass budget limits the work. Only connectivity changes.
//!
//! Supply your own bindings and entry point. See `geom::grid` for the
//! geometric tests and `edit::batch` to customize attribute transfers.
import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::geom::predicates::orient2d_grid;
import package::mesh::layout::{
    MeshWords, ClaimWords, EditWords, MeshDesc, attribute_rows_fit, mesh_desc_checked, set_mesh_revision,
};
import package::topology::validate::{ValidationState, VALIDATION_OK, validate_mesh};
import package::edit::face::checked_face;
import package::geom::grid::delaunay_grid;
import package::mesh::quad::Quad;
import package::edit::select::{FlipState, flip_scratch, flip_select};
import package::edit::batch::{
    flip_begin, flip_offer, flip_request, flip_candidate_count, flip_apply, flip_end,
};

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
    /// Passes that changed the mesh.
    passes: u32,
    flips: u32,
    /// Set to 1 when the true total exceeds `0xffffffff`.
    saturated: u32,
    /// Unlocked requests on the final topology.
    remaining: u32,
}

/// The revision, totals and final scan are meaningful for these statuses.
/// A blocked edit may include progress made before it stalled.
public fn legalization_committed(status: u32) -> bool {
    return status == GRID_CONVERGED || status == GRID_BUDGET || status == GRID_BLOCKED;
}

alias Points = ptr<storage, array<vec2i>, read>;
alias ProtectedEdges = ptr<storage, array<u32>, read>;

struct Projection {
    min_x: atomic<i32>,
    min_y: atomic<i32>,
    max_x: atomic<i32>,
    max_y: atomic<i32>,
    signs: atomic<u32>,
    pending: atomic<u32>,
}

/// One instance per workgroup. All phases reset their own state.
/// Reuse it after the collective returns, including after a refusal.
public struct GridState {
    projection: Projection,
    validation: ValidationState,
    flips: FlipState,
}

// A guard for exact predicates, including pairs created by later passes.
// Require a single winding across all components. This does not prove
// that non-neighboring faces do not overlap in the projection.
fn check_projection(
    mesh: MeshWords, d: MeshDesc, points: Points, bounds: ptr<workgroup, Projection>,
    ctx: WorkgroupContext,
) -> u32 {
    var lo = vec2i(2147483647);
    var hi = vec2i(-2147483648);
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let p = (*points)[d.vertex_base + v];
        lo = min(lo, p);
        hi = max(hi, p);
    }
    if ctx.index == 0u {
        atomicStore(&(*bounds).min_x, lo.x);
        atomicStore(&(*bounds).min_y, lo.y);
        atomicStore(&(*bounds).max_x, hi.x);
        atomicStore(&(*bounds).max_y, hi.y);
        atomicStore(&(*bounds).signs, 0u);
    }
    workgroupBarrier();
    atomicMin(&(*bounds).min_x, lo.x);
    atomicMin(&(*bounds).min_y, lo.y);
    atomicMax(&(*bounds).max_x, hi.x);
    atomicMax(&(*bounds).max_y, hi.y);
    workgroupBarrier();
    let low = vec2i(atomicLoad(&(*bounds).min_x), atomicLoad(&(*bounds).min_y));
    let high = vec2i(atomicLoad(&(*bounds).max_x), atomicLoad(&(*bounds).max_y));
    let wide = d.vertex_count != 0u && any(vec2u(high) - vec2u(low) > vec2u(0x7fffffffu));
    if broadcast_u32(select(0u, 1u, wide), 0u, ctx) != 0u { return REFUSED_SPAN; }

    var mask = 0u;
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        let v = d.vertex_base + checked_face(mesh, d, f).vertices;
        let sign = orient2d_grid((*points)[v.x], (*points)[v.y], (*points)[v.z]);
        mask |= select(select(1u, 2u, sign > 0), 4u, sign == 0);
    }
    atomicOr(&(*bounds).signs, mask);
    let signs = workgroupUniformLoad(&(*bounds).signs);
    if (signs & 4u) != 0u { return REFUSED_DEGENERATE; }
    if signs == 3u { return REFUSED_WINDING; }
    return 0u;
}

fn wanted(d: MeshDesc, q: Quad, points: Points, protected_edges: ProtectedEdges) -> bool {
    if !q.ok || (*protected_edges)[d.edge_base + q.edge] != 0u { return false; }
    let v = d.vertex_base + vec4u(q.a, q.b, q.c, q.d);
    return delaunay_grid((*points)[v.x], (*points)[v.y], (*points)[v.z], (*points)[v.w]).wanted;
}

// A budget is a bound on mutating passes, not a convergence test.
fn remaining(
    mesh: MeshWords, d: MeshDesc, points: Points, protected_edges: ProtectedEdges,
    bounds: ptr<workgroup, Projection>, ctx: WorkgroupContext,
) -> u32 {
    if ctx.index == 0u { atomicStore(&(*bounds).pending, 0u); }
    workgroupBarrier();
    var count = 0u;
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        count += u32(wanted(d, flip_offer(mesh, d, e), points, protected_edges));
    }
    atomicAdd(&(*bounds).pending, count);
    return workgroupUniformLoad(&(*bounds).pending);
}

/// Every lane calls with the same arguments except for its unchanged
/// entry-point context. One workgroup owns this mesh. The caller checks
/// disjoint layout ranges and supplies a planar embedding, one point per
/// live vertex and one flag per live edge. Nonzero flags preserve edges.
/// Use the ordinary flip claim and edit ranges. No Nibe arena allocations.
///
/// Order prior storage writes before entry. Every lane gets the same
/// report. Orders writes to topology and scratch before returning.
/// Refusals leave topology untouched. Ignore scratch on every outcome.
/// Zero budget counts requests without editing. A changed mesh advances
/// its revision once per call, even on budget exhaustion or blockage.
/// Invalidate caches before the revision wraps.
public fn legalize_mesh(
    mesh: MeshWords, claims: ClaimWords, edits: EditWords,
    points: Points, protected_edges: ProtectedEdges,
    m: u32, pass_limit: u32, state: ptr<workgroup, GridState>, ctx: WorkgroupContext,
) -> LegalizationReport {
    var result: LegalizationReport;
    let checked = mesh_desc_checked(mesh, m, arrayLength(claims), arrayLength(edits));
    let d = checked.desc;
    var problem = 0u;
    if !checked.ok {
        problem = REFUSED_LAYOUT;
    } else if !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(points))
        || !attribute_rows_fit(d.edge_base, d.edge_count, arrayLength(protected_edges)) {
        problem = REFUSED_BINDINGS;
    }
    result.status = broadcast_u32(problem, 0u, ctx);
    if result.status == 0u {
        let check = validate_mesh(mesh, m, claims, &(*state).validation, ctx);
        storageBarrier();
        if broadcast_u32(check.status, 0u, ctx) != VALIDATION_OK {
            result.status = REFUSED_TOPOLOGY;
        } else {
            result.status = check_projection(mesh, d, points, &(*state).projection, ctx);
        }
    }
    if broadcast_u32(result.status, 0u, ctx) != 0u {
        storageBarrier();
        return result;
    }

    let limit = broadcast_u32(pass_limit, 0u, ctx);
    let flips = &(*state).flips;
    let s = flip_scratch(d);
    result.revision = d.revision;
    var passes = 0u;
    loop {
        if passes == limit {
            result.remaining = remaining(mesh, d, points, protected_edges, &(*state).projection, ctx);
            result.status = select(GRID_BUDGET, GRID_CONVERGED, result.remaining == 0u);
            break;
        }
        // Scratch describes just this pass. Saturate the reported total on overflow.
        flip_begin(claims, edits, d, s, 0u, flips, ctx);
        for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
            let q = flip_offer(mesh, d, e);
            flip_request(edits, s, q, wanted(d, q, points, protected_edges), flips);
        }
        flip_select(mesh, claims, edits, d, s, 4u, 0u, d.edge_count, flips, ctx);
        flip_apply(mesh, edits, d, s, flips, ctx);
        flip_end(edits, s, flips, ctx);
        let count = workgroupUniformLoad(&(*flips).selected);
        if count == 0u {
            result.remaining = flip_candidate_count(flips);
            result.status = select(GRID_BLOCKED, GRID_CONVERGED, result.remaining == 0u);
            break;
        }
        // Finish reading the count before the next flip_begin resets it.
        workgroupBarrier();
        passes++;
        if count > 0xffffffffu - result.flips {
            result.flips = 0xffffffffu;
            result.saturated = 1u;
        } else {
            result.flips += count;
        }
    }
    storageBarrier();
    result.passes = passes;
    if passes > 0u {
        result.revision++;
        if ctx.index == 0u { set_mesh_revision(mesh, m, result.revision); }
    }
    // Finish the last uniform load before the caller can reuse GridState.
    workgroupBarrier();
    storageBarrier();
    return result;
}
