//! Count boundary loops and find the next vertex along each loop.
//! One linear workgroup per validated mesh. Use distinct output and
//! temporary storage with one link per vertex slot. Only live rows
//! belonging to a successful report are defined.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import package::mesh::layout::{MeshWords, MeshDesc, INVALID, mesh_desc_checked_rows, attribute_rows_fit};
import package::mesh::query::boundary_next;

public const BOUNDARY_READY = 1u;
public const BOUNDARY_REFUSED = 2u;
public const BOUNDARY_NO_SCRATCH = 3u;

/// Mesh-local IDs. Both fields are INVALID off the boundary. Each
/// loop has exactly one start, the lowest vertex ID on the loop.
public struct BoundaryLink {
    first: u32,
    next: u32,
}

public struct BoundaryReport {
    status: u32,
    missing: u32,
    revision: u32,
    vertices: u32,
    boundary_vertices: u32,
    loops: u32,
}

public alias Links = ptr<storage, array<BoundaryLink>, read_write>;

/// Compare the report for this mesh in the same allocation. Edits must
/// publish a new revision. Positions do not affect the result.
public fn boundaries_current(d: MeshDesc, r: BoundaryReport) -> bool {
    return r.status == BOUNDARY_READY && r.revision == d.revision && r.vertices == d.vertex_count;
}

// A row initially describes the one-vertex segment starting at v.
// Combine two adjacent, equal-length segments from the same snapshot.
// Repetition after wrapping around a short cycle preserves its minimum.
fn double_segments(d: MeshDesc, source: Links, dest: Links, ctx: WorkgroupContext) {
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let i = d.vertex_base + v;
        var a = (*source)[i];
        if a.next < d.vertex_count {
            let b = (*source)[d.vertex_base + a.next];
            a = BoundaryLink(min(a.first, b.first), b.next);
        }
        (*dest)[i] = a;
    }
    storageBarrier();
}

/// All lanes call in uniform control flow with the same bindings, mesh
/// ID and unchanged entry-point context. Requires WORKGROUP_SIZE free
/// ordinary scratch words. The returned report and output links can be
/// consumed by the same group immediately. Never read temporary rows.
public fn boundary_loops(mesh: MeshWords, m: u32, links: Links, temp: Links,
                         ctx: WorkgroupContext) -> BoundaryReport {
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    let fits = checked.ok
        && attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(links))
        && attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(temp));
    if broadcast_u32(u32(fits), 0u, ctx) == 0u {
        return BoundaryReport(BOUNDARY_REFUSED, 0u, 0u, 0u, 0u, 0u);
    }
    var count = 0u;
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let next = boundary_next(mesh, d, v);
        count += u32(next != INVALID);
        (*links)[d.vertex_base + v] = BoundaryLink(select(INVALID, v, next != INVALID), next);
    }
    storageBarrier();
    let total = reduce_sum_u32(count, ctx);
    // ceil(log2(total)) doublings cover even a single loop containing
    // every boundary vertex. Shift down to avoid overflowing a step size.
    var in_temp = false;
    for (var left = max(total, 1u) - 1u; left > 0u; left >>= 1u) {
        if in_temp {
            double_segments(d, temp, links, ctx);
        } else {
            double_segments(d, links, temp, ctx);
        }
        in_temp = !in_temp;
    }
    var starts = 0u;
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        let i = d.vertex_base + v;
        var first = (*links)[i].first;
        if in_temp { first = (*temp)[i].first; }
        starts += u32(first == v);
        (*links)[i] = BoundaryLink(first, boundary_next(mesh, d, v));
    }
    storageBarrier();
    let loops = reduce_sum_u32(starts, ctx);
    let missing = scratch_max_missing(ctx);
    if missing != 0u {
        return BoundaryReport(BOUNDARY_NO_SCRATCH, missing, 0u, 0u, 0u, 0u);
    }
    return BoundaryReport(BOUNDARY_READY, 0u, d.revision, d.vertex_count, total, loops);
}
