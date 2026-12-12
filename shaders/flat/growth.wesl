// Fixed-cost edits. All IDs and capacities are local to one mesh.
// Give every potential edit one stable slot (e.g. its parent face ID).
// Resolve conflicts and write 0 or 1 to each slot before reservation.
// Afterward the same slots hold admitted ranks, or INVALID. No topology
// or application data is changed until the caller starts initialization.
import super::layout::{INVALID, MeshDesc, MeshWords};
@if(!mesh_read_only)
import super::layout::set_mesh_growth;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::allocate::allocate_ranges_ordered;
import nibe_gpu::collectives::broadcast::broadcast_u32;

// Numbers of rows in vertex, edge, face order. For a reservation these
// are counts. For a particular edit they identify the first new IDs.
public struct GrowthRows {
    vertices: u32,
    edges: u32,
    faces: u32,
}

// Free application rows, after subtracting all live rows and taking
// the minimum across attributes of each kind. records is the number of
// complete edits for which all other resources (e.g. provenance) fit.
// Use INVALID for an unlimited resource. The descriptor independently
// limits the room for topology.
public struct GrowthRoom {
    rows: GrowthRows,
    records: u32,
}

public struct GrowthPlan {
    ok: bool,
    missing: u32,
    eligible: u32,
    admitted: u32,
    start: GrowthRows,
    cost: GrowthRows,
}

fn fit(rows: u32, per_edit: u32) -> u32 {
    if per_edit == 0u { return INVALID; }
    return rows / per_edit;
}

// Maximum number of complete edits. Requires a checked descriptor.
// Dividing the room first avoids overflow even for very large costs.
public fn growth_limit(d: MeshDesc, cost: GrowthRows, room: GrowthRoom) -> u32 {
    let v = min(d.vertex_capacity - d.vertex_count, room.rows.vertices);
    let e = min(d.edge_capacity - d.edge_count, room.rows.edges);
    let f = min(d.face_capacity - d.face_count, room.rows.faces);
    return min(min(fit(v, cost.vertices), fit(e, cost.edges)), min(fit(f, cost.faces), room.records));
}

// Exactly one reserving workgroup per mesh until publication, with
// every lane using the same arguments except ctx. The range of
// slots [base, base + count) must be disjoint from all other groups.
// The caller can reuse edit storage or bind a separate table. A 1 is
// eligible. Every other input word is ineligible. Only consume output
// slots when ok is true. Missing ordinary scratch or a short binding
// refuses the whole plan. Every successful plan admits the prefix of
// eligible slots in increasing slot order, independent of workgroup size.
// With a ranked order, slots follow priority instead of mesh-local IDs.
public fn reserve_growth(
    ranks: ptr<storage, array<u32>, read_write>, base: u32, count: u32,
    d: MeshDesc, cost: GrowthRows, room: GrowthRoom, ctx: WorkgroupContext,
) -> GrowthPlan {
    var plan: GrowthPlan;
    plan.start = GrowthRows(d.vertex_count, d.edge_count, d.face_count);
    plan.cost = cost;
    let length = arrayLength(ranks);
    let fits = base <= length && count <= length - base;
    if broadcast_u32(select(0u, 1u, fits), 0u, ctx) == 0u {
        // No safe range to clear. Leave the input flags untouched.
        return plan;
    }
    let n = broadcast_u32(count, 0u, ctx);
    let limit = growth_limit(d, cost, room);
    storageBarrier();
    var total = 0u;
    for (var tile = 0u; tile < n; tile += min(WORKGROUP_SIZE, n - tile)) {
        let live = ctx.index < n - tile;
        var flag = 0u;
        if live {
            flag = select(0u, 1u, (*ranks)[base + tile + ctx.index] == 1u);
        }
        let allocation = allocate_ranges_ordered(flag, ctx);
        // The running sum never exceeds n, with one flag per input.
        let rank = total + allocation.offset;
        if live {
            (*ranks)[base + tile + ctx.index] = select(INVALID, rank, flag == 1u && rank < limit);
        }
        total += allocation.total;
    }
    storageBarrier();
    // Keep the uniform result separate. The descriptor-derived fields
    // make the aggregate plan nonuniform in Tint's analysis.
    let missing = scratch_max_missing(ctx);
    if missing != 0u {
        plan.missing = missing;
        // Failed scan outputs are undefined. Leave no apparent winners.
        for (var tile = 0u; tile < n; tile += min(WORKGROUP_SIZE, n - tile)) {
            if ctx.index < n - tile {
                (*ranks)[base + tile + ctx.index] = INVALID;
            }
        }
        storageBarrier();
        return plan;
    }
    plan.ok = true;
    plan.eligible = total;
    plan.admitted = min(total, limit);
    return plan;
}

// The first free row of each kind after 'edits' admitted edits. For
// an individual edit pass its zero-based rank. For the final counts
// pass plan.admitted. Requires plan.ok and edits <= plan.admitted.
public fn growth_rows(plan: GrowthPlan, edits: u32) -> GrowthRows {
    return GrowthRows(
        plan.start.vertices + edits * plan.cost.vertices,
        plan.start.edges + edits * plan.cost.edges,
        plan.start.faces + edits * plan.cost.faces,
    );
}

// Finish a successful plan for this mesh. All lanes must have completed
// every admitted edit, including the caller's attribute and provenance
// writes. Keep the same live counts from reservation to publication.
// A refusal or an empty prefix leaves both counts and revision untouched.
@if(!mesh_read_only)
public fn publish_growth(mesh: MeshWords, m: u32, plan: GrowthPlan, revision: u32, ctx: WorkgroupContext) {
    storageBarrier();
    if ctx.index == 0u && plan.ok && plan.admitted > 0u {
        let end = growth_rows(plan, plan.admitted);
        set_mesh_growth(mesh, m, vec3(end.vertices, end.edges, end.faces), revision);
    }
    storageBarrier();
}
