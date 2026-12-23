//! Track changes to vertex positions and check whether normals are up to date.
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import package::mesh::layout::{MeshWords, MeshDesc, attribute_rows_fit, mesh_desc_checked_rows};

public const POSITIONS_READY = 1u;
public const NORMALS_READY = 2u;
public const VERTEX_REFUSED = 3u;
public const VERTEX_STALE = 4u;
public const VERTEX_INCOMPLETE = 5u;
public const VERTEX_NO_SCRATCH = 6u;
public const VERTEX_EXHAUSTED = 7u;
public const VERTEX_STALE_FEATURES = 8u;

/// One slot per mesh per field. A position field owns a unique nonzero
/// id. Never reset its generation, even on failure. Normal slots borrow
/// the source stamp and are never valid inputs to a position step.
public struct VertexReport {
    status: u32,
    revision: u32,
    vertices: u32,
    id: u32,
    generation: u32,
    failed: u32,
}

public alias Positions = ptr<storage, array<vec4f>, read>;
public alias ValuesOut = ptr<storage, array<vec4f>, read_write>;
public alias Reports = ptr<storage, array<VertexReport>, read>;
public alias ReportsOut = ptr<storage, array<VertexReport>, read_write>;
public alias Locks = ptr<storage, array<u32>, read>;

/// Initialize a new position slot once, before any writers run.
/// Application IDs use 1..0x7fffffff. Rust reserves the high bit.
public fn position_slot(id: u32) -> VertexReport {
    return VertexReport(0u, 0u, 0u, id, 0u, 0u);
}

public fn positions_ready(d: MeshDesc, p: VertexReport) -> bool {
    return p.status == POSITIONS_READY && p.failed == 0u
        && p.id != 0u && p.generation != 0u
        && p.revision == d.revision && p.vertices == d.vertex_count;
}

/// Compare live slots for the same mesh, never cached reports.
public fn normals_match(d: MeshDesc, p: VertexReport, n: VertexReport) -> bool {
    return positions_ready(d, p) && n.status == NORMALS_READY && n.failed == 0u
        && n.id == p.id && n.generation == p.generation
        && n.revision == p.revision && n.vertices == p.vertices;
}

/// For collective authors. Publish once after all rows and failures
/// are visible to the publishing lane. Only a complete output may use
/// POSITIONS_READY. Use mark_written for trusted external uploads.
public fn position_result(old: VertexReport, d: MeshDesc, status: u32, failed: u32) -> VertexReport {
    if old.id == 0u {
        return VertexReport(VERTEX_REFUSED, 0u, 0u, 0u, 0u, 0u);
    }
    if status != POSITIONS_READY {
        return VertexReport(status, 0u, 0u, old.id, old.generation, failed);
    }
    if old.generation == 0xffffffffu {
        return VertexReport(VERTEX_EXHAUSTED, 0u, 0u, old.id, old.generation, 0u);
    }
    return VertexReport(POSITIONS_READY, d.revision, d.vertex_count, old.id, old.generation + 1u, 0u);
}

/// Lane zero records the caller's assertion that all live rows have been
/// written for this topology. Order the upload before this dispatch.
public fn mark_written(mesh: MeshWords, m: u32, rows: u32, out: ReportsOut) {
    if m >= arrayLength(out) { return; }
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    let ok = checked.ok && attribute_rows_fit(d.vertex_base, d.vertex_count, rows);
    (*out)[m] = position_result((*out)[m], d, select(VERTEX_REFUSED, POSITIONS_READY, ok), 0u);
}

public struct VertexStep {
    mesh_id: u32,
    desc: MeshDesc,
    source: VertexReport,
    status: u32,
}

/// Preflight a vec4f output field. Only process rows if status is POSITIONS_READY.
/// All lanes must finish with the same output report array.
public fn begin_field(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                        output: ValuesOut, out: ReportsOut) -> VertexStep {
    return begin_vertices(mesh, m, source, reports, arrayLength(output), arrayLength(out));
}

/// Common preflight for position-derived fields with one row per vertex.
/// Output row and report counts come from the caller's own bindings.
public fn begin_vertices(mesh: MeshWords, m: u32, source: Positions, reports: Reports,
                         rows: u32, slots: u32) -> VertexStep {
    let checked = mesh_desc_checked_rows(mesh, m);
    let d = checked.desc;
    if !checked.ok || m >= arrayLength(reports) || m >= slots
        || !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(source))
        || !attribute_rows_fit(d.vertex_base, d.vertex_count, rows) {
        return VertexStep(m, d, VertexReport(), VERTEX_REFUSED);
    }
    let p = (*reports)[m];
    return VertexStep(m, d, p, select(VERTEX_STALE, POSITIONS_READY, positions_ready(d, p)));
}

/// Every lane contributes the number of its failed rows. Needs
/// WORKGROUP_SIZE free ordinary scratch words and zero-initialized
/// workgroup memory. No storage scratch. A previous shortfall also counts.
/// All lanes receive the same result. The caller publishes on lane zero
/// after this barrier and orders any later reads of that slot.
public fn vertex_result(step: VertexStep, failed: u32, ctx: WorkgroupContext) -> VertexReport {
    let count = reduce_sum_u32(failed, ctx);
    let missing = scratch_max_missing(ctx);
    storageBarrier();
    if step.status != POSITIONS_READY {
        return VertexReport(step.status, 0u, 0u, 0u, 0u, 0u);
    }
    if missing != 0u {
        return VertexReport(VERTEX_NO_SCRATCH, 0u, 0u, 0u, 0u, 0u);
    }
    if count != 0u {
        return VertexReport(VERTEX_INCOMPLETE, 0u, 0u, 0u, 0u, count);
    }
    return step.source;
}

/// All lanes must finish, including on refusal. Write a separate report
/// array paired permanently with the destination positions.
public fn finish_positions(step: VertexStep, failed: u32, out: ReportsOut, ctx: WorkgroupContext) {
    let result = vertex_result(step, failed, ctx);
    let m = step.mesh_id;
    if ctx.index == 0u && m < arrayLength(out) {
        (*out)[m] = position_result((*out)[m], step.desc, result.status, result.failed);
    }
    storageBarrier();
}
