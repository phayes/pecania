// A topology-only consumer. The host supplies one non-overlapping
// region of identity and attribute rows per mesh and per kind.
// Region layout is vertices, edges, faces, at full capacity.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import mopmesh::flat::layout::{INVALID, mesh_desc_checked_rows};
import mopmesh::flat::validate::{ValidationReport, VALIDATION_OK, FAULT_KINDS};
import mopmesh::flat::collapse::collapse_offer;
import mopmesh::flat::contract::{plan_collapse, apply_collapse, publish_collapse};
import mopmesh::flat::retire::{
    RowRetirement, handle_table, row_handle, handle_row, ElementHandle,
    can_retire_handles, retire_handles, remaining_row,
};

struct Request {
    edge_id: u32,
    generation: u32,
    revision: u32,
    keep_second: u32,
    base: u32,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> handles: array<u32>;
@group(0) @binding(3) var<storage, read_write> attributes: array<vec4u>;
@group(0) @binding(4) var<storage, read> requests: array<Request>;
@group(0) @binding(5) var<storage, read> checks: array<ValidationReport>;
@group(0) @binding(6) var<storage, read_write> results: array<vec4u>;

// Preserve surviving per-row labels and corner payloads in winding
// order. An application can replace this policy. Clear just the old tail.
fn move_labels(base: u32, p: RowRetirement) {
    for (var i = 0u; i < 3u; i++) {
        if p.moved[i] != INVALID {
            attributes[base + p.retired[i]] = attributes[base + p.moved[i]];
        }
    }
    for (var i = p.after; i < p.before; i++) {
        attributes[base + i] = vec4u(INVALID);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn contract(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    let r = requests[m];
    let d0 = mesh_desc_checked_rows(&mesh, m);
    let d = d0.desc;
    let ok = d0.ok && checks[m].status == VALIDATION_OK && checks[m].checked == FAULT_KINDS
        && d.revision == r.revision && r.keep_second <= 1u;
    if ctx.index == 0u { results[m] = vec4u(); }
    if broadcast_u32(u32(ok), 0u, ctx) == 0u { return; }
    let vb = r.base;
    let eb = vb + d.vertex_capacity;
    let fb = eb + d.edge_capacity;
    let vt = handle_table(&handles, 3u * vb, d.vertex_capacity);
    let et = handle_table(&handles, 3u * eb, d.edge_capacity);
    let ft = handle_table(&handles, 3u * fb, d.face_capacity);
    let edge = handle_row(&handles, et, d.edge_count, ElementHandle(r.edge_id, r.generation));
    let offer = collapse_offer(&mesh, d, edge, r.keep_second == 1u);
    let plan = plan_collapse(d, offer, arrayLength(&claims));
    let ready = plan.ok && fb + d.face_capacity <= arrayLength(&attributes)
        && can_retire_handles(&handles, vt, plan.vertices)
        && can_retire_handles(&handles, et, plan.edges)
        && can_retire_handles(&handles, ft, plan.faces);
    if broadcast_u32(u32(ready), 0u, ctx) == 0u { return; }
    apply_collapse(&mesh, &claims, d, plan, ctx);
    if ctx.index == 0u {
        move_labels(vb, plan.vertices);
        move_labels(eb, plan.edges);
        move_labels(fb, plan.faces);
        _ = retire_handles(&handles, vt, plan.vertices);
        _ = retire_handles(&handles, et, plan.edges);
        _ = retire_handles(&handles, ft, plan.faces);
        let kept = remaining_row(plan.vertices, plan.kept);
        let key = row_handle(&handles, vt, plan.vertices.after, kept);
        results[m] = vec4u(1u, d.revision + 1u, kept, key.id);
    }
    publish_collapse(&mesh, m, plan, d.revision + 1u, ctx);
}
