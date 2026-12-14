// Application policy for one point per parent face, in planar grid
// coordinates. Dispatch one group per mesh after GPU validation.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import pecania::workgroup::layout::{INVALID, MeshDesc, mesh_desc_checked, flip_edit_words};
import pecania::workgroup::order::{edit_keys, set_edit_key, sort_edits, edit_slot};
import pecania::workgroup::validate::{ValidationReport, VALIDATION_OK};
import pecania::workgroup::growth::{GrowthRoom, reserve_growth, publish_growth};
import pecania::workgroup::insert::{
    INSERT_COST, insert_offer, insert_allowed, strictly_inside_grid,
    insert_delta, insert_initialize, insert_commit,
};

struct Vertex {
    point: vec2i,
    locked: u32,
    dirty: atomic<u32>,
}
struct Edge {
    locked: u32,
    dirty: atomic<u32>,
}
// A scalar per corner, discontinuous across edges. The request supplies
// the value of the new point in this face's chart.
struct Face {
    corners: array<u32, 3>,
    material: u32,
    locked: u32,
    dirty: u32,
    priority: u32,
    tie: u32,
    requested: u32,
    x: i32,
    y: i32,
    value: u32,
}
struct Record {
    parent: u32,
    vertex: u32,
    first_spoke: u32,
    first_child: u32, // first additional face
}
struct Result {
    ok: u32,
    missing: u32,
    eligible: u32,
    admitted: u32,
    original_faces: u32,
    refusal: u32,
}
struct Control {
    ranked: u32,
    room: GrowthRoom,
    result: Result,
}

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> edits: array<u32>;
@group(0) @binding(2) var<storage, read> checks: array<ValidationReport>;
@group(0) @binding(3) var<storage, read_write> vertices: array<Vertex>;
@group(0) @binding(4) var<storage, read_write> edges: array<Edge>;
@group(0) @binding(5) var<storage, read_write> faces: array<Face>;
@group(0) @binding(6) var<storage, read_write> records: array<Record>;
@group(0) @binding(7) var<storage, read_write> controls: array<Control>;

// The second scratch word per original face holds the decision. Consume
// these and the provenance prefix only on a successful mesh result.
const REFUSED_DESCRIPTOR = 1u;
const REFUSED_TOPOLOGY = 2u;
const REFUSED_BINDINGS = 3u;
const REFUSED_SCAN = 4u;

const NONE = 0u;
const LOCKED = 1u;
const BAD_POINT = 2u;
const NO_ROOM = 3u;
const INSERTED = 4u;
const BAD_FACE = 5u;

fn classify(d: MeshDesc, f: u32) -> u32 {
    let request = faces[d.face_base + f];
    if request.requested == 0u { return NONE; }
    let site = insert_offer(&mesh, d, f);
    if !site.ok { return BAD_FACE; }
    let v = d.vertex_base + site.vertices;
    let locks = vec3(vertices[v.x].locked, vertices[v.y].locked, vertices[v.z].locked);
    if !insert_allowed(request.locked != 0u, locks != vec3u()) { return LOCKED; }
    let p = vec2(request.x, request.y);
    if !strictly_inside_grid(vertices[v.x].point, vertices[v.y].point, vertices[v.z].point, p) {
        return BAD_POINT;
    }
    // Eligible, pending allocation.
    return NO_ROOM;
}

fn child_face(parent: Face, i: u32) -> Face {
    var out: Face;
    out.corners = array(parent.corners[i], parent.corners[(i + 1u) % 3u], parent.value);
    out.material = parent.material;
    out.dirty = 1u;
    return out;
}

// Accepted ranks write distinct new rows. Multiple faces can mark the
// same old vertex or edge dirty, so these marks use atomics.
fn initialize(d: MeshDesc, f: u32, rank: u32) {
    let site = insert_offer(&mesh, d, f);
    let delta = insert_delta(d, f, rank);
    insert_initialize(&mesh, d, site, rank);
    let parent = faces[d.face_base + f];
    let v = d.vertex_base + delta.vertex;
    vertices[v].point = vec2(parent.x, parent.y);
    vertices[v].locked = 0u;
    atomicStore(&vertices[v].dirty, 1u);
    for (var i = 0u; i < 3u; i++) {
        let e = d.edge_base + delta.spokes[i];
        edges[e].locked = 0u;
        atomicStore(&edges[e].dirty, 1u);
        atomicOr(&vertices[d.vertex_base + site.vertices[i]].dirty, 1u);
        atomicOr(&edges[d.edge_base + (site.outer[i] >> 1u)].dirty, 1u);
        if i != 0u {
            faces[d.face_base + delta.faces[i]] = child_face(parent, i);
        }
    }
    records[d.face_base + rank] = Record(f, delta.vertex, delta.spokes.x, delta.faces.y);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn insert(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&controls) { return; }
    let checked = mesh_desc_checked(&mesh, m, INVALID, arrayLength(&edits));
    let d = checked.desc;
    // Reuse flip storage. Validate the whole staging range before writing
    // flags. Per-mesh limits can further restrict the physical room.
    let n = d.face_count;
    let status = d.edit_base + n;
    // Flags, outcomes and four optional ordering words per original face.
    let raw = edit_keys(&edits, status + n, n, controls[m].ranked != 0u);
    var refusal = 0u;
    if !checked.ok {
        refusal = REFUSED_DESCRIPTOR;
    } else if m >= arrayLength(&checks) || checks[m].status != VALIDATION_OK {
        refusal = REFUSED_TOPOLOGY;
    } else if !raw.ok || d.face_count > flip_edit_words(d.edge_capacity) / 6u
        || d.vertex_base + d.vertex_capacity > arrayLength(&vertices)
        || d.edge_base + d.edge_capacity > arrayLength(&edges)
        || d.face_base + d.face_capacity > arrayLength(&faces) {
        refusal = REFUSED_BINDINGS;
    }
    let reason = broadcast_u32(refusal, 0u, ctx);
    if reason != 0u {
        if ctx.index == 0u { controls[m].result = Result(0u, 0u, 0u, 0u, 0u, reason); }
        return;
    }
    if raw.ranked {
        for (var f = ctx.index; f < n; f += WORKGROUP_SIZE) {
            let row = faces[d.face_base + f];
            set_edit_key(&edits, raw, f, vec2(row.priority, row.tie));
        }
    }
    let order = sort_edits(&edits, raw, ctx);
    for (var f = ctx.index; f < n; f += WORKGROUP_SIZE) {
        let decision = classify(d, f);
        edits[status + f] = decision;
        edits[d.edit_base + edit_slot(&edits, order, f)] = select(0u, 1u, decision == NO_ROOM);
    }

    var room = controls[m].room;
    let available = arrayLength(&records) - min(d.face_base, arrayLength(&records));
    room.records = min(room.records, available);
    let plan = reserve_growth(&edits, d.edit_base, n, d, INSERT_COST, room, ctx);
    if ctx.index == 0u {
        controls[m].result = Result(
            select(0u, 1u, plan.ok), plan.missing, plan.eligible, plan.admitted, n,
            select(REFUSED_SCAN, 0u, plan.ok),
        );
    }
    // A failed plan admits no winners. Only visit the original face IDs.
    for (var f = ctx.index; f < n; f += WORKGROUP_SIZE) {
        let rank = edits[d.edit_base + edit_slot(&edits, order, f)];
        if rank < plan.admitted { initialize(d, f, rank); }
    }
    storageBarrier();
    for (var f = ctx.index; f < n; f += WORKGROUP_SIZE) {
        let rank = edits[d.edit_base + edit_slot(&edits, order, f)];
        if rank < plan.admitted {
            insert_commit(&mesh, d, f, rank);
            let at = d.face_base + f;
            faces[at] = child_face(faces[at], 0u);
            edits[status + f] = INSERTED;
        }
    }
    publish_growth(&mesh, m, plan, d.revision + 1u, ctx);
}
