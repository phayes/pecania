// Example placement policy for an already embedded, simplicial
// heightfield. Later passes may rank legal offers by their own costs.
// Each vertex holds integer xyz (as bits) and pin/frozen flags.
// Each edge has a feature ID in x. Each face has a lock in y.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::flat::layout::{MeshDesc, mesh_desc_checked_rows};
import mopmesh::flat::collapse::{CollapseOffer, COLLAPSE_ALLOWED, collapse_offer};
import mopmesh::flat::query::{
    vertex_is_boundary, vertex_fan_begin, vertex_fan_next, VERTEX_FAN_WALKING, VERTEX_FAN_DONE,
};
import mopmesh::flat::policy::collapse_wedge;
import mopmesh::flat::grid::{replace_corner_grid, GRID_SPAN, GRID_DEGENERATE, GRID_WINDING};

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> attributes: array<vec4u>;
// Header (label base, revision, proposal base, sort base) per mesh.
@group(0) @binding(2) var<storage, read_write> jobs: array<vec4u>;

const TOPOLOGY = 1u;
const BOUNDARY = 2u;
const PINNED = 4u;
const FROZEN = 8u;
const FEATURE = 16u;
const LOCKED_FACE = 32u;
const SPAN = 64u;
const FLAT = 128u;
const TURNED = 256u;

fn xy(base: u32, vertex: u32) -> vec2i {
    return bitcast<vec2i>(attributes[base + vertex].xy);
}

// Return all policy failures for a directed offer. A position pin
// prevents removal. An incidence lock freezes the entire vertex star.
fn blockers(d: MeshDesc, vb: u32, q: CollapseOffer) -> u32 {
    if q.status != COLLAPSE_ALLOWED { return TOPOLOGY; }
    if vertex_is_boundary(&mesh, d, q.removed) { return BOUNDARY; }
    let eb = vb + d.vertex_capacity;
    let fb = eb + d.edge_capacity;
    let flags = attributes[vb + q.removed].w;
    var mask = select(0u, PINNED, (flags & 1u) != 0u) | select(0u, FROZEN, (flags & 2u) != 0u);
    var fan = vertex_fan_begin(&mesh, d, q.removed, d.edge_count);
    loop {
        fan = vertex_fan_next(&mesh, d, fan);
        if fan.state != VERTEX_FAN_WALKING { break; }
        let w = collapse_wedge(&mesh, d, q, fan);
        if !w.ok { return TOPOLOGY; }
        if (attributes[vb + fan.far].w & 2u) != 0u { mask |= FROZEN; }
        if attributes[eb + fan.edge].x != 0u { mask |= FEATURE; }
        if attributes[fb + fan.face].y != 0u { mask |= LOCKED_FACE; }
        if w.erased { continue; }
        let x = w.before[(w.corner + 1u) % 3u];
        let y = w.before[(w.corner + 2u) % 3u];
        let status = replace_corner_grid(xy(vb, q.removed), xy(vb, x), xy(vb, y), xy(vb, w.after[w.corner]));
        if status == GRID_SPAN { mask |= SPAN; }
        if status == GRID_DEGENERATE { mask |= FLAT; }
        if status == GRID_WINDING { mask |= TURNED; }
    }
    return select(TOPOLOGY, mask, fan.state == VERTEX_FAN_DONE);
}

// Diagnostics for both directions, using the same checked storage and
// job ranges as coarsen. Does not make any proposals or change topology.
@compute @workgroup_size(WORKGROUP_SIZE)
fn inspect(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let checked = mesh_desc_checked_rows(&mesh, group.x);
    if !checked.ok { return; }
    let d = checked.desc;
    let job = jobs[group.x];
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let first = blockers(d, job.x, collapse_offer(&mesh, d, e, false));
        let second = blockers(d, job.x, collapse_offer(&mesh, d, e, true));
        jobs[job.z + e] = vec4u(first, second, 0u, 0u);
    }
}
