// Application-owned boundary extraction. Link with mesh_read_only and
// one free ordinary scratch word per lane. One linear group per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import mopmesh::workgroup::layout::{INVALID, attribute_rows_fit, mesh_desc_checked_rows};
import mopmesh::workgroup::boundary::{
    BoundaryLink, BoundaryReport, BOUNDARY_REFUSED, BOUNDARY_READY, boundary_loops, boundaries_current,
};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> links: array<BoundaryLink>;
@group(0) @binding(2) var<storage, read_write> temp: array<BoundaryLink>;
@group(0) @binding(3) var<storage, read_write> reports: array<BoundaryReport>;
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> visible: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn extract(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&reports) { return; }
    let r = boundary_loops(&mesh, group.x, &links, &temp, ctx);
    if ctx.index == 0u { reports[group.x] = r; }
}

// Use the links in the same dispatch. Each start gets its loop's edge
// count. All other live rows receive zero.
@compute @workgroup_size(WORKGROUP_SIZE)
fn count_edges(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    var r = boundary_loops(&mesh, m, &links, &temp, ctx);
    let d = mesh_desc_checked_rows(&mesh, m).desc;
    if !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(&counts)) {
        r = BoundaryReport(BOUNDARY_REFUSED, 0u, 0u, 0u, 0u, 0u);
    }
    if r.status == BOUNDARY_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            atomicStore(&counts[d.vertex_base + v], 0u);
        }
    }
    storageBarrier();
    if r.status == BOUNDARY_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            let first = links[d.vertex_base + v].first;
            if first != INVALID { atomicAdd(&counts[d.vertex_base + first], 1u); }
        }
    }
    storageBarrier();
    if ctx.index == 0u { reports[m] = r; }
}

// A later pass may consume only the links that still match live topology.
@compute @workgroup_size(WORKGROUP_SIZE)
fn check_loops(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&visible) { return; }
    let checked = mesh_desc_checked_rows(&mesh, m);
    visible[m] = u32(checked.ok && m < arrayLength(&reports) && boundaries_current(checked.desc, reports[m]));
}
