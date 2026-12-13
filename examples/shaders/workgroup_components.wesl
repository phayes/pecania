// One linear workgroup per mesh. Link with mesh_read_only and one free
// ordinary scratch word per lane. The application owns all bindings.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import mopmesh::workgroup::components::{
    ComponentReport, COMPONENTS_READY, COMPONENTS_REFUSED, connected_components, components_current,
};
import mopmesh::workgroup::layout::{mesh_desc_checked_rows, attribute_rows_fit};
import mopmesh::workgroup::query::face_corners;

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> labels: array<u32>;
@group(0) @binding(2) var<storage, read_write> temp: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> reports: array<ComponentReport>;
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> visible: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn label(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    let r = connected_components(&mesh, m, &labels, &temp, ctx);
    if ctx.index == 0u { reports[m] = r; }
}

// Count triangles per connected surface in the same dispatch. All
// three corners have the same label. Isolated vertices keep zero.
@compute @workgroup_size(WORKGROUP_SIZE)
fn count_faces(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    var r = connected_components(&mesh, m, &labels, &temp, ctx);
    let d = mesh_desc_checked_rows(&mesh, m).desc;
    if !attribute_rows_fit(d.vertex_base, d.vertex_count, arrayLength(&counts)) {
        r = ComponentReport(COMPONENTS_REFUSED, 0u, 0u, 0u, 0u, 0u);
    }
    if r.status == COMPONENTS_READY {
        for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
            atomicStore(&counts[d.vertex_base + v], 0u);
        }
    }
    storageBarrier();
    if r.status == COMPONENTS_READY {
        for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
            let v = face_corners(&mesh, d, f).x;
            if v < d.vertex_count {
                atomicAdd(&counts[d.vertex_base + labels[d.vertex_base + v]], 1u);
            }
        }
    }
    storageBarrier();
    if ctx.index == 0u { reports[m] = r; }
}

// A later pass checks freshness before using a label.
@compute @workgroup_size(WORKGROUP_SIZE)
fn check_labels(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index != 0u || m >= arrayLength(&visible) { return; }
    let checked = mesh_desc_checked_rows(&mesh, m);
    visible[m] = u32(checked.ok && m < arrayLength(&reports) && components_current(checked.desc, reports[m]));
}
