//! Validate connectivity and count mesh elements, components and boundary
//! loops.
//! Link with `mesh_read_only`. One linear group per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::topology::boundary::BoundaryLink;
import package::topology::validate::{ValidationState, ValidationRules};
import package::topology::inspection::{InspectionReport, inspect_topology};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> links: array<BoundaryLink>;
@group(0) @binding(3) var<storage, read_write> temp_links: array<BoundaryLink>;
@group(0) @binding(4) var<storage, read_write> labels: array<u32>;
@group(0) @binding(5) var<storage, read_write> temp_labels: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> reports: array<InspectionReport>;
var<workgroup> state: ValidationState;

@id(1001) override PILLOW_ALLOWED: bool = true;

@compute @workgroup_size(WORKGROUP_SIZE)
fn inspect(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&reports) { return; }
    let r = inspect_topology(&mesh, group.x, &claims, &state, ValidationRules(PILLOW_ALLOWED),
                             &links, &temp_links, &labels, &temp_labels, ctx);
    if ctx.index == 0u { reports[group.x] = r; }
}
