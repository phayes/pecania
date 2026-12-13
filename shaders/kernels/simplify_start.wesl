// Immediately after the topology copy and strict validation. The revision
// is independent of the source. No connectivity changes before the start.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::layout::set_mesh_revision;
import super::super::workgroup::validate::ValidationReport;
import super::super::workgroup::simplify::{Face, Vertex, Job, start_simplification};

@group(0) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read> pins: array<u32>;
@group(0) @binding(3) var<storage,read_write> faces: array<Face>;
@group(0) @binding(4) var<storage,read_write> vertices: array<Vertex>;
@group(0) @binding(5) var<storage,read> checks: array<ValidationReport>;
@group(0) @binding(6) var<storage,read_write> history: array<vec4u>;
@group(0) @binding(7) var<storage,read_write> jobs: array<Job>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn initialize(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if ctx.index == 0u { set_mesh_revision(&mesh, m, jobs[m].revision); }
    storageBarrier();
    start_simplification(&mesh, &points, &pins, &faces, &vertices, &jobs,
        checks[m], arrayLength(&history), m, ctx);
}
