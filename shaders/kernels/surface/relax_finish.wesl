//! Publish the final positions after iterative smoothing.
//! Link with `mesh_read_only`. Dispatch one linear workgroup per mesh.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::mesh::positions::VertexReport;
import package::surface::relax::{RelaxationReport, finish_relaxation};

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> odd: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> even: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> progress: array<RelaxationReport>;
@group(0) @binding(4) var<storage, read_write> out: array<VertexReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn finish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    finish_relaxation(&mesh, group.x, &odd, &even, &progress, &out, ctx);
}
