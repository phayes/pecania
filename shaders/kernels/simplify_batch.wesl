// Call once per round on the initialized destination.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import super::super::workgroup::simplify::{Face, Vertex, Job, simplify_batch};

@group(0) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage,read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage,read_write> faces: array<Face>;
@group(0) @binding(3) var<storage,read_write> vertices: array<Vertex>;
@group(0) @binding(4) var<storage,read_write> history: array<vec4u>;
@group(0) @binding(5) var<storage,read_write> scratch: array<u32>;
@group(0) @binding(6) var<storage,read_write> jobs: array<Job>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn advance(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    simplify_batch(&mesh, &claims, &faces, &vertices, &jobs, &history, &scratch, group.x, ctx);
}
