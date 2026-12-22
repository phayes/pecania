//! Validate the inputs and initialize simplification state. Dispatch one workgroup per
//! job.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import package::simplification::simplify::{SimplifyJob, SimplifyReport, begin_simplify};

@group(0) @binding(0) var<storage,read> jobs: array<SimplifyJob>;
@group(0) @binding(1) var<storage,read> points: array<vec4f>;
@group(0) @binding(2) var<storage,read> tags: array<vec2u>;
// Attribute values by vertex. Jobs without attributes leave this binding unread.
@group(0) @binding(3) var<storage,read> values: array<f32>;
@group(0) @binding(4) var<storage,read_write> indices: array<u32>;
@group(0) @binding(5) var<storage,read_write> words: array<u32>;
@group(0) @binding(6) var<storage,read_write> claims: array<atomic<u32>>;
@group(0) @binding(7) var<storage,read_write> reports: array<SimplifyReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn simplify_start(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    begin_simplify(&jobs, &points, &tags, &values, &indices, &words, &claims, &reports, group.x, ctx);
}
