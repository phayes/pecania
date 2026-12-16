// One independent lane per source triangle or sample. Bind the prepared
// buffer for reading in a later dispatch only.
import pecania::workgroup::source::{SourceTriangle, source_triangle};
import pecania::workgroup::projection::{Projection, project_point};

@group(0) @binding(0) var<storage, read> corners: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> prepared: array<SourceTriangle>;
@group(0) @binding(2) var<storage, read> surface: array<SourceTriangle>;
@group(0) @binding(3) var<storage, read> jobs: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> results: array<Projection>;

@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) id: vec3u) {
    let f = id.x;
    if f >= arrayLength(&prepared) { return; }
    prepared[f] = source_triangle(corners[3u*f].xyz, corners[3u*f+1u].xyz, corners[3u*f+2u].xyz);
}

@compute @workgroup_size(64)
fn query(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&results) { return; }
    let range = jobs[2u*i];
    let p = bitcast<vec4f>(jobs[2u*i+1u]).xyz;
    results[i] = project_point(&surface, range.x, range.y, range.z, p);
}
