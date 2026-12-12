// Application shader. Sum integer grid coordinates over the copies of
// the midpoint. Use only the values agreed by all replicas.
import package::junction_result::{SplitRequest, SplitReport, VertexSample, midpoint_matches, split_can_retry};

@group(0) @binding(3) var<storage, read> requested: array<SplitRequest>;
@group(0) @binding(7) var<storage, read> results: array<SplitReport>;
@group(0) @binding(2) var<storage, read> vertices: array<VertexSample>;
@group(0) @binding(0) var<storage, read_write> colors: array<vec4u>;

@compute @workgroup_size(1)
fn shade(@builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    if split_can_retry(results[i], requested[i]) {
        colors[i] = vec4u(0u, 0u, 1u, 0u);
        return;
    }
    let v = vertices[i];
    if !midpoint_matches(v, results[i], requested[i]) {
        colors[i] = vec4u();
        return;
    }
    colors[i] = vec4u(v.x * v.copies, v.y * v.copies, v.owner, v.copies);
}
