// Read the closest triangle's original corner IDs, normal and area.
// Dispatch one invocation per point after the prepared surface is built.
import mopmesh::workgroup::prepared::{
    PreparedDesc, FaceFeatures, PointJob, FEATURES, INDEX,
    nearest, feature_mask, normal_area,
};
import mopmesh::workgroup::projection::{HIT, SourceTriangle, RESOURCE};
import nibe_gpu::spatial::bvh::BvhNode;

struct Pick {
    normal_area: vec4f,
    vertices: vec3u,
    status: u32,
    edges: vec3u,
    mask: u32,
}

@group(0) @binding(0) var<storage, read> surfaces: array<PreparedDesc>;
@group(0) @binding(1) var<storage, read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage, read> features: array<FaceFeatures>;
@group(0) @binding(4) var<storage, read> points: array<PointJob>;
@group(0) @binding(5) var<storage, read_write> output: array<Pick>;

@compute @workgroup_size(64)
fn pick(@builtin(global_invocation_id) pos: vec3u) {
    let i = pos.x;
    if i >= arrayLength(&points) || i >= arrayLength(&output) { return; }
    let job = points[i];
    var result: Pick;
    result.status = RESOURCE;
    if job.mesh < arrayLength(&surfaces) {
        let d = surfaces[job.mesh];
        let hit = nearest(&surfaces,&triangles,&nodes,job,(d.ready & INDEX) != 0u);
        result.status = hit.status;
        if hit.status == HIT {
            let row = d.capture.base + hit.face;
            if (d.ready & FEATURES) == 0u || row >= arrayLength(&features) {
                result.status = RESOURCE;
            } else {
                result.normal_area = normal_area(triangles[row]);
                result.vertices = features[row].vertices;
                result.edges = features[row].edges;
                result.mask = feature_mask(hit);
            }
        }
    }
    output[i] = result;
}
