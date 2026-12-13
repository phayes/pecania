// Read the closest triangle's original corner IDs, normal and area.
// Dispatch one invocation per point after the prepared surface is built.
import mopmesh::workgroup::prepared::{
    PreparedDesc, FaceFeatures, PointJob, FEATURES, INDEX,
    nearest, feature_mask, normal_area, prepared_status, snapshot_matches,
};
import mopmesh::workgroup::layout::mesh_desc;
import mopmesh::workgroup::smooth::VertexReport;
import mopmesh::workgroup::projection::{HIT, EMPTY, SourceTriangle, RESOURCE};
import mopmesh::workgroup::spatial::surface_bounds;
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

struct Bounds {
    low: vec3f,
    status: u32,
    high: vec3f,
    epoch: u32,
}

@group(0) @binding(6) var<storage, read_write> boxes: array<Bounds>;

// Dispatch once per capture to inspect the current root of each tree.
@compute @workgroup_size(64)
fn bounds(@builtin(global_invocation_id) pos: vec3u) {
    let i = pos.x;
    if i >= arrayLength(&surfaces) || i >= arrayLength(&boxes) { return; }
    let d = surfaces[i];
    let status = prepared_status(d,d.epoch,INDEX,arrayLength(&triangles),arrayLength(&nodes));
    var b = Bounds(vec3f(),status,vec3f(),d.epoch);
    if status == HIT || status == EMPTY {
        let root = surface_bounds(d,&nodes);
        b.low = root.low;
        b.high = root.high;
    }
    boxes[i] = b;
}

@if(mesh_read_only)
@group(0) @binding(7) var<storage, read> mesh: array<u32>;
@else
@group(0) @binding(7) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(8) var<storage, read> positions: array<VertexReport>;
@group(0) @binding(9) var<storage, read_write> current: array<u32>;

// Check the indexed path. Supply one complete row of each binding
// per validated mesh and consume only those current[] entries.
@compute @workgroup_size(64)
fn check_current(@builtin(global_invocation_id) pos: vec3u) {
    let i = pos.x;
    if i >= arrayLength(&surfaces) || i >= arrayLength(&current) || i >= arrayLength(&positions) { return; }
    let d = surfaces[i];
    let status = prepared_status(d,d.epoch,INDEX,arrayLength(&triangles),arrayLength(&nodes));
    current[i] = u32((status == HIT || status == EMPTY)
                  && snapshot_matches(mesh_desc(&mesh,i),positions[i],d));
}
