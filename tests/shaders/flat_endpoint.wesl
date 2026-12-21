// One small reference mesh per group. Replay a known sequence of
// accepted merges, then evaluate every requested directed pair.
import pecania::simplification::endpoint::{
    Cluster, endpoint, add_incident_face, merge_endpoints, endpoint_cost, valid_cluster,
};

@group(0) @binding(0) var<storage, read> input: array<vec4u>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4u>;
var<workgroup> clusters: array<Cluster, 64>;

@compute @workgroup_size(64)
fn classify(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) i: u32) {
    let header = input[2u * group.x];
    let ranges = input[2u * group.x + 1u];
    let vertices = header.x;
    let faces = vertices + header.y;
    let edits = faces + header.z;
    let pairs = edits + header.w;
    if i < header.y {
        let v = bitcast<vec4f>(input[vertices + i]);
        var q = endpoint(v.xyz, v.w);
        for (var f = faces; f < edits; f++) {
            let t = input[f].xyz;
            if all(t != vec3u(i)) { continue; }
            let k = select(select(2u, 1u, i == t.y), 0u, i == t.x);
            let b = bitcast<vec4f>(input[vertices + t[(k + 1u) % 3u]]);
            let c = bitcast<vec4f>(input[vertices + t[(k + 2u) % 3u]]);
            q = add_incident_face(q, b.xyz, c.xyz);
        }
        clusters[i] = q;
    }
    workgroupBarrier();
    if i == 0u {
        for (var e = edits; e < pairs; e++) {
            let pair = input[e];
            clusters[pair.y] = merge_endpoints(clusters[pair.y], clusters[pair.x]);
            clusters[pair.x] = Cluster();
        }
    }
    workgroupBarrier();
    for (var j = i; j < ranges.y; j += 64u) {
        let pair = input[pairs + j];
        let keep = clusters[pair.y];
        let remove = clusters[pair.x];
        let cost = endpoint_cost(keep, remove, bitcast<f32>(pair.z));
        let merged = merge_endpoints(keep, remove);
        // A fresh singleton at the survivor contributes zero at that
        // sample. Re-evaluate the merged factor to check the update too.
        let probe = endpoint(keep.sample.xyz, keep.sample.w);
        let again = endpoint_cost(merged, probe, bitcast<f32>(pair.z));
        let ok = cost.valid && valid_cluster(merged) && again.valid;
        output[ranges.x + j] = vec4u(bitcast<u32>(cost.value), bitcast<u32>(again.value),
                                     select(0u, merged.vertices, ok), merged.planes);
    }
}
