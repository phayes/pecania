// Application-side diagnostic. Compare the angular sign heuristic
// with checked crossings. For small fixtures only: find the incident
// fan by a full scan of captured identities, with no derived buffers.
import pecania::workgroup::prepared::{
    PreparedDesc, FaceFeatures, PointJob, nearest, normal_area, feature_mask,
};
import pecania::workgroup::projection::{SourceTriangle,HIT};
import pecania::workgroup::solid::SolidReport;
import pecania::workgroup::signed_distance::{
    DistanceJob, DistanceHit, signed_distance, INSIDE, OUTSIDE, UNRESOLVED,
};
import nibe_gpu::spatial::bvh::BvhNode;
import nibe_gpu::geom::triangle::triangle_corner_angle_3d;

struct Comparison {
    checked_hit: DistanceHit,
    prediction: u32,
    corners: u32,
    incident: u32,
    cosine: f32,
}

@group(0) @binding(0) var<storage,read> surfaces: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(3) var<storage,read> solids: array<SolidReport>;
@group(0) @binding(4) var<storage,read> features: array<FaceFeatures>;
@group(0) @binding(5) var<storage,read> jobs: array<DistanceJob>;
@group(0) @binding(6) var<storage,read_write> rows: array<Comparison>;

fn compare(job: DistanceJob) -> Comparison {
    let hit = signed_distance(&surfaces,&triangles,&nodes,&solids,job,8192u,262144u);
    var result = Comparison(hit,UNRESOLVED,0u,0u,0.0);
    if hit.status != INSIDE && hit.status != OUTSIDE { return result; }
    let d = surfaces[job.mesh];
    let r = d.capture;
    if r.faces > 256u || r.base > arrayLength(&features) || r.faces > arrayLength(&features)-r.base {
        return result;
    }
    let point = PointJob(job.point,job.mesh,bitcast<f32>(0x7f7fffffu),job.epoch);
    let h = nearest(&surfaces,&triangles,&nodes,point,true);
    if h.status != HIT { return result; }
    let ids = features[r.base+h.face].vertices;
    let mask = feature_mask(h);
    let count = countOneBits(mask);
    result.corners = count;
    var n = vec3f();
    if count == 3u {
        n = normal_area(triangles[r.base+h.face]).xyz;
        result.incident = 1u;
    } else if count == 1u || count == 2u {
        let first = ids[firstTrailingBit(mask)];
        let last = ids[firstLeadingBit(mask)];
        for (var i = 0u; i < r.faces; i++) {
            let v = features[r.base+i].vertices;
            if !any(v == vec3u(first)) || !any(v == vec3u(last)) { continue; }
            let t = triangles[r.base+i];
            var weight = 1.0;
            if count == 1u {
                let k = select(select(2u,1u,v.y == first),0u,v.x == first);
                let p = array(t.a,t.b,t.c);
                let a = (p[(k+1u)%3u] - p[k])/t.unit;
                let b = (p[(k+2u)%3u] - p[k])/t.unit;
                weight = triangle_corner_angle_3d(vec3f(),a,b);
            }
            n += weight * normal_area(t).xyz;
            result.incident++;
        }
        if (count == 2u && result.incident != 2u) || (count == 1u && result.incident < 3u) {
            return result;
        }
    }
    let delta = job.point-h.point;
    if length(n) <= 0.001 || dot(delta,delta) == 0.0 { return result; }
    result.cosine = dot(normalize(n),normalize(delta));
    if abs(result.cosine) > 0.001 {
        result.prediction = select(OUTSIDE,INSIDE,result.cosine < 0.0);
    }
    return result;
}

@compute @workgroup_size(64)
fn compare_signs(@builtin(global_invocation_id) pos: vec3u) {
    if pos.x >= arrayLength(&jobs) || pos.x >= arrayLength(&rows) { return; }
    rows[pos.x] = compare(jobs[pos.x]);
}
