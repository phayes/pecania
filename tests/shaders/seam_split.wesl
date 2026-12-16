// Single-pair experiment. Each source face stays intact. A shared rank
// names one vertex on each input and its exact position. No fuzzy keys.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import pecania::workgroup::layout::{INVALID,attribute_rows_fit};
import pecania::workgroup::prepared::{PreparedDesc,FaceFeatures};
import pecania::workgroup::solid::{SolidReport,solid_matches};
import pecania::workgroup::source::SourceTriangle;
import pecania::workgroup::pair_job::PairJob;
import pecania::workgroup::pair::pair_current;
import pecania::workgroup::corefine::{RefinementReport,SPLIT,RESOURCE,STALE};
import pecania::workgroup::split_face::{FaceSplit,Corner,SPLIT_OK};

@group(0) @binding(0) var<storage,read> descs: array<PreparedDesc>;
@group(0) @binding(1) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(2) var<storage,read> features: array<FaceFeatures>;
@group(0) @binding(3) var<storage,read> solids: array<SolidReport>;
// Job, vertex counts, loop length, one rank per vertex (A then B),
// then one [A vertex, B vertex, x, y, z] record per rank.
@group(0) @binding(4) var<storage,read> seam: array<u32>;
@group(0) @binding(5) var<storage,read_write> faces: array<FaceSplit>;
@group(0) @binding(6) var<storage,read_write> reports: array<RefinementReport>;

fn preflight() -> RefinementReport {
    var r: RefinementReport;
    r.first = INVALID;
    r.second = INVALID;
    r.status = RESOURCE;
    r.capacity = arrayLength(&faces);
    if arrayLength(&seam) < 7u { return r; }
    let job = PairJob(seam[0],seam[1],seam[2],seam[3]);
    r.job = job;
    if !pair_current(job,&descs) { r.status = STALE; return r; }
    if max(job.a,job.b) >= arrayLength(&solids) || job.a == job.b { return r; }
    let n = seam[6];
    if n < 3u || n > min(seam[4],seam[5]) || max(seam[4],seam[5]) > 65536u
            || arrayLength(&seam) != 7u+seam[4]+seam[5]+5u*n { return r; }
    for (var side = 0u; side < 2u; side++) {
        let id = select(job.a,job.b,side == 1u);
        let d = descs[id];
        if !solid_matches(solids[id],d) || d.capture.faces > 65536u ||
            !attribute_rows_fit(d.capture.base,d.capture.faces,
                min(arrayLength(&triangles),arrayLength(&features))) { return r; }
    }
    r.faces_a = descs[job.a].capture.faces;
    r.faces_b = descs[job.b].capture.faces;
    if r.faces_a+r.faces_b <= r.capacity { r.status = SPLIT; }
    return r;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_corefine(ctx: WorkgroupContext) {
    var r = preflight();
    var bad = 0u;
    var marked = vec2u();
    if r.status == SPLIT {
        let n = seam[6];
        let records = 7u+seam[4]+seam[5];
        for (var i = ctx.index; i < n; i += WORKGROUP_SIZE) {
            let a = seam[records+5u*i];
            let b = seam[records+5u*i+1u];
            if a >= seam[4] || b >= seam[5] || seam[7u+a] != i
                    || seam[7u+seam[4]+b] != i { bad = 1u; }
        }
        for (var i = ctx.index; i < r.faces_a+r.faces_b; i += WORKGROUP_SIZE) {
            let side = u32(i >= r.faces_a);
            let mesh = select(r.job.a,r.job.b,side == 1u);
            let src = descs[mesh].capture.base+(i-side*r.faces_a);
            let t = triangles[src];
            let p = array(t.a,t.b,t.c);
            var ranks = vec3u(INVALID);
            for (var k = 0u; k < 3u; k++) {
                let v = features[src].vertices[k];
                if v >= seam[4u+side] { bad = 1u; break; }
                let rank = seam[7u+side*seam[4]+v];
                ranks[k] = rank;
                var key = vec2u(INVALID);
                key[side] = v;
                if rank != INVALID {
                    if rank >= n { bad = 1u; break; }
                    let pos = records+5u*rank;
                    if seam[pos+side] != v || any(bitcast<vec3u>(p[k]) !=
                        vec3u(seam[pos+2u],seam[pos+3u],seam[pos+4u])) { bad = 1u; break; }
                    key[1u-side] = seam[pos+1u-side];
                }
                var weights = vec3f();
                weights[k] = 1.;
                faces[i].corners[k] = Corner(p[k],key.x,weights,key.y);
            }
            var flags = 0u;
            for (var k = 0u; k < 3u; k++) {
                let a = ranks[k];
                let b = ranks[(k+1u)%3u];
                if a < n && b < n && ((a+1u)%n == b || (b+1u)%n == a) {
                    flags |= 1u << k;
                    marked[side]++;
                }
            }
            faces[i].vertices = 3u;
            faces[i].count = 1u;
            faces[i].pieces[0] = vec4u(0u,1u,2u,flags);
            faces[i].status = SPLIT_OK;
            faces[i].reserved = 0u;
        }
    }
    let invalid = reduce_sum_u32(bad,ctx);
    let a = reduce_sum_u32(marked.x,ctx);
    let b = reduce_sum_u32(marked.y,ctx);
    let missing = scratch_max_missing(ctx);
    if r.status == SPLIT {
        if missing != 0u || invalid != 0u || a != 2u*seam[6] || b != a { r.status = RESOURCE; }
        else { r.pieces_a = r.faces_a; r.pieces_b = r.faces_b; }
    }
    if ctx.index == 0u { reports[0] = r; }
}
