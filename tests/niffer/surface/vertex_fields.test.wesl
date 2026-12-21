import workgroup::context::WorkgroupContext;
import package::flat_support::build_mesh;
import pecania::workgroup::layout::{mesh_desc, set_mesh_revision};
import pecania::workgroup::positions::{
    VertexReport, position_slot, mark_written, positions_ready, VERTEX_INCOMPLETE, VERTEX_STALE,
};
import pecania::workgroup::smooth::{normal_vertex, smooth_mesh, laplacian, tangential};
import pecania::workgroup::analysis::{
    AnalysisReport, analyze_mesh, analysis_matches, frozen_locks_ready, BOUNDARY, CALLER_LOCK,
};
import pecania::workgroup::curvature::{
    VertexCurvature, CotangentWeight, measure_curvature, curvature_matches,
    CURVATURE_INTERIOR, CURVATURE_BOUNDARY, CURVATURE_ISOLATED, WEIGHT_INTERIOR, WEIGHT_BOUNDARY,
};

@group(1) @binding(0) var<storage,read_write> mesh: array<u32>;
@group(1) @binding(1) var<storage,read_write> tris: array<u32>;
@group(1) @binding(2) var<storage,read_write> input: array<vec4f>;
@group(1) @binding(3) var<storage,read> points: array<vec4f>;
@group(1) @binding(4) var<storage,read_write> stamps: array<VertexReport>;
@group(1) @binding(5) var<storage,read> source: array<VertexReport>;
@group(1) @binding(6) var<storage,read> pins: array<u32>;
@group(1) @binding(7) var<storage,read_write> faces: array<vec4f>;
@group(1) @binding(8) var<storage,read_write> features: array<u32>;
@group(1) @binding(9) var<storage,read_write> analysis: array<AnalysisReport>;
@group(1) @binding(10) var<storage,read_write> edges: array<CotangentWeight>;
@group(1) @binding(11) var<storage,read_write> curvature: array<VertexCurvature>;
@group(1) @binding(12) var<storage,read_write> output: array<vec4f>;
@group(1) @binding(13) var<storage,read_write> report: array<VertexReport>;

// Four right triangles, one isolated vertex, and a scalar in every w.
fn fan(lane: u32) {
    if lane != 0u { return; }
    build_mesh(&mesh,&tris,4u,6u);
    input[0] = vec4f(0,0,0,7);
    input[1] = vec4f(1,0,0,8);
    input[2] = vec4f(0,1,0,9);
    input[3] = vec4f(-1,0,0,10);
    input[4] = vec4f(0,-1,0,11);
    input[5] = vec4f(5,5,5,12);
    stamps[0] = position_slot(1u);
    mark_written(&mesh,0u,6u,&stamps);
}

@buffer(mesh,90u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(input,24u,0u)
@buffer_view(points,input)
@buffer(stamps,6u,0u)
@buffer_view(source,stamps)
@buffer(pins,array(0u,1u,0u,0u,0u,0u))
@buffer(faces,16u,0u)
@buffer(features,6u,0xffffffffu)
@buffer(analysis,8u,0u)
@setup(fan)
@expects(true)
fn test_analyze_and_invalidate_snapshot(ctx: WorkgroupContext) -> bool {
    analyze_mesh(&mesh,0u,&points,&source,&pins,1.0,8u,&faces,&features,&analysis,ctx);
    let d = mesh_desc(&mesh,0u);
    let r = analysis[0];
    var next = source[0];
    if !analysis_matches(d,next,r) || features[0] != 0u || features[5] != 0u { return false; }
    for (var i = 0u; i < 4u; i++) {
        let flags = BOUNDARY | select(0u,CALLER_LOCK,i == 0u);
        if features[i+1u] != flags || any(faces[i].xyz != vec3f(0,0,1)) { return false; }
    }
    next.generation++;
    return !analysis_matches(d,next,r) && frozen_locks_ready(d,r);
}

@buffer(mesh,90u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(input,24u,0u)
@buffer_view(points,input)
@buffer(stamps,6u,0u)
@buffer_view(source,stamps)
@buffer(faces,16u,0u)
@buffer(edges,16u,0u)
@buffer(curvature,48u,0u)
@setup(fan)
@expects(true)
fn test_flat_curvature_weights_and_angle_defect(ctx: WorkgroupContext) -> bool {
    let r = measure_curvature(&mesh,0u,&points,&source,8u,&faces,&edges,&curvature,ctx);
    let d = mesh_desc(&mesh,0u);
    if !curvature_matches(d,source[0],r) || r.undefined_vertices+r.undefined_edges != 0u { return false; }
    let center = curvature[0];
    if center.kind != CURVATURE_INTERIOR || center.valence != 4u || center.defect != 0.0
        || any(center.mean_normal != vec3f()) || abs(center.area-2.0/3.0) > 1e-6 { return false; }
    var interior = 0u;
    for (var i = 0u; i < 8u; i++) {
        let w = edges[i];
        if w.kind == WEIGHT_INTERIOR {
            interior++;
            if w.weight != 1.0 { return false; }
        } else if w.kind != WEIGHT_BOUNDARY || w.weight != 0.0 { return false; }
    }
    for (var i = 1u; i < 5u; i++) {
        let v = curvature[i];
        if v.kind != CURVATURE_BOUNDARY || abs(v.defect-1.5707963) > 2e-5 { return false; }
    }
    return interior == 4u && curvature[5].kind == CURVATURE_ISOLATED;
}

fn offset(lane: u32) {
    if lane == 0u {
        input[0].x = 0.25;
        mark_written(&mesh,0u,6u,&stamps);
        report[0] = position_slot(2u);
    }
}

@buffer(mesh,90u,0xffffffffu)
@buffer(tris,array(0u,1u,2u,0u,2u,3u,0u,3u,4u,0u,4u,1u))
@buffer(input,24u,0u)
@buffer_view(points,input)
@buffer(stamps,6u,0u)
@buffer_view(source,stamps)
@buffer(pins,6u,0u)
@buffer(output,24u,0u)
@buffer(report,6u,0u)
@setup(fan)
@setup(offset)
@expects(true)
fn test_smoothing_retry_after_short_walk_and_stale_revision(ctx: WorkgroupContext) -> bool {
    smooth_mesh(&mesh,0u,&points,&source,&output,&pins,laplacian(1.0),1u,&report,ctx);
    storageBarrier();
    let failed = report[0];
    storageBarrier();
    smooth_mesh(&mesh,0u,&points,&source,&output,&pins,tangential(0.5),8u,&report,ctx);
    storageBarrier();
    let d = mesh_desc(&mesh,0u);
    let result = report[0];
    var ok = failed.status == VERTEX_INCOMPLETE && positions_ready(d,result)
        && all(output[0] == vec4f(0.125,0,0,7)) && source[0].generation == 2u;
    for (var i = 1u; i < 6u; i++) { ok = ok && all(output[i] == points[i]); }
    let n = normal_vertex(&mesh,d,&points,0u,8u);
    let isolated = normal_vertex(&mesh,d,&points,5u,8u);
    storageBarrier();
    if ctx.index == 0u { set_mesh_revision(&mesh,0u,1u); }
    storageBarrier();
    smooth_mesh(&mesh,0u,&points,&source,&output,&pins,laplacian(1.0),8u,&report,ctx);
    storageBarrier();
    return ok && n.ok && all(n.value == vec4f(0,0,1,0)) && isolated.ok
        && all(isolated.value == vec4f()) && report[0].status == VERTEX_STALE;
}
