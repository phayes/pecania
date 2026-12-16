// Compact the classified pair returned by workgroup_fused. The saved
// pair needs just the prepared rows, its small report and its directory.
// Use start to build and select in one dispatch, then again to reuse.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import pecania::workgroup::prepared::{PreparedDesc,FaceFeatures};
import pecania::workgroup::source::SourceTriangle;
import pecania::workgroup::split_face::FaceSplit;
import pecania::workgroup::arrangement::PIECES;
import pecania::workgroup::construction::{BooleanReport, INDEXED, RESOURCE};
import pecania::workgroup::boolean::corner;
import pecania::workgroup::selection::Selection;
import pecania::workgroup::fusion::{Result,prepare_pair};
import nibe_gpu::spatial::bvh::BvhNode;
import pecania::workgroup::solid::SolidReport;
import pecania::workgroup::pair_job::PairJob;
import pecania::workgroup::candidates::PairLimits;
import pecania::workgroup::intersection::TriangleCut;
import pecania::workgroup::fragment::Neighbors;
import pecania::workgroup::sparse_pair::{RetainedPair,retain_pair,select_retained,retained_corner};

struct Previous {
    result: Result,
    first_position: vec4f,
}

@group(0) @binding(1) var<storage,read> surfaces: array<PreparedDesc>;
@group(0) @binding(2) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(3) var<storage,read> features: array<FaceFeatures>;
@group(0) @binding(8) var<storage,read_write> faces: array<FaceSplit>;
@group(0) @binding(12) var<storage,read_write> sides: array<u32>;
@group(0) @binding(13) var<storage,read_write> origins: array<u32>;
@group(0) @binding(14) var<storage,read_write> scratch: array<atomic<u32>>;
@group(0) @binding(15) var<storage,read_write> positions: array<vec4f>;
@group(0) @binding(16) var<storage,read_write> indices: array<u32>;
@group(0) @binding(17) var<storage,read_write> counts: array<vec2u>;
@group(0) @binding(18) var<storage,read> options: Selection;
@group(0) @binding(19) var<storage,read> previous: array<Previous>;
@group(0) @binding(20) var<storage,read_write> saved: array<RetainedPair>;
@group(0) @binding(21) var<storage,read_write> directory: array<u32>;
@group(0) @binding(22) var<storage,read_write> outputs: array<BooleanReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn retain(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    if i >= arrayLength(&saved) { return; }
    if arrayLength(&previous) != arrayLength(&saved) {
        if ctx.index == 0u { saved[i] = RetainedPair(); }
        return;
    }
    let record = retain_pair(i,arrayLength(&previous),previous[i].result.pair.classification,
        &surfaces,&triangles,&features,&faces,&sides,&directory,&scratch,ctx);
    if ctx.index == 0u { saved[i] = record; }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn again(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    if i >= arrayLength(&saved) || i >= arrayLength(&outputs) { return; }
    let result = select_retained(i,arrayLength(&saved),saved[i],&surfaces,&triangles,&features,
        &directory,options,&origins,&scratch,&positions,&indices,&counts,ctx);
    if ctx.index == 0u { outputs[i] = result; }
}

@if(bench_retained_check)
@group(0) @binding(23) var<storage,read_write> failures: array<atomic<u32>>;

// Compare all corner donor words in a separate diagnostic dispatch.
@if(bench_retained_check)
@compute @workgroup_size(WORKGROUP_SIZE)
fn donors(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    if i >= arrayLength(&outputs) || i >= arrayLength(&saved) || i >= arrayLength(&failures) { return; }
    let r = outputs[i];
    if r.status != INDEXED { return; }
    for (var j = ctx.index; j < 3u*r.faces; j += WORKGROUP_SIZE) {
        let origin = origins[i*r.capacity+j/3u];
        let a = retained_corner(i,saved[i],&surfaces,&triangles,&features,&directory,origin,j%3u);
        let b = corner(&faces,r.source_base,origin,j%3u);
        if a.a != b.a || a.b != b.b || any(bitcast<vec3u>(a.position) != bitcast<vec3u>(b.position)) ||
           any(bitcast<vec3u>(a.weights) != bitcast<vec3u>(b.weights)) {
            atomicAdd(&failures[i],1u);
        }
    }
}

// The first operation may prepare, retain and consume a selection
// within one caller dispatch. Classification scratch is dead after
// prepare_pair and can be repurposed for both remaining calls.
@group(0) @binding(0) var<storage,read> jobs: array<PairJob>;
@group(0) @binding(4) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(5) var<storage,read> checks: array<SolidReport>;
@group(0) @binding(6) var<storage,read_write> ids: array<vec2u>;
@group(0) @binding(7) var<storage,read_write> cuts: array<TriangleCut>;
@group(0) @binding(9) var<storage,read_write> links: array<Neighbors>;
@group(0) @binding(10) var<storage,read_write> labels: array<u32>;
@group(0) @binding(11) var<storage,read_write> temp: array<atomic<u32>>;
// Keep the first call at twenty storage bindings. One uniform holds
// the two limits, operation and output capacity.
@group(0) @binding(24) var<uniform> request: vec4u;

@compute @workgroup_size(WORKGROUP_SIZE)
fn start(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    let n = arrayLength(&jobs);
    // Classification strides by the face allocation while retention
    // strides by the scratch allocation. Never borrow a neighbor's
    // scratch before that workgroup has finished classification.
    let stride = arrayLength(&temp)/max(1u,n);
    if n != arrayLength(&saved) || n != arrayLength(&outputs) ||
       stride%PIECES != 0u || stride/PIECES != arrayLength(&faces)/max(1u,n) {
        if ctx.index == 0u {
            if i < arrayLength(&saved) {
                var failed: RetainedPair;
                failed.status = RESOURCE;
                saved[i] = failed;
            }
            if i < arrayLength(&outputs) {
                var rejected: BooleanReport;
                rejected.status = RESOURCE;
                rejected.operation = request.z;
                rejected.capacity = request.w;
                outputs[i] = rejected;
            }
            if i < arrayLength(&counts) { counts[i] = vec2u(); }
        }
        return;
    }
    if i >= n { return; }
    let p = prepare_pair(i,&jobs,&surfaces,&triangles,&features,&nodes,&checks,
        PairLimits(request.x,request.y),&ids,&cuts,&faces,&links,&labels,&temp,&sides,ctx);
    let snapshot = retain_pair(i,n,p.classification,&surfaces,&triangles,
        &features,&faces,&sides,&directory,&temp,ctx);
    let mesh = select_retained(i,n,snapshot,&surfaces,&triangles,&features,
        &directory,Selection(request.z,request.w),&origins,&temp,&positions,&indices,&counts,ctx);
    if ctx.index == 0u {
        saved[i] = snapshot;
        outputs[i] = mesh;
    }
}
