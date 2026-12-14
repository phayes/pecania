// Compact the classified pair returned by workgroup_fused. The saved
// pair needs just the prepared rows, its small report and its directory.
// The two functions can also be called directly inside another shader.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::prepared::{PreparedDesc,FaceFeatures};
import mopmesh::workgroup::projection::SourceTriangle;
import mopmesh::workgroup::split_face::FaceSplit;
import mopmesh::workgroup::boolean::{BooleanReport,INDEXED,corner};
import mopmesh::workgroup::selection::Selection;
import mopmesh::workgroup::fusion::Result;
import mopmesh::workgroup::sparse_pair::{RetainedPair,retain_pair,select_retained,retained_corner};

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
