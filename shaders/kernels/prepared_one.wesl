//! Compute one indexed Boolean result per workgroup.

import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::spatial::bvh::BvhNode;
import super::super::workgroup::prepared::{PreparedDesc,FaceFeatures};
import super::super::workgroup::source::SourceTriangle;
import super::super::workgroup::solid::SolidReport;
import super::super::workgroup::pair_job::PairJob;
import super::super::workgroup::candidates::PairLimits;
import super::super::workgroup::intersection::TriangleCut;
import super::super::workgroup::split_face::FaceSplit;
import super::super::workgroup::fragment::Neighbors;
import super::super::workgroup::selection::Selection;
import super::super::workgroup::construction::BooleanReport;
@if(!optional_weights)
import super::super::workgroup::fusion::mesh_boolean_one;
@if(optional_weights)
import super::super::workgroup::fusion::mesh_boolean_boundary;

// The first two words are also the Selection consumed by certify.
struct Options {
    selection: Selection,
    limits: PairLimits,
    @if(optional_weights) weights:u32,
}

// Immutable prepared inputs. Bind one epoch-checked job per slot.
@group(0) @binding(0) var<storage,read> jobs: array<PairJob>;
@group(0) @binding(1) var<storage,read> surfaces: array<PreparedDesc>;
@group(0) @binding(2) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(3) var<storage,read> features: array<FaceFeatures>;
@group(0) @binding(4) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(5) var<storage,read> checks: array<SolidReport>;

// Complete per-job scratch for both attempts. Retain donor faces.
@group(0) @binding(6) var<storage,read_write> ids: array<vec2u>;
@group(0) @binding(7) var<storage,read_write> cuts: array<TriangleCut>;
@group(0) @binding(8) var<storage,read_write> faces: array<FaceSplit>;
@group(0) @binding(9) var<storage,read_write> links: array<Neighbors>;
@group(0) @binding(10) var<storage,read_write> labels: array<u32>;
@group(0) @binding(11) var<storage,read_write> temp: array<atomic<u32>>;
@group(0) @binding(12) var<storage,read_write> sides: array<u32>;

// One indexed output per job.
@group(0) @binding(13) var<storage,read_write> origins: array<u32>;
@group(0) @binding(14) var<storage,read_write> scratch: array<atomic<u32>>;
@group(0) @binding(15) var<storage,read_write> positions: array<vec4f>;
@group(0) @binding(16) var<storage,read_write> indices: array<u32>;
@group(0) @binding(17) var<storage,read_write> counts: array<vec2u>;
@group(0) @binding(18) var<storage,read> options: Options;
@group(0) @binding(19) var<storage,read_write> reports: array<BooleanReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn prepared_one(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let i = group.x;
    if i >= arrayLength(&reports) { return; }
    @if(optional_weights)
    let mesh = mesh_boolean_boundary(i,&jobs,&surfaces,&triangles,&features,&nodes,&checks,
        options.limits,&ids,&cuts,&faces,&links,&labels,&temp,&sides,options.selection,
        &origins,&scratch,&positions,&indices,&counts,options.weights!=0u,ctx);
    @if(!optional_weights)
    let mesh = mesh_boolean_one(i,&jobs,&surfaces,&triangles,&features,&nodes,&checks,
        options.limits,&ids,&cuts,&faces,&links,&labels,&temp,&sides,options.selection,
        &origins,&scratch,&positions,&indices,&counts,ctx);
    if ctx.index == 0u { reports[i] = mesh; }
}
