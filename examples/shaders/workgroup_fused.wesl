// Caller-owned shader. See docs/boolean_dispatch.md for the feature
// set, uniform call contract and required sizes. One job per workgroup.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::spatial::bvh::BvhNode;
import pecania::workgroup::prepared::{PreparedDesc,FaceFeatures};
import pecania::workgroup::source::SourceTriangle;
import pecania::workgroup::solid::SolidReport;
import pecania::workgroup::pair_job::PairJob;
import pecania::workgroup::candidates::PairLimits;
import pecania::workgroup::intersection::TriangleCut;
import pecania::workgroup::split_face::FaceSplit;
import pecania::workgroup::fragment::Neighbors;
import pecania::workgroup::selection::Selection;
import pecania::workgroup::construction::INDEXED;
import pecania::workgroup::fusion::{Result,mesh_boolean,select_pair};

struct Options {
    limits: PairLimits,
    selection: Selection,
}

struct Output {
    result: Result,
    first_position: vec4f,
}

// Immutable prepared inputs. Bind one epoch-checked job per slot.
@group(0) @binding(0) var<storage,read> jobs: array<PairJob>;
@group(0) @binding(1) var<storage,read> surfaces: array<PreparedDesc>;
@group(0) @binding(2) var<storage,read> triangles: array<SourceTriangle>;
@group(0) @binding(3) var<storage,read> features: array<FaceFeatures>;
@group(0) @binding(4) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(5) var<storage,read> checks: array<SolidReport>;

// Preparation scratch and retained subdivision.
@group(0) @binding(6) var<storage,read_write> ids: array<vec2u>;
@group(0) @binding(7) var<storage,read_write> cuts: array<TriangleCut>;
@group(0) @binding(8) var<storage,read_write> faces: array<FaceSplit>;
@group(0) @binding(9) var<storage,read_write> links: array<Neighbors>;
@group(0) @binding(10) var<storage,read_write> labels: array<u32>;
@group(0) @binding(11) var<storage,read_write> temp: array<atomic<u32>>;
@group(0) @binding(12) var<storage,read_write> sides: array<u32>;

// One output per job. Subsequent selections may use fresh output buffers.
@group(0) @binding(13) var<storage,read_write> origins: array<u32>;
@group(0) @binding(14) var<storage,read_write> scratch: array<atomic<u32>>;
@group(0) @binding(15) var<storage,read_write> positions: array<vec4f>;
@group(0) @binding(16) var<storage,read_write> indices: array<u32>;
@group(0) @binding(17) var<storage,read_write> counts: array<vec2u>;
@group(0) @binding(18) var<storage,read> options: Options;
@group(0) @binding(19) var<storage,read_write> outputs: array<Output>;

@group(0) @binding(20) var<storage,read_write> extra: array<Output>;

// Consume another lane's output before the dispatch ends.
fn witness(index: u32, r: Result) -> Output {
    var first = vec4f();
    if r.mesh.status == INDEXED && r.mesh.faces != 0u {
        let base = 3u*index*r.mesh.capacity;
        first = positions[base+indices[base]];
    }
    return Output(r,first);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn subtract_or_combine(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let r = mesh_boolean(group.x,&jobs,&surfaces,&triangles,&features,&nodes,&checks,
        options.limits,&ids,&cuts,&faces,&links,&labels,&temp,&sides,options.selection,
        &origins,&scratch,&positions,&indices,&counts,ctx);
    if ctx.index == 0u && group.x < arrayLength(&outputs) {
        outputs[group.x] = witness(group.x,r);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn select_again(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let index = group.x;
    var r: Result;
    if index < arrayLength(&outputs) { r.pair = outputs[index].result.pair; }
    r.mesh = select_pair(index,arrayLength(&outputs),&surfaces,r.pair.classification,
        &faces,&sides,options.selection,&origins,&scratch,&positions,&indices,&counts,ctx);
    if ctx.index == 0u && index < arrayLength(&extra) {
        extra[index] = witness(index,r);
    }
}
