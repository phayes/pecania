// Caller-owned shader. See docs/boolean_dispatch.md for the feature
// set, uniform call contract and required sizes. One job per workgroup.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
@if(bench_arena_caller)
import workgroup::scratch::{scratch as ordinary,atomic_scratch,ATOMIC_SCRATCH_SIZE,
    scratch_acquire,scratch_release,scratch_max_missing,atomic_scratch_acquire,
    atomic_scratch_release,atomic_scratch_max_missing};
@if(bench_arena_caller)
import workgroup::arena::allocation_ok;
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
@if(bench_arena_one)
import pecania::workgroup::fusion::mesh_boolean_one;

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
@if(!bench_table_borrow)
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

fn construct(job:u32,ctx:WorkgroupContext)->Result {
    @if(!bench_table_borrow) let link_ref=&links;
    @if(bench_table_borrow) let link_ref=0u;
    @if(bench_arena_one) {
        var r:Result;
        r.mesh=mesh_boolean_one(job,&jobs,&surfaces,&triangles,&features,&nodes,&checks,
            options.limits,&ids,&cuts,&faces,link_ref,&labels,&temp,&sides,options.selection,
            &origins,&scratch,&positions,&indices,&counts,ctx);
        return r;
    }
    @if(!bench_arena_one)
    return mesh_boolean(job,&jobs,&surfaces,&triangles,&features,&nodes,&checks,
        options.limits,&ids,&cuts,&faces,link_ref,&labels,&temp,&sides,options.selection,
        &origins,&scratch,&positions,&indices,&counts,ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn subtract_or_combine(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    // Test caller. Hold both prefixes, initialize the entire remaining
    // atomic region with garbage, then use identical bindings twice.
    @if(bench_arena_caller)
    let a = atomic_scratch_acquire(7u,ctx);
    @if(bench_arena_caller)
    let b = scratch_acquire(5u,ctx);
    @if(bench_arena_caller) {
        let tail = atomic_scratch_acquire(ATOMIC_SCRATCH_SIZE-7u,ctx);
        if !allocation_ok(a) || !allocation_ok(b) || !allocation_ok(tail) { return; }
        if ctx.index < 7u { atomicStore(&atomic_scratch[a.first+ctx.index],123456u+ctx.index); }
        if ctx.index < 5u { ordinary[b.first+ctx.index] = 254315u+ctx.index; }
        for (var i=ctx.index;i<tail.length;i+=WORKGROUP_SIZE) {
            atomicStore(&atomic_scratch[tail.first+i],0xffffffffu);
        }
        if !atomic_scratch_release(tail,ctx) { return; }
    }
    // Keep one call site. Inlining two complete one-shot programs can
    // exceed Metal's stack limit. Every live batch has at least one job.
    var r:Result;
    @if(!bench_arena_caller) { r = construct(group.x,ctx); }
    @if(bench_arena_caller) var first_status = 0u;
    @if(bench_arena_caller)
    for (var i=0u; i<min(2u,1u+arrayLength(&jobs)); i++) {
        r = construct(group.x,ctx);
        if i == 0u { first_status = r.mesh.status; }
        storageBarrier();
    }
    @if(bench_arena_caller) {
        var ok = true;
        for (var i=0u;i<7u;i++) {
            ok = ok && atomicLoad(&atomic_scratch[a.first+i]) == 123456u+i;
            if i<5u { ok = ok && ordinary[b.first+i] == 254315u+i; }
        }
        let stack = scratch_release(b,ctx);
        let atom = atomic_scratch_release(a,ctx);
        let report = vec4u(atomic_scratch_max_missing(ctx),scratch_max_missing(ctx),
            u32(ok && stack && atom),first_status);
        if ctx.index == 0u && group.x < arrayLength(&outputs) {
            outputs[group.x] = Output(r,bitcast<vec4f>(report));
        }
        return;
    }
    @if(!bench_arena_caller)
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
