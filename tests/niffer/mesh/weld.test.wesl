import workgroup::context::{WorkgroupContext,WORKGROUP_SIZE};
import workgroup::scratch::{SCRATCH_SIZE,scratch_acquire,scratch_release};
import nibe_gpu::device::compact::CompactStep;
import nibe_gpu::device::raw::scan::RawScanStep;
import pecania::mesh::weld::{
    weld_vertices,WELDED,WELD_INPUT,WELD_NONFINITE,WELD_SCRATCH,POSITION,POSITION_TAG,KEY,WeldReport,
    WeldStep,weld_vertices_step,WELD_CLEAR,WELD_INSERT,WELD_OWNERS,WELD_COMPACT,WELD_FINISH,
};

@group(1) @binding(0) var<storage,read> rows:array<vec4u>;
@group(1) @binding(1) var<storage,read_write> table:array<atomic<u32>>;
@group(1) @binding(2) var<storage,read_write> remap:array<u32>;
@group(1) @binding(3) var<storage,read_write> source:array<u32>;
@group(1) @binding(4) var<storage,read_write> unique:array<vec4u>;
@group(1) @binding(5) var<storage,read_write> workspace:array<u32>;
@group(1) @binding(6) var<storage,read_write> reports:array<WeldReport>;

@buffer(rows,array(0u,0u,0u,0u,
    0u,0u,0u,3u, 0x3f800000u,0u,0u,1u, 0u,0u,0u,4u,
    0x80000000u,0u,0u,3u, 0x3f800000u,0u,0u,1u, 0u,0u,0u,3u,
    0x7fc00000u,0u,0u,0u))
@buffer(table,16u,123u)
@buffer(remap,8u,123u)
@buffer(source,8u,123u)
@buffer(unique,32u,123u)
@expects(0u)
fn test_weld_identity_and_refusals(ctx:WorkgroupContext)->u32 {
    var fault=0u;
    let tagged=weld_vertices(&rows,1u,6u,POSITION_TAG,&table,&remap,&source,&unique,ctx);
    if tagged.status!=WELDED || tagged.vertices!=3u { fault|=1u; }
    for (var i=0u;i<6u;i++) {
        if remap[i+1u]!=array(0u,1u,2u,0u,1u,0u)[i] { fault|=2u; }
    }
    if source[3]!=2u || unique[1].w!=3u || unique[3].w!=4u || remap[0]!=123u || remap[7]!=123u { fault|=4u; }
    storageBarrier();
    let raw=weld_vertices(&rows,1u,7u,KEY,&table,&remap,&source,&unique,ctx);
    if raw.status!=WELDED || raw.vertices!=5u || remap[4]!=3u || source[5]!=6u { fault|=8u; }
    storageBarrier();
    let bad=weld_vertices(&rows,1u,7u,POSITION,&table,&remap,&source,&unique,ctx);
    if bad.status!=WELD_NONFINITE || bad.vertices!=0u || bad.first_bad!=6u { fault|=16u; }
    let short=weld_vertices(&rows,1u,8u,KEY,&table,&remap,&source,&unique,ctx);
    if short.status!=WELD_INPUT || short.vertices!=0u { fault|=32u; }
    let empty=weld_vertices(&rows,8u,0u,POSITION,&table,&remap,&source,&unique,ctx);
    if empty.status!=WELDED || empty.vertices!=0u { fault|=64u; }
    return fault;
}

@buffer(rows,4108u,42u)
@buffer(table,2054u,0u)
@buffer(remap,1027u,99u)
@buffer(source,1027u,99u)
@buffer(unique,4108u,99u)
@expects(0u)
fn test_weld_hot_key(ctx:WorkgroupContext)->u32 {
    let r=weld_vertices(&rows,0u,1027u,KEY,&table,&remap,&source,&unique,ctx);
    if r.status!=WELDED || r.vertices!=1u || source[0]!=0u || unique[0].w!=42u { return 1u; }
    for (var i=ctx.index;i<1027u;i+=WORKGROUP_SIZE) {
        if remap[i]!=0u { return 2u; }
    }
    return 0u;
}

@buffer(rows,array(1u,0u,0u,0u, 2u,0u,0u,0u, 1u,0u,0u,0u, 3u,0u,0u,0u,
                   3u,0u,0u,0u, 3u,0u,0u,0u, 2u,0u,0u,0u, 3u,0u,0u,0u))
@buffer(table,16u,77u)
@buffer(remap,8u,77u)
@buffer(source,8u,77u)
@buffer(unique,32u,77u)
@dispatch(2,1,1)
@expects(0u)
fn test_weld_disjoint_ranges(ctx:WorkgroupContext,@builtin(workgroup_id) group:vec3u)->u32 {
    let first=group.x*4u;
    let r=weld_vertices(&rows,first,4u,KEY,&table,&remap,&source,&unique,ctx);
    if r.status!=WELDED || r.vertices!=3u-group.x { return 1u; }
    let ids=vec4u(remap[first],remap[first+1u],remap[first+2u],remap[first+3u]);
    if group.x==0u {
        if any(ids!=vec4u(0,1,0,2)) || source[2]!=3u || unique[2].x!=3u { return 2u; }
    } else if any(ids!=vec4u(0,0,1,0)) || source[5]!=2u || unique[4].x!=3u { return 3u; }
    return 0u;
}

// Run all weld steps in one workgroup. Set `held` to reserve all scratch
// during compaction and trigger WELD_SCRATCH.
fn weld_in_steps(count:u32,mode:u32,held:bool,ctx:WorkgroupContext) {
    // One row fits in a single block, so selection needs no separate scan.
    let plan=CompactStep(RawScanStep(0u,0u,0u,0u),count,0u,0u,0u,1u,2u,65535u,1u);
    for (var action=WELD_CLEAR;action<=WELD_FINISH;action++) {
        let taken=scratch_acquire(select(0u,SCRATCH_SIZE,held && action==WELD_COMPACT),ctx);
        // Simulate three groups so even a single lane can clear all three table words.
        let groups=vec3u(select(1u,3u,action==WELD_CLEAR),1u,1u);
        for (var g=0u;g<groups.x;g++) {
            weld_vertices_step(WeldStep(plan,action,mode,vec2u()),&rows,&table,&remap,&source,&unique,
                &workspace,&reports,vec3u(g,0u,0u),groups,ctx);
        }
        scratch_release(taken,ctx);
        storageBarrier();
    }
}

@buffer(rows,array(1u,2u,3u,4u))
@buffer(table,3u,77u)
@buffer(remap,1u,77u)
@buffer(source,1u,77u)
@buffer(unique,4u,77u)
@buffer(workspace,8u,77u)
@buffer(reports,4u,77u)
@expects(0u)
fn test_weld_steps_refuse_bad_input(ctx:WorkgroupContext)->u32 {
    var fault=0u;
    weld_in_steps(1u,3u,false,ctx);
    if reports[0].status!=WELD_INPUT || reports[0].vertices!=0u || remap[0]!=77u { fault|=1u; }
    storageBarrier();
    weld_in_steps(2u,KEY,false,ctx);
    if reports[0].status!=WELD_INPUT || reports[0].rows!=2u || remap[0]!=77u { fault|=2u; }
    storageBarrier();
    weld_in_steps(1u,KEY,false,ctx);
    if reports[0].status!=WELDED || reports[0].vertices!=1u || remap[0]!=0u || unique[0].w!=4u { fault|=4u; }
    return fault;
}

@buffer(rows,array(1u,2u,3u,4u))
@buffer(table,3u,77u)
@buffer(remap,1u,77u)
@buffer(source,1u,77u)
@buffer(unique,4u,77u)
@buffer(workspace,8u,77u)
@buffer(reports,4u,77u)
@expects(0u)
fn test_weld_steps_report_missing_scratch(ctx:WorkgroupContext)->u32 {
    weld_in_steps(1u,KEY,true,ctx);
    if reports[0].status!=WELD_SCRATCH || reports[0].vertices!=0u { return 1u; }
    return 0u;
}
