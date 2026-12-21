import workgroup::context::{WorkgroupContext,WORKGROUP_SIZE};
import pecania::workgroup::weld::{weld_vertices,WELDED,WELD_INPUT,WELD_NONFINITE,POSITION,POSITION_TAG,KEY};

@group(1) @binding(0) var<storage,read> rows:array<vec4u>;
@group(1) @binding(1) var<storage,read_write> table:array<atomic<u32>>;
@group(1) @binding(2) var<storage,read_write> remap:array<u32>;
@group(1) @binding(3) var<storage,read_write> source:array<u32>;
@group(1) @binding(4) var<storage,read_write> unique:array<vec4u>;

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
