// Is there any way for the selected path walk to enter each cut
// triangle from its boundary? Reuse the packed splitter's bitmap
// until it takes ownership. Each side has 8192 possible buckets.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import super::cut_ranges::buckets;

@if(!bench_route_events || !bench_one_retry || shared_boolean_scratch || !packed_split)
const_assert false;

var<workgroup> reason:atomic<u32>;
var<workgroup> decision:u32;

public fn begin(lane:u32){
    if lane==0u {atomicStore(&reason,0u);}
    for(var i=lane;i<1024u;i+=WORKGROUP_SIZE){atomicStore(&buckets[i],0u);}
    workgroupBarrier();
}

// First bitmap records a segment with both endpoints interior.
// Second records a segment with a boundary endpoint. Collisions can
// hide an isolated loop but never create one in a complete bucket.
fn record(face:u32, offset:u32, shared_mask:u32){
    let bucket=offset+((face>>5u)&255u)+select(512u,0u,shared_mask==7u);
    atomicOr(&buckets[bucket],1u<<(face&31u));
}

public fn segment(pair:vec2u, a:u32, b:u32, vote:u32){
    if vote==0u {atomicOr(&reason,1u);}
    record(pair.x,0u,a);
    record(pair.y,256u,b);
}

public fn finish(ctx:WorkgroupContext)->u32{
    workgroupBarrier();
    for(var i=ctx.index;i<512u;i+=WORKGROUP_SIZE){
        let interior=atomicLoad(&buckets[i]);
        let edge=atomicLoad(&buckets[512u+i]);
        if (interior & ~edge)!=0u {
            atomicOr(&reason,2u);
            break;
        }
    }
    workgroupBarrier();
    if ctx.index==0u {decision=atomicLoad(&reason);}
    return workgroupUniformLoad(&decision);
}
