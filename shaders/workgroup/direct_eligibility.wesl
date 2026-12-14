// Is there any way for the selected path walk to enter each cut
// triangle from its boundary? Reuse the packed splitter's bitmap
// until it takes ownership. Each side has 8192 possible buckets.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import super::cut_ranges::buckets;
@if((one_shot && !bench_recovery_control) || bench_route_count)
import super::arrangement::VERTICES;

@if((bench_recovery_control && (!bench_route_edges || !bench_route_events)) || !one_shot || shared_boolean_scratch || !packed_split)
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
@if(bench_recovery_control && !bench_route_count)
fn record(face:u32, offset:u32, shared_mask:u32){
    let bucket=offset+((face>>5u)&255u)+select(512u,0u,shared_mask==7u);
    atomicOr(&buckets[bucket],1u<<(face&31u));
}

@if(bench_recovery_control && !bench_route_count)
public fn segment(pair:vec2u, a:u32, b:u32, vote:u32){
    if vote==0u {atomicOr(&reason,1u);}
    record(pair.x,0u,a);
    record(pair.y,256u,b);
}

// For a proper transverse cut on a closed input, each key on a
// triangle edge appears once on that face. An interior key on
// the other mesh's edge appears twice. Accumulate twice the
// number of distinct added keys. Keep the boundary bit above it.
@if((one_shot && !bench_recovery_control) || bench_route_count)
fn add_hits(i:u32,ends:u32){
    let shift=8u*(i%4u);
    let amount=2u+ends;
    let word=atomicAdd(&buckets[i/4u],amount<<shift);
    let previous=(word>>shift)&127u;
    // Each increment is at most four. A valid row can never reach a
    // carry. On an oversized row the addition first crossing the bound
    // unconditionally records a handoff even if later adds wrap.
    if previous+amount>2u*(VERTICES-3u){atomicOr(&reason,4u);}
    if ends!=0u {atomicOr(&buckets[i/4u],128u<<shift);}
}

@if((one_shot && !bench_recovery_control) || bench_route_count)
public fn count_segment(pair:vec2u, a:u32, rows:u32, u:vec2u, v:vec2u, vote:u32){
    if vote==0u {atomicOr(&reason,1u);return;}
    // Larger jobs keep the vote and event checks and normal recovery.
    if rows>4096u {return;}
    add_hits(pair.x,u32(u.x!=7u)+u32(v.x!=7u));
    add_hits(a+pair.y,u32(u.y!=7u)+u32(v.y!=7u));
}

public fn finish(ctx:WorkgroupContext)->u32{
    workgroupBarrier();
    @if((one_shot && !bench_recovery_control) || bench_route_count)
    for(var i=ctx.index;i<1024u;i+=WORKGROUP_SIZE){
        let data=atomicLoad(&buckets[i]);
        if data==0u {continue;}
        for(var j=0u;j<32u;j+=8u){
            let hits=(data>>j)&255u;
            if hits!=0u && hits<128u {atomicOr(&reason,2u);}
        }
    }
    @if(bench_recovery_control && !bench_route_count)
    for(var i=ctx.index;i<512u;i+=WORKGROUP_SIZE){
        let interior=atomicLoad(&buckets[i]);
        let edge=atomicLoad(&buckets[512u+i]);
        if (interior & ~edge)!=0u {
            atomicOr(&reason,2u);
            break;
        }
    }
    workgroupBarrier();
    if ctx.index==0u {
        decision=atomicLoad(&reason);
        // Once a counter overflowed the layout, byte carries can
        // obscure a neighbor's boundary flag. Use the width diagnosis
        // alone in preference to any order-dependent secondary reason.
        @if((one_shot && !bench_recovery_control) || bench_route_count) if (decision&4u)!=0u {decision=4u;}
    }
    return workgroupUniformLoad(&decision);
}
