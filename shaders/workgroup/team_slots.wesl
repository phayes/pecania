// Experimental handoff between the portable row builder and
// one complete subgroup per dense face. The queue stores only
// source row IDs. Ring data temporarily occupies that face's
// unpublished piece slots. A miss goes directly to the serial walk.
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
import super::layout::INVALID;
import super::arrangement::PIECES;

@if(!subgroups || !ranked_ears || !boundary_order || !fine_cut_ranges ||
    !packed_split || bench_edge_audit || bench_child_audit || bench_shared_force ||
    bench_shared_trace || bench_four_audit || bench_face_bands || bench_split_subset ||
    bench_full_repair || bench_linear_scan || bench_survivors || bench_cache_audit)
const_assert false;

@if((bench_team_claim && bench_team_rounds) || (bench_team_medium && bench_team_small))
const_assert false;
public const PENDING=8u;
public const SLOTS=64u;
public var<workgroup> next_task:atomic<u32>;
var<workgroup> tickets:atomic<u32>;
var<workgroup> requested:u32;
var<workgroup> rows:array<u32,SLOTS>;
var<private> limit:u32;
var<private> row_id:u32;

public fn begin(ctx:WorkgroupContext) {
    if ctx.index==0u {
        atomicStore(&tickets,0u);
        atomicStore(&next_task,0u);
    }
    for(var i=ctx.index;i<SLOTS;i+=WORKGROUP_SIZE){rows[i]=INVALID;}
    workgroupBarrier();
    let rank=subgroupExclusiveAdd(1u);
    let usable=ctx.subgroup_size==32u && ctx.num_subgroups*32u==WORKGROUP_SIZE &&
        ctx.index==ctx.subgroup_id*32u+rank;
    @if(bench_team_wrong) let valid=usable && ctx.index!=0u;
    @if(!bench_team_wrong) let valid=usable;
    if !subgroupAll(valid) {atomicStore(&tickets,INVALID);}
    workgroupBarrier();
    if ctx.index==0u {requested=atomicLoad(&tickets);}
    let failure=workgroupUniformLoad(&requested);
    limit=select(0u,min(WORKGROUP_SIZE,SLOTS),failure==0u);
    @if(bench_team_one) {limit=min(limit,1u);}
}

public fn identify(row:u32) {row_id=row;}

public fn reserve(n:u32)->bool {
    @if(bench_team_medium) let threshold=13u;
    @if(bench_team_small) let threshold=7u;
    @if(!bench_team_small && !bench_team_medium) let threshold=17u;
    if n<threshold || limit==0u || 2u*n-3u>PIECES {return false;}
    let i=atomicAdd(&tickets,1u);
    if i>=limit {return false;}
    rows[i]=row_id;
    return true;
}

public fn submitted(lane:u32)->u32 {
    workgroupBarrier();
    // A private limit is not a uniform expression. Cap the count before
    // broadcasting it, since the caller uses it to guard barriers.
    if lane==0u {requested=min(atomicLoad(&tickets),limit);}
    let live=workgroupUniformLoad(&requested);
    limit=0u;
    return live;
}

public fn lookup(team:u32)->u32 {
    return select(INVALID,rows[min(team,SLOTS-1u)],team<SLOTS);
}
