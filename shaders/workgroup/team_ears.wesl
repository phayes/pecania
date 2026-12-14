// One lane per corner of the current ring, in packing order.
// The workgroup has already agreed to use full 32-lane subgroups.
// Everyone, including padding, executes the same collective sequence.
import workgroup::context::{WorkgroupContext,WORKGROUP_SIZE};
import super::layout::INVALID;
import super::team_slots::{lookup,PENDING,SLOTS,next_task};
import super::split_face::{FaceSplit,SPLIT_OK};
import super::arrangement::PIECES;
import super::turn_filter::certified_turn;
import super::projection::{source_triangle,HIT};
import super::contact::{face_units,grid_coordinates,planar};
import nibe_gpu::geom::predicates::orient2d_grid;

alias Rows=ptr<storage,array<FaceSplit>,read_write>;

fn prior(bits:u32,k:u32)->u32{
    let lower=bits & ((1u<<k)-1u);
    return firstLeadingBit(select(bits,lower,lower!=0u));
}

fn following(bits:u32,k:u32)->u32{
    let above=bits & ((0xfffffffeu)<<k);
    return firstTrailingBit(select(bits,above,above!=0u));
}

fn priority(a:vec4u,b:vec4u,c:vec4u,sign:i32)->f32{
    let u=vec2i(b.zw)-vec2i(a.zw);
    let v=vec2i(c.zw)-vec2i(a.zw);
    let d=(u.x*v.y-u.y*v.x)*sign;
    let span=max(dot(u,u),max(dot(v,v),dot(u-v,u-v)));
    return f32(d)/f32(max(1i,span));
}

// Return 2 on uncertainty. The parent lane will reconstruct the
// face with the original exact determinant and repair machinery.
fn side(a:vec4u,b:vec4u,c:vec4u,sign:i32)->i32{
    if ((a.x|b.x|c.x)&224u)!=224u {return 0i;}
    let turn=certified_turn(vec2i(a.zw),vec2i(b.zw),vec2i(c.zw));
    return select(turn*sign,2i,turn==0i);
}

// Match append() and write_pieces() including cyclic order.
// The high bits carry the flag mask rotated to the same start.
fn encode(a:vec4u,b:vec4u,c:vec4u)->u32{
    let i=a.x&31u;
    let j=b.x&31u;
    let k=c.x&31u;
    let lo=min(i,min(j,k));
    let hi=max(i,max(j,k));
    let mid=i+j+k-lo-hi;
    let second=select(select(i,k,lo==j),j,lo==i);
    let flags=((a.y>>j)&1u)|(((b.y>>k)&1u)<<1u)|(((c.y>>i)&1u)<<2u);
    let shift=select(select(2u,1u,lo==j),0u,lo==i);
    let aligned=((flags|(flags<<3u))>>shift)&7u;
    return (aligned<<16u)|(lo<<11u)|(mid<<6u)|(hi<<1u)|u32(second==hi);
}

fn decode(value:u32)->vec4u{
    let a=(value>>11u)&31u;
    let mid=(value>>6u)&31u;
    let hi=(value>>1u)&31u;
    let b=select(mid,hi,(value&1u)!=0u);
    return vec4u(a,b,mid+hi-b,value>>16u);
}

fn valid_child(faces:Rows,row:u32,v:vec4u,axis:u32,sign:i32)->bool{
    let a=(*faces)[row].corners[v.x].position;
    let b=(*faces)[row].corners[v.y].position;
    let c=(*faces)[row].corners[v.z].position;
    let t=source_triangle(a,b,c);
    if t.kind!=HIT {return false;}
    let g=grid_coordinates(t,face_units(t));
    return g.ok && orient2d_grid(planar(g.p[0],axis),planar(g.p[1],axis),planar(g.p[2],axis))==sign;
}

fn fetch(x:vec4u,y:vec4u,i:u32)->vec4u{
    let a=subgroupShuffle(x,i&31u);
    let b=subgroupShuffle(y,i&31u);
    return select(a,b,i>=32u);
}

fn clip(base:u32,faces:Rows,lane:u32,slot:u32,team:u32){
    let row=base+slot;
    // Only lane zero reads or changes the row header. The other
    // fields remain immutable while this subgroup owns the row.
    var info=vec2u();
    if lane==0u && slot!=INVALID && (*faces)[row].status==PENDING {
        info=vec2u((*faces)[row].count,(*faces)[row].reserved);
    }
    let header=subgroupBroadcastFirst(info);
    let total=header.x;
    let parameters=header.y;
    var x=vec4u();
    var y=vec4u();
    if lane<total {x=(*faces)[row].pieces[lane];}
    if lane+32u<total {y=(*faces)[row].pieces[lane+32u];}
    let sign=select(1i,-1i,(parameters&4u)!=0u);
    var ok=total>0u && total<=PIECES;
    var start=0u;
    var live=0u;
    var ready=0u;
    var size=3u;
    var vertex=vec4u();
    @if(bench_team_trace) var used=0u;
    @if(bench_team_trace) var steps=0u;
    var emitted=0u;
    var results=vec2u(INVALID);
    // Each step attempts one ear. Extra rejected tips are bounded.
    // A depleted budget replays this face from immutable cuts.
    for(var step=0u;step<80u;step++){
        if !ok || start>=total {break;}
        let next=fetch(x,y,start+lane);
        let width=subgroupBroadcastFirst(next.x>>8u);
        if live==0u && ok && start<total {
            size=clamp(width,3u,32u);
            ok=width==size && start+size<=total;
            live=0xffffffffu>>(32u-size);
            ready=live;
            vertex=next;
        }
        let running=ok && start<total && ready!=0u;
        let bits=select(7u,live,running);
        @if(bench_team_trace) {steps++;used+=countOneBits(bits);}
        let left=prior(bits,lane);
        let right=following(bits,lane);
        let p=subgroupShuffle(vertex,left);
        let q=subgroupShuffle(vertex,right);
        let r=subgroupShuffle(vertex,following(bits,right));
        var score=priority(p,vertex,q,sign);
        if countOneBits(bits)==4u {score=min(score,priority(p,q,r,sign));}
        let value=select(-2.0,score,(ready&(1u<<lane))!=0u);
        let best=subgroupMax(value);
        let choices=subgroupBallot(value==best).x;
        let tip=min(31u,firstTrailingBit(choices));
        let a=subgroupShuffle(p,tip);
        let b=subgroupShuffle(vertex,tip);
        let c=subgroupShuffle(q,tip);
        let nearby=(1u<<prior(bits,tip))|(1u<<tip)|(1u<<following(bits,tip));
        let turn=side(a,b,c,sign);
        var blocked=false;
        var unknown=false;
        if ((bits&~nearby)&(1u<<lane))!=0u && turn==1i {
            let lo=vec2i(min(a.zw,min(b.zw,c.zw)))-vec2i(2i);
            let hi=vec2i(max(a.zw,max(b.zw,c.zw)))+vec2i(2i);
            let pos=vec2i(vertex.zw);
            if all(pos>=lo) && all(pos<=hi) {
                let tests=vec3i(side(c,a,vertex,sign),side(a,b,vertex,sign),side(b,c,vertex,sign));
                if all(tests>=vec3i()) {
                    unknown=any(tests==vec3i(2i));
                    blocked=!unknown;
                }
            }
        }
        let stop=subgroupBallot(blocked).x!=0u;
        let doubt=subgroupBallot(unknown).x!=0u;
        if running {
            if turn==2i || (turn==1i && !stop && doubt) || choices==0u {ok=false;}
            else if turn!=1i || stop {
                ready&=~(1u<<tip);
                if ready==0u {ok=false;}
            } else {
                if lane==(emitted&31u) {results[min(emitted>>5u,1u)]=encode(a,b,c);}
                emitted++;
                live&=~(1u<<tip);
                if countOneBits(live)==2u {
                    start+=size;
                    live=0u;
                }
                ready=live;
            }
        }
    }
    ok=ok && start==total && emitted>0u && emitted<=PIECES;
    // Rank both triangles of every lane by the canonical low,
    // middle, high and winding key. A duplicate requires replay.
    let keys=results&vec2u(65535u);
    var ranks=vec2u();
    var matches=vec2u();
    for(var j=0u;j<32u;j++){
        let pair=subgroupShuffle(keys,j);
        ranks+=vec2u(keys>pair.xx)+vec2u(keys>pair.yy);
        matches+=vec2u(keys==pair.xx)+vec2u(keys==pair.yy);
    }
    let first=decode(results.x);
    let second=decode(results.y);
    if ok && lane<emitted {
        ok=matches.x==1u && ranks.x<emitted && valid_child(faces,row,first,parameters&3u,sign);
    }
    if ok && lane+32u<emitted {
        ok=matches.y==1u && ranks.y<emitted && valid_child(faces,row,second,parameters&3u,sign);
    }
    @if(bench_team_retry) if lane==31u {ok=false;}
    let accepted=subgroupAll(ok);
    // Each lane owns its two piece slots from the initial reads
    // through final publication. Shuffle the sorted records back to
    // their owners. No lane writes another lane's input in storage.
    var sorted=vec2u(INVALID);
    for(var i=0u;i<32u;i++){
        let item=subgroupShuffle(vec4u(ranks,results),i);
        if item.x==lane {sorted.x=item.z;}
        if item.y==lane {sorted.x=item.w;}
        if item.x==lane+32u {sorted.y=item.z;}
        if item.y==lane+32u {sorted.y=item.w;}
    }
    if accepted {
        if lane<emitted {(*faces)[row].pieces[lane]=decode(sorted.x);}
        if lane+32u<emitted {(*faces)[row].pieces[lane+32u]=decode(sorted.y);}
        if lane==0u {
            (*faces)[row].status=SPLIT_OK;
            (*faces)[row].reserved=0u;
            (*faces)[row].count=emitted;
        }
    }
    @if(bench_team_trace) if lane==0u && slot!=INVALID {
        (*faces)[row].reserved=select(2u,1u,accepted)|(team<<2u)|(steps<<8u)|(used<<16u);
    }
}

public fn finish(base:u32,faces:Rows,count:u32,ctx:WorkgroupContext){
    let lane=subgroupExclusiveAdd(1u);
    @if(bench_team_claim) {
        for(var visit=0u;visit<SLOTS;visit++){
            var ticket=INVALID;
            if lane==0u {ticket=atomicAdd(&next_task,1u);}
            let slot=subgroupBroadcastFirst(ticket);
            if slot>=count {break;}
            clip(base,faces,lane,lookup(slot),ctx.subgroup_id);
        }
    }
    @if(!bench_team_claim && !bench_team_rounds) {
        for(var slot=ctx.subgroup_id;slot<count;slot+=ctx.num_subgroups){
            clip(base,faces,lane,lookup(slot),ctx.subgroup_id);
        }
    }
    @if(bench_team_rounds) {
        // The control makes each subgroup wait for the slowest in a
        // round. Workgroup size is an exact multiple of 32 here.
        for(var offset=0u;offset<count;offset+=WORKGROUP_SIZE/32u){
            let slot=offset+ctx.subgroup_id;
            if slot<count {clip(base,faces,lane,lookup(slot),ctx.subgroup_id);}
            workgroupBarrier();
        }
    }
    storageBarrier();
}
