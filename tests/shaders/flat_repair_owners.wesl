// Frozen repair decisions, real directed-edge traffic. Timed
// variants emit every lookup and final piece. The untimed audit
// also derives and checks all membership masks. Test-only inputs.
// See verify_repair() for compulsory host validation before binding.
// The plan and all referenced traces are immutable after validation.
import pecania::workgroup::repair_probe::{Log,REQUESTS,pack};
import workgroup::context::{WORKGROUP_SIZE,WorkgroupContext};
@if(bench_shared_masks)
import workgroup::scratch::{scratch,scratch_acquire,scratch_release};
@if(bench_shared_masks)
import workgroup::arena::allocation_ok;

struct Result {
    owners:array<vec4u,32>,
    lookups:array<vec4u,REQUESTS>,
}

@group(0) @binding(0) var<storage,read> traces:array<Log>;
@group(0) @binding(1) var<storage,read> plan:array<u32>;
@group(0) @binding(2) var<storage,read_write> results:array<Result>;

fn corners(t:u32) -> vec3u {
    return vec3u(t,t>>5u,t>>10u)&vec3u(31u);
}

fn bit(i:u32) -> vec2u {
    var v=vec2u();
    v[(i>>5u)&1u]=1u<<(i&31u);
    return v;
}

fn next_id(bits:vec2u) -> u32 {
    if bits.x!=0u {return firstTrailingBit(bits.x);}
    if bits.y!=0u {return firstTrailingBit(bits.y)+32u;}
    return 63u;
}

fn read_piece(t:u32,id:u32,i:u32,j:u32) -> vec2u {
    if id>=59u {return vec2u();}
    let c=corners(t);
    let v=select(select(c.zxy,c.yzx,c.y==i),c,c.x==i);
    if v.x!=i || (v.y!=j && v.z!=j) {return vec2u(0xffffffffu);}
    let ref_id=(id+1u)<<5u;
    return select(vec2u(0u,ref_id|v.y),vec2u(ref_id|v.z,0u),v.y==j);
}

fn replace_bits(bits:vec2u,id:u32,t:u32,lane:u32) -> vec2u {
    let mask=bit(id);
    return select(bits&(~mask),bits|mask,any(corners(t)==vec3u(lane)));
}

// Full-width controls maintain the same directed entries as the
// original repair. The lookup returns the same two membership
// words too, so the CPU compares the same records for every layout.
@if(bench_owner_table && bench_owner_audit)
fn as_mask(pair:vec2u) -> vec2u {
    var m=vec2u();
    if pair.x!=0u {m|=bit((pair.x>>5u)-1u);}
    if pair.y!=0u {m|=bit((pair.y>>5u)-1u);}
    return m;
}

@if(bench_owner_table && !subgroups)
fn insert_table(table:ptr<function,array<u32,1024>>,id:u32,v:vec3u) {
    let val=(id+1u)<<5u;
    (*table)[32u*v.x+v.y]=val|v.z;
    (*table)[32u*v.y+v.z]=val|v.x;
    (*table)[32u*v.z+v.x]=val|v.y;
}

@if(bench_owner_table && subgroups)
fn insert_row(row:ptr<function,array<u32,32>>,lane:u32,id:u32,v:vec3u) {
    let val=(id+1u)<<5u;
    if v.x==lane {(*row)[v.y]=val|v.z;}
    if v.y==lane {(*row)[v.z]=val|v.x;}
    if v.z==lane {(*row)[v.x]=val|v.y;}
}

@if(!subgroups)
@compute @workgroup_size(WORKGROUP_SIZE)
fn replay(ctx: WorkgroupContext) {
    let r=ctx.index;
    if r>=plan[0] {return;}
    let s=plan[2u+r];
    @if(!bench_owner_table) var mask:array<vec2u,32>;
    @if(bench_owner_table) var table:array<u32,1024>;
    var tris:array<u32,64>;
    for(var id=0u;id<traces[s].pieces;id++) {
        let t=traces[s].initial[id];
        tris[id]=t;
        let v=corners(t);
        @if(bench_owner_table) {insert_table(&table,id,v);}
        @if(!bench_owner_table) for(var k=0u;k<3u;k++) {mask[v[k]]|=bit(id);}
    }
    for(var q=0u;q<traces[s].count;q++) {
        let step=traces[s].steps[q];
        let i=step.x&31u;
        let j=step.x>>5u;
        @if(!bench_owner_table) let hits=mask[i]&mask[j];
        @if(!bench_owner_table) let a=next_id(hits);
        @if(!bench_owner_table) let b=next_id(hits&(~bit(a)));
        @if(!bench_owner_table) let answer=read_piece(tris[a],a,i,j)|read_piece(tris[b],b,i,j);
        @if(bench_owner_table) let answer=vec2u(table[32u*i+j],table[32u*j+i]);
        @if(bench_owner_table && bench_owner_audit) let hits=as_mask(answer);
        @if(bench_owner_audit) { results[r].lookups[q]=vec4u(answer,hits); }
        @if(!bench_owner_audit) { results[r].lookups[q]=vec4u(answer,0u,0u); }
        if step.w!=0u {
            let first=(step.y>>5u)-1u;
            let second=(step.z>>5u)-1u;
            let k=step.y&31u;
            let l=step.z&31u;
            tris[first]=pack(k,l,j);
            tris[second]=pack(l,k,i);
            let vertices=vec4u(i,j,k,l);
            @if(bench_owner_table) {
                table[32u*i+j]=0u;
                table[32u*j+i]=0u;
                insert_table(&table,first,vec3u(k,l,j));
                insert_table(&table,second,vec3u(l,k,i));
            }
            @if(!bench_owner_table) for(var u=0u;u<4u;u++) {
                let v=vertices[u];
                mask[v]=replace_bits(replace_bits(mask[v],first,tris[first],v),second,tris[second],v);
            }
        }
    }
    for(var v=0u;v<32u;v++){
        var m=vec2u();
        @if(!bench_owner_table && bench_owner_audit) { m=mask[v]; }
        @if(bench_owner_table && bench_owner_audit) for(var j=0u;j<32u;j++) {
            let ref_id=table[32u*v+j];
            if ref_id!=0u {m|=bit((ref_id>>5u)-1u);}
        }
        results[r].owners[v]=vec4u(m,tris[v],tris[v+32u]);
    }
}

@if(subgroups)
var<workgroup> settings:vec2u;
@if(subgroups)
var<workgroup> longest:u32;
@if(bench_shared_masks)
var<workgroup> changed:u32;

@if(subgroups)
@compute @workgroup_size(WORKGROUP_SIZE)
fn replay(ctx:WorkgroupContext) {
    if ctx.index==0u {
        let valid=ctx.subgroup_size==32u && ctx.num_subgroups==8u && plan[1]>0u && plan[1]<=8u;
        settings=vec2u(select(0u,plan[0],valid),plan[1]);
    }
    let config=workgroupUniformLoad(&settings);
    if config.x==0u {return;}
    let slots=config.y;
    let team=ctx.subgroup_id;
    let lane=subgroupExclusiveAdd(1u);
    @if(bench_shared_masks)
    let region=scratch_acquire(64u*slots,ctx);
    @if(bench_shared_masks)
    if !allocation_ok(region) {return;}
    @if(bench_shared_masks)
    let base=region.first+64u*team;
    for(var first=0u;first<config.x;first+=slots) {
        let r=first+team;
        let live=team<slots && r<config.x;
        // The final partial round still participates in all barriers
        // and shuffles, following the same publication plan.
        // No lane accesses a nonexistent scratch slot.
        let s=plan[2u+select(0u,r,live)];
        workgroupBarrier();
        if ctx.index==0u {
            var m=0u;
            for(var i=first;i<min(config.x,first+slots);i++){
                m=max(m,traces[plan[2u+i]].count);
            }
            longest=m;
        }
        let length=workgroupUniformLoad(&longest);
        var mask=vec2u();
        @if(bench_owner_table) var row:array<u32,32>;
        var tris=vec2u();
        if live {
            for(var id=0u;id<traces[s].pieces;id++){
                let t=traces[s].initial[id];
                @if(!bench_owner_table) if any(corners(t)==vec3u(lane)) {mask|=bit(id);}
                @if(bench_owner_table) {insert_row(&row,lane,id,corners(t));}
                if (id&31u)==lane {tris[id>>5u]=t;}
            }
        }
        @if(bench_shared_masks) var updates=0u;
        for(var q=0u;q<length;q++) {
            let use_step=live && q<traces[s].count;
            var step=vec4u();
            if use_step {step=traces[s].steps[q];}
            let i=step.x&31u;
            let j=step.x>>5u;
            @if(bench_shared_masks)
            var hits=vec2u();
            @if(bench_shared_masks) {
                // The frozen trace allows this uniform publication
                // schedule to be computed offline. Each bit means
                // at least one slot needs to publish before query q.
                if (q&31u)==0u {
                    workgroupBarrier();
                    if ctx.index==0u {
                        changed=plan[2u+config.x+16u*(first/slots)+(q>>5u)];
                    }
                    updates=workgroupUniformLoad(&changed);
                }
                if (updates&(1u<<(q&31u)))!=0u {
                    // Finish all readers before any owner writes.
                    workgroupBarrier();
                    if live {
                        scratch[base+2u*lane]=mask.x;
                        scratch[base+2u*lane+1u]=mask.y;
                    }
                    workgroupBarrier();
                }
                if use_step {
                    hits=vec2u(scratch[base+2u*i]&scratch[base+2u*j],
                        scratch[base+2u*i+1u]&scratch[base+2u*j+1u]);
                }
            }
            @if(bench_owner_table)
            let answer=vec2u(subgroupShuffle(row[j],i),subgroupShuffle(row[i],j));
            @if(bench_owner_table && bench_owner_audit) let hits=as_mask(answer);
            @if(!bench_shared_masks && !bench_owner_table)
            let hits=subgroupShuffle(mask,i)&subgroupShuffle(mask,j);
            @if(!bench_owner_table) let a=next_id(hits);
            @if(!bench_owner_table) let b=next_id(hits&(~bit(a)));
            @if(!bench_owner_table) let ta=subgroupShuffle(tris,a&31u)[a>>5u];
            @if(!bench_owner_table) let tb=subgroupShuffle(tris,b&31u)[b>>5u];
            @if(!bench_owner_table) let answer=read_piece(ta,a,i,j)|read_piece(tb,b,i,j);
            if use_step && lane==0u {
                @if(bench_owner_audit) {results[r].lookups[q]=vec4u(answer,hits);}
                @if(!bench_owner_audit) {results[r].lookups[q]=vec4u(answer,0u,0u);}
            }
            let flip=subgroupBroadcastFirst(step);
            if flip.w!=0u {
                let x=(flip.y>>5u)-1u;
                let y=(flip.z>>5u)-1u;
                let k=flip.y&31u;
                let l=flip.z&31u;
                let tx=pack(k,l,j);
                let ty=pack(l,k,i);
                @if(bench_owner_table) {
                    if lane==i {row[j]=0u;}
                    if lane==j {row[i]=0u;}
                    insert_row(&row,lane,x,vec3u(k,l,j));
                    insert_row(&row,lane,y,vec3u(l,k,i));
                }
                @if(!bench_owner_table) { mask=replace_bits(replace_bits(mask,x,tx,lane),y,ty,lane); }
                if (x&31u)==lane {tris[x>>5u]=tx;}
                if (y&31u)==lane {tris[y>>5u]=ty;}
            }
        }
        @if(bench_owner_table && bench_owner_audit) for(var j=0u;j<32u;j++) {
            if row[j]!=0u {mask|=bit((row[j]>>5u)-1u);}
        }
        if live {
            @if(bench_owner_audit) {results[r].owners[lane]=vec4u(mask,tris);}
            @if(!bench_owner_audit) {results[r].owners[lane]=vec4u(0u,0u,tris);}
        }
    }
    @if(bench_shared_masks) { _ = scratch_release(region,ctx); }
}
