// Isolated visibility checks from a real walk. Each live entry
// describes a single chord. Only original, active queries are timed.
import pecania::workgroup::chord_probe::{Trace,LIMIT};
import pecania::workgroup::rational::projected_turn;
import pecania::workgroup::turn_filter::certified_turn;
import workgroup::context::WorkgroupContext;

@group(0) @binding(0) var<storage,read> traces: array<Trace>;
// count, exact capacity, force portable path, force exact, query ids.
@group(0) @binding(1) var<storage,read> requests: array<u32>;
@group(0) @binding(2) var<storage,read_write> verdicts: array<vec4u>;

const UNKNOWN = 2i;

fn point(slot: u32, id: u32) -> vec4i {
    return vec4i(traces[slot].points[id].xy,i32(traces[slot].points[id].rank),
                 i32(traces[slot].points[id].mask));
}

fn guess(a: vec4i, b: vec4i, c: vec4i) -> i32 {
    if (a.w | b.w | c.w) != 7i { return 0i; }
    if requests[3] != 0u { return UNKNOWN; }
    let fast = certified_turn(a.xy,b.xy,c.xy);
    return select(UNKNOWN,fast,fast != 0i);
}

fn resolve(slot: u32, tri: vec3u) -> i32 {
    return projected_turn(traces[slot].points[tri.x].exact,
                          traces[slot].points[tri.y].exact,
                          traces[slot].points[tri.z].exact,traces[slot].axis);
}

fn test_edge(a: vec4i,b: vec4i,x: vec4i,y: vec4i) -> bool {
    let lo = min(a.xy,b.xy)-vec2i(2);
    let hi = max(a.xy,b.xy)+vec2i(2);
    return min(x.z,y.z) < b.z && all(min(x.xy,y.xy) <= hi) && all(max(x.xy,y.xy) >= lo);
}

fn blocks(turns: vec4i, tip: i32, x: i32, y: i32) -> bool {
    return (turns.x == 0i && x < tip) || (turns.y == 0i && y < tip) ||
           (turns.x*turns.y < 0i && turns.z*turns.w < 0i);
}

fn after(mask: u32, lane: u32) -> u32 {
    let above = mask & (0xfffffffeu << lane);
    return firstTrailingBit(select(mask,above,above != 0u));
}

// Coordinates are packed as pivot, tip, edge start and edge end.
fn triple(v: vec4u, sign_id: u32) -> vec3u {
    if sign_id == 0u { return v.xyz; }
    if sign_id == 1u { return v.xyw; }
    if sign_id == 2u { return v.zwx; }
    return v.zwy;
}

fn inline_turns(slot:u32, v:vec4u, first:vec4i, second:vec4i,
                x:vec4i, y:vec4i, calls:ptr<function,u32>) -> vec4i {
    var d = vec4i(guess(first,second,x),guess(first,second,y),0i,0i);
    for (var k=0u;k<4u;k++) {
        if k == 2u {
            if d.x*d.y >= 0i { break; }
            d.z = guess(x,y,first);
            d.w = guess(x,y,second);
        }
        if d[k] == UNKNOWN {
            d[k] = resolve(slot,triple(v,k));
            *calls += 1u;
        }
    }
    return d;
}

fn serial(slot:u32, q:u32) -> vec4u {
    let mask = traces[slot].queries[q].bits;
    let p = traces[slot].queries[q].pivot;
    let t = traces[slot].queries[q].tip;
    let a = traces[slot].queries[q].ring[p];
    let b = traces[slot].queries[q].ring[t];
    let first = point(slot,a);
    let second = point(slot,b);
    var rejected = 0u;
    var tested = 0u;
    var calls = 0u;
    var i = after(mask,p);
    for (var k = 0u; k<32u; k++) {
        let j = after(mask,i);
        if j == p { break; }
        let u = traces[slot].queries[q].ring[i];
        let v = traces[slot].queries[q].ring[j];
        let x = point(slot,u);
        let y = point(slot,v);
        if i != t && j != t && test_edge(first,second,x,y) {
            tested |= 1u << i;
            let signs = inline_turns(slot,vec4u(a,b,u,v),first,second,x,y,&calls);
            if blocks(signs,second.z,x.z,y.z) {
                rejected |= 1u << i;
                @if(bench_break) { break; }
            }
        }
        i = j;
    }
    return vec4u(rejected,tested,calls,0u);
}

// Compact up to four masks of uncertain signs into the active
// lanes. Resolve at most one sign per worker. If there are too many,
// repeat the ordinary inline decision instead of dropping a sign.
@if(bench_queue && subgroups)
fn batched(slot:u32, lane:u32, v:vec4u, need:bool, first:vec4i, second:vec4i,
           x:vec4i, y:vec4i, calls:ptr<function,u32>, overflow:ptr<function,u32>) -> vec4i {
    var signs = vec4i();
    if need {
        signs = vec4i(guess(first,second,x),guess(first,second,y),
                      guess(x,y,first),guess(x,y,second));
        if signs.x != UNKNOWN && signs.y != UNKNOWN && signs.x*signs.y >= 0i {
            signs.z = 0i;
            signs.w = 0i;
        }
    }
    let masks = vec4u(subgroupBallot(signs.x == UNKNOWN).x,subgroupBallot(signs.y == UNKNOWN).x,
                      subgroupBallot(signs.z == UNKNOWN).x,subgroupBallot(signs.w == UNKNOWN).x);
    let sums = countOneBits(masks);
    let start = vec4u(0u,sums.x,sums.x+sums.y,sums.x+sums.y+sums.z);
    let count = start.w+sums.w;
    let full = count > min(32u,requests[1]);
    *overflow = u32(full);
    // Unassigned lanes read their own live invocation, even when
    // the mask is empty or fallback is forced.
    var owner = lane;
    var which = 0u;
    if lane < count && !full {
        which = u32(lane >= start.y)+u32(lane >= start.z)+u32(lane >= start.w);
        var mask = masks[which];
        let skip = lane-start[which];
        for (var k=0u;k<skip;k++) { mask &= mask-1u; }
        owner = firstTrailingBit(mask);
    }
    let source = subgroupShuffle(v,owner);
    var result = 0i;
    if lane < count && !full {
        result = resolve(slot,triple(source,which));
        *calls += 1u;
    }
    let offsets = start + countOneBits(masks & vec4u((1u << lane)-1u));
    for (var k=0u;k<4u;k++) {
        let answer = subgroupShuffle(result,min(31u,offsets[k]));
        if signs[k] == UNKNOWN {
            @if(bench_sign_audit) if !full && answer != resolve(slot,triple(v,k)) {
                *overflow |= 2u;
            }
            signs[k] = answer;
        }
    }
    if full && need { return inline_turns(slot,v,first,second,x,y,calls); }
    return signs;
}

@if(subgroups)
fn shared_query(slot:u32, q:u32, lane:u32) -> vec4u {
    let bits = traces[slot].queries[q].bits;
    let p = traces[slot].queries[q].pivot;
    let t = traces[slot].queries[q].tip;
    let j = after(bits,lane);
    let live = (bits & (1u << lane)) != 0u;
    // Lanes not in the live ring have no vote. All lanes, including
    // those beyond the polygon, execute every collective together.
    let src = select(0u,traces[slot].queries[q].ring[lane],live);
    let local = point(slot,src);
    let a = subgroupShuffle(src,p);
    let b = subgroupShuffle(src,t);
    let end = subgroupShuffle(src,j);
    let first = subgroupShuffle(local,p);
    let second = subgroupShuffle(local,t);
    let y = subgroupShuffle(local,j);
    let need = live && lane != p && lane != t && j != p && j != t && test_edge(first,second,local,y);
    let tuple = vec4u(a,b,src,end);
    var calls = 0u;
    var overflow = 0u;
    @if(bench_queue) let signs = batched(slot,lane,tuple,need,first,second,local,y,&calls,&overflow);
    @if(!bench_queue) var signs = vec4i();
    @if(!bench_queue) if need {
        signs = inline_turns(slot,tuple,first,second,local,y,&calls);
    }
    @if(bench_sign_audit) { overflow = subgroupOr(overflow); }
    let stop = need && blocks(signs,second.z,local.z,y.z);
    return vec4u(subgroupBallot(stop).x,subgroupBallot(need).x,subgroupAdd(calls),overflow | 4u);
}

var<workgroup> schedule: vec2u;

@compute @workgroup_size(32)
fn replay(ctx:WorkgroupContext) {
    if ctx.index == 0u {
        let count = min(requests[0],min(arrayLength(&requests)-4u,arrayLength(&verdicts)));
        @if(subgroups) let fast = ctx.subgroup_size == 32u && ctx.num_subgroups == 1u && requests[2] == 0u;
        @if(!subgroups) let fast = false;
        schedule = vec2u(count,u32(fast));
    }
    let work = workgroupUniformLoad(&schedule);
    @if(subgroups) let lane = subgroupExclusiveAdd(1u);
    // Input is produced by capture. The Rust harness validates the
    // entire stream, including ring, vertex and shuffle indices.
    @if(subgroups)
    if work.y != 0u {
        for (var i=0u;i<work.x;i++) {
            let id = requests[4u+i];
            let value = shared_query(id/LIMIT,id%LIMIT,lane);
            if lane == 0u { verdicts[i] = value; }
        }
        return;
    }
    if ctx.index == 0u {
        for (var i=0u;i<work.x;i++) {
            let id = requests[4u+i];
            verdicts[i] = serial(id/LIMIT,id%LIMIT);
        }
    }
}
