// A separate repair index for experimental path walkers. Every bit
// names a live triangle in the current transaction. The original sign
// table, when linked, is reserved for retry from the immutable patch.
import super::arrangement::{Pieces,VERTICES,PIECES};
@if(bench_half_links) enable f16;

// WESL 0.6 cannot resolve the fork's native extension type. Only the
// experimental Metal harness links this alias and specializes its
// declaration to u16 before Naga validation.
@if(bench_native_links)
alias NativeRepairWord = u32;

const_assert VERTICES <= 32u && PIECES <= 59u;
@if(bench_trial_index && !(bench_membership || bench_packed_ids || bench_packed_links || bench_native_links || bench_half_links || bench_word_links))
const_assert false;
@if(bench_trial_index && bench_membership && (bench_packed_ids || bench_packed_links || bench_native_links || bench_half_links || bench_word_links))
const_assert false;

public struct Index {
    @if(bench_membership) mask: array<vec2u,VERTICES>,
    @if(bench_packed_ids) words: array<u32,VERTICES*VERTICES/4u>,
    @if(bench_word_links) words: array<u32,VERTICES*VERTICES>,
    @if(bench_packed_links) words: array<u32,VERTICES*VERTICES/2u>,
    @if(bench_native_links) words: array<NativeRepairWord,VERTICES*VERTICES>,
    @if(bench_half_links) words: array<f16,VERTICES*VERTICES>,
}

@if(bench_membership)
fn membership(id: u32) -> vec2u {
    let bit = 1u << (id & 31u);
    return select(vec2u(bit,0u),vec2u(0u,bit),id >= 32u);
}

@if(bench_membership)
public fn insert(index: ptr<function,Index>, id: u32, v: vec3u) {
    let m = membership(id);
    (*index).mask[v.x] |= m;
    (*index).mask[v.y] |= m;
    (*index).mask[v.z] |= m;
}

@if(bench_membership)
public fn erase(index: ptr<function,Index>, id: u32, v: vec3u) {
    let m = ~membership(id);
    (*index).mask[v.x] &= m;
    (*index).mask[v.y] &= m;
    (*index).mask[v.z] &= m;
}

// Return the directed record in exactly one of x (i->j) or y (j->i).
// A nonzero z invalidates this trial. Never turn missing data into a
// zero corner or use the first two matches of a nonmanifold edge.
@if(bench_membership || bench_packed_ids)
fn record(pieces: ptr<function,Pieces>, id: u32, i: u32, j: u32) -> vec3u {
    if id >= (*pieces).count { return vec3u(0u,0u,1u); }
    let v = (*pieces).triangles[id].xyz;
    let a = v == vec3u(i);
    let b = v == vec3u(j);
    let forward = any(a & b.yzx);
    let reverse = any(b & a.yzx);
    if forward == reverse { return vec3u(0u,0u,1u); }
    let k = v.x+v.y+v.z-i-j;
    let word = ((id+1u) << 5u) | k;
    return select(vec3u(0u,word,0u),vec3u(word,0u,0u),forward);
}

@if(bench_membership)
public fn lookup(index: ptr<function,Index>, pieces: ptr<function,Pieces>,
                 i: u32, j: u32) -> vec3u {
    var m = (*index).mask[i] & (*index).mask[j];
    var pair = vec3u();
    for (var k = 0u; k < 2u && any(m != vec2u()); k++) {
        let id = select(firstTrailingBit(m.x),32u+firstTrailingBit(m.y),m.x == 0u);
        m &= ~membership(id);
        let r = record(pieces,id,i,j);
        if any((r.xy != vec2u()) & (pair.xy != vec2u())) { return vec3u(0u,0u,1u); }
        pair |= r;
    }
    if any(m != vec2u()) { pair.z = 1u; }
    return pair;
}

@if(!bench_membership)
fn put(index: ptr<function,Index>, i: u32, j: u32, record_id: u32, opposite: u32) {
    let at = i*VERTICES+j;
    @if(bench_packed_ids) {
        let shift = (at & 3u)*8u;
        let off = at >> 2u;
        (*index).words[off] = ((*index).words[off] & ~(255u << shift)) | (record_id << shift);
    }
    @if(!bench_packed_ids) let v = (record_id << 5u) | opposite;
    @if(bench_native_links) { (*index).words[at] = NativeRepairWord(v); }
    @if(bench_half_links) { (*index).words[at] = f16(v); }
    @if(bench_word_links) { (*index).words[at] = v; }
    @if(bench_packed_links) {
        let shift = (at & 1u)*16u;
        let off = at >> 1u;
        (*index).words[off] = ((*index).words[off] & ~(65535u << shift)) | (v << shift);
    }
}

@if(!bench_membership)
fn read_word(index: ptr<function,Index>, i: u32, j: u32) -> u32 {
    let at = i*VERTICES+j;
    @if(bench_native_links || bench_half_links) return u32((*index).words[at]);
    @if(bench_packed_ids) return ((*index).words[at >> 2u] >> ((at & 3u)*8u)) & 255u;
    @if(bench_word_links) return (*index).words[at];
    @if(bench_packed_links)
    return ((*index).words[at >> 1u] >> ((at & 1u)*16u)) & 65535u;
}

@if(!bench_membership)
public fn insert(index: ptr<function,Index>, id: u32, v: vec3u) {
    put(index,v.x,v.y,id+1u,v.z);
    put(index,v.y,v.z,id+1u,v.x);
    put(index,v.z,v.x,id+1u,v.y);
}

// The four sides are immediately overwritten. Clear only the two
// retired diagonal entries. v.xy is the old directed diagonal.
@if(!bench_membership)
public fn erase(index: ptr<function,Index>, id: u32, v: vec3u) {
    put(index,v.x,v.y,0u,0u);
}

@if(!bench_membership)
public fn lookup(index: ptr<function,Index>, pieces: ptr<function,Pieces>,
                 i: u32, j: u32) -> vec3u {
    let a = read_word(index,i,j);
    let b = read_word(index,j,i);
    @if(!bench_packed_ids) return vec3u(a,b,0u);
    @if(bench_packed_ids) {
        var result = vec3u();
        if a != 0u {
            let r = record(pieces,a-1u,i,j);
            if r.x == 0u { return vec3u(0u,0u,1u); }
            result.x = r.x;
        }
        if b != 0u {
            let r = record(pieces,b-1u,i,j);
            if r.y == 0u { return vec3u(0u,0u,1u); }
            result.y = r.y;
        }
        return result;
    }
}
