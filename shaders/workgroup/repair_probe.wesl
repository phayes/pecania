// Capture ordered index traffic after the original diagonals have
// been chosen. This trace is used only by the wide path benchmark.
@if(bench_repair_capture)
import super::arrangement::Pieces;

public const REQUESTS = 512u;
public struct Log {
    n:u32,
    pieces:u32,
    count:u32,
    flips:u32,
    initial:array<u32,60>,
    steps:array<vec4u,REQUESTS>,
}

public fn pack(i:u32,j:u32,k:u32) -> u32 {
    return i | (j<<5u) | (k<<10u);
}

@if(bench_repair_capture && (!wide_split || !path_split || !bench_paths_only || bench_trial_index || bench_chord_capture))
const_assert false;

@if(bench_repair_capture)
@group(0) @binding(0) public var<storage,read_write> captures:array<Log>;

@if(bench_repair_capture)
public var<private> capture_slot:u32;

@if(bench_repair_capture)
public fn begin_repair(n:u32,pieces:ptr<function,Pieces>) {
    let s=capture_slot;
    if s>=arrayLength(&captures) { return; }
    captures[s].n=n;
    captures[s].pieces=(*pieces).count;
    captures[s].count=0u;
    captures[s].flips=0u;
    for(var i=0u;i<(*pieces).count;i++) {
        let p=(*pieces).triangles[i];
        captures[s].initial[i]=pack(p.x,p.y,p.z);
    }
}

@if(bench_repair_capture)
public fn observe(i:u32,j:u32,a:u32,b:u32) {
    let s=capture_slot;
    if s>=arrayLength(&captures) { return; }
    let q=captures[s].count;
    if q<REQUESTS {
        captures[s].steps[q]=vec4u(i|(j<<5u),a,b,0u);
        captures[s].count=q+1u;
    } else { captures[s].count=REQUESTS+1u; }
}

@if(bench_repair_capture)
public fn flip_step() {
    let s=capture_slot;
    if s>=arrayLength(&captures) { return; }
    let q=captures[s].count;
    if q>0u && q<=REQUESTS {
        captures[s].steps[q-1u].w=1u;
        captures[s].flips+=1u;
    }
}
