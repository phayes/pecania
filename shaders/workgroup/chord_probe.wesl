// Diagnostic replay of real visibility queries. Never feeds back
// into a split. The caller owns one disjoint row per captured face.
import super::rational::RationalPoint;
@if(bench_chord_capture)
import super::arrangement::{Patch,Graph,TurnGrid,preview};

public const LIMIT = 512u;

public struct Vertex {
    xy: vec2i,
    rank: u32,
    mask: u32,
    exact: RationalPoint,
}

public struct Query {
    bits: u32,
    pivot: u32,
    tip: u32,
    clear: u32,
    ring: array<u32,32>,
}

public struct Trace {
    axis: u32,
    n: u32,
    count: u32,
    pieces: u32,
    points: array<Vertex,32>,
    queries: array<Query,LIMIT>,
}

@if(bench_chord_capture && (!wide_split || !path_split || !bench_paths_only || bench_fine_turns))
const_assert false;

@if(bench_chord_capture)
@group(0) @binding(0) public var<storage,read_write> captures: array<Trace>;

@if(bench_chord_capture)
public var<private> capture_slot: u32;

@if(bench_chord_capture)
public fn begin_record(p: ptr<function,Patch>, g: ptr<function,Graph>, grid: ptr<function,TurnGrid>,
          axis: u32) {
    let key = capture_slot;
    if key >= arrayLength(&captures) { return; }
    captures[key].axis = axis;
    captures[key].n = (*p).n;
    captures[key].count = 0u;
    for (var i=0u;i<(*p).n;i++) {
        captures[key].points[i] = Vertex(preview(grid,i),(*g).rank[i],(*p).masks[i],(*p).exact[i]);
    }
}

@if(bench_chord_capture)
public fn record_query(bits: u32, pivot: u32, tip: u32, clear: bool, ring: ptr<function,array<u32,32>>) {
    let key = capture_slot;
    if key >= arrayLength(&captures) { return; }
    let q = captures[key].count;
    if q < LIMIT {
        captures[key].queries[q] = Query(bits,pivot,tip,u32(clear),*ring);
        captures[key].count = q+1u;
    } else {
        captures[key].count = LIMIT+1u;
    }
}
