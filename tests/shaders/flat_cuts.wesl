import mopmesh::workgroup::projection::source_triangle;
@if(bench_narrow)
import mopmesh::workgroup::local_span::{orient,local};
@if(bench_narrow)
import nibe_gpu::geom::predicates::orient3d_grid;
import mopmesh::workgroup::orientation::crosses_probe;
import mopmesh::workgroup::intersection::triangle_cut;
import mopmesh::workgroup::rational::{RationalPoint,rounded_point,ordered_output,projected_turn,short_turn};
import mopmesh::workgroup::split_face::{FaceSplit,turn_grid};
import mopmesh::workgroup::arrangement::{TurnGrid,VERTICES,preview_turn};

struct Job {
    a: array<vec4f,3>,
    b: array<vec4f,3>,
    units: vec3u,
}
struct Sample {
    point: RationalPoint,
    masks: vec2u,
    unused: vec2u,
    rounded: vec3f,
    ok: u32,
}
struct Result {
    header: vec4u,
    samples: array<Sample,6>,
}
@group(0) @binding(0) var<storage, read> jobs: array<Job>;
@group(0) @binding(1) var<storage, read_write> results: array<Result>;

@compute @workgroup_size(64)
fn check(@builtin(global_invocation_id) pos: vec3u) {
    let i = pos.x;
    if i >= arrayLength(&jobs) { return; }
    let job = jobs[i];
    let u = source_triangle(job.a[0].xyz,job.a[1].xyz,job.a[2].xyz);
    let v = source_triangle(job.b[0].xyz,job.b[1].xyz,job.b[2].xyz);
    let cut = triangle_cut(u,v,job.units);
    results[i].header = vec4u(cut.kind,cut.count,cut.coplanar,0u);
    for (var j = 0u; j < cut.count; j++) {
        let sample = cut.vertices[j];
        let p = rounded_point(sample.point,job.units);
        results[i].samples[j] = Sample(sample.point,vec2u(sample.on_a,sample.on_b),vec2u(),p.xyz,u32(p.ok));
    }
}

// Compare pairs of exact points, including cuts made on other faces.
struct Pair {
    a: RationalPoint,
    b: RationalPoint,
    units: vec3u,
}
@group(0) @binding(2) var<storage, read> pairs: array<Pair>;
@group(0) @binding(3) var<storage, read_write> orders: array<vec4u>;

@compute @workgroup_size(64)
fn order(@builtin(global_invocation_id) pos: vec3u) {
    let i = pos.x;
    if i >= arrayLength(&pairs) { return; }
    let p = pairs[i];
    let o = ordered_output(p.a,p.b,p.units);
    orders[i] = vec4u(bitcast<u32>(o.order),o.status,
        bitcast<u32>(rounded_point(p.a,p.units).xyz.x),bitcast<u32>(rounded_point(p.b,p.units).xyz.x));
}

struct Triple {
    p: array<RationalPoint,3>,
}
@group(0) @binding(4) var<storage, read> triples: array<Triple>;
@group(0) @binding(5) var<storage, read_write> turns: array<vec4i>;

@compute @workgroup_size(64)
fn turn(@builtin(global_invocation_id) pos: vec3u) {
    let i = pos.x;
    if i >= arrayLength(&triples) { return; }
    let t = triples[i];
    for (var k = 0u; k < 3u; k++) {
        turns[i][k] = projected_turn(t.p[0],t.p[1],t.p[2],k);
    }
}

@compute @workgroup_size(64)
fn filter_short(@builtin(global_invocation_id) pos: vec3u) {
    let i = pos.x;
    if i >= arrayLength(&triples) { return; }
    let t = triples[i];
    for (var k = 0u; k < 3u; k++) {
        turns[i][k] = short_turn(t.p[0],t.p[1],t.p[2],k);
    }
}

@compute @workgroup_size(64)
fn filter_turn(@builtin(global_invocation_id) pos: vec3u) {
    let i = pos.x;
    if i >= arrayLength(&triples) { return; }
    var face: FaceSplit;
    face.vertices = select(3u,VERTICES,i%2u != 0u);
    for (var k = 0u; k < 3u; k++) {
        let preview = rounded_point(triples[i].p[k],vec3u(150u));
        if !preview.ok { turns[i] = vec4i(2i); return; }
        face.corners[k].position = preview.xyz;
    }
    // Make distant, unrelated points set the scale and span on some
    // faces. Compare the original triple on this shared grid.
    for (var j = 3u; j < face.vertices; j++) {
        let p = face.corners[j%3u].position;
        face.corners[j].position = select(p.zxy,-4.0*p,j%2u == 0u);
    }
    for (var k = 0u; k < 3u; k++) {
        var grid: TurnGrid;
        turn_grid(&face,k,&grid);
        turns[i][k] = preview_turn(&grid,0u,1u,2u);
    }
}

@group(0) @binding(6) var<storage,read> probes: array<Job>;
@group(0) @binding(7) var<storage,read_write> crossings: array<i32>;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) pos: vec3u) {
    let i = pos.x;
    if i >= arrayLength(&probes) { return; }
    let job = probes[i];
    let a = source_triangle(job.a[0].xyz,job.a[1].xyz,job.a[2].xyz);
    let b = source_triangle(job.b[0].xyz,job.b[1].xyz,job.b[2].xyz);
    crossings[i] = crosses_probe(a,b,job.units.x);
}

@if(bench_narrow)
@group(0) @binding(8) var<storage,read> tetra: array<array<vec4i,4>>;
@if(bench_narrow)
@group(0) @binding(9) var<storage,read_write> signs: array<vec4i>;

@if(bench_narrow)
@compute @workgroup_size(64)
fn span_sign(@builtin(global_invocation_id) pos:vec3u){
    let i=pos.x;
    if i>=arrayLength(&tetra){return;}
    let t=tetra[i];
    let a=t[0].xyz;
    let b=t[1].xyz;
    let c=t[2].xyz;
    let d=t[3].xyz;
    signs[i]=vec4i(orient(a,b,c,d),orient3d_grid(a,b,c,d),i32(local(a,b,c,d)),1i);
}
