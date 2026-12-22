// Each workgroup divides one test surface into small batches of triangles
// called meshlets. See tests/fixtures/README.md for the input layout.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import pecania::meshlets::build::{
    ChunkJob, ChunkReport, chunk_words, chunk_meshlet_bound, begin_chunk, advance_chunk, copy_chunk, CHUNK_DONE,
};
import pecania::meshlets::layout::{Meshlet, unpack_triangle};
import nibe_gpu::collectives::reduce::{reduce_or_u32, reduce_sum_u32};

@group(1) @binding(0) var<storage,read> cases: array<array<u32,16>>;
@group(1) @binding(1) var<storage,read> coordinates: array<f32>;
@group(1) @binding(2) var<storage,read> corners: array<u32>;
@group(1) @binding(3) var<storage,read_write> points_out: array<vec4f>;
@group(1) @binding(4) var<storage,read> points: array<vec4f>;
@group(1) @binding(5) var<storage,read_write> jobs_out: array<ChunkJob>;
@group(1) @binding(6) var<storage,read> jobs: array<ChunkJob>;
@group(1) @binding(7) var<storage,read_write> indices: array<u32>;
@group(1) @binding(8) var<storage,read_write> words: array<u32>;
@group(1) @binding(9) var<storage,read_write> reports: array<ChunkReport>;
@group(1) @binding(10) var<storage,read_write> meshlets: array<Meshlet>;
@group(1) @binding(11) var<storage,read_write> vertices: array<u32>;
@group(1) @binding(12) var<storage,read_write> triangles: array<u32>;

const CASES = 11u;

fn prepare(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let row = cases[group.x];
    for (var i = ctx.index; i < row[1]; i += WORKGROUP_SIZE) {
        let v = row[0] + i;
        points_out[v] = vec4f(coordinates[3u*v],coordinates[3u*v+1u],coordinates[3u*v+2u],7.0);
    }
    for (var i = ctx.index; i < row[3]; i += WORKGROUP_SIZE) { indices[row[2]+i] = row[0] + corners[row[2]+i]; }
    if ctx.index != 0u { return; }
    var base = 0u;
    for (var c = 0u; c < group.x; c++) { base += chunk_words(job(c)); }
    jobs_out[group.x] = job(group.x);
    jobs_out[group.x].words = base;
}

fn job(c: u32) -> ChunkJob {
    return ChunkJob(cases[c][2],cases[c][3]/3u,128u,128u,42u,2.0,0u,0u);
}

fn begin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    begin_chunk(&jobs,&points,&indices,&words,&reports,group.x,ctx);
}

fn advance(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_chunk(&jobs,&words,&reports,group.x,400u,ctx);
}

// Reserve enough space for earlier chunks even if each uses its full allowance.
fn first_meshlet(c: u32) -> u32 {
    var total = 0u;
    for (var i = 0u; i < c; i++) { total += chunk_meshlet_bound(job(i)); }
    return total;
}

fn copy(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let first = jobs[group.x].first;
    copy_chunk(&jobs,&words,&reports,group.x,vec3u(first_meshlet(group.x),first,first/3u),&meshlets,&vertices,&triangles,ctx);
}

const NOT_DONE = 1u;
const BAD_SIZE = 2u;
const BAD_LIST = 4u;
const LOST = 8u;
const TOO_MANY = 16u;

// The reference tool's `geometry` command supplies the finest level (level 0).
fn reference_meshlets(c: u32) -> u32 {
    return array(2u,5u,6u,8u,4u,5u,1u,2u,1u,2u,1u)[c];
}

@buffer(cases,fixture(simplify.cases))
@buffer(coordinates,fixture(simplify.points))
@buffer(corners,fixture(simplify.corners))
@buffer(points_out,24000u,0u)
@buffer_view(points,points_out)
@buffer(jobs_out,88u,0u)
@buffer_view(jobs,jobs_out)
@buffer(indices,30000u,0u)
@buffer(words,140000u,0xdeadbeefu)
@buffer(reports,44u,0u)
@buffer(meshlets,1200u,0u)
@buffer(vertices,30000u,0u)
@buffer(triangles,10000u,0u)
@setup(prepare,11,1,1)
@setup(begin,11,1,1)
@setup(advance,11,1,1)
@setup(advance,11,1,1)
@setup(advance,11,1,1)
@setup(copy,11,1,1)
@dispatch(11,1,1)
@expects(vec4u(0u))
fn test_every_triangle_is_in_one_valid_meshlet(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec4u {
    let row = cases[group.x];
    let r = reports[group.x];
    let base = first_meshlet(group.x);
    var fault = 0u;
    if r.status != CHUNK_DONE || 3u*r.triangles != row[3] { fault |= NOT_DONE; }
    var next = vec2u(row[2],row[2]/3u);
    for (var m = 0u; m < r.meshlets; m++) {
        let meshlet = meshlets[base+m];
        // Each meshlet starts where the previous one ends.
        if any(vec2u(meshlet.first_vertex,meshlet.first_triangle) != next) { fault |= BAD_LIST; }
        next += vec2u(meshlet.vertex_count,meshlet.triangle_count);
        // Group assignment happens after construction.
        if meshlet.group != 0xffffffffu || meshlet.source != 0xffffffffu { fault |= BAD_LIST; }
        if meshlet.triangle_count == 0u || meshlet.triangle_count > 128u || meshlet.vertex_count > 128u { fault |= BAD_SIZE; }
        for (var i = ctx.index; i < meshlet.vertex_count; i += WORKGROUP_SIZE) {
            let v = vertices[meshlet.first_vertex+i];
            for (var k = 0u; k < i; k++) { if vertices[meshlet.first_vertex+k] == v { fault |= BAD_LIST; } }
        }
    }
    if next.y*3u != row[2]+row[3] { fault |= BAD_LIST; }

    // Each triangle must appear as often as it did in the input, including
    // duplicates.
    for (var f = ctx.index; 3u*f < row[3]; f += WORKGROUP_SIZE) {
        let at = row[2] + 3u*f;
        let wanted = vec3u(indices[at],indices[at+1u],indices[at+2u]);
        var balance = 0;
        for (var g = 0u; 3u*g < row[3]; g++) {
            let other = row[2] + 3u*g;
            balance += i32(all(vec3u(indices[other],indices[other+1u],indices[other+2u]) == wanted));
        }
        for (var m = 0u; m < r.meshlets; m++) {
            let meshlet = meshlets[base+m];
            for (var i = 0u; i < meshlet.triangle_count; i++) {
                let v = unpack_triangle(triangles[meshlet.first_triangle+i]);
                if any(v >= vec3u(meshlet.vertex_count)) { fault |= BAD_LIST; continue; }
                let found = vec3u(vertices[meshlet.first_vertex+v.x],vertices[meshlet.first_vertex+v.y],vertices[meshlet.first_vertex+v.z]);
                balance -= i32(all(found == wanted));
            }
        }
        if balance != 0 { fault |= LOST; }
    }
    if r.meshlets > reference_meshlets(group.x) { fault |= TOO_MANY; }
    let faults = reduce_or_u32(fault,ctx);
    if faults == 0u || ctx.index != 0u { return vec4u(); }
    return vec4u(faults,r.meshlets,r.vertices,r.triangles);
}
