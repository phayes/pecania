// A hundred triangles share one vertex at the origin and no other vertices.
// Their centers lie at x = 1 through 100. Starting at x = 1, the builder should
// visit them in order before any of the ten disconnected triangles, even when
// those are closer.
import workgroup::context::WorkgroupContext;
import pecania::meshlets::build::{
    ChunkJob, ChunkReport, begin_chunk, advance_chunk, copy_chunk, CHUNK_DONE,
};
import pecania::meshlets::layout::{Meshlet, unpack_triangle};

@group(1) @binding(0) var<storage,read_write> points_out: array<vec4f>;
@group(1) @binding(1) var<storage,read> points: array<vec4f>;
@group(1) @binding(2) var<storage,read_write> jobs_out: array<ChunkJob>;
@group(1) @binding(3) var<storage,read> jobs: array<ChunkJob>;
@group(1) @binding(4) var<storage,read_write> indices: array<u32>;
@group(1) @binding(5) var<storage,read_write> words: array<u32>;
@group(1) @binding(6) var<storage,read_write> reports: array<ChunkReport>;
@group(1) @binding(7) var<storage,read_write> meshlets: array<Meshlet>;
@group(1) @binding(8) var<storage,read_write> vertices: array<u32>;
@group(1) @binding(9) var<storage,read_write> triangles: array<u32>;

const PETALS = 100u;
const LOOSE = 10u;

fn prepare(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    points_out[0] = vec4f();
    for (var p = 0u; p < PETALS; p++) {
        let x = 1.5 * f32(p + 1u);
        points_out[1u + 2u * p] = vec4f(x, 0.0, -1.0, 0.0);
        points_out[2u + 2u * p] = vec4f(x, 0.0, 1.0, 0.0);
    }
    for (var i = 0u; i < 3u * LOOSE; i++) {
        points_out[1u + 2u * PETALS + i] = vec4f(5.0 + f32(i / 3u), 0.5, 0.1 * f32(i % 3u), 0.0);
    }

    // Put disconnected triangles first and shuffle the connected ones so input
    // order cannot produce the expected result.
    for (var i = 0u; i < 3u * LOOSE; i++) { indices[i] = 1u + 2u * PETALS + i; }
    for (var f = 0u; f < PETALS; f++) {
        // The first connected triangle in the input ranks sixth by distance.
        let p = (f * 37u + 5u) % PETALS;
        let at = 3u * (LOOSE + f);
        indices[at] = 0u;
        indices[at + 1u] = 1u + 2u * p;
        indices[at + 2u] = 2u + 2u * p;
    }
    jobs_out[0] = ChunkJob(0u, PETALS + LOOSE, 256u, PETALS, PETALS, 0.0, 0u, 0u);
}

fn begin(ctx: WorkgroupContext) { begin_chunk(&jobs, &points, &indices, &words, &reports, 0u, ctx); }

// The next dispatch must remember which vertices have many incident triangles.
fn advance(ctx: WorkgroupContext) { advance_chunk(&jobs, &words, &reports, 0u, 20u, ctx); }

fn copy(ctx: WorkgroupContext) {
    copy_chunk(&jobs, &words, &reports, 0u, vec3u(), &meshlets, &vertices, &triangles, ctx);
}

@buffer(points_out, 924u, 0u)
@buffer_view(points, points_out)
@buffer(jobs_out, 8u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 330u, 0u)
@buffer(words, 3214u, 0xdeadbeefu)
@buffer(reports, 4u, 0u)
@buffer(meshlets, 12u, 0u)
@buffer(vertices, 231u, 0u)
@buffer(triangles, 110u, 0u)
@setup(prepare)
@setup(begin)
@setup(advance)
@setup(advance)
@setup(advance)
@setup(advance)
@setup(advance)
@setup(advance)
@setup(copy)
@expects(vec4u(2u, 100u, 201u, 0u))
fn test_a_wide_fan_is_scanned_completely(ctx: WorkgroupContext) -> vec4u {
    let r = reports[0];
    if r.status != CHUNK_DONE || r.triangles != PETALS + LOOSE { return vec4u(); }
    var out_of_order = 0u;
    for (var f = 0u; f < PETALS; f++) {
        let v = unpack_triangle(triangles[f]);
        let corners = vec3u(vertices[v.x], vertices[v.y], vertices[v.z]);
        out_of_order += u32(any(corners != vec3u(0u, 1u + 2u * f, 2u + 2u * f)));
    }
    return vec4u(r.meshlets, meshlets[0].triangle_count, meshlets[0].vertex_count, out_of_order);
}

// Triangle 0 connects two distinct vertices at the origin. Each has 100 more
// triangles with tips at x = 1 through 100. At each x the two candidates are
// equally far away, so input order should break the tie.
fn prepare_pair(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    points_out[0] = vec4f();
    points_out[1] = vec4f();
    indices[0] = 0u;
    indices[1] = 1u;
    indices[2] = 1u;
    for (var i = 0u; i < 2u * PETALS; i++) {
        let x = (i * 37u + 5u) % PETALS;
        let tip = 2u + 2u * x + i / PETALS;
        points_out[tip] = vec4f(f32(x + 1u), 0.0, 0.0, 0.0);
        // Alternate which vertex wins the tie at each x.
        indices[3u * i + 3u] = (i / PETALS) ^ (x & 1u);
        indices[3u * i + 4u] = tip;
        indices[3u * i + 5u] = tip;
    }
    jobs_out[0] = ChunkJob(0u, 2u * PETALS + 1u, 256u, 256u, 2u * PETALS + 1u, 0.0, 0u, 0u);
}

fn advance_far(ctx: WorkgroupContext) { advance_chunk(&jobs, &words, &reports, 0u, 50u, ctx); }

@buffer(points_out, 808u, 0u)
@buffer_view(points, points_out)
@buffer(jobs_out, 8u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 603u, 0u)
@buffer(words, 5857u, 0xdeadbeefu)
@buffer(reports, 4u, 0u)
@buffer(meshlets, 18u, 0u)
@buffer(vertices, 202u, 0u)
@buffer(triangles, 201u, 0u)
@setup(prepare_pair)
@setup(begin)
@setup(advance_far)
@setup(advance_far)
@setup(advance_far)
@setup(advance_far)
@setup(advance_far)
@setup(copy)
@expects(vec4u(1u, 201u, 202u, 0u))
fn test_two_wide_fans_are_scanned_together(ctx: WorkgroupContext) -> vec4u {
    let r = reports[0];
    if r.status != CHUNK_DONE { return vec4u(); }
    // Exclude the tail because the builder may prioritize the last triangle
    // attached to a vertex.
    var out_of_order = 0u;
    for (var i = 0u; i < 180u; i++) {
        let v = unpack_triangle(triangles[i + 1u]);
        let corners = vec3u(vertices[v.x], vertices[v.y], vertices[v.z]);
        let x = i / 2u;
        out_of_order += u32(any(corners != vec3u((i ^ x) & 1u, 2u + i, 2u + i)));
    }
    return vec4u(r.meshlets, r.triangles, r.vertices, out_of_order);
}
