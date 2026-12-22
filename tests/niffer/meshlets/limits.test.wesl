// Each workgroup tests one set of meshlet limits or invalid inputs. Most jobs
// use two widely separated strips of 20 triangles each.
import workgroup::context::WorkgroupContext;
import workgroup::scratch::{SCRATCH_SIZE, scratch_acquire, scratch_release};
import pecania::meshlets::build::{
    ChunkJob, ChunkReport, chunk_words, chunk_meshlet_bound, begin_chunk, advance_chunk, copy_chunk,
    CHUNK_TRIANGLES, CHUNK_ACTIVE, CHUNK_DONE, CHUNK_BAD_INPUT, CHUNK_RESOURCE,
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

const JOBS = 24u;
const ROOM = 2000u;

fn job_at(j: u32) -> ChunkJob {
    var job = ChunkJob(0u, 40u, 64u, 64u, 20u, 2.0, ROOM * j, 0u);
    switch j {
        // Disabling distance splits or requiring more than 20 triangles keeps
        // both strips together.
        case 1u: { job.split_distance = 0.0; }
        case 2u: { job.min_triangles = 21u; }
        // A one-triangle limit or a three-vertex limit isolates each triangle.
        case 3u: { job.max_triangles = 1u; job.min_triangles = 1u; }
        case 4u: { job.max_vertices = 3u; job.min_triangles = 1u; }
        case 5u: { job.triangles = 0u; }
        // Jobs 6 through 12 each violate a size or distance limit.
        case 6u: { job.max_vertices = 2u; }
        case 7u: { job.max_vertices = 257u; }
        case 8u: { job.max_triangles = 257u; }
        case 9u: { job.min_triangles = 0u; }
        case 10u: { job.min_triangles = 65u; }
        case 11u: { job.split_distance = -1.0; }
        case 12u: { job.split_distance = bitcast<f32>(0x7f800000u + j - 12u); }
        // Test an invalid vertex index, a NaN coordinate and an oversized
        // coordinate.
        case 13u: { job.triangles = 41u; }
        case 14u: { job.first = 123u; job.triangles = 1u; }
        case 15u: { job.first = 126u; job.triangles = 1u; }
        // The index buffer or scratch space is too short, or the chunk exceeds
        // its triangle limit.
        case 16u: { job.first = arrayLength(&indices) - 119u; }
        case 17u: { job.words = arrayLength(&words) - chunk_words(job) + 1u; }
        case 18u: { job.triangles = CHUNK_TRIANGLES + 1u; }
        // A meshlet can hold up to 256 vertices and 256 triangles.
        case 19u: { job.max_vertices = 256u; job.max_triangles = 256u; job.min_triangles = 256u; }
        case 20u: { job = ChunkJob(129u, 4u, 4u, 4u, 1u, 0.0, ROOM * j, 0u); }
        case 21u: { job = ChunkJob(141u, 2u, 6u, 2u, 1u, 2.0, ROOM * j, 0u); }
        // Each triangle has area 0.5, so the reference radius for 64 triangles
        // is sqrt(32) / 2. Multipliers of 32 and 39 give distances of about 91
        // and 110, on opposite sides of the 100-unit gap.
        case 22u: { job.split_distance = 32.0; }
        case 23u: { job.split_distance = 39.0; }
        default: { }
    }
    return job;
}

fn expected(j: u32) -> vec4u {
    // The two strips use 22 distinct vertices each, for 44 in total.
    switch j {
        case 0u, 22u: { return vec4u(CHUNK_DONE, 2u, 44u, 40u); }
        case 1u, 2u, 19u, 23u: { return vec4u(CHUNK_DONE, 1u, 44u, 40u); }
        // Storing three vertices separately for each of 40 triangles takes 120
        // entries.
        case 3u, 4u: { return vec4u(CHUNK_DONE, 40u, 120u, 40u); }
        case 5u: { return vec4u(CHUNK_DONE, 0u, 0u, 0u); }
        case 16u, 17u, 18u: { return vec4u(CHUNK_RESOURCE, 0u, 0u, 0u); }
        // Only one vertex slot remains after the first triangle. The nearest
        // neighbor needs two slots, but the next candidate fits.
        case 20u: { return vec4u(CHUNK_DONE, 3u, 10u, 4u); }
        // The two triangles have zero area but are far enough apart to split.
        case 21u: { return vec4u(CHUNK_DONE, 2u, 2u, 2u); }
        default: { return vec4u(CHUNK_BAD_INPUT, 0u, 0u, 0u); }
    }
}

fn prepare(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    for (var v = 0u; v < 44u; v++) {
        points_out[v] = vec4f(f32(v % 22u / 2u), f32(v % 2u), f32(v / 22u) * 100.0, 0.0);
    }
    // Construct NaN at runtime because Tint rejects NaN constants.
    var not_a_number = 0x7fc00000u;
    points_out[44] = vec4f(0, bitcast<f32>(not_a_number), 0, 1);
    points_out[45] = vec4f(0, 2147483648.0, 0, 1);
    let corner = array(
        vec2f(0, 0), vec2f(1, 0), vec2f(0, 1), vec2f(2, 0), vec2f(0, 2), vec2f(10, 10), vec2f(3, 0), vec2f(2, 3),
    );
    for (var v = 0u; v < 8u; v++) { points_out[46u + v] = vec4f(corner[v], 0, 1); }

    for (var f = 0u; f < 40u; f++) {
        let v = f + 2u * (f / 20u);
        indices[3u * f] = v;
        indices[3u * f + 1u] = v + 1u + f % 2u;
        indices[3u * f + 2u] = v + 2u - f % 2u;
    }
    let rest = array(
        0u, 1u, 54u, 0u, 1u, 44u, 0u, 1u, 45u,
        46u, 47u, 48u, 46u, 49u, 50u, 47u, 48u, 51u, 49u, 52u, 53u,
        0u, 0u, 0u, 22u, 22u, 22u,
    );
    for (var i = 0u; i < 27u; i++) { indices[120u + i] = rest[i]; }
    for (var j = 0u; j < JOBS; j++) { jobs_out[j] = job_at(j); }
}

fn begin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    begin_chunk(&jobs, &points, &indices, &words, &reports, group.x, ctx);
}

fn advance(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_chunk(&jobs, &words, &reports, group.x, 39u, ctx);
}

@buffer(points_out, 216u, 0u)
@buffer_view(points, points_out)
@buffer(jobs_out, 192u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 147u, 0u)
@buffer(words, 48000u, 0xdeadbeefu)
@buffer(reports, 96u, 0u)
@setup(prepare)
@setup(begin, 24, 1, 1)
@setup(advance, 24, 1, 1)
@dispatch(6, 1, 1)
@expects(true)
fn test_a_build_can_continue_in_a_later_dispatch(@builtin(workgroup_id) group: vec3u) -> bool {
    let r = reports[group.x];
    if group.x == 5u { return r.status == CHUNK_DONE && r.triangles == 0u && r.meshlets == 0u; }
    return r.status == CHUNK_ACTIVE && r.triangles == 39u && r.meshlets == 0u && r.vertices == 0u;
}

@buffer(points_out, 216u, 0u)
@buffer_view(points, points_out)
@buffer(jobs_out, 192u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 147u, 0u)
@buffer(words, 48000u, 0xdeadbeefu)
@buffer(reports, 96u, 0u)
@setup(prepare)
@setup(begin, 24, 1, 1)
@setup(advance, 24, 1, 1)
@setup(advance, 24, 1, 1)
@dispatch(24, 1, 1)
@expects(vec4u(0u))
fn test_limits_and_refusals(@builtin(workgroup_id) group: vec3u) -> vec4u {
    let r = reports[group.x];
    let found = vec4u(r.status, r.meshlets, r.vertices, r.triangles);
    // Record mismatches explicitly so an unwritten, all-zero report fails.
    return select(found + vec4u(1000u, 0u, 0u, 0u), vec4u(), all(found == expected(group.x)));
}

fn advance_half(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_chunk(&jobs, &words, &reports, 22u + group.x, 20u, ctx);
}

// The second dispatch begins at the gap between strips. It needs the radius
// saved by the first dispatch to decide whether to split there.
@buffer(points_out, 216u, 0u)
@buffer_view(points, points_out)
@buffer(jobs_out, 192u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 147u, 0u)
@buffer(words, 48000u, 0xdeadbeefu)
@buffer(reports, 96u, 0u)
@setup(prepare)
@setup(begin, 24, 1, 1)
@setup(advance_half, 2, 1, 1)
@setup(advance_half, 2, 1, 1)
@expects(vec2u(2u, 1u))
fn test_the_usual_radius_is_kept_between_dispatches() -> vec2u {
    if reports[22].status != CHUNK_DONE || reports[23].status != CHUNK_DONE { return vec2u(); }
    return vec2u(reports[22].meshlets, reports[23].meshlets);
}

// Job 13 contains an out-of-range index. Without scratch space to validate it,
// the job must stop before reading the referenced vertex.
@buffer(points_out, 216u, 0u)
@buffer_view(points, points_out)
@buffer(jobs_out, 192u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 147u, 0u)
@buffer(words, 48000u, 7u)
@buffer(reports, 96u, 0u)
@setup(prepare)
@expects(vec3u(1u, 7u, 7u))
fn test_no_scratch_is_reported(ctx: WorkgroupContext) -> vec3u {
    let held = scratch_acquire(SCRATCH_SIZE, ctx);
    begin_chunk(&jobs, &points, &indices, &words, &reports, 13u, ctx);
    scratch_release(held, ctx);
    let base = ROOM * 13u;
    return vec3u(u32(reports[13].status == CHUNK_RESOURCE), words[base + ctx.index], words[base + 500u + ctx.index]);
}

// The first job fits exactly when all output lists start at zero. Each
// workgroup shifts one list to test that its capacity check includes the
// offset.
fn copy(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let first = vec3u(vec3u(group.x) == vec3u(0u, 1u, 2u));
    copy_chunk(&jobs, &words, &reports, 0u, first, &meshlets, &vertices, &triangles, ctx);
}

@buffer(points_out, 216u, 0u)
@buffer_view(points, points_out)
@buffer(jobs_out, 192u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 147u, 0u)
@buffer(words, 48000u, 0xdeadbeefu)
@buffer(reports, 96u, 0u)
@buffer(meshlets, 12u, 77u)
@buffer(vertices, 44u, 77u)
@buffer(triangles, 40u, 77u)
@setup(prepare)
@setup(begin, 24, 1, 1)
@setup(advance, 24, 1, 1)
@setup(advance, 24, 1, 1)
@setup(copy, 3, 1, 1)
@expects(vec4u(77u))
fn test_a_result_that_does_not_fit_is_not_copied(ctx: WorkgroupContext) -> vec4u {
    let i = ctx.index;
    return vec4u(meshlets[i % 2u].first_vertex, meshlets[1].triangle_count, vertices[i % 44u], triangles[i % 40u]);
}

@expects(vec4u(1, 128, 255, 4))
fn test_packed_triangle_and_meshlet_bound() -> vec4u {
    // Ten triangles with no shared corners need 30 vertex entries.
    let job = ChunkJob(0u, 40u, 30u, 64u, 42u, 2.0, 0u, 0u);
    return vec4u(unpack_triangle(0xabff8001u), chunk_meshlet_bound(job));
}
