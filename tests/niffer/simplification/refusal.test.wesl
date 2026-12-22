// Gives one square to many jobs, most of them with one mistake. Each workgroup
// takes one job.
import workgroup::context::WorkgroupContext;
import pecania::simplification::simplify::{
    SimplifyJob, SimplifyReport, simplify_words, simplify_claims, begin_simplify, advance_simplify,
    finish_simplify, SIMPLIFY_REACHED, SIMPLIFY_CONSTRAINED, SIMPLIFY_BAD_INPUT, SIMPLIFY_RESOURCE,
};

@group(1) @binding(0) var<storage,read_write> points_out: array<vec4f>;
@group(1) @binding(1) var<storage,read> points: array<vec4f>;
@group(1) @binding(2) var<storage,read_write> tags_out: array<vec2u>;
@group(1) @binding(3) var<storage,read> tags: array<vec2u>;
@group(1) @binding(4) var<storage,read_write> jobs_out: array<SimplifyJob>;
@group(1) @binding(5) var<storage,read> jobs: array<SimplifyJob>;
@group(1) @binding(6) var<storage,read_write> indices: array<u32>;
@group(1) @binding(7) var<storage,read_write> words: array<u32>;
@group(1) @binding(8) var<storage,read_write> claims: array<atomic<u32>>;
@group(1) @binding(9) var<storage,read_write> reports: array<SimplifyReport>;

const JOBS = 13u;
const SQUARE = array(0u, 1u, 2u, 0u, 2u, 3u);

fn expected(job: u32) -> u32 {
    if job == 0u { return SIMPLIFY_CONSTRAINED; }
    if job <= 6u { return SIMPLIFY_BAD_INPUT; }
    if job == 12u { return SIMPLIFY_REACHED; }
    return SIMPLIFY_RESOURCE;
}

// The last index of the square, changed for the jobs with a bad vertex.
fn corner(job: u32, c: u32) -> u32 {
    if c == 5u && job >= 1u && job <= 3u { return 3u + job; }
    return SQUARE[c];
}

fn prepare(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    points_out[0] = vec4f(0, 0, 0, 1);
    points_out[1] = vec4f(1, 0, 0, 1);
    points_out[2] = vec4f(1, 1, 0, 1);
    points_out[3] = vec4f(0, 1, 0, 1);
    // Tint refuses a constant that is not a number.
    var not_a_number = 0x7fc00000u;
    points_out[4] = vec4f(0, bitcast<f32>(not_a_number), 0, 1);
    points_out[5] = vec4f(0, 2147483648.0, 0, 1);
    for (var v = 0u; v < 6u; v++) { tags_out[v] = vec2u(v, 0u); }
    let room = simplify_words(6u, 4u);
    for (var j = 0u; j < JOBS; j++) {
        for (var c = 0u; c < 6u; c++) { indices[6u * j + c] = corner(j, c); }
        var job = SimplifyJob(6u * j, 6u, 4u, 0u, 0.1, room * j, simplify_claims(4u) * j, 0u);
        if j == 4u { job.corners = 5u; }
        if j == 5u { job.max_error = -1.0; }
        if j == 6u { job.max_error = bitcast<f32>(0x7fc00000u + j - 6u); }
        if j == 7u { job.vertices = 3u; }
        if j == 8u { job.words = arrayLength(&words) - room + 1u; }
        if j == 9u { job.claims = arrayLength(&claims) - simplify_claims(4u) + 1u; }
        if j == 10u { job.first = arrayLength(&indices) - 5u; }
        if j == 11u { job.vertices = 7u; }
        if j == 12u { job.corners = 0u; job.vertices = 0u; }
        jobs_out[j] = job;
    }
}

// Vertex 6 is out of range for job 3.
@buffer(points_out, 24u, 0u)
@buffer_view(points, points_out)
@buffer(tags_out, 12u, 0u)
@buffer_view(tags, tags_out)
@buffer(jobs_out, 104u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 78u, 0u)
@buffer(words, 2106u, 0xdeadbeefu)
@buffer(claims, 104u, 0xdeadbeefu)
@buffer(reports, 52u, 0u)
@setup(prepare)
@dispatch(13, 1, 1)
@expects(vec4u(0u))
fn test_each_mistake_is_refused_without_changes(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec4u {
    let j = group.x;
    begin_simplify(&jobs, &points, &tags, &indices, &words, &claims, &reports, j, ctx);
    advance_simplify(&jobs, &words, &claims, &reports, j, 4u, ctx);
    finish_simplify(&jobs, &indices, &words, &reports, j, ctx);
    let r = reports[j];
    var changed = 0u;
    for (var c = 0u; c < 6u; c++) { changed += u32(indices[6u * j + c] != corner(j, c)); }
    let triangles = select(0u, 2u, j == 0u);
    if r.status == expected(j) && changed == 0u && r.triangles == triangles { return vec4u(); }
    return vec4u(100u + j, r.status, r.triangles, changed);
}
