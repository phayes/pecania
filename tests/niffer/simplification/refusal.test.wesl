// Each workgroup starts with the same square. Most jobs introduce a single
// fault to check which inputs the simplifier rejects.
import workgroup::context::WorkgroupContext;
import pecania::simplification::simplify::{
    SimplifyJob, SimplifyReport, simplify_words, simplify_claims, begin_simplify, advance_simplify,
    finish_simplify, SIMPLIFY_ATTRIBUTES, SIMPLIFY_REACHED, SIMPLIFY_CONSTRAINED, SIMPLIFY_BAD_INPUT,
    SIMPLIFY_RESOURCE,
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
@group(1) @binding(10) var<storage,read> values: array<f32>;

const NO_WEIGHTS = array<f32, SIMPLIFY_ATTRIBUTES>();
const JOBS = 16u;
const SQUARE = array(0u, 1u, 2u, 0u, 2u, 3u);

fn expected(job: u32) -> u32 {
    if job == 0u { return SIMPLIFY_CONSTRAINED; }
    if job <= 6u || job >= 14u { return SIMPLIFY_BAD_INPUT; }
    if job == 12u { return SIMPLIFY_REACHED; }
    return SIMPLIFY_RESOURCE;
}

// Jobs 1–3 replace the final corner with a vertex that has an invalid
// coordinate or index.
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
    // Build NaN at runtime because Tint rejects NaN constants.
    var not_a_number = 0x7fc00000u;
    points_out[4] = vec4f(0, bitcast<f32>(not_a_number), 0, 1);
    points_out[5] = vec4f(0, 2147483648.0, 0, 1);
    for (var v = 0u; v < 6u; v++) { tags_out[v] = vec2u(v, 0u); }
    let need = simplify_words(6u, 4u, 0u);
    let room = simplify_words(6u, 4u, 2u);
    for (var j = 0u; j < JOBS; j++) {
        for (var c = 0u; c < 6u; c++) { indices[6u * j + c] = corner(j, c); }
        var job = SimplifyJob(6u * j, 6u, 4u, 0u, 0.1, room * j, simplify_claims(4u) * j, 0u, 0u, NO_WEIGHTS);
        if j == 4u { job.corners = 5u; }
        if j == 5u { job.max_error = -1.0; }
        if j == 6u { job.max_error = bitcast<f32>(0x7fc00000u + j - 6u); }
        if j == 7u { job.vertices = 3u; }
        if j == 8u { job.words = arrayLength(&words) - need + 1u; }
        if j == 9u { job.claims = arrayLength(&claims) - simplify_claims(4u) + 1u; }
        if j == 10u { job.first = arrayLength(&indices) - 5u; }
        if j == 11u { job.vertices = 7u; }
        if j == 12u { job.corners = 0u; job.vertices = 0u; }
        if j == 13u { job.attributes = SIMPLIFY_ATTRIBUTES + 1u; }
        // Job 14 uses a NaN weight. Job 15 needs two values for each of four
        // vertices, but the buffer holds only seven.
        if j >= 14u { job.attributes = j - 13u; }
        if j == 14u { job.weights[0] = bitcast<f32>(0x7fc00000u + j - 14u); }
        jobs_out[j] = job;
    }
}

fn begin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    begin_simplify(&jobs, &points, &tags, &values, &indices, &words, &claims, &reports, group.x, ctx);
}

// Job 3 references vertex 6 in a buffer indexed from 0 to 5.
@buffer(points_out, 24u, 0u)
@buffer_view(points, points_out)
@buffer(tags_out, 12u, 0u)
@buffer_view(tags, tags_out)
@buffer(jobs_out, 400u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(values, 7u, 0u)
@buffer(indices, 96u, 0u)
@buffer(words, 3936u, 0xdeadbeefu)
@buffer(claims, 128u, 0xdeadbeefu)
@buffer(reports, 64u, 0u)
@setup(prepare)
@setup(begin, 16, 1, 1)
@dispatch(16, 1, 1)
@expects(vec4u(0u))
fn test_each_mistake_is_refused_without_changes(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec4u {
    let j = group.x;
    advance_simplify(&jobs, &words, &claims, &reports, j, 4u, ctx);
    finish_simplify(&jobs, &indices, &words, &reports, j, ctx);
    let r = reports[j];
    var changed = 0u;
    for (var c = 0u; c < 6u; c++) { changed += u32(indices[6u * j + c] != corner(j, c)); }
    let triangles = select(0u, 2u, j == 0u);
    if r.status == expected(j) && changed == 0u && r.triangles == triangles { return vec4u(); }
    return vec4u(100u + j, r.status, r.triangles, changed);
}
