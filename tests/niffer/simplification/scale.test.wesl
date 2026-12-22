// Very small surfaces, and small details in a large one.
import workgroup::context::WorkgroupContext;
import pecania::simplification::simplify::{
    SimplifyJob, SimplifyReport, begin_simplify, advance_simplify, finish_simplify, VERTEX_LOCKED,
    SIMPLIFY_ATTRIBUTES, SIMPLIFY_CONSTRAINED,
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

fn begin(ctx: WorkgroupContext) {
    begin_simplify(&jobs, &points, &tags, &values, &indices, &words, &claims, &reports, 0u, ctx);
}

// The number of triangles left once no edit is allowed, or 100 for another end.
// Call it after `begin`.
fn triangles_left(ctx: WorkgroupContext) -> u32 {
    advance_simplify(&jobs, &words, &claims, &reports, 0u, 4u, ctx);
    finish_simplify(&jobs, &indices, &words, &reports, 0u, ctx);
    let r = reports[0];
    return select(100u, r.triangles, r.status == SIMPLIFY_CONSTRAINED);
}

// Its own scale must not make a surface vanish. Removing any vertex of a square
// loses area, so nothing may go without an error.
fn square(size: f32) {
    let corners = array(vec4f(0, 0, 0, 1), vec4f(1, 0, 0, 1), vec4f(1, 1, 0, 1), vec4f(0, 1, 0, 1));
    let list = array(0u, 1u, 2u, 0u, 2u, 3u);
    for (var v = 0u; v < 4u; v++) {
        points_out[v] = corners[v] * size;
        tags_out[v] = vec2u(v, 0u);
    }
    for (var c = 0u; c < 6u; c++) { indices[c] = list[c]; }
    jobs_out[0] = SimplifyJob(0u, 6u, 4u, 0u, 0.0, 0u, 0u, 0u, 0u, NO_WEIGHTS);
}

fn small_square(ctx: WorkgroupContext) {
    if ctx.index == 0u { square(1e-16); }
}

fn tiny_square(ctx: WorkgroupContext) {
    if ctx.index == 0u { square(1e-35); }
}

@buffer(points_out, 16u, 0u)
@buffer_view(points, points_out)
@buffer(tags_out, 8u, 0u)
@buffer_view(tags, tags_out)
@buffer(jobs_out, 25u, 0u)
@buffer(values, 1u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 6u, 0u)
@buffer(words, 162u, 0u)
@buffer(claims, 8u, 0u)
@buffer(reports, 4u, 0u)
@setup(small_square)
@setup(begin)
@expects(2u)
fn test_a_small_surface_stays(ctx: WorkgroupContext) -> u32 {
    return triangles_left(ctx);
}

@buffer(points_out, 16u, 0u)
@buffer_view(points, points_out)
@buffer(tags_out, 8u, 0u)
@buffer_view(tags, tags_out)
@buffer(jobs_out, 25u, 0u)
@buffer(values, 1u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 6u, 0u)
@buffer(words, 162u, 0u)
@buffer(claims, 8u, 0u)
@buffer(reports, 4u, 0u)
@setup(tiny_square)
@setup(begin)
@expects(2u)
fn test_a_surface_too_small_to_scale_stays(ctx: WorkgroupContext) -> u32 {
    return triangles_left(ctx);
}

// A square, and a triangle whose vertices 0 and 4 share a position. It has no
// area, so it must be gone before the first round.
fn joined(ctx: WorkgroupContext) {
    if ctx.index != 0u { return; }
    square(1.0);
    points_out[4] = points_out[0];
    tags_out[4] = vec2u(0u, 0u);
    indices[6] = 0u;
    indices[7] = 4u;
    indices[8] = 1u;
    jobs_out[0] = SimplifyJob(0u, 9u, 5u, 0u, 0.0, 0u, 0u, 0u, 0u, NO_WEIGHTS);
}

@buffer(points_out, 20u, 0u)
@buffer_view(points, points_out)
@buffer(tags_out, 10u, 0u)
@buffer_view(tags, tags_out)
@buffer(jobs_out, 25u, 0u)
@buffer(values, 1u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 9u, 0u)
@buffer(words, 215u, 0u)
@buffer(claims, 10u, 0u)
@buffer(reports, 4u, 0u)
@setup(joined)
@setup(begin)
@expects(2u)
fn test_a_triangle_between_copies_of_a_vertex_is_dropped() -> u32 {
    return reports[0].triangles;
}

// Vertex 0 can move to vertex 1 or 3. The first turns the other triangle over, and
// the second is for the caller to choose. The two triangles are about a
// hundred-thousandth of the size of the third one, which nothing can move.
fn small_pair(third: vec3f) {
    let e = 1.0 / 131072.0;
    points_out[0] = vec4f(0, e, 0, 1);
    points_out[1] = vec4f(0, 0, 0, 1);
    points_out[2] = vec4f(e, 0, 0, 1);
    points_out[3] = vec4f(e * third, 1);
    points_out[4] = vec4f(0, 0, 1, 1);
    points_out[5] = vec4f(1, 0, 1, 1);
    points_out[6] = vec4f(0, 1, 1, 1);
    let list = array(0u, 1u, 2u, 0u, 2u, 3u, 4u, 5u, 6u);
    for (var v = 0u; v < 7u; v++) { tags_out[v] = vec2u(v, select(VERTEX_LOCKED, 0u, v == 0u)); }
    for (var c = 0u; c < 9u; c++) { indices[c] = list[c]; }
    jobs_out[0] = SimplifyJob(0u, 9u, 7u, 0u, 1e9, 0u, 0u, 0u, 0u, NO_WEIGHTS);
}

// The remaining triangle would turn by 83 degrees, past the limit of about 75.
fn detail(ctx: WorkgroupContext) {
    if ctx.index == 0u { small_pair(vec3f(0, 1.0 / 128.0, 1.0 / 16.0)); }
}

// The remaining triangle would lie flat, but be thinner than rounding can resolve.
fn sliver(ctx: WorkgroupContext) {
    if ctx.index == 0u { small_pair(vec3f(0, 1.0 / 128.0, 0)); }
}

// The same with a triangle that is thick enough to keep.
fn slat(ctx: WorkgroupContext) {
    if ctx.index == 0u { small_pair(vec3f(0, 1.0 / 16.0, 0)); }
}

@buffer(points_out, 28u, 0u)
@buffer_view(points, points_out)
@buffer(tags_out, 14u, 0u)
@buffer_view(tags, tags_out)
@buffer(jobs_out, 25u, 0u)
@buffer(values, 1u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 9u, 0u)
@buffer(words, 261u, 0u)
@buffer(claims, 14u, 0u)
@buffer(reports, 4u, 0u)
@setup(detail)
@setup(begin)
@expects(3u)
fn test_a_small_triangle_is_not_turned_too_far(ctx: WorkgroupContext) -> u32 {
    return triangles_left(ctx);
}

@buffer(points_out, 28u, 0u)
@buffer_view(points, points_out)
@buffer(tags_out, 14u, 0u)
@buffer_view(tags, tags_out)
@buffer(jobs_out, 25u, 0u)
@buffer(values, 1u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 9u, 0u)
@buffer(words, 261u, 0u)
@buffer(claims, 14u, 0u)
@buffer(reports, 4u, 0u)
@setup(sliver)
@setup(begin)
@expects(3u)
fn test_no_triangle_becomes_too_thin(ctx: WorkgroupContext) -> u32 {
    return triangles_left(ctx);
}

@buffer(points_out, 28u, 0u)
@buffer_view(points, points_out)
@buffer(tags_out, 14u, 0u)
@buffer_view(tags, tags_out)
@buffer(jobs_out, 25u, 0u)
@buffer(values, 1u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 9u, 0u)
@buffer(words, 261u, 0u)
@buffer(claims, 14u, 0u)
@buffer(reports, 4u, 0u)
@setup(slat)
@setup(begin)
@expects(2u)
fn test_a_thin_triangle_that_can_be_resolved_may_remain(ctx: WorkgroupContext) -> u32 {
    return triangles_left(ctx);
}
