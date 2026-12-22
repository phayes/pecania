// Each workgroup simplifies a roof whose two sides meet at a seam. Only the
// ridge midpoint can move. Moving it to either end of the ridge costs least.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::reduce::reduce_sum_u32;
import pecania::simplification::simplify::{
    SimplifyJob, SimplifyReport, simplify_words, simplify_claims, begin_simplify, advance_simplify,
    finish_simplify, SIMPLIFY_ATTRIBUTES, SIMPLIFY_CONSTRAINED, SIMPLIFY_PERMISSIVE, VERTEX_LOCKED,
    VERTEX_PROTECTED,
};
import pecania::simplification::kinds::{KIND_COMPLEX, KIND_SEAM};
import pecania::simplification::internal::workspace::workspace_at;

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
@group(1) @binding(10) var<storage,read_write> values_out: array<f32>;
@group(1) @binding(11) var<storage,read> values: array<f32>;

const VERTICES = 12u;
const CORNERS = 24u;
// The left side uses vertices 0–5 and the right uses 6–11. Along the ridge,
// vertices 3–5 coincide with 6–8, so vertices 4 and 7 share the midpoint.
const LEFT_MIDDLE = 4u;
const RIGHT_MIDDLE = 7u;

// Jobs 0 and 3 omit attributes. Job 3 protects one copy of the midpoint. Jobs 1
// and 2 raise the midpoint attribute by 1 above a baseline of 0 and 4096
// respectively.
fn prepare(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if ctx.index != 0u { return; }
    let g = group.x;
    let first = VERTICES * g;
    let side = array(0u, 3u, 4u, 0u, 4u, 1u, 1u, 4u, 5u, 1u, 5u, 2u);
    for (var c = 0u; c < 12u; c++) {
        indices[CORNERS * g + c] = first + side[c];
        indices[CORNERS * g + 12u + c] = first + side[c] + 6u;
    }
    let across = array(0.0, 1.0, 1.0, 2.0);
    let place = array(0u, 1u, 1u, 2u);
    for (var v = 0u; v < VERTICES; v++) {
        let x = across[v / 3u];
        points_out[first + v] = vec4f(x, f32(v % 3u), 1.0 - abs(x - 1.0), 1);
        let middle = v == LEFT_MIDDLE || v == RIGHT_MIDDLE;
        var tag = select(VERTEX_LOCKED, 0u, middle);
        if g == 3u && v == RIGHT_MIDDLE { tag = VERTEX_PROTECTED; }
        tags_out[first + v] = vec2u(3u * place[v / 3u] + v % 3u, tag);
        values_out[first + v] = select(0.0, 4096.0, g == 2u) + f32(middle);
    }
    var weights = array<f32, SIMPLIFY_ATTRIBUTES>();
    // Keep the weight small so moving off the ridge costs more than moving
    // along it.
    weights[0] = 0.125;
    jobs_out[g] = SimplifyJob(
        CORNERS * g, CORNERS, VERTICES, 0u, 1e9, simplify_words(CORNERS, VERTICES, 1u) * g,
        simplify_claims(VERTICES) * g, SIMPLIFY_PERMISSIVE, u32(g == 1u || g == 2u), weights,
    );
}

fn begin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    begin_simplify(&jobs, &points, &tags, &values, &indices, &words, &claims, &reports, group.x, ctx);
}

fn run(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_simplify(&jobs, &words, &claims, &reports, group.x, 4u, ctx);
    finish_simplify(&jobs, &indices, &words, &reports, group.x, ctx);
}

// Removing the midpoint drops one triangle per side, leaving six. Check the
// result, count triangles crossing the seam and verify the midpoint's
// classification.
@buffer(points_out, 192u, 0u)
@buffer_view(points, points_out)
@buffer(tags_out, 96u, 0u)
@buffer_view(tags, tags_out)
@buffer(values_out, 48u, 0u)
@buffer_view(values, values_out)
@buffer(jobs_out, 100u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 96u, 0u)
@buffer(words, 2872u, 0xdeadbeefu)
@buffer(claims, 96u, 0xdeadbeefu)
@buffer(reports, 16u, 0u)
@setup(prepare, 4, 1, 1)
@setup(begin, 4, 1, 1)
@setup(run, 4, 1, 1)
@dispatch(4, 1, 1)
@expects(vec3u(0u))
fn test_each_side_of_a_broken_seam_keeps_its_own_vertices(
    ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u,
) -> vec3u {
    let g = group.x;
    let r = reports[g];
    let outcome = u32(r.status != SIMPLIFY_CONSTRAINED || r.triangles != 6u);
    var joined = 0u;
    for (var f = ctx.index; f < r.triangles; f += WORKGROUP_SIZE) {
        let c = CORNERS * g + 3u * f;
        let right = vec3u(indices[c], indices[c + 1u], indices[c + 2u]) % VERTICES >= vec3u(6u);
        joined += u32(any(right) && !all(right));
    }
    let job = jobs[g];
    let w = workspace_at(job.words, job.claims, job.corners, job.vertices, job.attributes);
    var wrong_kind = 0u;
    for (var v = ctx.index; v < VERTICES; v += WORKGROUP_SIZE) {
        if words[w.source + v] != VERTICES * g + LEFT_MIDDLE { continue; }
        let kind = words[w.kind + words[w.place + v]];
        wrong_kind = u32(kind != select(KIND_COMPLEX, KIND_SEAM, g == 3u));
    }
    return vec3u(outcome, reduce_sum_u32(joined, ctx), reduce_sum_u32(wrong_kind, ctx));
}

// Moving along the straight ridge adds no geometric error. Adding 4096 to every
// attribute value leaves the differences and their error unchanged.
@buffer(points_out, 192u, 0u)
@buffer_view(points, points_out)
@buffer(tags_out, 96u, 0u)
@buffer_view(tags, tags_out)
@buffer(values_out, 48u, 0u)
@buffer_view(values, values_out)
@buffer(jobs_out, 100u, 0u)
@buffer_view(jobs, jobs_out)
@buffer(indices, 96u, 0u)
@buffer(words, 2872u, 0xdeadbeefu)
@buffer(claims, 96u, 0xdeadbeefu)
@buffer(reports, 16u, 0u)
@setup(prepare, 4, 1, 1)
@setup(begin, 4, 1, 1)
@setup(run, 4, 1, 1)
@dispatch(1, 1, 1)
@expects(vec3<bool>(true))
fn test_the_attribute_error_does_not_depend_on_the_offset() -> vec3<bool> {
    let none = reports[0].error;
    let error = reports[1].error;
    return vec3<bool>(0.01 >= none, error >= 0.05, error == reports[2].error);
}
