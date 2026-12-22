// Each workgroup simplifies one reference surface and compares the result with
// meshoptimizer's measurements. See tests/fixtures/README.md for the layout.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import pecania::simplification::simplify::{
    SimplifyJob, SimplifyReport, simplify_words, simplify_claims, begin_simplify, advance_simplify,
    finish_simplify, VERTEX_LOCKED, VERTEX_PROTECTED, SIMPLIFY_PERMISSIVE, SIMPLIFY_ATTRIBUTES, SIMPLIFY_REACHED,
    SIMPLIFY_CONSTRAINED, SIMPLIFY_BUDGET,
};
import pecania::simplification::internal::workspace::{workspace_at, next_corner};
import nibe_gpu::collectives::reduce::{reduce_sum_u32, reduce_or_u32, reduce_max_f32};

struct Case {
    first: u32,
    vertices: u32,
    corner: u32,
    corners: u32,
    goal: u32,
    most_corners: u32,
    // Each pair gives the minimum and maximum for one reference measurement.
    error: vec2f,
    deviation: vec2f,
    area: vec2f,
    border: vec2f,
    // The first field counts attribute components per vertex. The second is 1
    // when permissive simplification is enabled.
    attributes: u32,
    permissive: u32,
}

@group(1) @binding(0) var<storage,read> cases: array<Case>;
@group(1) @binding(1) var<storage,read> coordinates: array<f32>;
@group(1) @binding(2) var<storage,read> corners: array<u32>;
@group(1) @binding(3) var<storage,read> locks: array<u32>;
@group(1) @binding(4) var<storage,read> kinds: array<u32>;
@group(1) @binding(5) var<storage,read_write> points_out: array<vec4f>;
@group(1) @binding(6) var<storage,read> points: array<vec4f>;
@group(1) @binding(7) var<storage,read_write> tags_out: array<vec2u>;
@group(1) @binding(8) var<storage,read> tags: array<vec2u>;
@group(1) @binding(9) var<storage,read_write> jobs_out: array<SimplifyJob>;
@group(1) @binding(10) var<storage,read> jobs: array<SimplifyJob>;
@group(1) @binding(11) var<storage,read_write> indices: array<u32>;
@group(1) @binding(12) var<storage,read_write> words: array<u32>;
@group(1) @binding(13) var<storage,read_write> claims: array<atomic<u32>>;
@group(1) @binding(14) var<storage,read_write> reports: array<SimplifyReport>;
@group(1) @binding(15) var<storage,read> lines: array<u32>;
// The source stores a normal and two texture coordinates (UV) per vertex. Only
// the components used by this case go into `values`.
@group(1) @binding(16) var<storage,read> attributes: array<f32>;
@group(1) @binding(17) var<storage,read_write> values_out: array<f32>;
@group(1) @binding(18) var<storage,read> values: array<f32>;

fn coordinate(v: u32) -> vec3f {
    return vec3f(coordinates[3u*v],coordinates[3u*v+1u],coordinates[3u*v+2u]);
}

// Use the first vertex at each position as its identifier.
fn prepare(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let row = cases[group.x];
    for (var i = ctx.index; i < row.vertices; i += WORKGROUP_SIZE) {
        let v = row.first + i;
        points_out[v] = vec4f(coordinate(v),7.0);
        var first = row.first;
        while any(coordinate(first) != coordinate(v)) { first++; }
        tags_out[v] = vec2u(first,locks[v]*VERTEX_LOCKED);
    }
    for (var i = ctx.index; i < row.corners; i += WORKGROUP_SIZE) {
        indices[row.corner+i] = row.first + corners[row.corner+i];
    }
    if ctx.index != 0u { return; }
    var base = 0u;
    for (var c = 0u; c < group.x; c++) {
        base += simplify_words(cases[c].corners,cases[c].vertices,cases[c].attributes);
    }
    let options = select(0u,SIMPLIFY_PERMISSIVE,row.permissive != 0u);
    var weights = array<f32,SIMPLIFY_ATTRIBUTES>();
    weights[0] = 0.5;
    weights[1] = 0.5;
    weights[2] = 0.5;
    weights[3] = 0.25;
    weights[4] = 0.25;
    jobs_out[group.x] = SimplifyJob(
        row.corner,row.corners,row.vertices,row.goal/3u,1e9,base,simplify_claims(row.first),options,row.attributes,weights,
    );
}

// Sorting cases by increasing attribute count keeps their output ranges from
// overlapping.
fn shade(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let row = cases[group.x];
    for (var i = ctx.index; i < row.vertices; i += WORKGROUP_SIZE) {
        let v = row.first + i;
        for (var k = 0u; k < row.attributes; k++) { values_out[row.attributes*v+k] = attributes[5u*v+k]; }
    }
}

fn begin(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    begin_simplify(&jobs,&points,&tags,&values,&indices,&words,&claims,&reports,group.x,ctx);
}

fn advance(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_simplify(&jobs,&words,&claims,&reports,group.x,16u,ctx);
}

fn finish(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    finish_simplify(&jobs,&indices,&words,&reports,group.x,ctx);
}

// Compare each vertex classification and each edge marked as a border or seam
// with meshoptimizer's result.
@buffer(cases,fixture(simplify.cases))
@buffer(coordinates,fixture(simplify.points))
@buffer(corners,fixture(simplify.corners))
@buffer(locks,fixture(simplify.locks))
@buffer(attributes,fixture(simplify.attributes))
@buffer(values_out,46170u,0u)
@buffer_view(values,values_out)
@buffer(kinds,fixture(simplify.kinds))
@buffer(lines,fixture(simplify.lines))
@buffer(points_out,36936u,0u)
@buffer_view(points,points_out)
@buffer(tags_out,18468u,0u)
@buffer_view(tags,tags_out)
@buffer(jobs_out,900u,0u)
@buffer_view(jobs,jobs_out)
@buffer(indices,46965u,0u)
@buffer(words,780312u,0xdeadbeefu)
@buffer(claims,18468u,0xdeadbeefu)
@buffer(reports,144u,0u)
@setup(prepare,36,1,1)
@setup(shade,36,1,1)
@setup(begin,36,1,1)
@dispatch(36,1,1)
@expects(vec3u(0u))
fn test_kinds_and_lines_match(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec3u {
    let row = cases[group.x];
    let job = jobs[group.x];
    let w = workspace_at(job.words,job.claims,job.corners,job.vertices,job.attributes);
    let wedges = words[w.state+1u];
    var bad = vec3u();
    for (var i = ctx.index; i < wedges; i += WORKGROUP_SIZE) {
        let kind = words[w.kind+words[w.place+i]];
        bad.x += u32(kind != kinds[words[w.source+i]]);
    }
    // Corner indices match the reference order only if setup kept every
    // triangle.
    if words[w.state] == row.corners {
        for (var c = ctx.index; c < row.corners; c += WORKGROUP_SIZE) {
            let a = words[w.tri+c];
            let b = words[w.tri+next_corner(c)];
            let line = words[w.next+a] == b || words[w.previous+b] == a;
            bad.y += u32(u32(line) != lines[row.corner+c]);
        }
    }
    bad.z = u32(wedges != row.vertices);
    return bad;
}

fn protect(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let row = cases[group.x];
    for (var i = ctx.index; i < row.vertices; i += WORKGROUP_SIZE) { tags_out[row.first+i].y |= VERTEX_PROTECTED; }
}

// Cases 29–32 repeat cases 4, 7, 8 and 9 in permissive mode. Protecting every
// vertex should restore the original classifications.
@buffer(cases,fixture(simplify.cases))
@buffer(coordinates,fixture(simplify.points))
@buffer(corners,fixture(simplify.corners))
@buffer(locks,fixture(simplify.locks))
@buffer(attributes,fixture(simplify.attributes))
@buffer(values_out,46170u,0u)
@buffer_view(values,values_out)
@buffer(kinds,fixture(simplify.kinds))
@buffer(points_out,36936u,0u)
@buffer_view(points,points_out)
@buffer(tags_out,18468u,0u)
@buffer_view(tags,tags_out)
@buffer(jobs_out,900u,0u)
@buffer_view(jobs,jobs_out)
@buffer(indices,46965u,0u)
@buffer(words,780312u,0xdeadbeefu)
@buffer(claims,18468u,0xdeadbeefu)
@buffer(reports,144u,0u)
@setup(prepare,36,1,1)
@setup(protect,36,1,1)
@setup(begin,36,1,1)
@dispatch(4,1,1)
@expects(vec2u(0u))
fn test_protected_vertices_keep_their_kind(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec2u {
    let plain = cases[select(group.x+6u,4u,group.x == 0u)];
    let job = jobs[29u+group.x];
    let w = workspace_at(job.words,job.claims,job.corners,job.vertices,job.attributes);
    let wedges = words[w.state+1u];
    var bad = 0u;
    for (var i = ctx.index; i < wedges; i += WORKGROUP_SIZE) {
        let v = words[w.source+i] - cases[29u+group.x].first;
        bad += u32(words[w.kind+words[w.place+i]] != kinds[plain.first+v]);
    }
    return vec2u(bad,u32(wedges != plain.vertices));
}

fn tighten(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if ctx.index == 0u { jobs_out[group.x].max_error = 0.02; }
}

// Cutting the triangle count in half would exceed the 0.02 error limit in every
// case, so simplification should stop short of the target.
@buffer(cases,fixture(simplify.cases))
@buffer(coordinates,fixture(simplify.points))
@buffer(corners,fixture(simplify.corners))
@buffer(locks,fixture(simplify.locks))
@buffer(attributes,fixture(simplify.attributes))
@buffer(values_out,46170u,0u)
@buffer_view(values,values_out)
@buffer(points_out,36936u,0u)
@buffer_view(points,points_out)
@buffer(tags_out,18468u,0u)
@buffer_view(tags,tags_out)
@buffer(jobs_out,900u,0u)
@buffer_view(jobs,jobs_out)
@buffer(indices,46965u,0u)
@buffer(words,780312u,0xdeadbeefu)
@buffer(claims,18468u,0xdeadbeefu)
@buffer(reports,144u,0u)
@setup(prepare,36,1,1)
@setup(shade,36,1,1)
@setup(tighten,36,1,1)
@setup(begin,36,1,1)
@setup(advance,36,1,1)
@setup(advance,36,1,1)
@setup(finish,36,1,1)
@dispatch(4,1,1)
@expects(true)
fn test_error_limit_stops_early(@builtin(workgroup_id) group: vec3u) -> bool {
    let r = reports[group.x];
    if group.x == 0u { return r.status == SIMPLIFY_REACHED; }
    return r.status == SIMPLIFY_CONSTRAINED && r.error > 0.0 && r.error <= 0.02
        && 3u*r.triangles > cases[group.x].goal && 3u*r.triangles < cases[group.x].corners;
}

fn advance_once(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    advance_simplify(&jobs,&words,&claims,&reports,group.x,1u,ctx);
}

// The hills need more than one round. The partial result must still be a usable
// mesh.
@buffer(cases,fixture(simplify.cases))
@buffer(coordinates,fixture(simplify.points))
@buffer(corners,fixture(simplify.corners))
@buffer(locks,fixture(simplify.locks))
@buffer(attributes,fixture(simplify.attributes))
@buffer(values_out,46170u,0u)
@buffer_view(values,values_out)
@buffer(points_out,36936u,0u)
@buffer_view(points,points_out)
@buffer(tags_out,18468u,0u)
@buffer_view(tags,tags_out)
@buffer(jobs_out,900u,0u)
@buffer_view(jobs,jobs_out)
@buffer(indices,46965u,0u)
@buffer(words,780312u,0xdeadbeefu)
@buffer(claims,18468u,0xdeadbeefu)
@buffer(reports,144u,0u)
@setup(prepare,36,1,1)
@setup(shade,36,1,1)
@setup(begin,36,1,1)
@setup(advance_once,36,1,1)
@setup(finish,36,1,1)
@expects(true)
fn test_running_out_of_rounds_is_reported(ctx: WorkgroupContext) -> bool {
    let row = cases[1];
    let r = reports[1];
    var valid = true;
    for (var f = ctx.index; f < r.triangles; f += WORKGROUP_SIZE) {
        let v = face_key(row.corner,f);
        valid &= v.x != v.y && v.y != v.z && v.z != v.x;
    }
    return valid && r.status == SIMPLIFY_BUDGET && r.rounds == 1u
        && 3u*r.triangles > row.goal && 3u*r.triangles < row.corners;
}

// Vertices that start at the same position must move together so one side of a
// seam cannot slide past the other.
@buffer(cases,fixture(simplify.cases))
@buffer(coordinates,fixture(simplify.points))
@buffer(corners,fixture(simplify.corners))
@buffer(locks,fixture(simplify.locks))
@buffer(attributes,fixture(simplify.attributes))
@buffer(values_out,46170u,0u)
@buffer_view(values,values_out)
@buffer(points_out,36936u,0u)
@buffer_view(points,points_out)
@buffer(tags_out,18468u,0u)
@buffer_view(tags,tags_out)
@buffer(jobs_out,900u,0u)
@buffer_view(jobs,jobs_out)
@buffer(indices,46965u,0u)
@buffer(words,780312u,0xdeadbeefu)
@buffer(claims,18468u,0xdeadbeefu)
@buffer(reports,144u,0u)
@setup(prepare,36,1,1)
@setup(shade,36,1,1)
@setup(begin,36,1,1)
@setup(advance_once,36,1,1)
@dispatch(36,1,1)
@expects(vec2<bool>(true))
fn test_both_sides_of_a_seam_move_together(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec2<bool> {
    let job = jobs[group.x];
    let w = workspace_at(job.words,job.claims,job.corners,job.vertices,job.attributes);
    // A round with no edits writes no destinations to the move table.
    let edited = 3u*reports[group.x].triangles < job.corners;
    let wedges = select(0u,words[w.state+1u],edited);
    var apart = 0u;
    var moved = 0u;
    for (var v = ctx.index; v+1u < wedges; v += WORKGROUP_SIZE) {
        if words[w.place+v] != words[w.place+v+1u] { continue; }
        let to = vec2u(words[w.place+words[w.moved+v]],words[w.place+words[w.moved+v+1u]]);
        apart += u32(to.x != to.y);
        moved += u32(to.x != words[w.place+v]);
    }
    // Cases 4, 7 and 20 must each move at least one seam position in round one.
    let has_moves = group.x == 4u || group.x == 7u || group.x == 20u;
    return vec2<bool>(reduce_sum_u32(apart,ctx) == 0u,!has_moves || reduce_sum_u32(moved,ctx) != 0u);
}

// Seed the report with an error of 50 from a simulated earlier dispatch.
fn earlier_error(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if ctx.index == 0u { reports[group.x].error = 50.0; }
}

@buffer(cases,fixture(simplify.cases))
@buffer(coordinates,fixture(simplify.points))
@buffer(corners,fixture(simplify.corners))
@buffer(locks,fixture(simplify.locks))
@buffer(attributes,fixture(simplify.attributes))
@buffer(values_out,46170u,0u)
@buffer_view(values,values_out)
@buffer(points_out,36936u,0u)
@buffer_view(points,points_out)
@buffer(tags_out,18468u,0u)
@buffer_view(tags,tags_out)
@buffer(jobs_out,900u,0u)
@buffer_view(jobs,jobs_out)
@buffer(indices,46965u,0u)
@buffer(words,780312u,0xdeadbeefu)
@buffer(claims,18468u,0xdeadbeefu)
@buffer(reports,144u,0u)
@setup(prepare,36,1,1)
@setup(shade,36,1,1)
@setup(begin,36,1,1)
@setup(earlier_error,36,1,1)
@setup(advance_once,36,1,1)
@dispatch(8,1,1)
@expects(true)
fn test_the_error_includes_earlier_dispatches(@builtin(workgroup_id) group: vec3u) -> bool {
    return abs(reports[group.x].error - 50.0) < 0.001 && reports[group.x].rounds == 1u;
}

fn segment_distance(p: vec3f, a: vec3f, b: vec3f) -> f32 {
    let d = b - a;
    return distance(p,a + d*clamp(dot(p-a,d)/max(dot(d,d),1e-20),0.0,1.0));
}

fn triangle_distance(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> f32 {
    let n = cross(b-a,c-a);
    let inside = dot(n,n) > 0.0 && dot(cross(b-a,p-a),n) >= 0.0
        && dot(cross(c-b,p-b),n) >= 0.0 && dot(cross(a-c,p-c),n) >= 0.0;
    if inside { return abs(dot(p-a,n))/length(n); }
    return min(segment_distance(p,a,b),min(segment_distance(p,b,c),segment_distance(p,c,a)));
}

// Rotate the position indices of face `f` so the smallest comes first,
// preserving the order around the face.
fn face_key(first: u32, f: u32) -> vec3u {
    let k = first + 3u*f;
    let v = vec3u(tags[indices[k]].x,tags[indices[k+1u]].x,tags[indices[k+2u]].x);
    if v.x <= v.y && v.x <= v.z { return v; }
    return select(v.zxy,v.yzx,v.y <= v.z);
}

fn face_area(first: u32, f: u32) -> f32 {
    let v = face_key(first,f);
    return 0.5*length(cross(coordinate(v.y)-coordinate(v.x),coordinate(v.z)-coordinate(v.x)));
}

// Match the reference border measurement by skipping duplicate and zero-area
// triangles.
fn has_border(first: u32, f: u32) -> bool {
    if face_area(first,f) == 0.0 { return false; }
    let key = face_key(first,f);
    for (var g = 0u; g < f; g++) { if all(face_key(first,g) == key) { return false; } }
    return true;
}

// Count uses of the edge from `a` to `b` and in reverse. The third count
// includes both directions but only triangles eligible for the border
// measurement.
fn edge_uses(first: u32, count: u32, a: u32, b: u32) -> vec3u {
    var total = vec3u();
    for (var c = 0u; c < count; c++) {
        let ends = vec2u(tags[indices[first+c]].x,tags[indices[first+next_corner(c)]].x);
        let forward = all(ends == vec2u(a,b));
        let back = all(ends == vec2u(b,a));
        if forward || back { total += vec3u(u32(forward),u32(back),u32(has_border(first,c/3u))); }
    }
    return total;
}

const BAD_STATUS = 1u;
const TOO_MANY = 2u;
const BAD_TRIANGLE = 4u;
const OPENED = 8u;
const LOST_LOCK = 16u;
const CROSSED_SEAM = 32u;
const TOO_FAR = 64u;
const WRONG_AREA = 128u;
const WRONG_BORDER = 256u;
const WRONG_ERROR = 512u;

// Allow 0.1% for measurement rounding plus 0.0001 for values near zero.
fn within(value: f32, range: vec2f) -> bool {
    return value >= 0.999*range.x - 1e-4 && value <= 1.001*range.y + 1e-4;
}

@buffer(cases,fixture(simplify.cases))
@buffer(coordinates,fixture(simplify.points))
@buffer(corners,fixture(simplify.corners))
@buffer(locks,fixture(simplify.locks))
@buffer(attributes,fixture(simplify.attributes))
@buffer(values_out,46170u,0u)
@buffer_view(values,values_out)
@buffer(points_out,36936u,0u)
@buffer_view(points,points_out)
@buffer(tags_out,18468u,0u)
@buffer_view(tags,tags_out)
@buffer(jobs_out,900u,0u)
@buffer_view(jobs,jobs_out)
@buffer(indices,46965u,0u)
@buffer(words,780312u,0xdeadbeefu)
@buffer(claims,18468u,0xdeadbeefu)
@buffer(reports,144u,0u)
@setup(prepare,36,1,1)
@setup(shade,36,1,1)
@setup(begin,36,1,1)
@setup(advance,36,1,1)
@setup(advance,36,1,1)
@setup(finish,36,1,1)
@dispatch(36,1,1)
@expects(vec4f(0.0))
fn test_result_is_as_good_as_meshoptimizer(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) -> vec4f {
    let row = cases[group.x];
    let r = reports[group.x];
    let count = 3u*r.triangles;
    var fault = 0u;
    if r.status != SIMPLIFY_REACHED && r.status != SIMPLIFY_CONSTRAINED { fault |= BAD_STATUS; }
    if count > row.most_corners { fault |= TOO_MANY; }

    // Seams separate cube faces of 49 vertices and panel columns of 50
    // vertices. All corners of a triangle must belong to the same face or
    // column.
    let island = select(select(100000u,50u,row.vertices == 200u),49u,row.vertices == 294u);
    var area = 0.0;
    var border = 0.0;
    for (var f = ctx.index; f < r.triangles; f += WORKGROUP_SIZE) {
        var v: array<u32,3>;
        for (var k = 0u; k < 3u; k++) { v[k] = indices[row.corner+3u*f+k] - row.first; }
        if max(v[0],max(v[1],v[2])) >= row.vertices { fault |= BAD_TRIANGLE; continue; }
        let crossed = v[0]/island != v[1]/island || v[1]/island != v[2]/island;
        if crossed && row.permissive == 0u { fault |= CROSSED_SEAM; }
        let a = coordinate(row.first+v[0]);
        let b = coordinate(row.first+v[1]);
        let c = coordinate(row.first+v[2]);
        if all(a == b) || all(b == c) || all(c == a) { fault |= BAD_TRIANGLE; }
        area += face_area(row.corner,f);
        let bordered = has_border(row.corner,f);
        for (var k = 0u; k < 3u; k++) {
            let p = row.first + v[k];
            let q = row.first + v[(k+1u)%3u];
            let uses = edge_uses(row.corner,count,tags[p].x,tags[q].x);
            if uses.z == 1u && bordered { border += distance(coordinate(p),coordinate(q)); }
            // On a closed surface each use of an edge has a matching use in
            // reverse.
            if row.border.x == 0.0 && uses.x != uses.y { fault |= OPENED; }
        }
    }
    let total_area = sum(area,ctx);
    let total_border = sum(border,ctx);

    var far = 0.0;
    for (var i = ctx.index; i < row.vertices && count != 0u; i += WORKGROUP_SIZE) {
        let v = row.first + i;
        var nearest = 1e30;
        var used = locks[v] == 0u;
        for (var f = 0u; f < count; f += 3u) {
            let t = vec3u(indices[row.corner+f],indices[row.corner+f+1u],indices[row.corner+f+2u]);
            nearest = min(nearest,triangle_distance(coordinate(v),coordinate(t.x),coordinate(t.y),coordinate(t.z)));
            used |= tags[t.x].x == tags[v].x || tags[t.y].x == tags[v].x || tags[t.z].x == tags[v].x;
        }
        far = max(far,nearest);
        if !used { fault |= LOST_LOCK; }
    }
    let deviation = reduce_max_f32(far,ctx);
    // Parallel rounds can choose different edges from meshoptimizer's
    // sequential pass. Allow up to 25% above its maximum reported error.
    if !within(r.error,vec2f(row.error.x,1.25*row.error.y)) { fault |= WRONG_ERROR; }
    if deviation > row.deviation.y + 1e-4 { fault |= TOO_FAR; }
    if !within(total_area,row.area) { fault |= WRONG_AREA; }
    if !within(total_border,row.border) { fault |= WRONG_BORDER; }
    let all_faults = reduce_or_u32(fault,ctx);
    // Lane 0 reports the combined failures, error, area and border length once
    // per failed case.
    if all_faults == 0u || ctx.index != 0u { return vec4f(); }
    return vec4f(f32(all_faults),r.error,total_area,total_border);
}

fn sum(value: f32, ctx: WorkgroupContext) -> f32 {
    return f32(reduce_sum_u32(u32(value*65536.0),ctx))/65536.0;
}
