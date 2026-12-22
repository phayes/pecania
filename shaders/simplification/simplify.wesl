//! Reduce the triangle count of an indexed surface while keeping its shape.
//! The result uses a subset of the input vertices, so positions, normals and
//! other vertex data stay where they are. Only the index list changes.
//!
//! One workgroup handles one job. The input does not need to be a clean mesh.
//! Open borders, seams, repeated triangles and edges shared by many triangles
//! are all accepted. Where the surface is too irregular to edit, its vertices
//! stay in place, unless the job has the option [`SIMPLIFY_PERMISSIVE`].
//!
//! Give a job attributes, such as normals, to also keep the shading. Without them,
//! only the shape counts, and shading can change a lot where the shape hardly does.
//!
//! ### Run a job
//!
//! 1. Fill in a [`SimplifyJob`]. Reserve [`simplify_words`] ordinary words and
//!    [`simplify_claims`] atomic words. They need no initial value.
//! 2. Call [`begin_simplify`] once.
//! 3. Call [`advance_simplify`] until the job stops. A stopped job ignores
//!    further calls, so record as many dispatches as the largest job may need.
//! 4. Call [`finish_simplify`] once to write the new indices.
//!
//! Every lane calls each function together, in uniform control flow. Each
//! function finishes its own storage writes before it returns. Use ordered
//! dispatches, or make the calls one after another in the same workgroup.

// Provenance: ported from meshoptimizer's src/simplifier.cpp, MIT.
// See THIRD_PARTY_NOTICES.
//
// meshoptimizer accepts edits one at a time in order of cost. A round here takes
// the edits that such a loop would take with one extra rule: the neighbors of a
// removed vertex are not removed until the next round. That makes the flip test
// independent of other edits, so lanes can settle all edits together. One more
// difference is that edits that would flip a triangle never count towards the
// cost cutoff in accept_edits. meshoptimizer counts those it skips for another
// reason first.
//
// As in meshoptimizer, separate edits can bring two parts of a surface together
// at one vertex or edge. No gap opens, but a manifold may stop being one.
import package::mesh::layout::{ClaimWords, EditWords, INVALID};
import package::edit::order::{edit_keys, set_edit_key, sort_edits, edit_item, EditOrder};
import package::geom::triangle_frame::point_supported;
import package::simplification::quadric::{
    Quadric, QUADRIC_WORDS, quadric_add, quadric_error, quadric_sum, triangle_quadric, edge_quadric,
    point_quadric,
};
import package::simplification::attributes::{
    attribute_error, attribute_gradient, attribute_term, gradient_quadric,
};
import package::simplification::kinds::{
    KIND_MANIFOLD, KIND_BORDER, KIND_SEAM, KIND_COMPLEX, KIND_FRINGE, KIND_LOCKED,
    kind_can_collapse, kind_has_opposite, kind_is_loose, open_edges, classify_place, loose_kind, loose_target,
};
import package::simplification::internal::workspace::{
    Workspace, workspace_words, workspace_claims, workspace_at, shading_words, next_corner, previous_corner,
    place_of, corner_place, point_at, set_point, place_quadric, set_place_quadric, load_quadric, store_quadric,
    lane_block, rebuild_fans, drop_collapsed,
};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::{broadcast_u32, broadcast_vec2u, broadcast_vec4u};
import nibe_gpu::collectives::reduce::{
    reduce_sum_u32, reduce_min_u32, reduce_or_u32, reduce_max_f32, reduce_min_max_vec3f,
};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;

/// One surface to simplify.
public struct SimplifyJob {
    /// First entry of this job in the index list.
    first: u32,
    /// Number of indices, three per triangle. At most 2^22.
    corners: u32,
    /// Upper bound on the number of different vertices the job uses. At most
    /// `corners`.
    vertices: u32,
    /// Stop at this many triangles or fewer.
    goal: u32,
    /// Largest allowed error, as a distance in the units of the positions.
    max_error: f32,
    /// First ordinary word reserved for this job.
    words: u32,
    /// First atomic word reserved for this job.
    claims: u32,
    /// Zero, or [`SIMPLIFY_PERMISSIVE`].
    options: u32,
    /// How many attributes each vertex has, at most [`SIMPLIFY_ATTRIBUTES`]. With
    /// zero, only the shape counts.
    attributes: u32,
    /// How much each attribute matters. With a weight of 1, changing the attribute
    /// by 1 over some distance is as bad as moving the surface by that distance. A
    /// good weight for each part of a normal is 0.5.
    weights: array<f32, SIMPLIFY_ATTRIBUTES>,
}

/// The outcome of one job.
public struct SimplifyReport {
    /// One of the `SIMPLIFY_` constants. Zero means the job never ran.
    status: u32,
    /// Triangles left. Their indices start at the first entry of the job.
    triangles: u32,
    /// Largest error of any edit, as a distance in the units of the positions.
    /// Includes the error of the attributes.
    error: f32,
    /// Rounds used.
    rounds: u32,
}

/// The job can still make progress. Only seen before [`finish_simplify`].
public const SIMPLIFY_ACTIVE = 1u;
/// Met the triangle goal.
public const SIMPLIFY_REACHED = 2u;
/// Stopped above the goal because no allowed edit remained.
public const SIMPLIFY_CONSTRAINED = 3u;
/// Ran out of rounds above the goal. The result is still usable.
public const SIMPLIFY_BUDGET = 4u;
/// Refused an index out of range, a position or weighted attribute that is not
/// finite or exceeds 2^30 in magnitude, a missing attribute, a negative error limit,
/// or an incomplete triangle.
public const SIMPLIFY_BAD_INPUT = 5u;
/// Refused because the job has more than 2^22 indices or too many attributes per
/// vertex, `vertices` is lower than the number it uses or higher than `corners`, or a
/// buffer was too small.
public const SIMPLIFY_RESOURCE = 6u;

/// In the second word of a vertex tag, keeps that vertex in place. It can still
/// disappear together with every triangle that uses it, for example when a small
/// separate piece collapses.
public const VERTEX_LOCKED = 1u;
/// In the second word of a vertex tag, keeps a permissive job from breaking the
/// seams at its position. Other jobs never break seams.
public const VERTEX_PROTECTED = 2u;

/// In the options of a job, also simplifies where the surface is irregular or
/// several seams meet. Attributes can jump or stretch there, but no gaps open.
public const SIMPLIFY_PERMISSIVE = 1u;
/// Most attributes per vertex.
public const SIMPLIFY_ATTRIBUTES = 16u;

const MAX_CORNERS = 4194304u;
const BORDER_WEIGHT = 10.0;
// Applied from both sides of the seam.
const SEAM_WEIGHT = 0.5;
// Large enough to guide edits on flat areas, too small to affect the error.
const POINT_WEIGHT = 1e-7;
const MAX_ATTRIBUTE = 1073741824.0;
// The rounding error of a triangle's height, 2^-22 of the size of the surface.
const THINNEST = 0.0000002384185791015625;
const MAX_COST = 1e30;
// A smaller surface cannot be scaled to unit size, so none of it moves.
const MIN_EXTENT = 1e-30;
// Most surfaces need fewer than ten steps. A large regular grid can need
// hundreds, because edits of equal cost wait for each other in long chains. One
// lane finishes what is left after this many.
const MAX_STEPS = 64u;

// What became of an edit in this round.
const OPEN = 0u;
const TAKEN = 1u;
const DROPPED = 2u;
// Marks on places.
const REMOVED = 1u;
const KEPT = 2u;

alias Points = ptr<storage, array<vec4f>, read>;
alias Values = ptr<storage, array<f32>, read>;
alias Tags = ptr<storage, array<vec2u>, read>;
alias Jobs = ptr<storage, array<SimplifyJob>, read>;
alias Reports = ptr<storage, array<SimplifyReport>, read_write>;

/// Returns the ordinary words a job needs for its `corners`, `vertices` and
/// `attributes`.
public fn simplify_words(corners: u32, vertices: u32, attributes: u32) -> u32 {
    return workspace_words(corners, vertices, attributes);
}

/// Returns the atomic words a job needs for its `vertices`.
public fn simplify_claims(vertices: u32) -> u32 {
    return workspace_claims(vertices);
}

// Progress kept in the workspace between dispatches.
struct State {
    corners: u32,
    wedges: u32,
    places: u32,
    extent: f32,
}

fn load_state(words: EditWords, w: Workspace, ctx: WorkgroupContext) -> State {
    let s = broadcast_vec4u(vec4u(
        (*words)[w.state], (*words)[w.state + 1u], (*words)[w.state + 2u], (*words)[w.state + 3u],
    ), 0u, ctx);
    return State(s.x, s.y, s.z, bitcast<f32>(s.w));
}

fn job_workspace(job: SimplifyJob) -> Workspace {
    return workspace_at(job.words, job.claims, job.corners, job.vertices, job.attributes);
}

fn range_fits(first: u32, count: u32, length: u32) -> bool {
    return first <= length && count <= length - first;
}

/// Starts job `m`. Each vertex has one row in `points`, whose fourth component
/// is ignored, and one in `tags`. The first word of a tag names the position:
/// give two vertices the same number exactly when their positions are equal.
/// The second word is a sum of [`VERTEX_LOCKED`] and [`VERTEX_PROTECTED`], or zero.
/// Each of them also applies to every other vertex at that position in the same job.
/// Another job does not see it unless one of its own vertices has it.
///
/// `values` holds the attributes of all vertices, those of one vertex after each
/// other. It is not used by a job without attributes. Vertices at one position can
/// have different attributes. A value with weight zero is ignored. Values times
/// their weights should differ by less than about 100 within a job, because larger
/// differences make the attribute error inaccurate.
///
/// Positions are scaled to the size of the job, so shapes about a million times
/// smaller than the whole surface are not resolved well. If a triangle is thinner than
/// about a four-millionth of that size, its corners only move where it disappears.
///
/// Reads `indices` and leaves them unchanged. A refused job reports
/// `SIMPLIFY_BAD_INPUT` or `SIMPLIFY_RESOURCE`, and later calls ignore it.
/// Needs four free scratch words per lane.
public fn begin_simplify(
    jobs: Jobs, points: Points, tags: Tags, values: Values, indices: EditWords, words: EditWords,
    claims: ClaimWords, reports: Reports, m: u32, ctx: WorkgroupContext,
) {
    if m >= arrayLength(jobs) || m >= arrayLength(reports) { return; }
    let job = (*jobs)[m];
    let sized = job.corners <= MAX_CORNERS && job.vertices <= job.corners
        && job.attributes <= SIMPLIFY_ATTRIBUTES
        && range_fits(job.first, job.corners, arrayLength(indices))
        && range_fits(job.words, simplify_words(job.corners, job.vertices, job.attributes), arrayLength(words))
        && range_fits(job.claims, simplify_claims(job.vertices), arrayLength(claims));
    let shape = broadcast_vec4u(vec4u(u32(sized), job.corners, job.goal, job.vertices), 0u, ctx);
    if shape.x == 0u {
        refuse(reports, m, SIMPLIFY_RESOURCE, ctx);
        return;
    }
    let corners = shape.y;
    let attributes = broadcast_u32(job.attributes, 0u, ctx);

    // Check the input before using any index as an address.
    var bad = u32(corners % 3u != 0u || !(job.max_error >= 0.0));
    var low = vec3f(3.4028234e38);
    var high = -low;
    for (var c = ctx.index; c < corners; c += WORKGROUP_SIZE) {
        let v = (*indices)[job.first + c];
        if v >= arrayLength(points) || v >= arrayLength(tags) {
            bad = 1u;
            continue;
        }
        let p = (*points)[v].xyz;
        if !point_supported(p) || !attributes_supported(values, job, v) {
            bad = 1u;
            continue;
        }
        low = min(low, p);
        high = max(high, p);
    }
    let faults = reduce_or_u32(bad, ctx);
    let bounds = reduce_min_max_vec3f(low, high, ctx);
    if scratch_max_missing(ctx) != 0u {
        refuse(reports, m, SIMPLIFY_RESOURCE, ctx);
        return;
    }
    if faults != 0u {
        refuse(reports, m, SIMPLIFY_BAD_INPUT, ctx);
        return;
    }

    let w = job_workspace(job);
    let sizes = number_vertices(tags, indices, words, w, job.first, corners, shape.w, ctx);
    if sizes.x > shape.w {
        refuse(reports, m, SIMPLIFY_RESOURCE, ctx);
        return;
    }
    let span = bounds.max - bounds.min;
    let extent = select(1.0, max(span.x, max(span.y, span.z)), corners != 0u);
    let usable = extent > MIN_EXTENT;
    let scale = select(0.0, 1.0 / select(1.0, extent, usable), usable);
    for (var p = ctx.index; p < sizes.y; p += WORKGROUP_SIZE) {
        let v = (*words)[w.source + (*words)[w.wedge_first + p]];
        set_point(words, w, p, ((*points)[v].xyz - bounds.min) * scale);
    }
    storageBarrier();

    find_kinds(tags, words, w, sizes, !usable, (job.options & SIMPLIFY_PERMISSIVE) != 0u, ctx);
    for (var p = ctx.index; p < sizes.y; p += WORKGROUP_SIZE) {
        set_place_quadric(words, w, p, initial_quadric(words, w, p));
    }
    storageBarrier();
    begin_shading(values, words, w, job, sizes.x, attributes, ctx);

    // The fans are in a fixed order until this call.
    let kept = drop_collapsed(words, w, corners, ctx);
    if ctx.index == 0u {
        (*words)[w.state] = kept;
        (*words)[w.state + 1u] = sizes.x;
        (*words)[w.state + 2u] = sizes.y;
        (*words)[w.state + 3u] = bitcast<u32>(max(extent, MIN_EXTENT));
        let status = select(SIMPLIFY_ACTIVE, SIMPLIFY_REACHED, kept / 3u <= shape.z);
        (*reports)[m] = SimplifyReport(status, kept / 3u, 0.0, 0u);
    }
    storageBarrier();
}

fn refuse(reports: Reports, m: u32, status: u32, ctx: WorkgroupContext) {
    if ctx.index == 0u { (*reports)[m] = SimplifyReport(status, 0u, 0.0, 0u); }
    storageBarrier();
}

// Collective. Numbers the vertices and positions this job uses and groups its
// corners by position. Returns both counts. If there are more than `room`
// vertices, it writes nothing but sort keys.
fn number_vertices(
    tags: Tags, indices: EditWords, words: EditWords, w: Workspace,
    first: u32, corners: u32, room: u32, ctx: WorkgroupContext,
) -> vec2u {
    let keys = edit_keys(words, w.keys, corners, true);
    for (var c = ctx.index; c < corners; c += WORKGROUP_SIZE) {
        let v = (*indices)[first + c];
        set_edit_key(words, keys, c, vec2u(~(*tags)[v].x, ~v));
    }
    storageBarrier();
    let order = sort_edits(words, keys, ctx);

    let block = lane_block(corners, ctx);
    var fresh = vec2u();
    for (var s = block.begin; s < block.end; s++) { fresh += starts(tags, indices, words, order, first, s); }
    let wedges = inclusive_scan_sum_total(fresh.x, ctx);
    let places = inclusive_scan_sum_total(fresh.y, ctx);
    let sizes = broadcast_vec2u(vec2u(wedges.total, places.total), 0u, ctx);
    if sizes.x > room { return sizes; }

    var id = vec2u(wedges.through, places.through) - fresh;
    for (var s = block.begin; s < block.end; s++) {
        let c = edit_item(words, order, s);
        let start = starts(tags, indices, words, order, first, s);
        id += start;
        if start.x == 1u {
            (*words)[w.source + id.x - 1u] = (*indices)[first + c];
            (*words)[w.place + id.x - 1u] = id.y - 1u;
        }
        if start.y == 1u {
            (*words)[w.wedge_first + id.y - 1u] = id.x - 1u;
            (*words)[w.fan_first + id.y - 1u] = s;
        }
        (*words)[w.tri + c] = id.x - 1u;
        (*words)[w.fan + s] = c;
    }
    if ctx.index == 0u {
        (*words)[w.wedge_first + sizes.y] = sizes.x;
        (*words)[w.fan_first + sizes.y] = corners;
    }
    storageBarrier();
    return sizes;
}

// Is sorted corner `s` the first with its vertex, and the first at its position?
fn starts(tags: Tags, indices: EditWords, words: EditWords, order: EditOrder, first: u32, s: u32) -> vec2u {
    if s == 0u { return vec2u(1u); }
    let a = (*indices)[first + edit_item(words, order, s - 1u)];
    let b = (*indices)[first + edit_item(words, order, s)];
    return vec2u(u32(a != b), u32((*tags)[a].x != (*tags)[b].x));
}

fn find_kinds(
    tags: Tags, words: EditWords, w: Workspace, sizes: vec2u, lock_all: bool, permissive: bool,
    ctx: WorkgroupContext,
) {
    for (var v = ctx.index; v < sizes.x; v += WORKGROUP_SIZE) {
        let open = open_edges(words, w, v);
        (*words)[w.next + v] = open.x;
        (*words)[w.previous + v] = open.y;
    }
    storageBarrier();
    for (var p = ctx.index; p < sizes.y; p += WORKGROUP_SIZE) {
        var kind = classify_place(words, w, p);
        var tag = 0u;
        for (var v = (*words)[w.wedge_first + p]; v < (*words)[w.wedge_first + p + 1u]; v++) {
            tag |= (*tags)[(*words)[w.source + v]].y;
        }
        let loose = permissive && (tag & VERTEX_PROTECTED) == 0u;
        if loose && (kind == KIND_SEAM || kind == KIND_LOCKED) { kind = loose_kind(words, w, p); }
        if (tag & VERTEX_LOCKED) != 0u { kind = KIND_LOCKED; }
        (*words)[w.kind + p] = select(kind, KIND_LOCKED, lock_all);
    }
    storageBarrier();
}

// First word of the summed gradient of attribute `k` at a wedge.
fn gradient_at(w: Workspace, wedge: u32, k: u32) -> u32 {
    return w.shading + shading_words(w.attributes) * wedge + QUADRIC_WORDS + 4u * k;
}

// The word that holds attribute `k` of a wedge, times its weight.
fn value_at(w: Workspace, wedge: u32, k: u32) -> u32 {
    return gradient_at(w, wedge, w.attributes) + k;
}

fn corner_value(words: EditWords, w: Workspace, corner: u32, k: u32) -> f32 {
    return bitcast<f32>((*words)[value_at(w, (*words)[w.tri + corner], k)]);
}

fn attributes_supported(values: Values, job: SimplifyJob, vertex: u32) -> bool {
    if job.attributes == 0u { return true; }
    if job.attributes > SIMPLIFY_ATTRIBUTES || vertex >= arrayLength(values) / job.attributes { return false; }
    for (var k = 0u; k < job.attributes; k++) {
        if !(abs(weighted_value(values, job, vertex, k)) <= MAX_ATTRIBUTE) { return false; }
    }
    return true;
}

// A weight of zero also hides a value that is not a number.
fn weighted_value(values: Values, job: SimplifyJob, vertex: u32, k: u32) -> f32 {
    let weight = job.weights[k];
    return select((*values)[job.attributes * vertex + k] * weight, 0.0, weight == 0.0);
}

// Collective. Stores the attributes of each wedge and the error of its triangles.
fn begin_shading(
    values: Values, words: EditWords, w: Workspace, job: SimplifyJob, wedges: u32, attributes: u32,
    ctx: WorkgroupContext,
) {
    if attributes == 0u { return; }
    // Only differences matter. Large values would lose them to rounding, so count from
    // the values of the first vertex.
    let base = (*words)[w.source];
    for (var v = ctx.index; v < wedges; v += WORKGROUP_SIZE) {
        let source = (*words)[w.source + v];
        for (var k = 0u; k < attributes; k++) {
            let value = weighted_value(values, job, source, k) - weighted_value(values, job, base, k);
            (*words)[value_at(w, v, k)] = bitcast<u32>(value);
        }
    }
    storageBarrier();
    for (var v = ctx.index; v < wedges; v += WORKGROUP_SIZE) { sum_gradients(words, w, v); }
    storageBarrier();
}

// Adds up the attribute errors of the triangles around one wedge. The triangles are
// in a fixed order, so rounding does not depend on the lane count.
fn sum_gradients(words: EditWords, w: Workspace, wedge: u32) {
    let place = place_of(words, w, wedge);
    let end = (*words)[w.fan_first + place + 1u];
    var total = Quadric();
    var weight = 0.0;
    for (var k = 0u; k < w.attributes; k++) {
        var sum = vec4f();
        weight = 0.0;
        for (var s = (*words)[w.fan_first + place]; s < end; s++) {
            let c = (*words)[w.fan + s];
            if (*words)[w.tri + c] != wedge { continue; }
            let f = c - c % 3u;
            let a = corner_point(words, w, f);
            let b = corner_point(words, w, f + 1u);
            let d = corner_point(words, w, f + 2u);
            // The gradient of such a triangle is noise, and could be infinite.
            if is_thin(a, b, d) { continue; }
            let area = 0.5 * length(cross(b - a, d - a));
            let corners = vec3f(
                corner_value(words, w, f, k), corner_value(words, w, f + 1u, k), corner_value(words, w, f + 2u, k),
            );
            let gradient = attribute_gradient(a, b, d, corners);
            total = quadric_add(total, gradient_quadric(gradient, area));
            sum += gradient * area;
            weight += area;
        }
        let at = gradient_at(w, wedge, k);
        for (var i = 0u; i < 4u; i++) { (*words)[at + i] = bitcast<u32>(sum[i]); }
    }
    total.weight = weight;
    store_quadric(words, w.shading + shading_words(w.attributes) * wedge, total);
}

fn corner_point(words: EditWords, w: Workspace, corner: u32) -> vec3f {
    return point_at(words, w, corner_place(words, w, corner));
}

// The corners arrive in a fixed order here, so the rounding of this sum is the
// same for every lane count.
fn initial_quadric(words: EditWords, w: Workspace, place: u32) -> Quadric {
    var faces = Quadric();
    var edges = Quadric();
    let end = (*words)[w.fan_first + place + 1u];
    for (var s = (*words)[w.fan_first + place]; s < end; s++) {
        let c = (*words)[w.fan + s];
        let back = previous_corner(c);
        let a = corner_point(words, w, c);
        let b = corner_point(words, w, next_corner(c));
        let d = corner_point(words, w, back);
        faces = quadric_add(faces, triangle_quadric(a, b, d, 1.0));
        let out = guide_weight(words, w, c);
        if out > 0.0 { edges = quadric_add(edges, edge_quadric(a, b, d, out)); }
        let into = guide_weight(words, w, back);
        if into > 0.0 { edges = quadric_add(edges, edge_quadric(d, a, b, into)); }
    }
    let anchor = point_quadric(point_at(words, w, place), faces.weight * POINT_WEIGHT);
    return quadric_add(quadric_add(faces, anchor), edges);
}

fn follows_line(kind: u32) -> bool {
    return kind == KIND_BORDER || kind == KIND_SEAM;
}

// How firmly to hold the edge that leaves `corner`. Zero for inner edges.
fn guide_weight(words: EditWords, w: Workspace, corner: u32) -> f32 {
    let a = (*words)[w.tri + corner];
    let b = (*words)[w.tri + next_corner(corner)];
    let ka = (*words)[w.kind + place_of(words, w, a)];
    let kb = (*words)[w.kind + place_of(words, w, b)];
    if ka == KIND_MANIFOLD || kb == KIND_MANIFOLD { return 0.0; }
    // Fringe vertices have no single line to follow. Hold every edge between them, but
    // not those that lead inside.
    if ka == KIND_FRINGE || kb == KIND_FRINGE {
        if ka == KIND_COMPLEX || kb == KIND_COMPLEX { return 0.0; }
    } else if !follows_line(ka) && !follows_line(kb) { return 0.0; }
    if follows_line(ka) && (*words)[w.next + a] != b { return 0.0; }
    if follows_line(kb) && (*words)[w.previous + b] != a { return 0.0; }
    return select(BORDER_WEIGHT, SEAM_WEIGHT, ka == KIND_SEAM || kb == KIND_SEAM);
}

/// Runs up to `rounds` rounds of job `m`. Does nothing if the job has stopped
/// or was refused. Pass the same buffers as to [`begin_simplify`]. `rounds`
/// must be the same on every lane. Needs one free scratch word per lane.
public fn advance_simplify(
    jobs: Jobs, words: EditWords, claims: ClaimWords, reports: Reports,
    m: u32, rounds: u32, ctx: WorkgroupContext,
) {
    if m >= arrayLength(jobs) || m >= arrayLength(reports) { return; }
    let report = (*reports)[m];
    let begun = broadcast_vec4u(vec4u(report.status, report.triangles, bitcast<u32>(report.error), report.rounds), 0u, ctx);
    if begun.x != SIMPLIFY_ACTIVE { return; }

    // Later scans choose where to write, so make sure that they can run.
    _ = reduce_sum_u32(0u, ctx);
    if scratch_max_missing(ctx) != 0u {
        refuse(reports, m, SIMPLIFY_RESOURCE, ctx);
        return;
    }
    let job = (*jobs)[m];
    let w = job_workspace(job);
    let state = load_state(words, w, ctx);
    let goal = broadcast_u32(job.goal, 0u, ctx);

    // Costs are squared distances after scaling the surface to unit size.
    let relative = min(min(job.max_error, 1e15) / state.extent, 1e15);
    let limit = relative * relative;
    let previous = bitcast<f32>(begun.z) / state.extent;
    var worst = previous * previous;
    var corners = state.corners;
    var status = SIMPLIFY_ACTIVE;
    var used = 0u;
    while used < rounds && status == SIMPLIFY_ACTIVE {
        let result = simplify_round(words, claims, w, state, corners, goal, limit, worst, ctx);
        used++;
        if result.corners == corners {
            status = SIMPLIFY_CONSTRAINED;
        } else if result.corners / 3u <= goal {
            status = SIMPLIFY_REACHED;
        }
        corners = result.corners;
        worst = result.worst;
    }
    if ctx.index == 0u {
        (*words)[w.state] = corners;
        (*reports)[m] = SimplifyReport(status, corners / 3u, sqrt(worst) * state.extent, begun.w + used);
    }
    storageBarrier();
}

struct Round {
    corners: u32,
    worst: f32,
}

// Removes many vertices at once. Changes no triangle if none can go.
fn simplify_round(
    words: EditWords, claims: ClaimWords, w: Workspace, state: State,
    corners: u32, goal: u32, limit: f32, worst: f32, ctx: WorkgroupContext,
) -> Round {
    rebuild_fans(words, claims, w, corners, state.places, ctx);

    // List the edges that may collapse, then price them.
    let block = lane_block(corners, ctx);
    var count = 0u;
    for (var c = block.begin; c < block.end; c++) { count += u32(edge_choice(words, w, c) != NEITHER); }
    let scan = inclusive_scan_sum_total(count, ctx);
    let keys = edit_keys(words, w.keys, broadcast_u32(scan.total, 0u, ctx), true);
    var e = scan.through - count;
    var priced = 0u;
    for (var c = block.begin; c < block.end; c++) {
        let choice = edge_choice(words, w, c);
        if choice == NEITHER { continue; }
        let edit = price_edge(words, w, c, choice);
        (*words)[w.ends + 2u * e] = edit.removed;
        (*words)[w.ends + 2u * e + 1u] = edit.kept;
        (*words)[w.gain + e] = edit.gain;
        // sort_edits puts larger keys first. Refused edits sort last.
        let allowed = edit.gain != 0u && edit.cost <= limit;
        priced += u32(allowed);
        set_edit_key(words, keys, e, vec2u(select(0u, ~bitcast<u32>(edit.cost), allowed), ~e));
        e++;
    }
    let edits = reduce_sum_u32(priced, ctx);
    if edits == 0u { return Round(corners, worst); }
    storageBarrier();
    let order = sort_edits(words, keys, ctx);

    settle_edits(words, claims, w, order, edits, state.places, ctx);
    let reached = accept_edits(words, w, order, edits, corners / 3u - goal, worst, ctx);
    apply_edits(words, w, order, edits, state.wedges, corners, ctx);
    return Round(drop_collapsed(words, w, corners, ctx), max(worst, reached));
}

// Which way the edge leaving a corner may collapse.
const NEITHER = 0u;
const FORWARD = 1u;
const BACKWARD = 2u;
const EITHER = 3u;

fn edge_choice(words: EditWords, w: Workspace, corner: u32) -> u32 {
    let a = (*words)[w.tri + corner];
    let b = (*words)[w.tri + next_corner(corner)];
    let pa = place_of(words, w, a);
    let pb = place_of(words, w, b);
    let ka = (*words)[w.kind + pa];
    let kb = (*words)[w.kind + pb];
    // The triangle on the other side offers the same edge.
    if pa == pb || (kind_has_opposite(ka, kb) && pb > pa) { return NEITHER; }
    // Two vertices on different borders or seams must not merge.
    if follows_line(ka) && kb != KIND_MANIFOLD && (*words)[w.next + a] != b { return NEITHER; }
    if follows_line(kb) && ka != KIND_MANIFOLD && (*words)[w.previous + b] != a { return NEITHER; }
    return select(NEITHER, FORWARD, kind_can_collapse(ka, kb)) | select(NEITHER, BACKWARD, kind_can_collapse(kb, ka));
}

struct Edit {
    removed: u32,
    kept: u32,
    // Triangles that disappear, or zero if the edit would flip another one.
    gain: u32,
    cost: f32,
}

fn price_edge(words: EditWords, w: Workspace, corner: u32, choice: u32) -> Edit {
    let a = (*words)[w.tri + corner];
    let b = (*words)[w.tri + next_corner(corner)];
    let forward = merge_cost(words, w, a, b);
    let backward = merge_cost(words, w, b, a);
    let reverse = choice == BACKWARD || (choice == EITHER && backward < forward);
    let removed = select(a, b, reverse);
    let kept = select(b, a, reverse);
    return Edit(removed, kept, collapse_gain(words, w, removed, kept), select(forward, backward, reverse));
}

fn merge_cost(words: EditWords, w: Workspace, removed: u32, kept: u32) -> f32 {
    let place = place_of(words, w, removed);
    var cost = quadric_error(place_quadric(words, w, place), point_at(words, w, place_of(words, w, kept)));
    if w.attributes == 0u { return cost; }

    // The other vertices at this position move too, each with its own attributes.
    cost += shading_cost(words, w, removed, kept);
    let kind = (*words)[w.kind + place];
    if kind == KIND_SEAM {
        let twin = seam_twin(words, w, removed, kept);
        cost += shading_cost(words, w, twin.x, twin.y);
    } else if kind_is_loose(kind) {
        for (var v = (*words)[w.wedge_first + place]; v < (*words)[w.wedge_first + place + 1u]; v++) {
            if v != removed { cost += shading_cost(words, w, v, loose_target(words, w, v, kept)); }
        }
    }
    return cost;
}

// How much the attributes around wedge `removed` change if it takes over the
// position and the attributes of wedge `kept`.
fn shading_cost(words: EditWords, w: Workspace, removed: u32, kept: u32) -> f32 {
    let q = load_quadric(words, w.shading + shading_words(w.attributes) * removed);
    let point = point_at(words, w, place_of(words, w, kept));
    var total = quadric_sum(q, point);
    for (var k = 0u; k < w.attributes; k++) {
        let at = gradient_at(w, removed, k);
        let sum = bitcast<vec4f>(vec4u((*words)[at], (*words)[at + 1u], (*words)[at + 2u], (*words)[at + 3u]));
        total += attribute_term(sum, q.weight, point, bitcast<f32>((*words)[value_at(w, kept, k)]));
    }
    return attribute_error(total, q.weight);
}

// Adds the attribute errors of wedge `removed` to those of wedge `kept`.
fn merge_shading(words: EditWords, w: Workspace, removed: u32, kept: u32) {
    let stride = shading_words(w.attributes);
    let source = w.shading + stride * removed;
    let to = w.shading + stride * kept;
    for (var i = 0u; i < QUADRIC_WORDS + 4u * w.attributes; i++) {
        (*words)[to + i] = bitcast<u32>(bitcast<f32>((*words)[to + i]) + bitcast<f32>((*words)[source + i]));
    }
}

fn collapse_gain(words: EditWords, w: Workspace, removed: u32, kept: u32) -> u32 {
    let place = place_of(words, w, removed);
    let to = place_of(words, w, kept);
    let old = point_at(words, w, place);
    let moved = point_at(words, w, to);
    var gain = 0u;
    let end = (*words)[w.fan_first + place + 1u];
    for (var s = (*words)[w.fan_first + place]; s < end; s++) {
        let c = (*words)[w.fan + s];
        let a = corner_place(words, w, next_corner(c));
        let b = corner_place(words, w, previous_corner(c));
        if a == to || b == to {
            gain++;
        } else if flips(point_at(words, w, a), point_at(words, w, b), old, moved) {
            return 0u;
        }
    }
    return gain;
}

// Is a triangle so thin that rounding decides which way it faces?
fn is_thin(a: vec3f, b: vec3f, c: vec3f) -> bool {
    let longest = max(length(b - a), max(length(c - a), length(c - b)));
    return length(cross(b - a, c - a)) <= THINNEST * longest;
}

// Does a triangle on edge `ab` turn by more than about 75 degrees? Also true if it is
// thin before or after, because it could then end up with its back to the outside.
fn flips(a: vec3f, b: vec3f, old: vec3f, moved: vec3f) -> bool {
    let before = cross(b - a, old - a);
    let after = cross(b - a, moved - a);
    if is_thin(a, b, old) || is_thin(a, b, moved) { return true; }
    // Multiply the lengths, because the product of their squares can underflow.
    return dot(before, after) <= 0.25 * sqrt(dot(before, before)) * sqrt(dot(after, after));
}

fn edit_places(words: EditWords, w: Workspace, item: u32) -> vec2u {
    return vec2u(
        place_of(words, w, (*words)[w.ends + 2u * item]),
        place_of(words, w, (*words)[w.ends + 2u * item + 1u]),
    );
}

// Takes the edits that a walk in order of cost would take, skipping each one
// that conflicts with an edit already taken. Two edits conflict if they remove
// neighbors, or if one keeps a vertex that the other keeps or removes. An open
// edit is safe to take once no cheaper open edit conflicts with it.
fn settle_edits(
    words: EditWords, claims: ClaimWords, w: Workspace, order: EditOrder,
    edits: u32, places: u32, ctx: WorkgroupContext,
) {
    for (var r = ctx.index; r < edits; r += WORKGROUP_SIZE) { (*words)[w.fate + r] = OPEN; }
    for (var p = ctx.index; p < places; p += WORKGROUP_SIZE) { (*words)[w.mark + p] = 0u; }

    let removing = w.claims;
    let keeping = w.claims + w.vertices;
    // Every edit below this rank is settled.
    var settled = 0u;
    for (var step = 0u; step < MAX_STEPS && settled != edits; step++) {
        // Each open edit bids its rank at both ends. The lowest rank wins.
        for (var p = ctx.index; p < places; p += WORKGROUP_SIZE) {
            atomicStore(&(*claims)[removing + p], INVALID);
            atomicStore(&(*claims)[keeping + p], INVALID);
        }
        storageBarrier();
        for (var r = ctx.index; r < edits; r += WORKGROUP_SIZE) {
            if (*words)[w.fate + r] != OPEN { continue; }
            let ends = edit_places(words, w, edit_item(words, order, r));
            atomicMin(&(*claims)[removing + ends.x], r);
            atomicMin(&(*claims)[keeping + ends.y], r);
        }
        storageBarrier();

        // Take every edit that comes before all open edits it conflicts with.
        for (var r = ctx.index; r < edits; r += WORKGROUP_SIZE) {
            if (*words)[w.fate + r] != OPEN { continue; }
            let ends = edit_places(words, w, edit_item(words, order, r));
            let first = atomicLoad(&(*claims)[removing + ends.x]) == r && atomicLoad(&(*claims)[keeping + ends.y]) == r;
            if !first || first_removal_nearby(words, claims, w, ends.x) < r { continue; }
            (*words)[w.fate + r] = TAKEN;
            (*words)[w.mark + ends.x] = REMOVED;
            (*words)[w.mark + ends.y] = KEPT;
        }
        storageBarrier();

        // Drop the edits that now conflict with a taken one.
        var first_open = edits;
        for (var r = ctx.index; r < edits; r += WORKGROUP_SIZE) {
            if (*words)[w.fate + r] != OPEN { continue; }
            if conflicts(words, w, edit_places(words, w, edit_item(words, order, r))) {
                (*words)[w.fate + r] = DROPPED;
            } else {
                first_open = min(first_open, r);
            }
        }
        storageBarrier();
        settled = reduce_min_u32(first_open, ctx);
    }

    // Finish long chains with the walk itself.
    for (var r = settled; r < edits && ctx.index == 0u; r++) {
        if (*words)[w.fate + r] != OPEN { continue; }
        let ends = edit_places(words, w, edit_item(words, order, r));
        let dropped = conflicts(words, w, ends);
        (*words)[w.fate + r] = select(TAKEN, DROPPED, dropped);
        if dropped { continue; }
        (*words)[w.mark + ends.x] = REMOVED;
        (*words)[w.mark + ends.y] = KEPT;
    }
    storageBarrier();
}

// Does an edit that removes `ends.x` and keeps `ends.y` conflict with a taken one?
fn conflicts(words: EditWords, w: Workspace, ends: vec2u) -> bool {
    return (*words)[w.mark + ends.x] != 0u || (*words)[w.mark + ends.y] != 0u || beside_removed(words, w, ends.x);
}

fn first_removal_nearby(words: EditWords, claims: ClaimWords, w: Workspace, place: u32) -> u32 {
    var best = INVALID;
    let end = (*words)[w.fan_first + place + 1u];
    for (var s = (*words)[w.fan_first + place]; s < end; s++) {
        let c = (*words)[w.fan + s];
        best = min(best, atomicLoad(&(*claims)[w.claims + corner_place(words, w, next_corner(c))]));
        best = min(best, atomicLoad(&(*claims)[w.claims + corner_place(words, w, previous_corner(c))]));
    }
    return best;
}

fn beside_removed(words: EditWords, w: Workspace, place: u32) -> bool {
    let end = (*words)[w.fan_first + place + 1u];
    for (var s = (*words)[w.fan_first + place]; s < end; s++) {
        let c = (*words)[w.fan + s];
        if (*words)[w.mark + corner_place(words, w, next_corner(c))] == REMOVED { return true; }
        if (*words)[w.mark + corner_place(words, w, previous_corner(c))] == REMOVED { return true; }
    }
    return false;
}

fn rank_cost(words: EditWords, w: Workspace, order: EditOrder, rank: u32) -> f32 {
    return bitcast<f32>(~(*words)[w.keys + 2u * edit_item(words, order, rank)]);
}

// Keeps the cheapest taken edits until `excess` triangles are gone. Stops
// sooner where the cost climbs well above what this round should need, because
// later rounds may offer cheaper edits. Returns the largest cost it keeps.
fn accept_edits(
    words: EditWords, w: Workspace, order: EditOrder, edits: u32, excess: u32, worst: f32,
    ctx: WorkgroupContext,
) -> f32 {
    let expected = excess / 2u;
    let steep = select(MAX_COST, 1.5 * rank_cost(words, w, order, min(expected, edits - 1u)), expected < edits);
    let block = lane_block(edits, ctx);
    var gain = 0u;
    for (var r = block.begin; r < block.end; r++) {
        if (*words)[w.fate + r] == TAKEN { gain += (*words)[w.gain + edit_item(words, order, r)]; }
    }
    let scan = inclusive_scan_sum_total(gain, ctx);
    var before = scan.through - gain;
    var reached = 0.0;
    for (var r = block.begin; r < block.end; r++) {
        if (*words)[w.fate + r] != TAKEN { continue; }
        let cost = rank_cost(words, w, order, r);
        let late = cost > steep && cost > worst && before > excess / 6u;
        if before >= excess || late {
            (*words)[w.fate + r] = DROPPED;
        } else {
            reached = max(reached, cost);
        }
        before += (*words)[w.gain + edit_item(words, order, r)];
    }
    storageBarrier();
    return reduce_max_f32(reached, ctx);
}

// Moves the removed vertices onto the kept ones. No two edits share a vertex.
fn apply_edits(
    words: EditWords, w: Workspace, order: EditOrder, edits: u32, wedges: u32, corners: u32,
    ctx: WorkgroupContext,
) {
    for (var v = ctx.index; v < wedges; v += WORKGROUP_SIZE) { (*words)[w.moved + v] = v; }
    storageBarrier();
    for (var r = ctx.index; r < edits; r += WORKGROUP_SIZE) {
        if (*words)[w.fate + r] != TAKEN { continue; }
        let item = edit_item(words, order, r);
        let a = (*words)[w.ends + 2u * item];
        let b = (*words)[w.ends + 2u * item + 1u];
        let removed = place_of(words, w, a);
        let kept = place_of(words, w, b);
        (*words)[w.moved + a] = b;
        if (*words)[w.kind + removed] == KIND_SEAM {
            let twin = seam_twin(words, w, a, b);
            (*words)[w.moved + twin.x] = twin.y;
        }
        let end = (*words)[w.wedge_first + removed + 1u];
        for (var v = (*words)[w.wedge_first + removed]; v < end; v++) {
            if kind_is_loose((*words)[w.kind + removed]) && v != a {
                (*words)[w.moved + v] = loose_target(words, w, v, b);
            }
            if w.attributes != 0u { merge_shading(words, w, v, (*words)[w.moved + v]); }
        }
        set_place_quadric(words, w, kept, quadric_add(place_quadric(words, w, kept), place_quadric(words, w, removed)));
    }
    storageBarrier();

    // Follow each border and seam past the removed vertices. The edit list is
    // no longer needed, so its space holds the new links.
    for (var v = ctx.index; v < wedges; v += WORKGROUP_SIZE) {
        (*words)[w.ends + 2u * v] = moved_link(words, w, w.next, v);
        (*words)[w.ends + 2u * v + 1u] = moved_link(words, w, w.previous, v);
    }
    storageBarrier();
    for (var v = ctx.index; v < wedges; v += WORKGROUP_SIZE) {
        (*words)[w.next + v] = (*words)[w.ends + 2u * v];
        (*words)[w.previous + v] = (*words)[w.ends + 2u * v + 1u];
    }
    for (var c = ctx.index; c < corners; c += WORKGROUP_SIZE) {
        (*words)[w.tri + c] = (*words)[w.moved + (*words)[w.tri + c]];
    }
    storageBarrier();
}

// The wedge across the seam from `a`, and where it goes when `a` moves to `b`.
// At the end of a seam both sides share one wedge.
fn seam_twin(words: EditWords, w: Workspace, a: u32, b: u32) -> vec2u {
    let place = place_of(words, w, a);
    let first = (*words)[w.wedge_first + place];
    let last = (*words)[w.wedge_first + place + 1u] - 1u;
    let other = first + last - a;
    let link = select(w.next, w.previous, (*words)[w.next + a] == b);
    let next = (*words)[link + other];
    return vec2u(other, select(next, b, next == INVALID));
}

fn moved_link(words: EditWords, w: Workspace, table: u32, wedge: u32) -> u32 {
    let link = (*words)[table + wedge];
    if link == INVALID { return INVALID; }
    let now = (*words)[w.moved + link];
    if now != wedge { return now; }
    // The neighbor merged into this wedge, so continue with its neighbor.
    let further = (*words)[table + link];
    if further == INVALID { return INVALID; }
    return (*words)[w.moved + further];
}

/// Ends job `m` and writes its triangles to the start of its index range, using
/// the original vertex numbers. The rest of the range is left as it was. A job
/// that is still active is reported as `SIMPLIFY_BUDGET`. A refused job leaves
/// `indices` unchanged. Uses no scratch.
public fn finish_simplify(
    jobs: Jobs, indices: EditWords, words: EditWords, reports: Reports, m: u32, ctx: WorkgroupContext,
) {
    if m >= arrayLength(jobs) || m >= arrayLength(reports) { return; }
    let status = broadcast_u32((*reports)[m].status, 0u, ctx);
    if status < SIMPLIFY_ACTIVE || status > SIMPLIFY_BUDGET { return; }
    let job = (*jobs)[m];
    let w = job_workspace(job);
    let state = load_state(words, w, ctx);
    for (var c = ctx.index; c < state.corners; c += WORKGROUP_SIZE) {
        (*indices)[job.first + c] = (*words)[w.source + (*words)[w.tri + c]];
    }
    if ctx.index == 0u && status == SIMPLIFY_ACTIVE { (*reports)[m].status = SIMPLIFY_BUDGET; }
    storageBarrier();
}
