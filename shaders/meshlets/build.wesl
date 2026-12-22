//! Group nearby triangles into meshlets. A meshlet is a small piece of a surface
//! with its own short vertex list, so a renderer can cull and draw it as a unit.
//!
//! One workgroup builds the meshlets of one chunk, which is a run of up to
//! [`CHUNK_TRIANGLES`] triangles in an index list. Meshlets never cross from one
//! chunk to another, so put triangles that lie close together in the same chunk.
//!
//! ### Build a chunk
//!
//! 1. Fill in a [`ChunkJob`] and reserve [`chunk_words`] words for it. They need
//!    no initial value.
//! 2. Call [`begin_chunk`] once.
//! 3. Call [`advance_chunk`] until every triangle is placed. A chunk needs one
//!    step per triangle. A finished chunk ignores further calls.
//! 4. Call [`copy_chunk`] once to write the meshlets to their final place.
//!
//! Every lane calls each function together, in uniform control flow. Each
//! function finishes its own storage writes before it returns. Use ordered
//! dispatches, or make the calls one after another in the same workgroup.

// Provenance: ported from meshopt_buildMeshletsFlex in meshoptimizer's
// src/clusterizer.cpp, MIT. See THIRD_PARTY_NOTICES.
//
// The growth rule is the original's with a cone weight of zero. The differences:
// - The original starts a new meshlet from a short list of candidates it
//   collected along the way, and finds distant triangles with a tree. Here lanes
//   scan the whole chunk for both, which considers every candidate.
// - Distances are compared with a few low bits dropped, and ties go to the
//   lowest triangle number instead of the first one found.
// - A triangle that repeats a vertex counts it once against the vertex limit.
import package::mesh::layout::{EditWords, INVALID};
import package::edit::order::{edit_keys, set_edit_key, sort_edits, edit_item};
import package::geom::triangle_frame::point_supported;
import package::meshlets::layout::{Meshlet, MESHLET_MAX_VERTICES, MESHLET_MAX_TRIANGLES};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::{broadcast_u32, broadcast_vec4u};
import nibe_gpu::collectives::reduce::{reduce_or_u32, reduce_argmin_u32, reduce_min_max_vec3f};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;

/// Most triangles in one chunk.
public const CHUNK_TRIANGLES = 4096u;

/// One run of triangles to split into meshlets.
public struct ChunkJob {
    /// First entry of the chunk in the index list.
    first: u32,
    /// Number of triangles, at most [`CHUNK_TRIANGLES`].
    triangles: u32,
    /// Most vertices in a meshlet, from 3 to 256.
    max_vertices: u32,
    /// Most triangles in a meshlet, from 1 to 256.
    max_triangles: u32,
    /// A meshlet with this many triangles may end early instead of continuing
    /// with a distant piece of the surface. From 1 to `max_triangles`.
    min_triangles: u32,
    /// How distant such a piece must be, as a multiple of the expected radius of
    /// a meshlet. Finite and not negative. Zero never ends a meshlet early.
    split_distance: f32,
    /// First word reserved for this chunk. The words of two chunks must not
    /// overlap. This is not checked.
    words: u32,
    /// Ignored.
    padding: u32,
}

/// The progress or result of one chunk.
public struct ChunkReport {
    /// One of the `CHUNK_` status constants. Zero means the chunk never ran.
    status: u32,
    /// Number of meshlets. Zero until the chunk is done.
    meshlets: u32,
    /// Total length of the vertex lists. Zero until the chunk is done.
    vertices: u32,
    /// Triangles placed so far.
    triangles: u32,
}

/// Some triangles have no meshlet yet.
public const CHUNK_ACTIVE = 1u;
/// Every triangle has a meshlet.
public const CHUNK_DONE = 2u;
/// Refused an index out of range, a position that is not finite or exceeds 2^30
/// in magnitude, or a limit outside its range.
public const CHUNK_BAD_INPUT = 3u;
/// Refused because the chunk has more than [`CHUNK_TRIANGLES`] triangles, or a
/// buffer or the scratch space was too small.
public const CHUNK_RESOURCE = 4u;

alias Points = ptr<storage, array<vec4f>, read>;
alias Jobs = ptr<storage, array<ChunkJob>, read>;
alias Reports = ptr<storage, array<ChunkReport>, read_write>;

const STATE_WORDS = 16u;
const ROW_WORDS = 4u;
const WORDS_PER_TRIANGLE = 29u;

// All lanes share the scan of a vertex with more unplaced corners than this.
// Up to it, one lane scans all the corners of a vertex.
const WIDE_FAN = 64u;

// Marks for a vertex that is not in the current meshlet.
const SEEN = 0xfffffffeu;
const UNSEEN = 0xffffffffu;

// A closed meshlet can lack room for one more triangle, so it has at least
// `max_vertices - 2` vertices, or it reached one of the triangle limits.
fn fewest_triangles(job: ChunkJob) -> u32 {
    return max(1u, min(min(job.min_triangles, job.max_triangles), job.max_vertices / 3u));
}

/// Returns an upper bound on the number of meshlets that a chunk produces, for
/// limits in their valid range.
public fn chunk_meshlet_bound(job: ChunkJob) -> u32 {
    let least = fewest_triangles(job);
    return (job.triangles + least - 1u) / least;
}

/// Returns the words that a chunk needs.
public fn chunk_words(job: ChunkJob) -> u32 {
    return STATE_WORDS + WORDS_PER_TRIANGLE * job.triangles + ROW_WORDS * chunk_meshlet_bound(job);
}

// First word of each table.
struct Tables {
    state: u32,
    // Per corner: its vertex, numbered within the chunk.
    corner: u32,
    // Corners grouped by vertex. Those of placed triangles are taken out.
    fan: u32,
    // Per vertex: its first corner in `fan`, how many are left, its number in the
    // current meshlet or a mark, and its number in the mesh.
    fan_first: u32,
    live: u32,
    slot: u32,
    source: u32,
    // Per triangle: three floats for its center.
    center: u32,
    // Per corner: where it is in `fan`, or `INVALID` once its triangle is placed.
    position: u32,
    // The vertices of the current meshlet that had a wide fan when they joined.
    // Each has more than `WIDE_FAN` corners of its own, so there are fewer of
    // them than triangles.
    wide: u32,
    // The finished vertex lists, triangles and meshlets.
    list: u32,
    packed: u32,
    rows: u32,
}

fn tables_at(base: u32, triangles: u32) -> Tables {
    let corners = 3u * triangles;
    let corner = base + STATE_WORDS;
    let fan_first = corner + 2u * corners;
    let center = fan_first + 4u * corners;
    let position = center + corners;
    let wide = position + corners;
    let list = wide + triangles;
    let packed = list + corners;
    return Tables(
        base, corner, corner + corners,
        fan_first, fan_first + corners, fan_first + 2u * corners, fan_first + 3u * corners,
        center, position, wide, list, packed, packed + triangles,
    );
}

// The meshlet being built. Every lane keeps the same copy.
struct Growth {
    // Triangles placed in the whole chunk.
    placed: u32,
    // Finished meshlets, and where the current one starts.
    meshlets: u32,
    first_vertex: u32,
    first_triangle: u32,
    vertices: u32,
    // Number of entries in the `wide` table.
    wide: u32,
    // Sum of the centers of its triangles.
    sum: vec3f,
    // Where the chunk starts, and the usual radius of a meshlet.
    origin: vec3f,
    radius: f32,
}

fn save_growth(words: EditWords, t: Tables, g: Growth, ctx: WorkgroupContext) {
    if ctx.index == 0u {
        let row = array(
            g.placed, g.meshlets, g.first_vertex, g.first_triangle, g.vertices | (g.wide << 16u),
            bitcast<u32>(g.sum.x), bitcast<u32>(g.sum.y), bitcast<u32>(g.sum.z),
            bitcast<u32>(g.origin.x), bitcast<u32>(g.origin.y), bitcast<u32>(g.origin.z),
            bitcast<u32>(g.radius),
        );
        for (var i = 0u; i < 12u; i++) { (*words)[t.state + i] = row[i]; }
    }
    storageBarrier();
}

fn load_growth(words: EditWords, t: Tables, ctx: WorkgroupContext) -> Growth {
    let a = broadcast_vec4u(state_row(words, t.state), 0u, ctx);
    let b = broadcast_vec4u(state_row(words, t.state + 4u), 0u, ctx);
    let c = broadcast_vec4u(state_row(words, t.state + 8u), 0u, ctx);
    return Growth(
        a.x, a.y, a.z, a.w, b.x & 0xffffu, b.x >> 16u,
        bitcast<vec3f>(b.yzw), bitcast<vec3f>(c.xyz), bitcast<f32>(c.w),
    );
}

fn state_row(words: EditWords, at: u32) -> vec4u {
    return vec4u((*words)[at], (*words)[at + 1u], (*words)[at + 2u], (*words)[at + 3u]);
}

fn range_fits(first: u32, count: u32, length: u32) -> bool {
    return first <= length && count <= length - first;
}

fn limits_valid(job: ChunkJob) -> bool {
    // Compare bits, because compilers may assume that a float is finite.
    let distance_bits = bitcast<u32>(job.split_distance);
    let distance_valid = distance_bits < 0x7f800000u || distance_bits == 0x80000000u;
    return distance_valid && job.max_vertices >= 3u && job.max_vertices <= MESHLET_MAX_VERTICES
        && job.min_triangles >= 1u && job.min_triangles <= job.max_triangles
        && job.max_triangles <= MESHLET_MAX_TRIANGLES;
}

/// Starts chunk `c`. Reads the chunk's part of `indices`, which holds three
/// vertex numbers per triangle, and the first three components of each vertex in
/// `points`. A refused chunk reports the reason, and later calls ignore it.
/// Needs four free scratch words per lane.
public fn begin_chunk(
    jobs: Jobs, points: Points, indices: EditWords, words: EditWords, reports: Reports,
    c: u32, ctx: WorkgroupContext,
) {
    if c >= arrayLength(jobs) || c >= arrayLength(reports) { return; }
    let job = (*jobs)[c];
    let sized = job.triangles <= CHUNK_TRIANGLES
        && range_fits(job.first, 3u * job.triangles, arrayLength(indices));
    let valid = limits_valid(job);
    let roomy = !valid || range_fits(job.words, chunk_words(job), arrayLength(words));
    let shape = broadcast_vec4u(vec4u(u32(sized && roomy), u32(valid), job.triangles, 0u), 0u, ctx);
    if shape.x == 0u {
        report_chunk(reports, c, ChunkReport(CHUNK_RESOURCE, 0u, 0u, 0u), ctx);
        return;
    }
    let triangles = shape.z;
    let corners = 3u * triangles;

    // Check the input before using any index as an address.
    var bad = 0u;
    for (var i = ctx.index; i < corners; i += WORKGROUP_SIZE) {
        let v = (*indices)[job.first + i];
        if v >= arrayLength(points) {
            bad = 1u;
        } else if !point_supported((*points)[v].xyz) {
            bad = 1u;
        }
    }
    let faults = reduce_or_u32(bad, ctx);
    if scratch_max_missing(ctx) != 0u {
        report_chunk(reports, c, ChunkReport(CHUNK_RESOURCE, 0u, 0u, 0u), ctx);
        return;
    }
    if faults != 0u || shape.y == 0u {
        report_chunk(reports, c, ChunkReport(CHUNK_BAD_INPUT, 0u, 0u, 0u), ctx);
        return;
    }

    let t = tables_at(job.words, triangles);
    var low = vec3f(3.4028234e38);
    for (var f = ctx.index; f < triangles; f += WORKGROUP_SIZE) {
        let corner = job.first + 3u * f;
        let sum = (*points)[(*indices)[corner]].xyz + (*points)[(*indices)[corner + 1u]].xyz
            + (*points)[(*indices)[corner + 2u]].xyz;
        let center = sum / 3.0;
        low = min(low, center);
        for (var k = 0u; k < 3u; k++) { (*words)[t.center + 3u * f + k] = bitcast<u32>(center[k]); }
    }
    let bounds = reduce_min_max_vec3f(low, low, ctx);
    if scratch_max_missing(ctx) != 0u {
        report_chunk(reports, c, ChunkReport(CHUNK_RESOURCE, 0u, 0u, 0u), ctx);
        return;
    }
    number_vertices(indices, words, t, job.first, corners, ctx);

    // One lane adds the areas, so that rounding is the same for every lane count.
    var area = 0.0;
    for (var f = 0u; f < select(0u, triangles, ctx.index == 0u); f++) {
        let corner = job.first + 3u * f;
        let a = (*points)[(*indices)[corner]].xyz;
        let b = (*points)[(*indices)[corner + 1u]].xyz;
        area += 0.5 * length(cross(b - a, (*points)[(*indices)[corner + 2u]].xyz - a));
    }
    // A meshlet is roughly a square patch of average triangles.
    let radius = 0.5 * sqrt(area / f32(max(triangles, 1u)) * f32(job.max_triangles));
    save_growth(words, t, Growth(0u, 0u, 0u, 0u, 0u, 0u, vec3f(), bounds.min, radius), ctx);
    let status = select(CHUNK_ACTIVE, CHUNK_DONE, triangles == 0u);
    report_chunk(reports, c, ChunkReport(status, 0u, 0u, 0u), ctx);
}

fn report_chunk(reports: Reports, c: u32, report: ChunkReport, ctx: WorkgroupContext) {
    if ctx.index == 0u { (*reports)[c] = report; }
    storageBarrier();
}

// Collective. Numbers the vertices of the chunk and groups triangles by vertex.
fn number_vertices(
    indices: EditWords, words: EditWords, t: Tables, first: u32, corners: u32, ctx: WorkgroupContext,
) {
    // The sort uses the space of the four vertex tables, which are filled after it.
    let keys = edit_keys(words, t.fan_first, corners, true);
    for (var i = ctx.index; i < corners; i += WORKGROUP_SIZE) {
        set_edit_key(words, keys, i, vec2u(~(*indices)[first + i], ~i));
    }
    storageBarrier();
    let order = sort_edits(words, keys, ctx);
    for (var s = ctx.index; s < corners; s += WORKGROUP_SIZE) { (*words)[t.fan + s] = edit_item(words, order, s); }
    storageBarrier();

    let width = (corners + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
    let begin = min(ctx.index * width, corners);
    let end = min(begin + width, corners);
    var fresh = 0u;
    for (var s = begin; s < end; s++) { fresh += u32(starts_vertex(indices, words, t, first, s)); }
    let scan = inclusive_scan_sum_total(fresh, ctx);
    let vertices = broadcast_u32(scan.total, 0u, ctx);
    var id = scan.through - fresh;
    for (var s = begin; s < end; s++) {
        let corner = (*words)[t.fan + s];
        if starts_vertex(indices, words, t, first, s) {
            id++;
            (*words)[t.fan_first + id - 1u] = s;
            (*words)[t.source + id - 1u] = (*indices)[first + corner];
            (*words)[t.slot + id - 1u] = UNSEEN;
        }
        (*words)[t.corner + corner] = id - 1u;
        (*words)[t.position + corner] = s;
    }
    storageBarrier();
    for (var v = ctx.index; v < vertices; v += WORKGROUP_SIZE) {
        let last = v + 1u == vertices;
        let next = select((*words)[t.fan_first + min(v + 1u, vertices - 1u)], corners, last);
        (*words)[t.live + v] = next - (*words)[t.fan_first + v];
    }
    storageBarrier();
}

fn starts_vertex(indices: EditWords, words: EditWords, t: Tables, first: u32, s: u32) -> bool {
    if s == 0u { return true; }
    return (*indices)[first + (*words)[t.fan + s - 1u]] != (*indices)[first + (*words)[t.fan + s]];
}

/// Places up to `steps` more triangles of chunk `c`. Does nothing if the chunk is
/// done or was refused. Pass the same buffers as to [`begin_chunk`]. `steps` must
/// be the same on every lane. Needs two free scratch words per lane.
public fn advance_chunk(
    jobs: Jobs, words: EditWords, reports: Reports, c: u32, steps: u32, ctx: WorkgroupContext,
) {
    if c >= arrayLength(jobs) || c >= arrayLength(reports) { return; }
    let status = broadcast_u32((*reports)[c].status, 0u, ctx);
    if status != CHUNK_ACTIVE { return; }
    let job = (*jobs)[c];
    let shape = broadcast_vec4u(vec4u(job.triangles, job.max_vertices, job.max_triangles, job.min_triangles), 0u, ctx);

    // Make sure that every later choice can be made.
    _ = reduce_argmin_u32(0u, 0u, ctx);
    if scratch_max_missing(ctx) != 0u {
        report_chunk(reports, c, ChunkReport(CHUNK_RESOURCE, 0u, 0u, 0u), ctx);
        return;
    }
    let t = tables_at(job.words, shape.x);
    var g = load_growth(words, t, ctx);
    for (var step = 0u; step < steps && g.placed < shape.x; step++) {
        let inside = g.placed - g.first_triangle;
        let middle = g.sum / f32(max(inside, 1u));

        // Prefer a triangle that touches the meshlet, then the closest one.
        var found = neighbor(words, t, g, middle, ctx);
        var distant = false;
        if found == INVALID {
            let near = closest(words, t, shape.x, select(middle, g.origin, inside == 0u), ctx);
            found = near.index;
            distant = inside >= shape.w && job.split_distance > 0.0
                && sqrt(bitcast<f32>(near.value)) > g.radius * job.split_distance;
        }
        var pick = describe(words, t, found, ctx);
        if distant || g.vertices + pick.fresh > shape.y || inside >= shape.z {
            // Continue from a better place. That triangle may still fit.
            let seed = next_seed(words, t, shape.x, g.origin, ctx);
            pick = describe(words, t, select(seed, found, seed == INVALID), ctx);
            if distant || g.vertices + pick.fresh > shape.y || inside >= shape.z {
                close_meshlet(words, t, g, ctx);
                g = Growth(
                    g.placed, g.meshlets + 1u, g.first_vertex + g.vertices, g.placed, 0u, 0u,
                    vec3f(), g.origin, g.radius,
                );
                // All its vertices are new again.
                pick = describe(words, t, pick.triangle, ctx);
            }
        }
        place(words, t, g, pick, ctx);
        g.placed++;
        g.vertices += pick.fresh;
        g.wide += pick.wide;
        g.sum += pick.center;
    }

    if g.placed == shape.x {
        close_meshlet(words, t, g, ctx);
        report_chunk(reports, c, ChunkReport(CHUNK_DONE, g.meshlets + 1u, g.first_vertex + g.vertices, g.placed), ctx);
    } else {
        save_growth(words, t, g, ctx);
        report_chunk(reports, c, ChunkReport(CHUNK_ACTIVE, 0u, 0u, g.placed), ctx);
    }
}

fn center_of(words: EditWords, t: Tables, f: u32) -> vec3f {
    let at = t.center + 3u * f;
    return bitcast<vec3f>(vec3u((*words)[at], (*words)[at + 1u], (*words)[at + 2u]));
}

fn squared_distance(a: vec3f, b: vec3f) -> f32 {
    let d = a - b;
    return dot(d, d);
}

struct Choice {
    key: u32,
    triangle: u32,
}

fn better(best: Choice, key: u32, f: u32) -> Choice {
    if key < best.key || (key == best.key && f < best.triangle) { return Choice(key, f); }
    return best;
}

// Collective. The best triangle that shares a vertex with the meshlet.
fn neighbor(words: EditWords, t: Tables, g: Growth, middle: vec3f, ctx: WorkgroupContext) -> u32 {
    var best = Choice(INVALID, INVALID);
    for (var i = ctx.index; i < g.vertices; i += WORKGROUP_SIZE) {
        let v = (*words)[t.list + g.first_vertex + i];
        let live = (*words)[t.live + v];
        if live <= WIDE_FAN { best = scan_fan(words, t, v, live, 0u, 1u, middle, best); }
    }
    // Without this, one lane would scan a wide fan while the others wait. A fan
    // that has become narrow was scanned above.
    for (var i = 0u; i < g.wide; i++) {
        let v = (*words)[t.wide + i];
        let live = (*words)[t.live + v];
        if live > WIDE_FAN { best = scan_fan(words, t, v, live, ctx.index, WORKGROUP_SIZE, middle, best); }
    }
    return reduce_argmin_u32(best.key, best.triangle, ctx).index;
}

// The best of `prior` and the triangles at every `stride`th corner of the vertex,
// from `begin`.
fn scan_fan(
    words: EditWords, t: Tables, v: u32, live: u32, begin: u32, stride: u32, middle: vec3f, prior: Choice,
) -> Choice {
    var best = prior;
    let first = (*words)[t.fan_first + v];
    for (var i = begin; i < live; i += stride) {
        let f = (*words)[t.fan + first + i] / 3u;
        // Rank by priority, then by distance with its last two bits dropped.
        let squared = bitcast<u32>(squared_distance(center_of(words, t, f), middle));
        best = better(best, (priority(words, t, f) << 29u) | (squared >> 2u), f);
    }
    return best;
}

fn is_placed(words: EditWords, t: Tables, f: u32) -> bool {
    return (*words)[t.position + 3u * f] == INVALID;
}

// Lower is better. Triangles that add no vertices come first. Next come those
// that would be expensive to leave behind, because few others use their vertices.
fn priority(words: EditWords, t: Tables, f: u32) -> u32 {
    var fresh = 0u;
    var last = 0u;
    var pairs = 0u;
    for (var k = 0u; k < 3u; k++) {
        let v = (*words)[t.corner + 3u * f + k];
        let live = (*words)[t.live + v];
        fresh += u32((*words)[t.slot + v] >= SEEN);
        last += u32(live == 1u);
        pairs += u32(live == 2u);
    }
    if fresh == 0u { return 0u; }
    if last != 0u { return 1u; }
    return select(2u, 1u, pairs >= 2u) + fresh;
}

struct Nearest {
    index: u32,
    // Bits of the squared distance.
    value: u32,
}

// Collective. The unplaced triangle whose center is closest to `point`.
fn closest(words: EditWords, t: Tables, triangles: u32, point: vec3f, ctx: WorkgroupContext) -> Nearest {
    var best = Choice(INVALID, INVALID);
    for (var f = ctx.index; f < triangles; f += WORKGROUP_SIZE) {
        if is_placed(words, t, f) { continue; }
        best = better(best, bitcast<u32>(squared_distance(center_of(words, t, f), point)), f);
    }
    let r = reduce_argmin_u32(best.key, best.triangle, ctx);
    return Nearest(r.index, r.value);
}

// Collective. Where to continue when the best neighbor does not fit: beside the
// placed triangles, where the fewest unplaced ones remain, then closest to the
// origin. Starting there leaves fewer small gaps to fill later. Counts of 254 or
// more are treated as equal.
fn next_seed(words: EditWords, t: Tables, triangles: u32, origin: vec3f, ctx: WorkgroupContext) -> u32 {
    var best = Choice(INVALID, INVALID);
    for (var f = ctx.index; f < triangles; f += WORKGROUP_SIZE) {
        if is_placed(words, t, f) { continue; }
        var live = 0u;
        var touches = false;
        for (var k = 0u; k < 3u; k++) {
            let v = (*words)[t.corner + 3u * f + k];
            live += (*words)[t.live + v];
            touches |= (*words)[t.slot + v] != UNSEEN;
        }
        if !touches { continue; }
        let squared = bitcast<u32>(squared_distance(center_of(words, t, f), origin));
        best = better(best, (min(live, 254u) << 24u) | (squared >> 7u), f);
    }
    return reduce_argmin_u32(best.key, best.triangle, ctx).index;
}

// A triangle to place, the same on every lane.
struct Pick {
    triangle: u32,
    // Different vertices that it adds to the meshlet, and how many have wide fans.
    fresh: u32,
    wide: u32,
    center: vec3f,
}

fn describe(words: EditWords, t: Tables, f: u32, ctx: WorkgroupContext) -> Pick {
    let a = (*words)[t.corner + 3u * f];
    let b = (*words)[t.corner + 3u * f + 1u];
    let c = (*words)[t.corner + 3u * f + 2u];
    let slots = vec3u((*words)[t.slot + a], (*words)[t.slot + b], (*words)[t.slot + c]);
    let live = vec3u((*words)[t.live + a], (*words)[t.live + b], (*words)[t.live + c]);
    let fresh = (slots >= vec3u(SEEN)) & vec3<bool>(true, b != a, c != a && c != b);
    let wide = fresh & (live > vec3u(WIDE_FAN));
    let counts = dot(vec3u(fresh), vec3u(1u)) | (dot(vec3u(wide), vec3u(1u)) << 2u);
    let row = broadcast_vec4u(vec4u(counts, bitcast<vec3u>(center_of(words, t, f))), 0u, ctx);
    return Pick(f, row.x & 3u, row.x >> 2u, bitcast<vec3f>(row.yzw));
}

// Collective. Records the meshlet and frees its vertices for the next one.
fn close_meshlet(words: EditWords, t: Tables, g: Growth, ctx: WorkgroupContext) {
    // Other lanes may have just read what this overwrites.
    storageBarrier();
    for (var i = ctx.index; i < g.vertices; i += WORKGROUP_SIZE) {
        (*words)[t.slot + (*words)[t.list + g.first_vertex + i]] = SEEN;
    }
    if ctx.index == 0u {
        let row = t.rows + ROW_WORDS * g.meshlets;
        (*words)[row] = g.first_vertex;
        (*words)[row + 1u] = g.vertices;
        (*words)[row + 2u] = g.first_triangle;
        (*words)[row + 3u] = g.placed - g.first_triangle;
    }
    storageBarrier();
}

// Collective. Adds the triangle to the meshlet and takes it out of the fans.
fn place(words: EditWords, t: Tables, g: Growth, pick: Pick, ctx: WorkgroupContext) {
    // Other lanes may have just read what this overwrites.
    storageBarrier();
    if ctx.index == 0u {
        var count = g.vertices;
        var wide = g.wide;
        var packed = 0u;
        for (var k = 0u; k < 3u; k++) {
            let corner = 3u * pick.triangle + k;
            let v = (*words)[t.corner + corner];
            let live = (*words)[t.live + v];
            if (*words)[t.slot + v] >= SEEN {
                (*words)[t.slot + v] = count;
                (*words)[t.list + g.first_vertex + count] = v;
                count++;
                if live > WIDE_FAN {
                    (*words)[t.wide + wide] = v;
                    wide++;
                }
            }
            packed |= (*words)[t.slot + v] << (8u * k);

            // Fill the gap in the fan with its last corner.
            let gap = (*words)[t.position + corner];
            let moved = (*words)[t.fan + (*words)[t.fan_first + v] + live - 1u];
            (*words)[t.fan + gap] = moved;
            (*words)[t.position + moved] = gap;
            (*words)[t.position + corner] = INVALID;
            (*words)[t.live + v] = live - 1u;
        }
        (*words)[t.packed + g.placed] = packed;
    }
    storageBarrier();
}

/// Copies the finished meshlets of chunk `c` to their final place. `first` holds
/// the number of meshlets, vertices and triangles that come before this chunk.
/// Writes one row per meshlet, one mesh vertex number per entry of a vertex list,
/// and one word per triangle. Does nothing unless the chunk is done and the
/// output has room. Two chunks must not write to the same place. Uses no scratch.
public fn copy_chunk(
    jobs: Jobs, words: EditWords, reports: Reports, c: u32, first: vec3u,
    meshlets: ptr<storage, array<Meshlet>, read_write>, vertices: EditWords, triangles: EditWords,
    ctx: WorkgroupContext,
) {
    if c >= arrayLength(jobs) || c >= arrayLength(reports) { return; }
    var r = (*reports)[c];
    let fits = range_fits(first.x, r.meshlets, arrayLength(meshlets))
        && range_fits(first.y, r.vertices, arrayLength(vertices))
        && range_fits(first.z, r.triangles, arrayLength(triangles));
    if r.status != CHUNK_DONE || !fits { r = ChunkReport(); }
    let t = tables_at((*jobs)[c].words, (*jobs)[c].triangles);
    for (var i = ctx.index; i < r.meshlets; i += WORKGROUP_SIZE) {
        let row = state_row(words, t.rows + ROW_WORDS * i);
        (*meshlets)[first.x + i] = Meshlet(first.y + row.x, row.y, first.z + row.z, row.w, INVALID, INVALID);
    }
    for (var i = ctx.index; i < r.vertices; i += WORKGROUP_SIZE) {
        (*vertices)[first.y + i] = (*words)[t.source + (*words)[t.list + i]];
    }
    for (var i = ctx.index; i < r.triangles; i += WORKGROUP_SIZE) {
        (*triangles)[first.z + i] = (*words)[t.packed + i];
    }
    storageBarrier();
}
