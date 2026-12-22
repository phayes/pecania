//! Split nearby triangles into meshlets that a renderer can draw or skip as a unit.
//! Each workgroup handles one chunk of up to [`CHUNK_TRIANGLES`] consecutive triangles.
//! Meshlets cannot cross chunk boundaries, so put nearby triangles in the same chunk.
//!
//! ### Build a chunk
//!
//! 1. Prepare a [`ChunkJob`] and reserve [`chunk_words`] uninitialized words.
//! 2. Call [`begin_chunk`] once and check the report for refusal.
//! 3. Call [`advance_chunk`] for one step per triangle, in as many calls as needed.
//! 4. Once the report says [`CHUNK_DONE`], call [`copy_chunk`] to write the output.
//!
//! Every lane must call each stage in uniform control flow. Order earlier storage
//! writes before the first call. Use ordered dispatches or consecutive calls in the
//! same workgroup. Each stage synchronizes its own storage writes before returning.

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
import nibe_gpu::collectives::reduce::{reduce_or_u32, reduce_min_max_vec3f};
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;

/// Maximum number of triangles per chunk.
public const CHUNK_TRIANGLES = 4096u;

/// One run of triangles to split into meshlets.
public struct ChunkJob {
    /// Offset into the index list, in u32 indices.
    first: u32,
    /// Number of triangles, at most [`CHUNK_TRIANGLES`].
    triangles: u32,
    /// Vertex limit per meshlet, from 3 to 256.
    max_vertices: u32,
    /// Triangle limit per meshlet, from 1 to 256.
    max_triangles: u32,
    /// Minimum triangle count for a distance-based split, from 1 to `max_triangles`.
    /// The vertex limit can still close a smaller meshlet.
    min_triangles: u32,
    /// Distance at which to start a new meshlet when no triangle shares a vertex.
    /// Measured in estimated meshlet radii. Use a finite nonnegative value. Zero
    /// disables distance-based splits.
    split_distance: f32,
    /// First reserved storage word. Give each chunk a disjoint range. Overlap is
    /// unchecked.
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
    /// Total vertex list entries, counting shared vertices once per list. Zero until
    /// completion.
    vertices: u32,
    /// Triangles placed so far.
    triangles: u32,
}

/// Some triangles have no meshlet yet.
public const CHUNK_ACTIVE = 1u;
/// Every triangle has a meshlet.
public const CHUNK_DONE = 2u;
/// An index was out of range, a position component was nonfinite or exceeded 2^30 in
/// magnitude, or a meshlet option was invalid.
public const CHUNK_BAD_INPUT = 3u;
/// The chunk exceeded [`CHUNK_TRIANGLES`], its indices or workspace did not fit, or the
/// workgroup recorded a scratch shortage.
public const CHUNK_RESOURCE = 4u;

alias Points = ptr<storage, array<vec4f>, read>;
alias Jobs = ptr<storage, array<ChunkJob>, read>;
alias Reports = ptr<storage, array<ChunkReport>, read_write>;

const STATE_WORDS = 16u;
const ROW_WORDS = 4u;
const WORDS_PER_TRIANGLE = 29u;

// Above this many unplaced corners at a vertex, split the search across lanes.
const WIDE_FAN = 64u;

// Marks for a vertex that is not in the current meshlet.
const SEEN = 0xfffffffeu;
const UNSEEN = 0xffffffffu;

// Except for the final meshlet, closing requires a triangle limit or at least
// `max_vertices - 2` vertices. Each triangle contributes at most three vertices.
fn fewest_triangles(job: ChunkJob) -> u32 {
    return max(1u, min(min(job.min_triangles, job.max_triangles), job.max_vertices / 3u));
}

/// Returns an upper bound on the number of meshlets that a chunk produces, for
/// limits in their valid range.
public fn chunk_meshlet_bound(job: ChunkJob) -> u32 {
    let least = fewest_triangles(job);
    return (job.triangles + least - 1u) / least;
}

/// Returns the number of temporary u32 storage words to reserve for this chunk.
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
    // Per vertex, store the start and remaining count in `fan`, the local index or
    // marker, and the original mesh index.
    fan_first: u32,
    live: u32,
    slot: u32,
    source: u32,
    // Per triangle: three floats for its center.
    center: u32,
    // Per corner: where it is in `fan`, or `INVALID` once its triangle is placed.
    position: u32,
    // Vertices with more than `WIDE_FAN` corners when added to this meshlet. Their
    // corner sets are disjoint, so fewer than one entry per triangle suffices.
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

/// Validates and initializes chunk `c`. Supply three mesh indices per triangle and one
/// `vec4f` per vertex. Only `xyz` is read. Provide a job and report row at `c`. A
/// missing row skips the call. Empty chunks finish immediately. Later stages skip
/// chunks refused with [`CHUNK_BAD_INPUT`] or [`CHUNK_RESOURCE`].
///
/// Every lane must call in uniform control flow with the same chunk. Reserve four free
/// scratch words per lane. Order earlier storage writes before calling. The function
/// synchronizes workgroup scratch and ends its writes with a storage barrier.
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

    // Reuse the packed triangle buffer for areas. Sum in triangle order on lane zero to
    // keep rounding independent of the lane count.
    for (var f = ctx.index; f < triangles; f += WORKGROUP_SIZE) {
        let corner = job.first + 3u * f;
        let a = (*points)[(*indices)[corner]].xyz;
        let b = (*points)[(*indices)[corner + 1u]].xyz;
        let double = length(cross(b - a, (*points)[(*indices)[corner + 2u]].xyz - a));
        (*words)[t.packed + f] = bitcast<u32>(0.5 * double);
    }
    storageBarrier();
    var area = 0.0;
    for (var f = 0u; f < select(0u, triangles, ctx.index == 0u); f++) {
        area += bitcast<f32>((*words)[t.packed + f]);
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

/// Places up to `steps` more triangles in chunk `c`. Completed and refused chunks stay
/// unchanged. Reuse the jobs, workspace and reports from [`begin_chunk`].
///
/// Every lane must call in uniform control flow with the same chunk and step count.
/// Uses no scratch. Workgroup barriers coordinate choices and storage barriers finish
/// the writes. No extra barrier is needed between stages in the same workgroup.
public fn advance_chunk(
    jobs: Jobs, words: EditWords, reports: Reports, c: u32, steps: u32, ctx: WorkgroupContext,
) {
    if c >= arrayLength(jobs) || c >= arrayLength(reports) { return; }
    let status = broadcast_u32((*reports)[c].status, 0u, ctx);
    if status != CHUNK_ACTIVE { return; }
    let job = (*jobs)[c];
    let shape = broadcast_vec4u(vec4u(job.triangles, job.max_vertices, job.max_triangles, job.min_triangles), 0u, ctx);

    let t = tables_at(job.words, shape.x);
    var g = load_growth(words, t, ctx);
    for (var step = 0u; step < steps && g.placed < shape.x; step++) {
        let inside = g.placed - g.first_triangle;
        let middle = g.sum / f32(max(inside, 1u));

        // Try a neighbor first. Lane zero can place it immediately if it fits.
        compete(neighbor(words, t, g, middle, ctx));
        storageBarrier();
        if ctx.index == 0u {
            var next = Turn(Pick(winner().triangle, 0u, 0u, vec3f()), 0u);
            if next.pick.triangle != INVALID {
                next.pick = look_at(words, t, next.pick.triangle);
                if g.vertices + next.pick.fresh <= shape.y && inside < shape.z {
                    place(words, t, g, next.pick);
                    next.placed = 1u;
                }
            }
            turn = next;
        }
        storageBarrier();
        let taken = workgroupUniformLoad(&turn);
        if taken.placed != 0u {
            g = grown(g, taken.pick);
            continue;
        }

        // If no triangle touches the meshlet, search by distance.
        var pick = taken.pick;
        var distant = false;
        if pick.triangle == INVALID {
            let near = closest(words, t, shape.x, select(middle, g.origin, inside == 0u), ctx);
            pick = describe(words, t, near.triangle, ctx);
            distant = inside >= shape.w && job.split_distance > 0.0
                && sqrt(bitcast<f32>(near.key)) > g.radius * job.split_distance;
        }
        if distant || g.vertices + pick.fresh > shape.y || inside >= shape.z {
            // Try another starting triangle before closing this meshlet.
            let seed = next_seed(words, t, shape.x, g.origin, ctx);
            pick = describe(words, t, select(seed, pick.triangle, seed == INVALID), ctx);
            if distant || g.vertices + pick.fresh > shape.y || inside >= shape.z {
                close_meshlet(words, t, g, ctx);
                g = Growth(
                    g.placed, g.meshlets + 1u, g.first_vertex + g.vertices, g.placed, 0u, 0u,
                    vec3f(), g.origin, g.radius,
                );
                // Recount vertices against the empty meshlet.
                pick = describe(words, t, pick.triangle, ctx);
            }
        }
        // Wait for all lanes to finish reading the tables before placement.
        storageBarrier();
        if ctx.index == 0u { place(words, t, g, pick); }
        storageBarrier();
        g = grown(g, pick);
    }

    if g.placed == shape.x {
        close_meshlet(words, t, g, ctx);
        report_chunk(reports, c, ChunkReport(CHUNK_DONE, g.meshlets + 1u, g.first_vertex + g.vertices, g.placed), ctx);
    } else {
        save_growth(words, t, g, ctx);
        report_chunk(reports, c, ChunkReport(CHUNK_ACTIVE, 0u, 0u, g.placed), ctx);
    }
}

// The meshlet after it gains a triangle.
fn grown(before: Growth, pick: Pick) -> Growth {
    var g = before;
    g.placed++;
    g.vertices += pick.fresh;
    g.wide += pick.wide;
    g.sum += pick.center;
    return g;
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

// Invert keys and triangle indices so atomic maximum selects the smallest value. Zero
// then represents `INVALID` between rounds.
var<workgroup> top_key: atomic<u32>;
var<workgroup> top_triangle: atomic<u32>;
var<workgroup> elected: Choice;

// Collective. Select the lowest key, breaking ties by triangle index. One lane must
// call `winner` to clear both atomics before the next round.
fn compete(mine: Choice) {
    atomicMax(&top_key, ~mine.key);
    workgroupBarrier();
    if atomicLoad(&top_key) == ~mine.key { atomicMax(&top_triangle, ~mine.triangle); }
    workgroupBarrier();
}

fn winner() -> Choice {
    let best = Choice(~atomicLoad(&top_key), ~atomicLoad(&top_triangle));
    atomicStore(&top_key, 0u);
    atomicStore(&top_triangle, 0u);
    return best;
}

// Collective. Returns the winner to every lane.
fn elect(mine: Choice, ctx: WorkgroupContext) -> Choice {
    compete(mine);
    if ctx.index == 0u { elected = winner(); }
    return workgroupUniformLoad(&elected);
}

// This lane's best triangle that shares a vertex with the meshlet.
fn neighbor(words: EditWords, t: Tables, g: Growth, middle: vec3f, ctx: WorkgroupContext) -> Choice {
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
    return best;
}

// The best of `prior` and the triangles at every `stride`th corner of the vertex,
// from `begin`.
fn scan_fan(
    words: EditWords, t: Tables, v: u32, live: u32, begin: u32, stride: u32, middle: vec3f, prior: Choice,
) -> Choice {
    var best = prior;
    if begin >= live { return best; }
    let first = t.fan + (*words)[t.fan_first + v];

    // Process four triangles together to overlap dependent storage reads.
    for (var i = begin; i < live; i += 4u * stride) {
        // Repeat the final triangle to fill an incomplete batch without changing the
        // best choice.
        let f = four(words, first + min(vec4u(i) + vec4u(0u, 1u, 2u, 3u) * stride, vec4u(live - 1u))) / 3u;
        let corner = t.corner + 3u * f;
        let a = four(words, corner);
        let b = four(words, corner + 1u);
        let c = four(words, corner + 2u);
        let center = t.center + 3u * f;
        let x = bitcast<vec4f>(four(words, center)) - middle.x;
        let y = bitcast<vec4f>(four(words, center + 1u)) - middle.y;
        let z = bitcast<vec4f>(four(words, center + 2u)) - middle.z;
        let ranks = priority(
            four(words, t.live + a), four(words, t.live + b), four(words, t.live + c),
            four(words, t.slot + a), four(words, t.slot + b), four(words, t.slot + c),
        );
        // Rank by priority, then by distance with its last two bits dropped.
        let keys = (ranks << vec4u(29u)) | (bitcast<vec4u>(x * x + y * y + z * z) >> vec4u(2u));
        best = better(better(best, keys.x, f.x), keys.y, f.y);
        best = better(better(best, keys.z, f.z), keys.w, f.w);
    }
    return best;
}

fn four(words: EditWords, at: vec4u) -> vec4u {
    return vec4u((*words)[at.x], (*words)[at.y], (*words)[at.z], (*words)[at.w]);
}

fn corners_of(words: EditWords, t: Tables, f: u32) -> vec3u {
    let at = t.corner + 3u * f;
    return vec3u((*words)[at], (*words)[at + 1u], (*words)[at + 2u]);
}

fn is_placed(words: EditWords, t: Tables, f: u32) -> bool {
    return (*words)[t.position + 3u * f] == INVALID;
}

// Lower scores win. Prefer triangles that reuse all vertices, then those with few
// remaining neighbors. Each argument holds data for one corner across four triangles.
fn priority(live_a: vec4u, live_b: vec4u, live_c: vec4u, slot_a: vec4u, slot_b: vec4u, slot_c: vec4u) -> vec4u {
    let seen = vec4u(SEEN);
    let fresh = vec4u(slot_a >= seen) + vec4u(slot_b >= seen) + vec4u(slot_c >= seen);
    let two = vec4u(2u);
    let pairs = vec4u(live_a == two) + vec4u(live_b == two) + vec4u(live_c == two);
    let one = vec4u(1u);
    let last = (live_a == one) | (live_b == one) | (live_c == one);
    let ranks = select(select(two, one, pairs >= two) + fresh, one, last);
    return select(ranks, vec4u(0u), fresh == vec4u(0u));
}

// Collective. The unplaced triangle whose center is closest to `point`. The key
// holds the bits of the squared distance.
fn closest(words: EditWords, t: Tables, triangles: u32, point: vec3f, ctx: WorkgroupContext) -> Choice {
    var best = Choice(INVALID, INVALID);
    for (var f = ctx.index; f < triangles; f += WORKGROUP_SIZE) {
        if is_placed(words, t, f) { continue; }
        best = better(best, bitcast<u32>(squared_distance(center_of(words, t, f), point)), f);
    }
    return elect(best, ctx);
}

// Collective. Choose a new starting triangle along the placed region. Prefer fewer
// remaining neighbors, then shorter distance to the origin. Counts of 254 and above
// tie.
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
    return elect(best, ctx).triangle;
}

// A triangle to place.
struct Pick {
    triangle: u32,
    // Different vertices that it adds to the meshlet, and how many have wide fans.
    fresh: u32,
    wide: u32,
    center: vec3f,
}

struct Turn {
    pick: Pick,
    // One if lane 0 already placed it.
    placed: u32,
}

var<workgroup> turn: Turn;

// Collective. Gives every lane the same description of the triangle.
fn describe(words: EditWords, t: Tables, f: u32, ctx: WorkgroupContext) -> Pick {
    if ctx.index == 0u { turn = Turn(look_at(words, t, f), 0u); }
    return workgroupUniformLoad(&turn).pick;
}

fn look_at(words: EditWords, t: Tables, f: u32) -> Pick {
    let v = corners_of(words, t, f);
    let slots = vec3u((*words)[t.slot + v.x], (*words)[t.slot + v.y], (*words)[t.slot + v.z]);
    let live = vec3u((*words)[t.live + v.x], (*words)[t.live + v.y], (*words)[t.live + v.z]);
    let fresh = (slots >= vec3u(SEEN)) & vec3<bool>(true, v.y != v.x, v.z != v.x && v.z != v.y);
    let wide = fresh & (live > vec3u(WIDE_FAN));
    return Pick(f, dot(vec3u(fresh), vec3u(1u)), dot(vec3u(wide), vec3u(1u)), center_of(words, t, f));
}

// Collective. Records the meshlet and frees its vertices for the next one.
fn close_meshlet(words: EditWords, t: Tables, g: Growth, ctx: WorkgroupContext) {
    // Finish outstanding reads before changing the vertex marks.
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

// Adds the triangle to the meshlet and takes it out of the fans. Only one lane may
// call this, while no other lane uses the tables.
fn place(words: EditWords, t: Tables, g: Growth, pick: Pick) {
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

/// Copies completed chunk `c` into the output buffers. Pass the preceding counts of
/// meshlet rows, vertex entries and packed triangles as `first.xyz`, respectively. Each
/// vertex entry holds one mesh index and each triangle occupies one word. Give chunks
/// disjoint output ranges. Nothing is written unless the chunk is done and all three
/// ranges fit.
///
/// Every lane must call in uniform control flow with the same arguments. Uses no
/// scratch. Order any externally written offsets before calling. A storage barrier
/// completes the output writes before return.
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
