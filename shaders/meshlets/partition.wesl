//! Collect meshlets that lie side by side into groups. Simplifying a group as one
//! surface can remove the edges between its meshlets, so a good group has long
//! shared edges inside and a short border around it.
//!
//! One workgroup handles one window, which is a run of up to [`WINDOW_MESHLETS`]
//! meshlets in a list. Groups never cross from one window to another, so put
//! meshlets that lie close together in the same window.
//!
//! ### Find shared positions first
//!
//! [`group_meshlets`] needs to know which meshlets meet at each position. Give
//! every entry of the vertex lists the number of its position, sort the entries
//! by that number with a stable sort, and store the result with [`write_link`].

// Provenance: ported from meshopt_partitionClusters in meshoptimizer's
// src/partition.cpp, MIT. See THIRD_PARTY_NOTICES.
//
// The smallest group merges with the neighbor that has the best score, until it
// is large enough. The differences:
// - Lanes find the smallest group and the best neighbor by looking at all of
//   them. The original keeps a heap and a table of neighbors.
// - Ties go to the lowest meshlet number.
// - At the end, small groups may merge with any group of the window. The
//   original looks only at groups in the same leaf of a tree.
// - Where a position has many entries in the sorted list, each entry sees only the
//   nearest ones. These may all belong to one meshlet that has many vertices there,
//   such as the tip of a cone with split normals. The work for one entry then has a
//   fixed limit. Locks do not depend on this.
import package::mesh::layout::{ClaimWords, EditWords, INVALID};
import package::meshlets::bounds::MeshletBounds;
import package::meshlets::layout::Meshlet;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::broadcast::{broadcast_u32, broadcast_vec4u};
import nibe_gpu::collectives::reduce::reduce_argmin_u32;
import nibe_gpu::geom::sphere::sphere_merge;

/// Most meshlets in one window.
public const WINDOW_MESHLETS = 512u;

/// One run of meshlets to group.
public struct WindowJob {
    /// First meshlet of the window.
    first: u32,
    /// Number of meshlets, at most [`WINDOW_MESHLETS`].
    meshlets: u32,
    /// A group with this many meshlets stops growing. From 1 to 512. A group can end
    /// up a third larger than this, and smaller where nothing fits.
    goal: u32,
    /// First ordinary word reserved for this window. See [`window_words`].
    words: u32,
    /// First atomic word reserved for this window, one per meshlet.
    tally: u32,
}

const WORDS_PER_MESHLET = 8u;
// How many list entries on each side of an entry count as its neighbors.
const REACH = 16u;
const FIRST_IN_RUN = 0x80000000u;

/// Returns the ordinary words that a window needs. They need no initial value.
public fn window_words(meshlets: u32) -> u32 {
    return WORDS_PER_MESHLET * meshlets;
}

/// Records entry `slot` of the sorted list. `entry` is the vertex list entry in
/// that slot and `owner` is its meshlet, below 2^31. `first` says whether it is
/// the first slot with its position. `links` needs two words per entry. Lanes may
/// call this independently for different slots.
public fn write_link(links: EditWords, entries: u32, slot: u32, entry: u32, owner: u32, first: bool) {
    (*links)[entry] = slot;
    (*links)[entries + slot] = owner | select(0u, FIRST_IN_RUN, first);
}

/// Returns the meshlet in a slot of the sorted list.
public fn link_owner(links: ptr<storage, array<u32>, read>, slot: u32) -> u32 {
    return (*links)[arrayLength(links) / 2u + slot] & ~FIRST_IN_RUN;
}

/// Returns whether a slot is the first one with its position.
public fn link_starts(links: ptr<storage, array<u32>, read>, slot: u32) -> bool {
    return ((*links)[arrayLength(links) / 2u + slot] & FIRST_IN_RUN) != 0u;
}

// First word of each table, with one entry per meshlet of the window. A group is
// known by one of its members, its root. `size` is zero for the others.
struct Tables {
    // The root of a group that can still grow or be merged, or `INVALID`.
    root: u32,
    // The next member of the same group, or `INVALID`.
    next: u32,
    size: u32,
    // About how many different positions the group has.
    vertices: u32,
    sphere: u32,
}

fn tables_at(job: WindowJob) -> Tables {
    let n = job.meshlets;
    return Tables(job.words, job.words + n, job.words + 2u * n, job.words + 3u * n, job.words + 4u * n);
}

fn sphere_at(words: EditWords, t: Tables, m: u32) -> vec4f {
    let at = t.sphere + 4u * m;
    return bitcast<vec4f>(vec4u((*words)[at], (*words)[at + 1u], (*words)[at + 2u], (*words)[at + 3u]));
}

fn set_sphere(words: EditWords, t: Tables, m: u32, sphere: vec4f) {
    for (var k = 0u; k < 4u; k++) { (*words)[t.sphere + 4u * m + k] = bitcast<u32>(sphere[k]); }
}

/// Splits one window into groups. For each of its meshlets, writes the number of
/// one meshlet of the same group to `groups`, the same for the whole group.
/// Returns whether it succeeded. On failure it writes nothing to `groups`.
///
/// `bounds` has one row per meshlet, of which only the sphere is used. `links`
/// must hold exactly two words per vertex list entry, as [`write_link`] stores
/// them. The vertex lists of `meshlets` must lie within those entries, and every
/// owner must be a meshlet number. The reserved words of two windows must not
/// overlap. These rules are not checked.
///
/// Every lane calls this together, in uniform control flow, with the same job. It
/// finishes its own storage writes before it returns.
/// Fails if a buffer is too small, the window has too many meshlets or the goal is
/// out of range, or if fewer than two scratch words per lane are free.
public fn group_meshlets(
    job: WindowJob, meshlets: ptr<storage, array<Meshlet>, read>, bounds: ptr<storage, array<MeshletBounds>, read>,
    links: ptr<storage, array<u32>, read>, words: EditWords, tally: ClaimWords, groups: EditWords,
    ctx: WorkgroupContext,
) -> bool {
    let n = job.meshlets;
    let valid = n <= WINDOW_MESHLETS && job.goal != 0u && job.goal <= WINDOW_MESHLETS
        && range_fits(job.first, n, min(arrayLength(meshlets), min(arrayLength(bounds), arrayLength(groups))))
        && range_fits(job.words, window_words(n), arrayLength(words))
        && range_fits(job.tally, n, arrayLength(tally));
    if broadcast_u32(u32(valid), 0u, ctx) == 0u { return false; }
    _ = reduce_argmin_u32(0u, 0u, ctx);
    if scratch_max_missing(ctx) != 0u { return false; }

    let t = tables_at(job);
    for (var m = ctx.index; m < n; m += WORKGROUP_SIZE) {
        (*words)[t.root + m] = m;
        (*words)[t.next + m] = INVALID;
        (*words)[t.size + m] = 1u;
        (*words)[t.vertices + m] = max(count_positions((*meshlets)[job.first + m], links), 1u);
        set_sphere(words, t, m, (*bounds)[job.first + m].sphere);
    }
    storageBarrier();

    // Every step merges two groups or closes one, so this many are enough.
    let count = broadcast_u32(n, 0u, ctx);
    let limit = broadcast_u32(job.goal, 0u, ctx);
    let most = limit + limit / 3u;
    for (var step = 0u; step < 2u * count; step++) {
        let id = smallest_group(words, t, count, ctx);
        if id == INVALID { break; }
        let size = broadcast_u32((*words)[t.size + id], 0u, ctx);
        var other = INVALID;
        if size < limit { other = best_neighbor(job, meshlets, links, words, tally, t, id, most, ctx); }
        merge_neighbor(job, words, tally, t, id, other, ctx);
    }
    merge_leftovers(words, t, count, limit, most, ctx);

    // Name each group after its root.
    for (var root = ctx.index; root < n; root += WORKGROUP_SIZE) {
        if (*words)[t.size + root] == 0u { continue; }
        for (var m = root; m != INVALID; m = (*words)[t.next + m]) { (*groups)[job.first + m] = job.first + root; }
    }
    storageBarrier();
    return true;
}

fn range_fits(first: u32, count: u32, length: u32) -> bool {
    return first <= length && count <= length - first;
}

// Several vertices can share one position, for example along a UV seam.
fn count_positions(meshlet: Meshlet, links: ptr<storage, array<u32>, read>) -> u32 {
    var count = 0u;
    for (var i = 0u; i < meshlet.vertex_count; i++) {
        count += u32(leads(links, (*links)[meshlet.first_vertex + i]));
    }
    return count;
}

// Collective. The group with the fewest positions that can still grow.
fn smallest_group(words: EditWords, t: Tables, n: u32, ctx: WorkgroupContext) -> u32 {
    var best = vec2u(INVALID);
    for (var m = ctx.index; m < n; m += WORKGROUP_SIZE) {
        if (*words)[t.root + m] != m { continue; }
        let vertices = (*words)[t.vertices + m];
        if vertices < best.x { best = vec2u(vertices, m); }
    }
    return reduce_argmin_u32(best.x, best.y, ctx).index;
}

// Collective. The neighbor of group `id` that fits and has the best score, or
// `INVALID`. Leaves the number of shared positions of each group in `tally`.
fn best_neighbor(
    job: WindowJob, meshlets: ptr<storage, array<Meshlet>, read>, links: ptr<storage, array<u32>, read>,
    words: EditWords, tally: ClaimWords, t: Tables, id: u32, most: u32, ctx: WorkgroupContext,
) -> u32 {
    for (var m = ctx.index; m < job.meshlets; m += WORKGROUP_SIZE) { atomicStore(&(*tally)[job.tally + m], 0u); }
    storageBarrier();
    for (var member = id; member != INVALID; member = (*words)[t.next + member]) {
        let m = job.first + member;
        let first = (*meshlets)[m].first_vertex;
        let count = (*meshlets)[m].vertex_count;
        for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
            count_shared(job, links, words, tally, t, id, m, (*links)[first + i]);
        }
    }
    storageBarrier();

    let size = (*words)[t.size + id];
    let sphere = sphere_at(words, t, id);
    let rate = inverseSqrt(f32((*words)[t.vertices + id]));
    var best = vec2u(INVALID);
    for (var m = ctx.index; m < job.meshlets; m += WORKGROUP_SIZE) {
        let meeting = atomicLoad(&(*tally)[job.tally + m]);
        if meeting == 0u || size + (*words)[t.size + m] > most { continue; }
        // Compare with the length of border to expect, and prefer close groups.
        let edges = f32(meeting) * (rate + inverseSqrt(f32((*words)[t.vertices + m])));
        let score = edges * (1.0 + 0.4 * closeness(sphere, sphere_at(words, t, m)));
        let key = ~bitcast<u32>(score);
        if key < best.x { best = vec2u(key, m); }
    }
    return reduce_argmin_u32(best.x, best.y, ctx).index;
}

// Adds one to every other group that has a meshlet at the position of this slot.
fn count_shared(
    job: WindowJob, links: ptr<storage, array<u32>, read>, words: EditWords, tally: ClaimWords,
    t: Tables, id: u32, m: u32, slot: u32,
) {
    // A meshlet can have several vertices at one position. Count it once.
    if !leads(links, slot) { return; }
    var at = slot;
    for (var k = 0u; k < REACH && !link_starts(links, at); k++) {
        at--;
        if leads(links, at) { add_shared(job, words, tally, t, id, link_owner(links, at)); }
    }
    at = slot + 1u;
    for (var k = 0u; k < REACH && at < arrayLength(links) / 2u; k++) {
        if link_starts(links, at) { break; }
        if leads(links, at) { add_shared(job, words, tally, t, id, link_owner(links, at)); }
        at++;
    }
}

// Is this the first slot with its position and meshlet?
fn leads(links: ptr<storage, array<u32>, read>, slot: u32) -> bool {
    if link_starts(links, slot) { return true; }
    return link_owner(links, slot - 1u) != link_owner(links, slot);
}

fn add_shared(job: WindowJob, words: EditWords, tally: ClaimWords, t: Tables, id: u32, owner: u32) {
    if owner < job.first || owner - job.first >= job.meshlets { return; }
    let root = (*words)[t.root + owner - job.first];
    if root != INVALID && root != id { atomicAdd(&(*tally)[job.tally + root], 1u); }
}

// How little a sphere has to grow to hold another one, from 0 to 1.
fn closeness(a: vec4f, b: vec4f) -> f32 {
    let both = sphere_merge(a.xyz, a.w, b.xyz, b.w).w;
    return select(0.0, a.w / both, both > 0.0);
}

// Collective. Adds group `other` to group `id`. Closes `id` if there is none.
fn merge_neighbor(
    job: WindowJob, words: EditWords, tally: ClaimWords, t: Tables, id: u32, other: u32, ctx: WorkgroupContext,
) {
    storageBarrier();
    if ctx.index == 0u {
        if other == INVALID {
            for (var m = id; m != INVALID; m = (*words)[t.next + m]) { (*words)[t.root + m] = INVALID; }
        } else {
            for (var m = other; m != INVALID; m = (*words)[t.next + m]) { (*words)[t.root + m] = id; }
            // Vertices on the common edge were counted twice.
            let vertices = (*words)[t.vertices + id] + (*words)[t.vertices + other];
            let meeting = atomicLoad(&(*tally)[job.tally + other]);
            (*words)[t.vertices + id] = select(1u, vertices - meeting, vertices > meeting);
            append(words, t, id, other);
        }
    }
    storageBarrier();
}

// Puts the members of group `b` at the end of group `a`.
fn append(words: EditWords, t: Tables, a: u32, b: u32) {
    var tail = a;
    while (*words)[t.next + tail] != INVALID { tail = (*words)[t.next + tail]; }
    (*words)[t.next + tail] = b;
    (*words)[t.size + a] += (*words)[t.size + b];
    (*words)[t.size + b] = 0u;
    let x = sphere_at(words, t, a);
    let y = sphere_at(words, t, b);
    set_sphere(words, t, a, sphere_merge(x.xyz, x.w, y.xyz, y.w));
}

// Collective. Adds each group below the goal to a nearby group with room, whether
// or not they touch. Small separate pieces of a surface need this.
fn merge_leftovers(words: EditWords, t: Tables, n: u32, goal: u32, most: u32, ctx: WorkgroupContext) {
    for (var id = 0u; id < n; id++) {
        let size = broadcast_u32((*words)[t.size + id], 0u, ctx);
        if size == 0u || size >= goal { continue; }
        let sphere = sphere_at(words, t, id);
        var best = vec2u(INVALID);
        for (var m = ctx.index; m < n; m += WORKGROUP_SIZE) {
            let more = (*words)[t.size + m];
            if m == id || more == 0u || size + more > most { continue; }
            // A single point has a closeness of 0, and may still be merged.
            let key = min(~bitcast<u32>(closeness(sphere, sphere_at(words, t, m))), INVALID - 1u);
            if key < best.x { best = vec2u(key, m); }
        }
        let other = reduce_argmin_u32(best.x, best.y, ctx).index;
        storageBarrier();
        if ctx.index == 0u && other != INVALID { append(words, t, other, id); }
        storageBarrier();
    }
}
