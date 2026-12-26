//! Reduce each job's triangle count by merging neighboring positions. Each round favors merges
//! that change the surface least. A job stops when it reaches its target, a round removes no
//! triangles or the job runs out of rounds.
//!
//! Rebuild the lists of adjacent triangles before each round as described in
//! `simplification::batch`. The lane counts below use batch totals for vertex slots (`N`),
//! corner slots (`C`) and jobs (`J`).
//!
//! 1. In rounds 0, 2, 4 and so on, refresh the position list. Call [`choose_batch_step`] with
//!    [`CHOOSE_LIVE`] (`N + 1`), scan `N + 1` words at `ranks` with `SCAN_ROUND`, then run
//!    [`CHOOSE_LIST`] (`N`).
//! 2. Call [`pick_batch_step`] (`N`).
//! 3. Run [`CHOOSE_CUTOFF`] (`J`) and [`CHOOSE_OPEN`] (`N`).
//! 4. Repeat [`CHOOSE_LOWEST`], [`CHOOSE_WINNER`] and [`CHOOSE_UPDATE`] in that order four times
//!    (`N` each).
//! 5. Run [`CHOOSE_CLASHES`] (`N`), [`CHOOSE_TALLY`] (`N`), [`CHOOSE_BUDGET`] (`J`),
//!    [`CHOOSE_SPLIT`] (`N`), [`CHOOSE_PART`] (`J`) and [`CHOOSE_RANKS`] (`N + 1`).
//! 6. Scan `N + 1` words at `ranks` with `SCAN_TRIM`, then run [`CHOOSE_TRIM`] (`N`).
//! 7. Run the five actions of [`apply_batch_step`] in declaration order, using the lane counts
//!    below.

// Provenance: the cost of a merge and the rules for borders and seams are ported from
// meshoptimizer's src/simplifier.cpp, MIT. See THIRD_PARTY_NOTICES.
import package::mesh::layout::{ClaimWords, EditWords, INVALID};
import package::simplification::attributes::{attribute_error, attribute_term};
import package::simplification::batch::BATCH_AVOID_CONTACTS;
import package::simplification::internal::batch_tables::{
    BatchStep, Tables, tables, job_state, job_word, batch_idle, fan_range, fan_entry, fan_places, wedge_place,
    wedge_point, read_quadric, write_quadric, shading_word, gradient_word, value_word, scatter_bits,
    tally_add, tally_total, tally_find, tally_next, BINS, TALLY_WORDS,
    FINISHED, OVER, LINES, STATUS, LIVE, GOAL, LIMIT, ROUNDS, WORST, DEAD, CUTOFF, STEEP, LAST_BIN, LAST_PART, REST, FIRST_PLACE, OPTIONS, UNEVEN,
};
import package::simplification::internal::merge_rules::flips;
import package::simplification::kinds::{
    KIND_MANIFOLD, KIND_BORDER, KIND_SEAM, KIND_LOCKED, kind_can_collapse, kind_is_loose,
};
import package::simplification::quadric::{Quadric, QUADRIC_WORDS, quadric_add, quadric_error, quadric_sum};
import package::simplification::simplify::{SIMPLIFY_ACTIVE, SIMPLIFY_REACHED, SIMPLIFY_CONSTRAINED};

// Wait until nearby merges reduce the number of triangles a lane must check.
const MAX_REMOVED_FAN = 256u;
// Estimate the work per position in one round. MAX_PRICED limits the cost calculations for
// edges and vertex attributes. MAX_VISITED limits triangle visits during contact checks.
const MAX_PRICED = 1048576u;
const MAX_VISITED = 8388608u;
// If even the shortest triangle list exceeds this limit, assume a possible contact.
const MAX_SEARCHED = 1024u;
// When avoiding contacts, reject an edge if we cannot store all its opposite corners.
const MAX_THIRDS = 4u;

// Three cost ranges correspond to roughly a 30% increase in cost.
const STEEP_RISE = 3u;

// Track whether this position is available, will disappear, must stay or must wait.
const OPEN = 0u;
const REMOVED = 1u;
const KEPT = 2u;
const CLOSED = 3u;

struct Pick {
    cost: f32,
    removed: u32,
    kept: u32,
    // Number of triangles the proposed merge would remove.
    gain: u32,
}

fn load_pick(words: EditWords, t: Tables, place: u32) -> Pick {
    let at = t.pick + 4u * place;
    return Pick(bitcast<f32>((*words)[at]), (*words)[at + 1u], (*words)[at + 2u], (*words)[at + 3u]);
}

// The leading 12 bits of the f32 value 2^-62 identify the first range.
const FIRST_RANGE = 520u;

/// Returns the range index for a nonnegative cost. Each doubling spans eight ranges.
/// Costs outside the covered interval fall in the first or last range.
public fn bin_of(cost: f32) -> u32 {
    let range = bitcast<u32>(cost) >> 20u;
    return clamp(range, FIRST_RANGE, FIRST_RANGE + BINS - 1u) - FIRST_RANGE;
}

/// Returns the subdivision within a cost range. When only some merges fit the triangle
/// target, lower subdivisions take priority.
public fn part_of(cost: f32) -> u32 {
    let first = FIRST_RANGE * BINS;
    return clamp(bitcast<u32>(cost) >> 11u, first, first + BINS * BINS - 1u) % BINS;
}

/// Records the lowest-cost allowed merge for entry `item` in the position list from
/// [`CHOOSE_LIST`]. Cost estimates the change to geometry and weighted attributes.
public fn pick_batch_step(step: BatchStep, corners: EditWords, words: EditWords, atoms: ClaimWords, item: u32) {
    if item >= step.vertices || batch_idle(step, atoms) { return; }
    let t = tables(step);
    let place = (*words)[t.live + item];
    if place == INVALID { return; }
    let range = fan_range(atoms, t, place);
    var best = Pick(0.0, INVALID, INVALID, 0u);
    var aim = INVALID;
    let kind = (*words)[t.kind + place];
    if range.x != range.y && range.y - range.x <= MAX_REMOVED_FAN && kind != KIND_LOCKED {
        let job = (*words)[t.owner + place];
        let limit = bitcast<f32>(job_state(atoms, t, job, LIMIT));
        let careful = (job_state(atoms, t, job, OPTIONS) & BATCH_AVOID_CONTACTS) != 0u;
        let q = read_quadric(words, t.quadric + QUADRIC_WORDS * place);

        let sides = sides_of(words, atoms, t, place);
        let edges = sides * (range.y - range.x);

        // Each try scans all edges to find the cheapest remaining candidate. Always allow one
        // scan. Limit retries when comparing attributes or checking contacts is expensive.
        let copies = (*words)[t.first_wedge + place + 1u] - (*words)[t.first_wedge + place];
        var most = max(MAX_PRICED / (edges * (1u + step.attributes * copies)), 1u);
        if careful { most = min(most, MAX_VISITED / (edges * MAX_SEARCHED)); }
        var last = Offer(-1.0, 0u, 0u, 0u);
        for (var tries = 0u; tries < min(edges, most) && aim == INVALID; tries++) {
            var next = Offer(limit, INVALID, INVALID, INVALID);
            for (var i = 0u; i < edges; i++) {
                let entry = fan_entry(corners, t, range.x + i / sides);
                let outgoing = i % sides == 0u;
                let kept = select(entry.z, entry.y, outgoing);
                let to = fan_places(corners, t, range.x + i / sides)[i % sides];
                if to == place || !edge_allowed(words, t, kind, entry.x, kept, to, outgoing) { continue; }
                var cost = quadric_error(q, wedge_point(words, t, kept));
                if step.attributes != 0u && cost <= limit { cost += shading_change(step, words, t, kind, entry.x, kept); }
                if !(cost <= limit) { continue; }
                let offer = Offer(cost, (*words)[t.source + kept], (*words)[t.source + entry.x], i);
                if is_cheaper(last, offer) && is_cheaper(offer, next) { next = offer; }
            }
            if next.edge == INVALID { break; }
            last = next;

            let slot = range.x + next.edge / sides;
            let to = fan_places(corners, t, slot)[next.edge % sides];
            let gain = collapse_gain(corners, words, t, range, place, to);
            if gain == 0u { continue; }
            if careful && touches(corners, words, atoms, t, range, sides, to) { continue; }
            let entry = fan_entry(corners, t, slot);
            best = Pick(next.cost, entry.x, select(entry.z, entry.y, next.edge % sides == 0u), gain);
            aim = to;
        }
        if aim != INVALID { tally_add(atoms, t.costs + TALLY_WORDS * job, bin_of(best.cost), 1u); }
    }

    let at = t.pick + 4u * place;
    (*words)[at] = bitcast<u32>(best.cost);
    (*words)[at + 1u] = best.removed;
    (*words)[at + 2u] = best.kept;
    (*words)[at + 3u] = best.gain;
    (*words)[t.aim + place] = aim;
}

// A candidate edge to test before committing to a proposal.
struct Offer {
    cost: f32,
    // Break cost ties by the original indices of the surviving and disappearing vertices.
    kept: u32,
    removed: u32,
    // Locate the candidate within this round's list of neighboring edges.
    edge: u32,
}

fn is_cheaper(a: Offer, b: Offer) -> bool {
    if a.cost != b.cost { return a.cost < b.cost; }
    if a.kept != b.kept { return a.kept < b.kept; }
    return a.removed < b.removed;
}

fn follows_line(kind: u32) -> bool {
    return kind == KIND_BORDER || kind == KIND_SEAM;
}

// Check whether an edge follows the merge rules for both endpoints.
fn edge_allowed(words: EditWords, t: Tables, kind: u32, removed: u32, kept: u32, to: u32, outgoing: bool) -> bool {
    if kind == KIND_MANIFOLD { return true; }
    let other = (*words)[t.kind + to];
    if !kind_can_collapse(kind, other) { return false; }
    // Keep separate borders and seams from joining.
    let link = select(t.previous, t.next, outgoing);
    let back = select(t.next, t.previous, outgoing);
    if follows_line(kind) && (*words)[link + removed] != kept { return false; }
    return !follows_line(other) || (*words)[back + kept] == removed;
}

// Estimate the attribute error across all vertices sharing the position.
fn shading_change(step: BatchStep, words: EditWords, t: Tables, kind: u32, removed: u32, kept: u32) -> f32 {
    var cost = shading_cost(step, words, t, removed, kept);
    if kind == KIND_SEAM {
        let twin = seam_twin(words, t, removed, kept);
        cost += shading_cost(step, words, t, twin.x, twin.y);
    } else if kind_is_loose(kind) {
        // Each copy moves with the position and retains its own attribute history.
        let place = wedge_place(words, t, removed);
        for (var v = (*words)[t.first_wedge + place]; v < (*words)[t.first_wedge + place + 1u]; v++) {
            if v != removed { cost += shading_cost(step, words, t, v, loose_target(words, t, v, kept)); }
        }
    }
    return cost;
}

fn shading_cost(step: BatchStep, words: EditWords, t: Tables, removed: u32, kept: u32) -> f32 {
    let q = read_quadric(words, shading_word(step, t, removed));
    let point = wedge_point(words, t, kept);
    var total = quadric_sum(q, point);
    for (var k = 0u; k < step.attributes; k++) {
        let at = gradient_word(step, t, removed, k);
        let sum = bitcast<vec4f>(vec4u((*words)[at], (*words)[at + 1u], (*words)[at + 2u], (*words)[at + 3u]));
        total += attribute_term(sum, q.weight, point, bitcast<f32>((*words)[value_word(step, t, kept, k)]));
    }
    return attribute_error(total, q.weight);
}

// Find the matching move on the opposite side of a seam. The sides can share a vertex at the
// seam's end.
fn seam_twin(words: EditWords, t: Tables, a: u32, b: u32) -> vec2u {
    let place = wedge_place(words, t, a);
    let other = (*words)[t.first_wedge + place] + (*words)[t.first_wedge + place + 1u] - 1u - a;
    let link = select(t.next, t.previous, (*words)[t.next + a] == b);
    let next = (*words)[link + other];
    return vec2u(other, select(next, b, next == INVALID));
}

// Prefer a target on the same side of the seam when permissive merging allows a choice.
fn loose_target(words: EditWords, t: Tables, wedge: u32, kept: u32) -> u32 {
    let to = wedge_place(words, t, kept);
    let out = (*words)[t.next + wedge];
    if out != INVALID && wedge_place(words, t, out) == to { return out; }
    let back = (*words)[t.previous + wedge];
    if back != INVALID && wedge_place(words, t, back) == to { return back; }
    return kept;
}

// Count triangles lost to this merge. Return zero if a surviving triangle would turn too far.
fn collapse_gain(corners: EditWords, words: EditWords, t: Tables, range: vec2u, place: u32, to: u32) -> u32 {
    let old = wedge_point(words, t, (*words)[t.first_wedge + place]);
    let moved = wedge_point(words, t, (*words)[t.first_wedge + to]);
    var gain = 0u;
    for (var s = range.x; s < range.y; s++) {
        if any(fan_places(corners, t, s) == vec2u(to)) {
            gain++;
            continue;
        }
        let entry = fan_entry(corners, t, s);
        if flips(wedge_point(words, t, entry.y), wedge_point(words, t, entry.z), old, moved) { return 0u; }
    }
    return gain;
}

// Reject a merge that could duplicate a triangle or join separate parts of the mesh. The
// endpoints may share a neighbor only if all three positions form a triangle on this edge.
fn touches(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, range: vec2u, sides: u32, to: u32) -> bool {
    var thirds: array<u32, MAX_THIRDS>;
    var count = 0u;
    for (var s = range.x; s < range.y; s++) {
        let ends = fan_places(corners, t, s);
        if !any(ends == vec2u(to)) { continue; }
        if count == MAX_THIRDS { return true; }
        thirds[count] = select(ends.x, ends.y, ends.x == to);
        count++;
    }

    for (var s = range.x; s < range.y; s++) {
        let ends = fan_places(corners, t, s);
        if any(ends == vec2u(to)) { continue; }
        var known = vec2<bool>();
        for (var k = 0u; k < count; k++) { known = known | (vec2u(thirds[k]) == ends); }
        for (var k = 0u; k < sides; k++) {
            if known[k] { continue; }
            if min(fan_size(atoms, t, ends[k]), fan_size(atoms, t, to)) > MAX_SEARCHED { return true; }
            if joined(corners, words, atoms, t, ends[k], to) { return true; }
        }
        if all(known) && has_triangle(corners, atoms, t, ends.x, ends.y, to) { return true; }
    }
    return false;
}

// Count the entries in this position's list of adjacent triangles.
fn fan_size(atoms: ClaimWords, t: Tables, place: u32) -> u32 {
    let range = fan_range(atoms, t, place);
    return range.y - range.x;
}

// Check whether two positions share a triangle by searching the shorter list.
fn joined(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, a: u32, b: u32) -> bool {
    let small = fan_size(atoms, t, a) <= fan_size(atoms, t, b);
    let from_place = select(b, a, small);
    let other = select(a, b, small);
    let range = fan_range(atoms, t, from_place);
    let both = sides_of(words, atoms, t, from_place) == 2u;
    for (var s = range.x; s < range.y; s++) {
        let ends = fan_places(corners, t, s);
        if ends.x == other || (both && ends.y == other) { return true; }
    }
    return false;
}

// Look for a triangle with these three positions in either order. If even the shortest list
// exceeds MAX_SEARCHED, assume the triangle exists so the merge cannot create a duplicate.
fn has_triangle(corners: EditWords, atoms: ClaimWords, t: Tables, a: u32, b: u32, c: u32) -> bool {
    // Rotate the shortest list to the front.
    let sizes = vec3u(fan_size(atoms, t, a), fan_size(atoms, t, b), fan_size(atoms, t, c));
    var order = vec3u(a, b, c);
    let least = min(sizes.x, min(sizes.y, sizes.z));
    if sizes.x != least { order = select(order.zxy, order.yzx, sizes.y == least); }
    if least > MAX_SEARCHED { return true; }

    let range = fan_range(atoms, t, order.x);
    for (var s = range.x; s < range.y; s++) {
        let ends = fan_places(corners, t, s);
        if all(ends == order.yz) || all(ends == order.zy) { return true; }
    }
    return false;
}

/// Set each job's cost cutoff for this round.
public const CHOOSE_CUTOFF = 0u;
/// Rank proposals and admit those within the cutoff.
public const CHOOSE_OPEN = 1u;
/// Nominate proposals that outrank their neighbors.
public const CHOOSE_LOWEST = 2u;
/// Choose at most one proposal per target.
public const CHOOSE_WINNER = 3u;
/// Reserve winning positions and exclude conflicting proposals.
public const CHOOSE_UPDATE = 4u;
/// Check for pairs of merges that would create the same edge or triangle.
public const CHOOSE_CLASHES = 5u;
/// Count proposed triangle removals by cost.
public const CHOOSE_TALLY = 6u;
/// Decide how many removals to accept in each job.
public const CHOOSE_BUDGET = 7u;
/// Subdivide the cost range near the goal.
public const CHOOSE_SPLIT = 8u;
/// Find the subdivision where the job must stop.
public const CHOOSE_PART = 9u;
/// Record removal counts for the scan that breaks close ties.
public const CHOOSE_RANKS = 10u;
/// Discard proposals beyond the job's limit.
public const CHOOSE_TRIM = 11u;
/// Mark positions still used by triangles and reserve a final count for the scan.
public const CHOOSE_LIVE = 12u;
/// Pack marked positions into a list using the offsets from the scan.
public const CHOOSE_LIST = 13u;

/// Selects proposals for this round. Pass the dispatch index as `item`. The action determines
/// whether it identifies a job, a position or an entry in the position list.
public fn choose_batch_step(step: BatchStep, corners: EditWords, words: EditWords, atoms: ClaimWords, item: u32) {
    if batch_idle(step, atoms) { return; }
    let t = tables(step);
    if step.action == CHOOSE_CUTOFF {
        if item < step.jobs { set_cutoff(atoms, t, item); }
        return;
    }
    if step.action == CHOOSE_BUDGET {
        if item < step.jobs { set_budget(atoms, t, item); }
        return;
    }
    if step.action == CHOOSE_PART {
        if item < step.jobs { set_last_part(atoms, t, item); }
        return;
    }
    if step.action == CHOOSE_RANKS {
        if item > step.vertices || atomicLoad(&(*atoms)[OVER]) == 0u { return; }
        var gain = 0u;
        if item < step.vertices { gain = last_gain(words, atoms, t, item); }
        atomicStore(&(*atoms)[t.ranks + item], gain);
        return;
    }
    if step.action == CHOOSE_LIVE {
        if item > step.vertices { return; }
        var live = false;
        if item < step.vertices {
            let range = fan_range(atoms, t, item);
            live = range.x != range.y;
        }
        atomicStore(&(*atoms)[t.ranks + item], u32(live));
        return;
    }
    if item >= step.vertices { return; }
    if step.action == CHOOSE_LIST {
        let rank = atomicLoad(&(*atoms)[t.ranks + item]);
        if atomicLoad(&(*atoms)[t.ranks + item + 1u]) != rank { (*words)[t.live + rank] = item; }
        if item >= atomicLoad(&(*atoms)[t.ranks + step.vertices]) { (*words)[t.live + item] = INVALID; }
        return;
    }

    let place = (*words)[t.live + item];
    if place == INVALID { return; }
    switch step.action {
        case CHOOSE_OPEN: { open_pick(step, words, atoms, t, place); }
        case CHOOSE_LOWEST: { find_lowest(corners, words, atoms, t, place); }
        case CHOOSE_WINNER: { find_winner(corners, words, atoms, t, place); }
        case CHOOSE_UPDATE: { update_status(corners, words, atoms, t, place); }
        case CHOOSE_CLASHES: { find_clash(corners, words, atoms, t, place); }
        case CHOOSE_TALLY: { tally(words, atoms, t, place); }
        case CHOOSE_SPLIT: { split_last(words, atoms, t, place); }
        default: { trim(words, atoms, t, place); }
    }
}

// Include the entire cost range containing the cheapest 80% cutoff.
fn set_cutoff(atoms: ClaimWords, t: Tables, job: u32) {
    if job_state(atoms, t, job, STATUS) != SIMPLIFY_ACTIVE { return; }
    let costs = t.costs + TALLY_WORDS * job;
    let picks = tally_total(atoms, costs);
    let wanted = picks - picks / 5u;
    let cutoff = tally_find(atoms, costs, max(wanted, 1u) - 1u).x;
    // Estimate the cost halfway to the goal, assuming about two triangles per merge.
    let expected = (job_state(atoms, t, job, LIVE) - job_state(atoms, t, job, GOAL)) / 4u;
    let steep = tally_find(atoms, costs, expected).x + STEEP_RISE;
    atomicStore(&(*atoms)[job_word(t, job, CUTOFF)], cutoff);
    atomicStore(&(*atoms)[job_word(t, job, STEEP)], steep);
}

// Give cheaper pairs of cost ranges priority. Shuffle ties by position and round so nearby
// proposals of similar cost can make progress across the mesh.
fn open_pick(step: BatchStep, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    var status = CLOSED;
    if (*words)[t.aim + place] != INVALID {
        let job = (*words)[t.owner + place];
        let bin = bin_of(load_pick(words, t, place).cost);
        let noise = scatter_bits((*words)[t.key + place] ^ (step.round << 24u));
        (*words)[t.rank + place] = ((bin / 2u) << 24u) | (noise >> 8u);
        if bin <= job_state(atoms, t, job, CUTOFF) { status = OPEN; }
    }
    (*words)[t.status + place] = status;
}

fn before(words: EditWords, t: Tables, a: u32, b: u32) -> bool {
    let x = (*words)[t.rank + a];
    let y = (*words)[t.rank + b];
    if x != y { return x < y; }
    return (*words)[t.key + a] < (*words)[t.key + b];
}

// An open proposal can still win if no winner has reserved its target.
fn can_go(words: EditWords, t: Tables, place: u32) -> bool {
    return (*words)[t.status + place] == OPEN && (*words)[t.status + (*words)[t.aim + place]] != KEPT;
}

// Visit just the next corner of each triangle when every edge at an interior position also
// appears in reverse. Otherwise visit both other corners to avoid missing a neighbor.
fn sides_of(words: EditWords, atoms: ClaimWords, t: Tables, place: u32) -> u32 {
    if (*words)[t.kind + place] != KIND_MANIFOLD { return 2u; }
    return 1u + job_state(atoms, t, (*words)[t.owner + place], UNEVEN);
}

fn neighbor(corners: EditWords, t: Tables, range: vec2u, sides: u32, i: u32) -> u32 {
    return fan_places(corners, t, range.x + i / sides)[i % sides];
}

// Nominate a proposal only if it outranks every eligible neighbor.
fn find_lowest(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    var lowest = can_go(words, t, place);
    if lowest {
        let range = fan_range(atoms, t, place);
        let sides = sides_of(words, atoms, t, place);
        for (var i = 0u; lowest && i < sides * (range.y - range.x); i++) {
            let other = neighbor(corners, t, range, sides, i);
            lowest = !(can_go(words, t, other) && before(words, t, other, place));
        }
    }
    (*words)[t.lowest + place] = u32(lowest);
}

// Each available target accepts its highest-priority nominee.
fn find_winner(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    var winner = INVALID;
    let status = (*words)[t.status + place];
    if status != REMOVED && status != KEPT {
        let range = fan_range(atoms, t, place);
        let sides = sides_of(words, atoms, t, place);
        for (var i = 0u; i < sides * (range.y - range.x); i++) {
            let other = neighbor(corners, t, range, sides, i);
            if (*words)[t.lowest + other] == 0u || (*words)[t.aim + other] != place { continue; }
            if winner == INVALID || before(words, t, other, winner) { winner = other; }
        }
    }
    (*words)[t.winner + place] = winner;
}

fn has_won(words: EditWords, t: Tables, place: u32) -> bool {
    return (*words)[t.lowest + place] != 0u && (*words)[t.winner + (*words)[t.aim + place]] == place;
}

// Reserve both endpoints and prevent adjacent removals in this round.
fn update_status(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    var status = (*words)[t.status + place];
    if status == REMOVED || status == KEPT { return; }
    if has_won(words, t, place) {
        status = REMOVED;
    } else if (*words)[t.winner + place] != INVALID {
        status = KEPT;
    } else if status == OPEN {
        let range = fan_range(atoms, t, place);
        let sides = sides_of(words, atoms, t, place);
        for (var i = 0u; status == OPEN && i < sides * (range.y - range.x); i++) {
            if has_won(words, t, neighbor(corners, t, range, sides, i)) { status = CLOSED; }
        }
    }
    (*words)[t.status + place] = status;
}

// Check whether edges a and b could form duplicate triangles after both merges. This can
// happen when their triangles share the same third position.
fn share_third(corners: EditWords, atoms: ClaimWords, t: Tables, a: vec2u, b: vec2u) -> bool {
    let range = fan_range(atoms, t, a.x);
    for (var s = range.x; s < range.y; s++) {
        let ends = fan_places(corners, t, s);
        if !any(ends == vec2u(a.y)) { continue; }
        let third = select(ends.x, ends.y, ends.x == a.y);
        if has_triangle(corners, atoms, t, b.x, b.y, third) { return true; }
    }
    return false;
}

// If two otherwise valid merges would create the same edge or triangle, flag the lower-priority
// one.
fn find_clash(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    var clash = false;
    if (*words)[t.status + place] == REMOVED {
        let to = (*words)[t.aim + place];
        let job = (*words)[t.owner + place];
        let careful = (job_state(atoms, t, job, OPTIONS) & BATCH_AVOID_CONTACTS) != 0u;
        let range = fan_range(atoms, t, to);
        let sides = sides_of(words, atoms, t, to);
        for (var i = 0u; careful && !clash && i < sides * (range.y - range.x); i++) {
            let other = neighbor(corners, t, range, sides, i);
            if other == place || (*words)[t.status + other] != REMOVED || !before(words, t, other, place) { continue; }
            let end = (*words)[t.aim + other];
            if !joined(corners, words, atoms, t, place, end) { continue; }
            clash = !joined(corners, words, atoms, t, to, end) || share_third(corners, atoms, t, vec2u(place, end), vec2u(other, to));
        }
    }
    (*words)[t.lowest + place] = u32(clash);
}

fn tally(words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    if (*words)[t.status + place] != REMOVED { return; }
    if (*words)[t.lowest + place] != 0u {
        (*words)[t.status + place] = CLOSED;
        return;
    }
    let gains = t.gains + TALLY_WORDS * (*words)[t.owner + place];
    let pick = load_pick(words, t, place);
    tally_add(atoms, gains, bin_of(pick.cost), pick.gain);
}

// Find where to stop accepting progressively more expensive merges.
fn set_budget(atoms: ClaimWords, t: Tables, job: u32) {
    if job_state(atoms, t, job, STATUS) != SIMPLIFY_ACTIVE { return; }
    let gains = t.gains + TALLY_WORDS * job;
    let excess = job_state(atoms, t, job, LIVE) - job_state(atoms, t, job, GOAL);

    // Find the first range that would take the triangle count below the goal.
    let full = tally_find(atoms, gains, excess);
    // After enough progress, defer a sharp increase in cost. A later round may find cheaper
    // merges.
    let worst = bin_of(bitcast<f32>(job_state(atoms, t, job, WORST)));
    let steep = max(worst, job_state(atoms, t, job, STEEP));
    let progress = tally_find(atoms, gains, excess / 5u).x;
    let late = tally_next(atoms, gains, max(steep, progress) + 1u);

    let last = min(full.x, late);
    atomicStore(&(*atoms)[job_word(t, job, LAST_BIN)], last);
    atomicStore(&(*atoms)[job_word(t, job, LAST_PART)], 0u);
    if last == BINS { return; }
    atomicStore(&(*atoms)[job_word(t, job, REST)], select(0u, excess - full.y, full.x < late));
    atomicStore(&(*atoms)[OVER], 1u);
}

// Only subdivide a range if the job needs some of its merges.
fn in_last_bin(words: EditWords, atoms: ClaimWords, t: Tables, place: u32) -> bool {
    if atomicLoad(&(*atoms)[OVER]) == 0u || (*words)[t.status + place] != REMOVED { return false; }
    let job = (*words)[t.owner + place];
    return bin_of(load_pick(words, t, place).cost) == job_state(atoms, t, job, LAST_BIN)
        && job_state(atoms, t, job, REST) != 0u;
}

// Count triangle removals separately for each subdivision.
fn split_last(words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    if !in_last_bin(words, atoms, t, place) { return; }
    let pick = load_pick(words, t, place);
    tally_add(atoms, t.parts + TALLY_WORDS * (*words)[t.owner + place], part_of(pick.cost), pick.gain);
}

// Locate the subdivision where taking every merge would overshoot the goal.
fn set_last_part(atoms: ClaimWords, t: Tables, job: u32) {
    if atomicLoad(&(*atoms)[OVER]) == 0u || job_state(atoms, t, job, STATUS) != SIMPLIFY_ACTIVE { return; }
    let rest = job_state(atoms, t, job, REST);
    if job_state(atoms, t, job, LAST_BIN) == BINS || rest == 0u { return; }
    // The whole range removes more triangles than needed, so a subdivision must cross the limit.
    let last = tally_find(atoms, t.parts + TALLY_WORDS * job, rest);
    atomicStore(&(*atoms)[job_word(t, job, REST)], rest - last.y);
    atomicStore(&(*atoms)[job_word(t, job, LAST_PART)], last.x);
}

// Contribute to the scan only for proposals in the final subdivision.
fn last_gain(words: EditWords, atoms: ClaimWords, t: Tables, place: u32) -> u32 {
    if !in_last_bin(words, atoms, t, place) { return 0u; }
    let pick = load_pick(words, t, place);
    let last = job_state(atoms, t, (*words)[t.owner + place], LAST_PART);
    return select(0u, pick.gain, part_of(pick.cost) == last);
}

// Keep cheaper merges first. Within the final subdivision, stop once earlier removals meet the
// job's target.
fn trim(words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    if atomicLoad(&(*atoms)[OVER]) == 0u || (*words)[t.status + place] != REMOVED { return; }
    let job = (*words)[t.owner + place];
    let cost = load_pick(words, t, place).cost;
    let bin = bin_of(cost);
    let last = job_state(atoms, t, job, LAST_BIN);
    if bin < last { return; }
    let rest = job_state(atoms, t, job, REST);
    let part = part_of(cost);
    let last_part = job_state(atoms, t, job, LAST_PART);
    if bin == last && part < last_part { return; }
    let first = atomicLoad(&(*atoms)[t.ranks + job_state(atoms, t, job, FIRST_PLACE)]);
    let earlier = atomicLoad(&(*atoms)[t.ranks + place]) - first;
    if bin > last || part > last_part || earlier >= rest { (*words)[t.status + place] = CLOSED; }
}

/// Map removed vertices to survivors and reset counts (`max(N + 1, 3 * TALLY_WORDS * J)`).
public const APPLY_MERGES = 0u;
/// Compute replacement links along borders and seams (`N`).
public const APPLY_LINKS = 1u;
/// Install the new links after all lanes have read the old ones (`N`).
public const APPLY_LINES = 2u;
/// Update triangle corners and discard triangles that collapse (`C / 3`).
public const APPLY_TRIANGLES = 3u;
/// Update triangle counts and stop jobs that reached their goal or made no progress (`J`).
public const APPLY_CLOSE = 4u;

/// Applies the selected merges to the temporary mesh. Run the actions above in order. The input
/// indices change only when the batch publishes its results.
public fn apply_batch_step(step: BatchStep, corners: EditWords, words: EditWords, atoms: ClaimWords, item: u32) {
    if batch_idle(step, atoms) { return; }
    let t = tables(step);
    switch step.action {
        case APPLY_MERGES: {
            // The next round needs fresh cost totals and triangle counts.
            if item < 3u * TALLY_WORDS * step.jobs { atomicStore(&(*atoms)[t.costs + item], 0u); }
            if item > step.vertices { return; }
            atomicStore(&(*atoms)[t.fans + item], 0u);
            if item < step.vertices { merge_place(step, words, atoms, t, item); }
        }
        case APPLY_LINKS, APPLY_LINES: {
            if atomicLoad(&(*atoms)[LINES]) == 0u || item >= step.vertices { return; }
            if item >= (*words)[t.first_wedge + step.vertices] { return; }
            if step.action == APPLY_LINKS {
                (*words)[t.links + 2u * item] = moved_link(words, t, t.next, item);
                (*words)[t.links + 2u * item + 1u] = moved_link(words, t, t.previous, item);
            } else {
                (*words)[t.next + item] = (*words)[t.links + 2u * item];
                (*words)[t.previous + item] = (*words)[t.links + 2u * item + 1u];
            }
        }
        case APPLY_TRIANGLES: { if item < step.corners / 3u { move_triangle(corners, words, atoms, t, item); } }
        default: { if item < step.jobs { close_round(atoms, t, item); } }
    }
}

// Redirect all copies of the removed position. Each target receives at most one merge.
fn merge_place(step: BatchStep, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    let first = (*words)[t.first_wedge + place];
    let end = (*words)[t.first_wedge + place + 1u];
    for (var v = first; v < end; v++) { (*words)[t.moved + v] = v; }
    if first == end || (*words)[t.status + place] != REMOVED { return; }
    // Clear the removal now because a later position list may omit this entry.
    (*words)[t.status + place] = CLOSED;

    let pick = load_pick(words, t, place);
    let kind = (*words)[t.kind + place];
    (*words)[t.moved + pick.removed] = pick.kept;
    if kind == KIND_SEAM {
        let twin = seam_twin(words, t, pick.removed, pick.kept);
        (*words)[t.moved + twin.x] = twin.y;
    }
    for (var v = first; v < end; v++) {
        if kind_is_loose(kind) && v != pick.removed { (*words)[t.moved + v] = loose_target(words, t, v, pick.kept); }
        if step.attributes != 0u { merge_shading(step, words, t, v, (*words)[t.moved + v]); }
    }

    let from_word = t.quadric + QUADRIC_WORDS * place;
    let to_word = t.quadric + QUADRIC_WORDS * (*words)[t.aim + place];
    write_quadric(words, to_word, quadric_add(read_quadric(words, to_word), read_quadric(words, from_word)));
    atomicMax(&(*atoms)[job_word(t, (*words)[t.owner + place], WORST)], bitcast<u32>(pick.cost));
}

fn merge_shading(step: BatchStep, words: EditWords, t: Tables, removed: u32, kept: u32) {
    let source = shading_word(step, t, removed);
    let to = shading_word(step, t, kept);
    for (var i = 0u; i < QUADRIC_WORDS + 4u * step.attributes; i++) {
        (*words)[to + i] = bitcast<u32>(bitcast<f32>((*words)[to + i]) + bitcast<f32>((*words)[source + i]));
    }
}

// Find the next surviving vertex along a seam or border.
fn moved_link(words: EditWords, t: Tables, table: u32, wedge: u32) -> u32 {
    let link = (*words)[table + wedge];
    if link == INVALID { return INVALID; }
    let now = (*words)[t.moved + link];
    if now != wedge { return now; }
    // If the neighbor merged here, skip it to avoid a link back to this vertex.
    let further = (*words)[table + link];
    if further == INVALID { return INVALID; }
    return (*words)[t.moved + further];
}

fn move_triangle(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, face: u32) {
    let at = t.tri + 3u * face;
    if (*corners)[at] == INVALID { return; }
    let a = (*words)[t.moved + (*corners)[at]];
    let b = (*words)[t.moved + (*corners)[at + 1u]];
    let c = (*words)[t.moved + (*corners)[at + 2u]];
    let pa = wedge_place(words, t, a);
    let pb = wedge_place(words, t, b);
    let pc = wedge_place(words, t, c);
    let dead = pa == pb || pb == pc || pc == pa;
    (*corners)[at] = select(a, INVALID, dead);
    (*corners)[at + 1u] = b;
    (*corners)[at + 2u] = c;
    if dead { atomicAdd(&(*atoms)[job_word(t, (*words)[t.owner + pa], DEAD)], 1u); }
}

fn close_round(atoms: ClaimWords, t: Tables, job: u32) {
    if job == 0u { atomicStore(&(*atoms)[OVER], 0u); }
    if job_state(atoms, t, job, STATUS) != SIMPLIFY_ACTIVE { return; }
    let dead = job_state(atoms, t, job, DEAD);
    let live = job_state(atoms, t, job, LIVE) - dead;
    atomicStore(&(*atoms)[job_word(t, job, LIVE)], live);
    atomicStore(&(*atoms)[job_word(t, job, DEAD)], 0u);
    atomicAdd(&(*atoms)[job_word(t, job, ROUNDS)], 1u);

    let reached = live <= job_state(atoms, t, job, GOAL);
    if dead != 0u && !reached { return; }
    atomicStore(&(*atoms)[job_word(t, job, STATUS)], select(SIMPLIFY_CONSTRAINED, SIMPLIFY_REACHED, reached));
    atomicAdd(&(*atoms)[FINISHED], 1u);
}
