//! Identify borders and seams and estimate how much merges would change the original mesh.
//! Run the actions below in order once the first lists of adjacent triangles are ready.
//! Lane counts use batch totals for vertex slots (`N`), corner slots (`C`) and jobs (`J`).

// Provenance: ported from meshoptimizer's src/simplifier.cpp, MIT.
// See THIRD_PARTY_NOTICES.
import package::mesh::layout::{ClaimWords, EditWords, INVALID};
import package::simplification::attributes::{attribute_gradient, gradient_quadric};
import package::simplification::kinds::{
    KIND_MANIFOLD, KIND_BORDER, KIND_SEAM, KIND_COMPLEX, KIND_FRINGE, KIND_LOCKED,
};
import package::simplification::internal::batch_tables::{
    BatchStep, Tables, tables, job_state, job_word, fan_range, fan_entry, fan_places, set_fan_entry, wedge_place,
    wedge_point, write_quadric, shading_word, gradient_word, value_word,
    FINISHED, LINES, STATUS, LIVE, GOAL, OPTIONS, EXTENT, UNEVEN,
};
import package::simplification::internal::merge_rules::{
    BORDER_WEIGHT, SEAM_WEIGHT, POINT_WEIGHT, MIN_EXTENT, is_thin,
};
import package::simplification::quadric::{
    Quadric, QUADRIC_WORDS, quadric_add, triangle_quadric, edge_quadric, point_quadric,
};
import package::simplification::simplify::{
    SIMPLIFY_ACTIVE, SIMPLIFY_REACHED, SIMPLIFY_PERMISSIVE, VERTEX_LOCKED, VERTEX_PROTECTED,
};

/// Lock positions with more than 4,096 incident corners to bound the work per lane.
const MAX_FAN = 4096u;
// Use strict merge rules when more than this many vertices share a position. Permissive
// merges would need to compare attributes for every copy.
const MAX_LOOSE = 256u;
// Above this many adjacent triangles, skip the edge count and search both directions.
const MAX_COUNTED = 256u;

/// Order adjacent triangles for consistent rounding (`N`).
public const SHAPE_ORDER = 0u;
/// Find edges missing a matching edge in the opposite direction (`N`).
public const SHAPE_LINES = 1u;
/// Decide which positions can move and which must follow a border or seam (`N`).
public const SHAPE_KINDS = 2u;
/// Measure the cost of moving away from each position's nearby faces and edges (`N`).
public const SHAPE_QUADRICS = 3u;
/// Measure how attributes vary across triangles (`N`). Skip when there are no attributes.
public const SHAPE_SHADING = 4u;
/// Remove triangles that repeat a position and reset fan counts (`max(N + 1, C / 3)`).
public const SHAPE_DROP = 5u;
/// Mark jobs that already meet their triangle targets (`J`).
public const SHAPE_READY = 6u;

/// Processes the selected action at the zero-based dispatch index `item`.
public fn shape_batch_step(step: BatchStep, corners: EditWords, words: EditWords, atoms: ClaimWords, item: u32) {
    let t = tables(step);
    switch step.action {
        case SHAPE_ORDER: { if item < step.vertices { order_fan(corners, fan_range(atoms, t, item), t); } }
        case SHAPE_LINES: { if is_wedge(step, words, t, item) { link_wedge(corners, words, atoms, t, item); } }
        case SHAPE_KINDS: { if item < step.vertices { set_kind(corners, words, atoms, t, item); } }
        case SHAPE_QUADRICS: {
            if item < step.vertices { measure_place(corners, words, atoms, t, item); }
        }
        case SHAPE_SHADING: {
            if is_wedge(step, words, t, item) { measure_shading(step, corners, words, atoms, t, item); }
        }
        case SHAPE_DROP: {
            if item <= step.vertices { atomicStore(&(*atoms)[t.fans + item], 0u); }
            if item < step.corners / 3u { drop_flat(corners, words, atoms, t, item); }
        }
        default: {
            if item >= step.jobs || job_state(atoms, t, item, STATUS) != SIMPLIFY_ACTIVE { return; }
            if job_state(atoms, t, item, LIVE) > job_state(atoms, t, item, GOAL) { return; }
            atomicStore(&(*atoms)[job_word(t, item, STATUS)], SIMPLIFY_REACHED);
            atomicAdd(&(*atoms)[FINISHED], 1u);
        }
    }
}

fn is_wedge(step: BatchStep, words: EditWords, t: Tables, item: u32) -> bool {
    return item < step.vertices && item < (*words)[t.first_wedge + step.vertices];
}

fn is_hub(range: vec2u) -> bool {
    return range.y - range.x > MAX_FAN;
}

fn comes_first(a: vec3u, b: vec3u) -> bool {
    if a.x != b.x { return a.x < b.x; }
    if a.y != b.y { return a.y < b.y; }
    return a.z < b.z;
}

// Sum triangle contributions in a consistent order regardless of which lane wrote first.
fn order_fan(corners: EditWords, range: vec2u, t: Tables) {
    if is_hub(range) { return; }
    let count = range.y - range.x;
    for (var gap = select(1u, count / 2u, count > 16u); gap > 0u && count > 1u; gap /= 2u) {
        for (var i = range.x + gap; i < range.y; i++) {
            let entry = fan_entry(corners, t, i);
            let places = fan_places(corners, t, i);
            var to = i;
            while to >= range.x + gap {
                let other = fan_entry(corners, t, to - gap);
                if !comes_first(entry, other) { break; }
                set_fan_entry(corners, t, to, other, fan_places(corners, t, to - gap));
                to -= gap;
            }
            set_fan_entry(corners, t, to, entry, places);
        }
    }
}

// Look for the directed edge from vertex `a` to vertex `b` in the shorter triangle list.
fn has_edge(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, a: u32, b: u32) -> bool {
    let from_a = fan_range(atoms, t, wedge_place(words, t, a));
    let from_b = fan_range(atoms, t, wedge_place(words, t, b));
    if from_a.y - from_a.x <= from_b.y - from_b.x {
        for (var s = from_a.x; s < from_a.y; s++) {
            let entry = fan_entry(corners, t, s);
            if entry.x == a && entry.y == b { return true; }
        }
    } else {
        for (var s = from_b.x; s < from_b.y; s++) {
            let entry = fan_entry(corners, t, s);
            if entry.x == b && entry.z == a { return true; }
        }
    }
    return false;
}

// Record the next and previous vertices along open edges. INVALID means no edge. A link back to
// the vertex itself marks an ambiguous direction.
fn link_wedge(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, wedge: u32) {
    let range = fan_range(atoms, t, wedge_place(words, t, wedge));
    var out = INVALID;
    var back = INVALID;
    for (var s = range.x; s < range.y && !is_hub(range); s++) {
        let entry = fan_entry(corners, t, s);
        if entry.x != wedge { continue; }
        // A repeated vertex makes both directions ambiguous.
        if entry.y == wedge || entry.z == wedge {
            out = wedge;
            back = wedge;
            break;
        }
        if !has_edge(corners, words, atoms, t, entry.y, wedge) { out = select(wedge, entry.y, out == INVALID); }
        if !has_edge(corners, words, atoms, t, wedge, entry.z) { back = select(wedge, entry.z, back == INVALID); }
    }
    (*words)[t.next + wedge] = out;
    (*words)[t.previous + wedge] = back;
    if out != INVALID || back != INVALID { atomicStore(&(*atoms)[LINES], 1u); }
}

// A unique edge points to a different vertex.
fn single(end: u32, wedge: u32) -> bool {
    return end != INVALID && end != wedge;
}

fn same_place(words: EditWords, t: Tables, a: u32, b: u32) -> bool {
    return wedge_place(words, t, a) == wedge_place(words, t, b);
}

fn set_kind(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    let first = (*words)[t.first_wedge + place];
    let count = (*words)[t.first_wedge + place + 1u] - first;
    if count == 0u { return; }
    let range = fan_range(atoms, t, place);
    let job = (*words)[t.owner + place];
    let flags = (*words)[t.kind + place];

    var kind = line_kind(words, t, first, count);
    let permissive = (job_state(atoms, t, job, OPTIONS) & SIMPLIFY_PERMISSIVE) != 0u && count <= MAX_LOOSE;
    if permissive && (flags & VERTEX_PROTECTED) == 0u && (kind == KIND_SEAM || kind == KIND_LOCKED) && !is_hub(range) {
        kind = loose_kind(corners, words, atoms, t, place);
    }
    let still = (flags & VERTEX_LOCKED) != 0u || is_hub(range)
        || !(bitcast<f32>(job_state(atoms, t, job, EXTENT)) > MIN_EXTENT);
    kind = select(kind, KIND_LOCKED, still);
    (*words)[t.kind + place] = kind;
    // Search both directions throughout the job if any interior edge counts differ or
    // are too expensive to check.
    if kind == KIND_MANIFOLD && !is_even(corners, t, range) { atomicStore(&(*atoms)[job_word(t, job, UNEVEN)], 1u); }
}

// Check that each edge occurs equally often in both directions. Return false if the list
// is too long to verify.
fn is_even(corners: EditWords, t: Tables, range: vec2u) -> bool {
    if range.y - range.x > MAX_COUNTED { return false; }
    for (var s = range.x; s < range.y; s++) {
        let to = fan_places(corners, t, s).x;
        var balance = 0i;
        for (var other = range.x; other < range.y; other++) {
            let ends = fan_places(corners, t, other);
            balance += i32(ends.x == to) - i32(ends.y == to);
        }
        if balance != 0i { return false; }
    }
    return true;
}

// Use open edges to distinguish the interior, borders, seams and ambiguous junctions.
fn line_kind(words: EditWords, t: Tables, a: u32, count: u32) -> u32 {
    let out = (*words)[t.next + a];
    let back = (*words)[t.previous + a];
    if count == 1u {
        if out == INVALID && back == INVALID { return KIND_MANIFOLD; }
        // At the end of a seam, both sides lead to the same neighboring position.
        if out != INVALID && back != INVALID && back != a && same_place(words, t, out, back) { return KIND_SEAM; }
        return select(KIND_LOCKED, KIND_BORDER, out != a && back != a);
    }
    if count != 2u { return KIND_LOCKED; }

    // Match opposite directions at the same positions on either side of the seam.
    let b = a + 1u;
    let out_b = (*words)[t.next + b];
    let back_b = (*words)[t.previous + b];
    if !single(out, a) || !single(back, a) || !single(out_b, b) || !single(back_b, b) { return KIND_LOCKED; }
    let seam = same_place(words, t, back, out_b) && same_place(words, t, out, back_b) && !same_place(words, t, back, out);
    return select(KIND_LOCKED, KIND_SEAM, seam);
}

// With permissive merging, a position still needs border protection if an edge has no reverse
// even after grouping coincident vertices.
fn loose_kind(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) -> u32 {
    let range = fan_range(atoms, t, place);
    for (var s = range.x; s < range.y; s++) {
        let to = fan_places(corners, t, s).x;
        if !places_joined(corners, words, atoms, t, to, place) { return KIND_FRINGE; }
    }
    return KIND_COMPLEX;
}

// Search the shorter list for an edge from position `a` to `b`, ignoring seams.
fn places_joined(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, a: u32, b: u32) -> bool {
    let from_a = fan_range(atoms, t, a);
    let from_b = fan_range(atoms, t, b);
    let forward = from_a.y - from_a.x <= from_b.y - from_b.x;
    let range = select(from_b, from_a, forward);
    for (var s = range.x; s < range.y; s++) {
        let places = fan_places(corners, t, s);
        if select(places.y == a, places.x == b, forward) { return true; }
    }
    return false;
}

fn measure_place(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    let first = (*words)[t.first_wedge + place];
    if first == (*words)[t.first_wedge + place + 1u] { return; }
    var faces = Quadric();
    var edges = Quadric();
    // A fixed position needs no estimate of the cost of moving it.
    if (*words)[t.kind + place] != KIND_LOCKED {
        let range = fan_range(atoms, t, place);
        let a = wedge_point(words, t, first);
        for (var s = range.x; s < range.y; s++) {
            let entry = fan_entry(corners, t, s);
            let b = wedge_point(words, t, entry.y);
            let c = wedge_point(words, t, entry.z);
            faces = quadric_add(faces, triangle_quadric(a, b, c, 1.0));
            let out = guide_weight(words, t, entry.x, entry.y);
            if out > 0.0 { edges = quadric_add(edges, edge_quadric(a, b, c, out)); }
            let into = guide_weight(words, t, entry.z, entry.x);
            if into > 0.0 { edges = quadric_add(edges, edge_quadric(c, a, b, into)); }
        }
        edges = quadric_add(edges, point_quadric(a, faces.weight * POINT_WEIGHT));
    }
    write_quadric(words, t.quadric + QUADRIC_WORDS * place, quadric_add(faces, edges));
}

fn follows_line(kind: u32) -> bool {
    return kind == KIND_BORDER || kind == KIND_SEAM;
}

// Penalize moves away from borders and seams. Interior edges add no penalty.
fn guide_weight(words: EditWords, t: Tables, a: u32, b: u32) -> f32 {
    let ka = (*words)[t.kind + wedge_place(words, t, a)];
    let kb = (*words)[t.kind + wedge_place(words, t, b)];
    if ka == KIND_MANIFOLD || kb == KIND_MANIFOLD { return 0.0; }
    // At an irregular border, protect edges along the boundary and skip those leading inward.
    if ka == KIND_FRINGE || kb == KIND_FRINGE {
        if ka == KIND_COMPLEX || kb == KIND_COMPLEX { return 0.0; }
    } else if !follows_line(ka) && !follows_line(kb) { return 0.0; }
    if follows_line(ka) && (*words)[t.next + a] != b { return 0.0; }
    if follows_line(kb) && (*words)[t.previous + b] != a { return 0.0; }
    return select(BORDER_WEIGHT, SEAM_WEIGHT, ka == KIND_SEAM || kb == KIND_SEAM);
}

// Measure each vertex separately so the two sides of a seam can carry different values.
fn measure_shading(step: BatchStep, corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, wedge: u32) {
    let place = wedge_place(words, t, wedge);
    let range = fan_range(atoms, t, place);
    let still = (*words)[t.kind + place] == KIND_LOCKED;
    let a = wedge_point(words, t, wedge);
    var total = Quadric();
    var weight = 0.0;
    for (var k = 0u; k < step.attributes; k++) {
        var sum = vec4f();
        weight = 0.0;
        for (var s = range.x; s < range.y && !still; s++) {
            let entry = fan_entry(corners, t, s);
            if entry.x != wedge { continue; }
            let b = wedge_point(words, t, entry.y);
            let c = wedge_point(words, t, entry.z);
            // Thin triangles give unreliable estimates of how quickly attributes change.
            if is_thin(a, b, c) { continue; }
            let area = 0.5 * length(cross(b - a, c - a));
            let values = bitcast<vec3f>(vec3u(
                (*words)[value_word(step, t, entry.x, k)],
                (*words)[value_word(step, t, entry.y, k)],
                (*words)[value_word(step, t, entry.z, k)],
            ));
            let gradient = attribute_gradient(a, b, c, values);
            total = quadric_add(total, gradient_quadric(gradient, area));
            sum += gradient * area;
            weight += area;
        }
        let at = gradient_word(step, t, wedge, k);
        for (var i = 0u; i < 4u; i++) { (*words)[at + i] = bitcast<u32>(sum[i]); }
    }
    total.weight = weight;
    write_quadric(words, shading_word(step, t, wedge), total);
}

// Discard a triangle if two of its corners share a position, even across a seam.
fn drop_flat(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, face: u32) {
    let at = t.tri + 3u * face;
    if (*corners)[at] == INVALID { return; }
    let a = wedge_place(words, t, (*corners)[at]);
    let b = wedge_place(words, t, (*corners)[at + 1u]);
    let c = wedge_place(words, t, (*corners)[at + 2u]);
    if a != b && b != c && c != a { return; }
    (*corners)[at] = INVALID;
    atomicSub(&(*atoms)[job_word(t, (*words)[t.owner + a], LIVE)], 1u);
}
