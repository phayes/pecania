//! Decide where each vertex may move during simplification. A vertex on the
//! outer border must stay on the border, for example, and one on a UV seam must
//! stay on the seam.

// Provenance: ported from meshoptimizer's src/simplifier.cpp, MIT.
// See THIRD_PARTY_NOTICES.
import package::mesh::layout::{EditWords, INVALID};
import package::simplification::internal::workspace::{
    Workspace, next_corner, previous_corner, place_of, corner_place,
};

/// Surrounded by triangles that share all attributes. May move anywhere.
public const KIND_MANIFOLD = 0u;
/// On the outer border of the surface. Moves along the border.
public const KIND_BORDER = 1u;
/// On a line where attributes such as UVs change. Moves along that line.
public const KIND_SEAM = 2u;
/// Where attributes change in an irregular way, away from the outer border. Moves
/// onto others of its kind, or onto fringe or locked vertices, together with every
/// other vertex at its position. This can break seams, so only permissive jobs use
/// this kind.
public const KIND_COMPLEX = 3u;
/// Like [`KIND_COMPLEX`], but on the outer border. Moves only onto its own kind.
public const KIND_FRINGE = 4u;
/// Must not move.
public const KIND_LOCKED = 5u;

/// Returns whether a vertex of kind `removed` may merge into one of kind `kept`.
public fn kind_can_collapse(removed: u32, kept: u32) -> bool {
    switch removed {
        case KIND_MANIFOLD: { return true; }
        case KIND_BORDER: { return kept == KIND_BORDER || kept == KIND_FRINGE || kept == KIND_LOCKED; }
        case KIND_SEAM: { return kept == KIND_SEAM || kept == KIND_LOCKED; }
        case KIND_COMPLEX: { return kept == KIND_COMPLEX || kept == KIND_FRINGE || kept == KIND_LOCKED; }
        case KIND_FRINGE: { return kept == KIND_FRINGE; }
        default: { return false; }
    }
}

/// Returns whether vertices of this kind move together with every other vertex at
/// their position, whichever way their attributes change.
public fn kind_is_loose(kind: u32) -> bool {
    return kind == KIND_COMPLEX || kind == KIND_FRINGE;
}

/// Returns whether an edge between vertices of these kinds always has a
/// triangle on both sides, so each direction of the edge appears once.
public fn kind_has_opposite(a: u32, b: u32) -> bool {
    if a == KIND_MANIFOLD || b == KIND_MANIFOLD { return true; }
    return (a == KIND_SEAM && !kind_is_loose(b)) || (b == KIND_SEAM && !kind_is_loose(a));
}

// Does any triangle run from wedge `a` to wedge `b`?
fn has_edge(words: EditWords, w: Workspace, a: u32, b: u32) -> bool {
    let p = place_of(words, w, a);
    let end = (*words)[w.fan_first + p + 1u];
    for (var s = (*words)[w.fan_first + p]; s < end; s++) {
        let c = (*words)[w.fan + s];
        if (*words)[w.tri + c] == a && (*words)[w.tri + next_corner(c)] == b { return true; }
    }
    return false;
}

/// Finds the edges at `wedge` with a triangle on one side only. Returns where
/// the outgoing one ends, then where the incoming one starts. Each is `INVALID`
/// if there is none and `wedge` itself if there are several.
public fn open_edges(words: EditWords, w: Workspace, wedge: u32) -> vec2u {
    var open = vec2u(INVALID);
    let p = place_of(words, w, wedge);
    let end = (*words)[w.fan_first + p + 1u];
    for (var s = (*words)[w.fan_first + p]; s < end; s++) {
        let c = (*words)[w.fan + s];
        if (*words)[w.tri + c] != wedge { continue; }
        let to = (*words)[w.tri + next_corner(c)];
        let back = (*words)[w.tri + previous_corner(c)];
        // A triangle that repeats a vertex hides the open edges beside it.
        if to == wedge || back == wedge { return vec2u(wedge); }
        if !has_edge(words, w, to, wedge) { open.x = select(wedge, to, open.x == INVALID); }
        if !has_edge(words, w, wedge, back) { open.y = select(wedge, back, open.y == INVALID); }
    }
    return open;
}

// One open edge on this side, as opposed to none or several.
fn single(end: u32, wedge: u32) -> bool {
    return end != INVALID && end != wedge;
}

fn same_place(words: EditWords, w: Workspace, a: u32, b: u32) -> bool {
    return place_of(words, w, a) == place_of(words, w, b);
}

/// Returns the kind of the vertex at `place`, from the open edges stored for
/// each wedge. Ignores locks requested by the caller.
public fn classify_place(words: EditWords, w: Workspace, place: u32) -> u32 {
    let a = (*words)[w.wedge_first + place];
    let count = (*words)[w.wedge_first + place + 1u] - a;
    let out = (*words)[w.next + a];
    let back = (*words)[w.previous + a];
    if count == 1u {
        if out == INVALID && back == INVALID { return KIND_MANIFOLD; }
        // A seam ends here. Both its sides meet at the same neighbor.
        if out != INVALID && back != INVALID && back != a && same_place(words, w, out, back) {
            return KIND_SEAM;
        }
        return select(KIND_LOCKED, KIND_BORDER, out != a && back != a);
    }
    if count != 2u { return KIND_LOCKED; }

    // The two sides of a seam run in opposite directions between the same places.
    let b = a + 1u;
    let out_b = (*words)[w.next + b];
    let back_b = (*words)[w.previous + b];
    if !single(out, a) || !single(back, a) || !single(out_b, b) || !single(back_b, b) { return KIND_LOCKED; }
    let seam = same_place(words, w, back, out_b) && same_place(words, w, out, back_b) && !same_place(words, w, back, out);
    return select(KIND_LOCKED, KIND_SEAM, seam);
}

/// Returns the kind that a seam or locked vertex gets in a permissive job.
public fn loose_kind(words: EditWords, w: Workspace, place: u32) -> u32 {
    let end = (*words)[w.fan_first + place + 1u];
    for (var s = (*words)[w.fan_first + place]; s < end; s++) {
        let to = corner_place(words, w, next_corner((*words)[w.fan + s]));
        if !places_joined(words, w, to, place) { return KIND_FRINGE; }
    }
    return KIND_COMPLEX;
}

// Does any triangle run from place `a` to place `b`?
fn places_joined(words: EditWords, w: Workspace, a: u32, b: u32) -> bool {
    let end = (*words)[w.fan_first + a + 1u];
    for (var s = (*words)[w.fan_first + a]; s < end; s++) {
        if corner_place(words, w, next_corner((*words)[w.fan + s])) == b { return true; }
    }
    return false;
}

/// Returns where a vertex of a loose kind goes when its position merges into that
/// of wedge `kept`. If the two are joined by an edge with a triangle on one side
/// only, it follows that edge, so that the attributes on its side continue.
public fn loose_target(words: EditWords, w: Workspace, wedge: u32, kept: u32) -> u32 {
    let to = place_of(words, w, kept);
    let out = (*words)[w.next + wedge];
    if out != INVALID && place_of(words, w, out) == to { return out; }
    let back = (*words)[w.previous + wedge];
    if back != INVALID && place_of(words, w, back) == to { return back; }
    return kept;
}
