//! Decide where each vertex may move during simplification. A vertex on the
//! outer border must stay on the border, for example, and one on a UV seam must
//! stay on the seam.

// Provenance: ported from meshoptimizer's src/simplifier.cpp, MIT.
// See THIRD_PARTY_NOTICES.
import package::mesh::layout::{EditWords, INVALID};
import package::simplification::internal::workspace::{
    Workspace, next_corner, previous_corner, place_of,
};

/// Surrounded by triangles that share all attributes. May move anywhere.
public const KIND_MANIFOLD = 0u;
/// On the outer border of the surface. Moves along the border.
public const KIND_BORDER = 1u;
/// On a line where attributes such as UVs change. Moves along that line.
public const KIND_SEAM = 2u;
/// Must not move.
public const KIND_LOCKED = 5u;

/// Returns whether a vertex of kind `removed` may merge into one of kind `kept`.
public fn kind_can_collapse(removed: u32, kept: u32) -> bool {
    switch removed {
        case KIND_MANIFOLD: { return true; }
        case KIND_BORDER: { return kept == KIND_BORDER || kept == KIND_LOCKED; }
        case KIND_SEAM: { return kept == KIND_SEAM || kept == KIND_LOCKED; }
        default: { return false; }
    }
}

/// Returns whether an edge between vertices of these kinds always has a
/// triangle on both sides, so each direction of the edge appears once.
public fn kind_has_opposite(a: u32, b: u32) -> bool {
    return a == KIND_MANIFOLD || b == KIND_MANIFOLD || a == KIND_SEAM || b == KIND_SEAM;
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
