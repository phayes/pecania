//! Temporary tables for one simplification job. A *wedge* represents one input vertex
//! used by the job. A *place* represents a position. At a UV seam, for example, two
//! wedges can occupy one place. Wedges at the same place have consecutive indices.
import package::mesh::layout::{ClaimWords, EditWords};
import package::simplification::quadric::{Quadric, QUADRIC_WORDS};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::collectives::scan::inclusive_scan_sum_total;

public const STATE_WORDS = 8u;

// Starting word of each table. Corner tables have `corners` rows. Other data tables
// have `vertices` rows. Each offset table needs one extra end marker.
public struct Workspace {
    corners: u32,
    vertices: u32,
    state: u32,
    // Per corner: its wedge.
    tri: u32,
    // Corners grouped by place. Free between rounds.
    fan: u32,
    // Four words per corner for sort_edits.
    keys: u32,
    // Two words per edit: the wedge to remove, then the wedge to keep.
    ends: u32,
    // Per edit: how many triangles it removes.
    gain: u32,
    // Decision for each edit in cost order.
    fate: u32,
    // Per wedge.
    source: u32,
    place: u32,
    next: u32,
    previous: u32,
    moved: u32,
    // Per place.
    fan_first: u32,
    wedge_first: u32,
    kind: u32,
    mark: u32,
    point: u32,
    quadric: u32,
    // Each wedge stores a quadric, four words per attribute gradient and one value per
    // attribute.
    shading: u32,
    attributes: u32,
    // Two claim words per vertex, in the atomic buffer.
    claims: u32,
}

const CORNER_WORDS = 10u;
const VERTEX_WORDS = 9u + 3u + QUADRIC_WORDS;

/// Returns the ordinary storage words for one job. Keep `corners` and `vertices` at
/// most 2^22 and `attributes` at most 16.
public fn workspace_words(corners: u32, vertices: u32, attributes: u32) -> u32 {
    return STATE_WORDS + CORNER_WORDS * corners + (VERTEX_WORDS + shading_words(attributes)) * vertices + 2u;
}

/// Words per wedge in the `shading` table.
public fn shading_words(attributes: u32) -> u32 {
    return select(QUADRIC_WORDS + 5u * attributes, 0u, attributes == 0u);
}

public fn workspace_claims(vertices: u32) -> u32 {
    return 2u * vertices;
}

public fn workspace_at(base: u32, claims: u32, corners: u32, vertices: u32, attributes: u32) -> Workspace {
    let tri = base + STATE_WORDS;
    let source = tri + CORNER_WORDS * corners;
    let fan_first = source + 5u * vertices;
    let wedge_first = fan_first + vertices + 1u;
    let kind = wedge_first + vertices + 1u;
    return Workspace(
        corners, vertices, base,
        tri, tri + corners, tri + 2u * corners, tri + 6u * corners, tri + 8u * corners, tri + 9u * corners,
        source, source + vertices, source + 2u * vertices, source + 3u * vertices, source + 4u * vertices,
        fan_first, wedge_first, kind, kind + vertices, kind + 2u * vertices, kind + 5u * vertices,
        kind + (5u + QUADRIC_WORDS) * vertices, attributes,
        claims,
    );
}

public fn next_corner(c: u32) -> u32 {
    return select(c + 1u, c - 2u, c % 3u == 2u);
}

public fn previous_corner(c: u32) -> u32 {
    return select(c - 1u, c + 2u, c % 3u == 0u);
}

public fn place_of(words: EditWords, w: Workspace, wedge: u32) -> u32 {
    return (*words)[w.place + wedge];
}

public fn corner_place(words: EditWords, w: Workspace, corner: u32) -> u32 {
    return (*words)[w.place + (*words)[w.tri + corner]];
}

public fn point_at(words: EditWords, w: Workspace, place: u32) -> vec3f {
    let at = w.point + 3u * place;
    return bitcast<vec3f>(vec3u((*words)[at], (*words)[at + 1u], (*words)[at + 2u]));
}

public fn set_point(words: EditWords, w: Workspace, place: u32, point: vec3f) {
    let at = w.point + 3u * place;
    let bits = bitcast<vec3u>(point);
    for (var k = 0u; k < 3u; k++) { (*words)[at + k] = bits[k]; }
}

public fn load_quadric(words: EditWords, at: u32) -> Quadric {
    var v: array<f32, 11>;
    for (var k = 0u; k < QUADRIC_WORDS; k++) { v[k] = bitcast<f32>((*words)[at + k]); }
    return Quadric(vec3f(v[0], v[1], v[2]), vec3f(v[3], v[4], v[5]), vec3f(v[6], v[7], v[8]), v[9], v[10]);
}

public fn store_quadric(words: EditWords, at: u32, q: Quadric) {
    let v = array<f32, 11>(
        q.squares.x, q.squares.y, q.squares.z,
        q.products.x, q.products.y, q.products.z,
        q.linear.x, q.linear.y, q.linear.z,
        q.constant, q.weight,
    );
    for (var k = 0u; k < QUADRIC_WORDS; k++) { (*words)[at + k] = bitcast<u32>(v[k]); }
}

public fn place_quadric(words: EditWords, w: Workspace, place: u32) -> Quadric {
    return load_quadric(words, w.quadric + QUADRIC_WORDS * place);
}

public fn set_place_quadric(words: EditWords, w: Workspace, place: u32, q: Quadric) {
    store_quadric(words, w.quadric + QUADRIC_WORDS * place, q);
}

/// A lane owns rows from `begin` up to but excluding `end`. Consecutive blocks keep
/// scans in row order.
public struct Block {
    begin: u32,
    end: u32,
}

public fn lane_block(count: u32, ctx: WorkgroupContext) -> Block {
    let width = count / WORKGROUP_SIZE + u32(count % WORKGROUP_SIZE != 0u);
    let begin = min(count, ctx.index * width);
    return Block(begin, min(count, begin + width));
}

/// Groups corners by position in no particular order. For position `p`, read `fan` from
/// `fan_first[p]` up to but excluding `fan_first[p + 1]`.
///
/// Every lane must call in uniform control flow with one free scratch word per lane.
/// Order earlier writes before calling. The scan synchronizes scratch and storage
/// barriers separate phases and complete the writes.
public fn rebuild_fans(words: EditWords, claims: ClaimWords, w: Workspace, corners: u32, places: u32, ctx: WorkgroupContext) {
    for (var p = ctx.index; p < places; p += WORKGROUP_SIZE) {
        atomicStore(&(*claims)[w.claims + p], 0u);
    }
    storageBarrier();
    for (var c = ctx.index; c < corners; c += WORKGROUP_SIZE) {
        atomicAdd(&(*claims)[w.claims + corner_place(words, w, c)], 1u);
    }
    storageBarrier();

    // Turn the counts into the first row of each place.
    let block = lane_block(places, ctx);
    var count = 0u;
    for (var p = block.begin; p < block.end; p++) {
        count += atomicLoad(&(*claims)[w.claims + p]);
    }
    let scan = inclusive_scan_sum_total(count, ctx);
    var first = scan.through - count;
    for (var p = block.begin; p < block.end; p++) {
        let size = atomicLoad(&(*claims)[w.claims + p]);
        (*words)[w.fan_first + p] = first;
        atomicStore(&(*claims)[w.claims + p], first);
        first += size;
    }
    if ctx.index == 0u { (*words)[w.fan_first + places] = corners; }
    storageBarrier();

    for (var c = ctx.index; c < corners; c += WORKGROUP_SIZE) {
        let slot = atomicAdd(&(*claims)[w.claims + corner_place(words, w, c)], 1u);
        (*words)[w.fan + slot] = c;
    }
    storageBarrier();
}

/// Removes triangles with fewer than three distinct positions and returns the remaining
/// corner count. Preserves triangle order and overwrites the fans.
///
/// Every lane must call in uniform control flow with one free scratch word per lane.
/// Order earlier writes before calling. The scan synchronizes scratch and storage
/// barriers separate the copies and complete the writes.
public fn drop_collapsed(words: EditWords, w: Workspace, corners: u32, ctx: WorkgroupContext) -> u32 {
    let block = lane_block(corners / 3u, ctx);
    var count = 0u;
    for (var f = block.begin; f < block.end; f++) { count += u32(is_open(words, w, f)); }
    let scan = inclusive_scan_sum_total(count, ctx);
    var to = scan.through - count;
    for (var f = block.begin; f < block.end; f++) {
        if !is_open(words, w, f) { continue; }
        for (var k = 0u; k < 3u; k++) {
            (*words)[w.fan + 3u * to + k] = (*words)[w.tri + 3u * f + k];
        }
        to++;
    }
    storageBarrier();
    let kept = 3u * broadcast_u32(scan.total, 0u, ctx);
    for (var c = ctx.index; c < kept; c += WORKGROUP_SIZE) {
        (*words)[w.tri + c] = (*words)[w.fan + c];
    }
    storageBarrier();
    return kept;
}

fn is_open(words: EditWords, w: Workspace, face: u32) -> bool {
    let a = corner_place(words, w, 3u * face);
    let b = corner_place(words, w, 3u * face + 1u);
    let c = corner_place(words, w, 3u * face + 2u);
    return a != b && b != c && c != a;
}
