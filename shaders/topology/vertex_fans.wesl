//! List the two neighbors of each vertex in every triangle that uses it.
//!
//! A vertex fan groups these pairs by vertex. First build the [edge ring](edge_ring_step)
//! and [corner lists](vertex_corners_step) from the same triangles. The fan follows the sorted
//! corner list, so you can reuse its offsets. For vertex `v`, call [`read_fan`] for each index from
//! `first[v]` up to but excluding `first[v + 1]`. Skip entries where `usable` is false.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::dispatch::linear_invocation_index;
import package::topology::edge_ring::{EDGES_READY, EdgeRing, Triangles, next_in_face};
import package::topology::vertex_corners::CORNERS_READY;

/// The neighbor lists are ready to read.
public const FANS_READY = 1u;
/// A prerequisite failed, a count exceeds its limit or a buffer is too small.
public const FANS_INPUT = 2u;

/// Maximum vertex count. Each neighbor index shares a word with two bits of edge information.
public const FAN_VERTICES = 0x3fffffffu;

// The top two bits describe the edge. Zero means two faces traverse it in opposite directions.
private const EDGE_KIND = 0xc0000000u;
private const CROWDED = 0x40000000u;
private const BORDER = 0x80000000u;
private const FLIPPED = 0xc0000000u;

/// Mesh dimensions for [`vertex_fans_step`].
public struct FanStep {
    /// Number of rows in the triangle list, including unused rows.
    faces: u32,
    /// Number of vertices used to build the corner lists, including isolated vertices.
    vertices: u32,
    padding: vec2u,
}

/// Check this report before reading the neighbor lists.
public struct FanReport {
    /// Only `FANS_READY` indicates success. On `FANS_INPUT`, discard the output.
    status: u32,
    padding: array<u32, 3>,
}

/// The two neighbors of a vertex in one triangle and the edges that connect them to it.
public struct FanFace {
    /// Index that follows the vertex in the triangle's cyclic order.
    next: u32,
    /// Index that precedes the vertex in the same order.
    previous: u32,
    /// Number of these two edges that belong to just one face.
    borders: u32,
    /// True if at least three faces share either edge.
    crowded: bool,
    /// True if exactly two faces share either edge and traverse it in the same direction.
    flipped: bool,
    /// False for unused rows and triangles with repeated indices. Ignore the other fields then.
    usable: bool,
}

/// Neighbor lists for [`read_fan`]. Bind the entire buffer so the reader can find the second half.
/// The first half stores the next indices and the second stores the previous indices.
public alias Fans = ptr<storage, array<u32>, read>;

/// Returns the neighbors and edge information for sorted corner `k`. Check for `FANS_READY` first.
/// Use the corner's position in the sorted list as `k`.
public fn read_fan(fans: Fans, k: u32) -> FanFace {
    let row = vec2u((*fans)[k], (*fans)[arrayLength(fans) / 2u + k]);
    let index = row & vec2u(FAN_VERTICES);
    let kind = row & vec2u(EDGE_KIND);
    let borders = u32(kind.x == BORDER) + u32(kind.y == BORDER);
    return FanFace(index.x, index.y, borders, any(kind == vec2u(CROWDED)),
                   any(kind == vec2u(FLIPPED)), index.x != index.y);
}

private fn edge_mark(triangles: Triangles, ring: EdgeRing, corner: u32) -> u32 {
    let other = (*ring)[corner];
    if other == corner { return BORDER; }
    if (*ring)[other] != corner { return CROWDED; }
    return select(0u, FLIPPED, (*triangles)[corner] == (*triangles)[other]);
}

/// Writes one neighbor pair per corner and sets the status in `report`. Pass the edge ring status
/// as `edges` and the corner list status as `corner_status`. Use the same triangle list and counts
/// that produced both reports.
///
/// For each triangle row, reserve three words each in `triangles`, `ring` and `corners`, and six
/// in `fans`. Dispatch at least one lane per corner (`3 * faces`) and at least one workgroup even
/// for an empty list. Every lane calls in uniform control flow with the same `step`. No workgroup
/// scratch or barriers are needed.
public fn vertex_fans_step(step: FanStep, triangles: Triangles, ring: EdgeRing, edges: u32,
        corners: ptr<storage, array<u32>, read>, corner_status: u32,
        fans: ptr<storage, array<u32>, read_write>,
        report: ptr<storage, FanReport, read_write>,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    let count = 3u * step.faces;
    let half = arrayLength(fans) / 2u;
    let room = min(min(arrayLength(triangles), arrayLength(ring)), min(arrayLength(corners), half));
    let ready = edges == EDGES_READY && corner_status == CORNERS_READY
        && step.vertices <= FAN_VERTICES && step.faces <= 0x55555555u && count <= room;
    if i == 0u { (*report).status = select(FANS_INPUT, FANS_READY, ready); }
    if !ready || i >= count { return; }

    let corner = (*corners)[i];
    let after = next_in_face(corner);
    let before = next_in_face(after);
    let v = vec3u((*triangles)[corner], (*triangles)[after], (*triangles)[before]);
    // Equal neighbors tell read_fan to skip this entry. Mark both words so smoothing also detects
    // repeated indices when it reads only the first half of the buffer.
    var row = vec2u(FLIPPED | v.x);
    if !any(v == v.yzx) {
        row = v.yz | vec2u(edge_mark(triangles, ring, corner), edge_mark(triangles, ring, before));
    }
    (*fans)[i] = row.x;
    (*fans)[half + i] = row.y;
}
