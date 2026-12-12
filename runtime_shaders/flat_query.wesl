// The crate's query kernel on the packed flat layout, linked with the
// `mesh_read_only` condition so the mesh is bound read-only. One workgroup
// per mesh; dispatch at least `mesh_count` workgroups along x. A workgroup
// past `mesh_count`, or whose mesh `mesh_desc_checked_rows` refuses, writes
// nothing. Each output row is written by one lane, so the results do not
// depend on the workgroup size, except the rounding of `summary`'s total
// area.
//
// Three entry points, each with its own bindings:
//
// - `geometry`: from `positions` at each mesh's vertex base, each face's
//   centroid and area (`face_geometry[2 * (face_base + f)]`, area in `w`)
//   and unit normal (the next row, `w` zero); each vertex's normal, the
//   normalized sum of its faces' area vectors (`w` 1 when its walk finished,
//   0 otherwise); and one smoothing step into `smoothed`, moving each vertex
//   `lambda` of the way to the mean of its neighbours. Boundary vertices,
//   vertices with no edge and vertices whose walk did not finish keep their
//   position. Zero-area faces have a zero normal.
// - `topology`: per vertex, eight words at `8 * (vertex_base + v)`: valence
//   (`INVALID` if the walk did not finish), whether it is on the boundary,
//   how its walk ended, the steps it took, and one more than the largest
//   edge, face and far vertex it met (0 if none), then how many steps had no
//   face after them. Per face, four words at `4 * (face_base + f)`: its three
//   neighbours, then 0. Per edge, four words at `4 * (edge_base + e)`:
//   whether it is on the boundary, its diamond's status, the existing-edge
//   check's answer for an ok diamond (`INVALID` otherwise), and the
//   diamond's c (`INVALID` unless ok).
// - `summary`: one block of `SUMMARY_WORDS` (16) words per mesh, at
//   `16 * m` in `summaries` for mesh `m`, written by lane 0:
//   - word 0: Workgroup scratch words found missing, `scratch_max_missing`. When
//     it is not zero, a reduction ran out of scratch and words 1 to 15 must
//     be discarded.
//   - words 1 to 6: vertices with an edge, isolated vertices, edges, faces,
//     boundary edges (`reduce::mesh_topology_counts`), then the Euler
//     characteristic `vertices - edges + faces` as an `i32`.
//   - word 7: total area of the faces, an `f32`. The sum's rounding depends on
//     the workgroup size.
//   - words 8 to 13: the bounding box of the vertices with an edge, minimum
//     then maximum x, y and z, as `f32`.
//   - words 14 and 15: the shortest and longest edge, as `f32`.
//   With no vertex with an edge, the box's minimum is `0x7f7fffff`
//   (`f32` max) in each component and its maximum `0xff7fffff` (its
//   negation); with no edge, the same for the shortest and longest edge. An
//   empty result shows as a minimum above its maximum. A face or edge whose
//   indices are out of range adds nothing. Positions must be finite, and
//   small enough that areas and their sum stay finite; otherwise words 7 to
//   15 are unspecified, and word 0 does not say so.
//
// Walks and the existing-edge check take at most `limit` steps. `summary`
// uses shared workgroup scratch, so the kernel must run with workgroup
// memory zero-filled (wgpu's default).
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::geom::triangle::{
    triangle_centroid_3d, triangle_area_3d, triangle_normal, triangle_area_vector,
};
import nibe_gpu::math::vector::normalize_or_zero_vec3f;
import nibe_gpu::collectives::reduce::{reduce_sum_f32, reduce_min_max_f32, reduce_min_max_vec3f, MinMax_f32, MinMax_vec3f};
import workgroup::scratch::scratch_max_missing;
import package::shaders::workgroup::layout::{
    INVALID, MeshDesc, CheckedMeshDesc, mesh_desc_checked_rows, edge_vertices, vertex_edge,
};
import package::shaders::workgroup::reduce::mesh_topology_counts;
import package::shaders::workgroup::query::{
    VERTEX_FAN_WALKING, VERTEX_FAN_DONE, vertex_fan_begin, vertex_fan_next,
    vertex_valence, vertex_is_boundary, edge_is_boundary, edge_diamond, face_neighbours,
    face_corners,
};
import package::shaders::workgroup::quad::edge_joined;

struct Params {
    mesh_count: u32,
    limit: u32,
    lambda: f32,
    pad: u32,
}

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read> positions: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> face_geometry: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> vertex_normals: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> smoothed: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> vertex_info: array<u32>;
@group(0) @binding(6) var<storage, read_write> face_info: array<u32>;
@group(0) @binding(7) var<storage, read_write> edge_info: array<u32>;
@group(0) @binding(8) var<uniform> params: Params;
@group(0) @binding(9) var<storage, read_write> summaries: array<u32>;

// Words in each mesh's block in `summaries`.
const SUMMARY_WORDS: u32 = 16u;
// Returns the largest finite `f32`, the neutral value of a minimum. Built
// from its bits in a function because `wesl` 0.6 links the literal into a
// form Tint rejects, and Naga cannot evaluate `bitcast` in a constant; see
// Nibe's known issue "Largest `f32` literal after linking with `wesl`".
fn largest() -> f32 {
    return bitcast<f32>(0x7f7fffffu);
}

// Returns the checked descriptor of this workgroup's mesh and whether every
// lane should go on, the same in every lane. Every lane calls it.
fn load(group: u32, ctx: WorkgroupContext) -> CheckedMeshDesc {
    var checked = mesh_desc_checked_rows(&mesh, group);
    checked.ok = broadcast_u32(select(0u, 1u, checked.ok), 0u, ctx) == 1u;
    return checked;
}

// Returns the position of vertex `v` of mesh `d`.
fn position(d: MeshDesc, v: u32) -> vec3f {
    return positions[d.vertex_base + v].xyz;
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn geometry(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= params.mesh_count {
        return;
    }
    let checked = load(group.x, ctx);
    if !checked.ok {
        return;
    }
    let d = checked.desc;

    // Each face's centroid, area and normal.
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        let corners = face_corners(&mesh, d, f);
        var first = vec4(0.0);
        var second = vec4(0.0);
        if corners.x != INVALID {
            let a = position(d, corners.x);
            let b = position(d, corners.y);
            let c = position(d, corners.z);
            first = vec4(triangle_centroid_3d(a, b, c), triangle_area_3d(a, b, c));
            second = vec4(triangle_normal(a, b, c), 0.0);
        }
        face_geometry[2u * (d.face_base + f)] = first;
        face_geometry[2u * (d.face_base + f) + 1u] = second;
    }

    // Each vertex's normal and smoothed position, from one walk around it.
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        var area = vec3(0.0);
        var around = vec3(0.0);
        var fan = vertex_fan_begin(&mesh, d, v, params.limit);
        loop {
            fan = vertex_fan_next(&mesh, d, fan);
            if fan.state != VERTEX_FAN_WALKING {
                break;
            }
            around += position(d, fan.far);
            let corners = face_corners(&mesh, d, fan.face);
            if corners.x != INVALID {
                area += triangle_area_vector(
                    position(d, corners.x), position(d, corners.y), position(d, corners.z),
                );
            }
        }
        let done = fan.state == VERTEX_FAN_DONE;
        vertex_normals[d.vertex_base + v] = vec4(normalize_or_zero_vec3f(area), select(0.0, 1.0, done));

        let source = positions[d.vertex_base + v];
        var moved = source.xyz;
        if done && fan.steps != 0u && !vertex_is_boundary(&mesh, d, v) {
            moved += params.lambda * (around / f32(fan.steps) - source.xyz);
        }
        smoothed[d.vertex_base + v] = vec4(moved, source.w);
    }
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn topology(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= params.mesh_count {
        return;
    }
    let checked = load(group.x, ctx);
    if !checked.ok {
        return;
    }
    let d = checked.desc;

    // Per vertex: the queries, then one walk recorded step by step.
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        var top = vec3(0u);
        var open_steps = 0u;
        var fan = vertex_fan_begin(&mesh, d, v, params.limit);
        loop {
            fan = vertex_fan_next(&mesh, d, fan);
            if fan.state != VERTEX_FAN_WALKING {
                break;
            }
            top.x = max(top.x, fan.edge + 1u);
            top.z = max(top.z, fan.far + 1u);
            if fan.face == INVALID {
                open_steps += 1u;
            } else {
                top.y = max(top.y, fan.face + 1u);
            }
        }
        let at = 8u * (d.vertex_base + v);
        let words = array(
            vertex_valence(&mesh, d, v, params.limit), select(0u, 1u, vertex_is_boundary(&mesh, d, v)),
            fan.state, fan.steps, top.x, top.y, top.z, open_steps,
        );
        for (var k = 0u; k < 8u; k++) {
            vertex_info[at + k] = words[k];
        }
    }

    // Per face: its neighbours.
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        let across = face_neighbours(&mesh, d, f);
        let at = 4u * (d.face_base + f);
        face_info[at] = across.x;
        face_info[at + 1u] = across.y;
        face_info[at + 2u] = across.z;
        face_info[at + 3u] = 0u;
    }

    // Per edge: boundary, diamond and existing-edge check.
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let q = edge_diamond(&mesh, d, e);
        let at = 4u * (d.edge_base + e);
        edge_info[at] = select(0u, 1u, edge_is_boundary(&mesh, d, e));
        edge_info[at + 1u] = q.status;
        var joined = INVALID;
        var c = INVALID;
        if q.ok {
            joined = edge_joined(&mesh, d, q, params.limit);
            c = q.c;
        }
        edge_info[at + 2u] = joined;
        edge_info[at + 3u] = c;
    }
}

fn mesh_area(d: MeshDesc, ctx: WorkgroupContext) -> f32 {
    // Total area: each lane sums its faces, then one reduction.
    var area = 0.0;
    for (var f = ctx.index; f < d.face_count; f += WORKGROUP_SIZE) {
        let corners = face_corners(&mesh, d, f);
        if corners.x != INVALID {
            area += triangle_area_3d(position(d, corners.x), position(d, corners.y), position(d, corners.z));
        }
    }
    return reduce_sum_f32(area, ctx);
}

fn mesh_bounds(d: MeshDesc, ctx: WorkgroupContext) -> MinMax_vec3f {
    // Bounding box of the vertices with an edge: one reduction.
    var low = vec3(largest());
    var high = vec3(-largest());
    for (var v = ctx.index; v < d.vertex_count; v += WORKGROUP_SIZE) {
        if vertex_edge(&mesh, d, v) != INVALID {
            low = min(low, position(d, v));
            high = max(high, position(d, v));
        }
    }
    return reduce_min_max_vec3f(low, high, ctx);
}

fn mesh_lengths(d: MeshDesc, ctx: WorkgroupContext) -> MinMax_f32 {
    // Shortest and longest edge: one reduction.
    var shortest = largest();
    var longest = -largest();
    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let ends = edge_vertices(&mesh, d, e);
        if ends.x < d.vertex_count && ends.y < d.vertex_count {
            let length = distance(position(d, ends.x), position(d, ends.y));
            shortest = min(shortest, length);
            longest = max(longest, length);
        }
    }
    return reduce_min_max_f32(shortest, longest, ctx);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn summary(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= params.mesh_count {
        return;
    }
    let checked = load(group.x, ctx);
    if !checked.ok {
        return;
    }
    let d = checked.desc;

    // Element counts: one reduction.
    let counts = mesh_topology_counts(&mesh, d, ctx);

    let total_area = mesh_area(d, ctx);
    let bounds = mesh_bounds(d, ctx);
    let lengths = mesh_lengths(d, ctx);

    // Whether any reduction ran out of scratch, then the block.
    let missing = scratch_max_missing(ctx);
    if ctx.index == 0u {
        let euler = i32(counts.vertices) - i32(counts.edges) + i32(counts.faces);
        let words = array(
            missing, counts.vertices, counts.isolated, counts.edges, counts.faces, counts.boundary_edges,
            bitcast<u32>(euler), bitcast<u32>(total_area),
            bitcast<u32>(bounds.min.x), bitcast<u32>(bounds.min.y), bitcast<u32>(bounds.min.z),
            bitcast<u32>(bounds.max.x), bitcast<u32>(bounds.max.y), bitcast<u32>(bounds.max.z),
            bitcast<u32>(lengths.min), bitcast<u32>(lengths.max),
        );
        for (var k = 0u; k < SUMMARY_WORDS; k++) {
            summaries[SUMMARY_WORDS * group.x + k] = words[k];
        }
    }
}

// Time the individual operations behind summary on identical bindings.
// This entry point is linked only by the benchmark. params.limit selects
// the operation. Output slots match the corresponding summary words.
@if(bench_reductions)
@compute @workgroup_size(WORKGROUP_SIZE)
fn measure(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= params.mesh_count {
        return;
    }
    let checked = load(group.x, ctx);
    if !checked.ok {
        return;
    }
    let d = checked.desc;
    let at = SUMMARY_WORDS * group.x;
    if params.limit == 1u {
        let counts = mesh_topology_counts(&mesh, d, ctx);
        if ctx.index == 0u {
            summaries[at + 1u] = counts.vertices;
            summaries[at + 2u] = counts.isolated;
            summaries[at + 3u] = counts.edges;
            summaries[at + 4u] = counts.faces;
            summaries[at + 5u] = counts.boundary_edges;
        }
    } else if params.limit == 2u {
        let area = mesh_area(d, ctx);
        if ctx.index == 0u {
            summaries[at + 7u] = bitcast<u32>(area);
        }
    } else if params.limit == 3u {
        let bounds = mesh_bounds(d, ctx);
        if ctx.index == 0u {
            for (var k = 0u; k < 3u; k++) {
                summaries[at + 8u + k] = bitcast<u32>(bounds.min[k]);
                summaries[at + 11u + k] = bitcast<u32>(bounds.max[k]);
            }
        }
    } else {
        let lengths = mesh_lengths(d, ctx);
        if ctx.index == 0u {
            summaries[at + 14u] = bitcast<u32>(lengths.min);
            summaries[at + 15u] = bitcast<u32>(lengths.max);
        }
    }
    let missing = scratch_max_missing(ctx);
    if ctx.index == 0u {
        summaries[at] = missing;
    }
}
