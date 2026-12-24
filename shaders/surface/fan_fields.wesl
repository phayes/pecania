//! Compute vertex normals, smoothed positions or curvature from neighboring triangles.
//!
//! Build the [vertex fans](../topology/vertex_fans.md) once and reuse them as positions change.
//! Rebuild them when the triangle indices change. Vertices with different indices stay separate
//! even at identical positions, so a texture seam can act as a border.
//!
//! Each operation ignores triangles with repeated indices. Their corners still count toward
//! [`FIELD_FACES`].
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::bits::float::classify::is_finite_bits_vec3f;
import nibe_gpu::dispatch::linear_invocation_index;
import nibe_gpu::geom::triangle::triangle_area_vector;
import nibe_gpu::math::integer::wide::{add_u64, u64_from_u32};
import package::mesh::layout::INVALID;
import package::surface::curvature::{
    CURVATURE_BOUNDARY, CURVATURE_INTERIOR, CURVATURE_ISOLATED, CURVATURE_UNDEFINED, VertexCurvature,
};
import package::surface::internal::curvature_terms::{angle_ticks, defect, triangle_cotangents};
import package::surface::smooth::{Motion, displaced_position};
import package::topology::vertex_fans::{FANS_READY, FAN_VERTICES, Fans, read_fan};

/// The pass completed. Check `undefined` for vertices without a reliable measurement.
public const FIELD_READY = 1u;
/// The fans are unavailable or a buffer lacks space for the requested rows.
public const FIELD_INPUT = 2u;
/// A normal's area sum or a smoothed position contains an infinity or NaN at `first_bad`.
public const FIELD_NONFINITE = 3u;
/// The corner count at `first_bad` exceeds [`FIELD_FACES`].
public const FIELD_LIMIT = 4u;

/// Maximum number of triangle corners that can refer to one vertex.
public const FIELD_FACES = 1048576u;

/// Reset the report before computing any values.
public const FIELD_BEGIN = 0u;
/// Write one output row per vertex.
public const FIELD_RUN = 1u;
/// Finalize the status and identify the first failing vertex.
public const FIELD_FINISH = 2u;

/// Parameters for one stage of a vertex calculation.
public struct FieldStep {
    /// Which stage to dispatch. Use `FIELD_BEGIN`, then `FIELD_RUN`, then `FIELD_FINISH`.
    action: u32,
    /// Number of vertices in the fan input, including vertices without faces.
    vertices: u32,
    /// Number of triangle rows used to build the fans, including unused rows.
    faces: u32,
    /// Fraction of the distance to the neighbor average to move in one smoothing round. One moves
    /// all the way and a negative factor moves away. Normals and curvature ignore this value.
    factor: f32,
}

/// Summary of the calculation. Read the output only after `FIELD_FINISH` reports `FIELD_READY`.
public struct FieldReport {
    /// `FIELD_READY` on success, otherwise `FIELD_INPUT`, `FIELD_NONFINITE` or `FIELD_LIMIT`.
    status: u32,
    /// Number of vertices with usable faces but no reliable normal or curvature. Zero for
    /// smoothing or if the pass fails.
    undefined: u32,
    /// Lowest vertex index with a reported error, or `INVALID` if no vertex was flagged.
    first_bad: u32,
    padding: u32,
}

public alias FanPositions = ptr<storage, array<vec4f>, read>;
public alias FanStarts = ptr<storage, array<u32>, read>;
public alias FieldReports = ptr<storage, array<atomic<u32>, 4>, read_write>;

// Store twice the vertex index so atomicMin selects the lowest failing index. The low bit
// distinguishes a corner limit error from a nonfinite value until FIELD_FINISH.
private const FIRST_BAD = 2u;

private struct Turn {
    vertex: u32,
    // The vertex's fan starts at first and stops just before end.
    first: u32,
    end: u32,
    run: bool,
}

// Handle setup and reporting for all three operations. Only lanes with run set may read a fan.
private fn take_turn(step: FieldStep, positions: FanPositions, first: FanStarts, fans: Fans,
             fan_status: u32, rows: u32, report: FieldReports,
             group: vec3u, groups: vec3u, ctx: WorkgroupContext) -> Turn {
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    if step.action == FIELD_BEGIN {
        if i == 0u {
            for (var word = 0u; word < 4u; word++) { atomicStore(&(*report)[word], 0u); }
            atomicStore(&(*report)[FIRST_BAD], INVALID);
        }
        return Turn();
    }

    let ready = fan_status == FANS_READY && step.vertices <= min(arrayLength(positions), rows)
        && step.vertices < arrayLength(first) && step.faces <= arrayLength(fans) / 6u;
    if step.action == FIELD_FINISH {
        if i == 0u { finish_field(ready, report); }
        return Turn();
    }

    if !ready || i >= step.vertices { return Turn(); }
    let begin = (*first)[i];
    let end = (*first)[i + 1u];
    if end - begin > FIELD_FACES {
        atomicMin(&(*report)[FIRST_BAD], 2u * i + 1u);
        return Turn();
    }
    return Turn(i, begin, end, true);
}

private fn finish_field(ready: bool, report: FieldReports) {
    let failure = atomicLoad(&(*report)[FIRST_BAD]);
    var status = FIELD_READY;
    if failure != INVALID {
        status = select(FIELD_NONFINITE, FIELD_LIMIT, (failure & 1u) != 0u);
        atomicStore(&(*report)[FIRST_BAD], failure / 2u);
    }
    if !ready { status = FIELD_INPUT; }
    if status != FIELD_READY { atomicStore(&(*report)[1], 0u); }
    atomicStore(&(*report)[0], status);
}

private fn check_finite(value: vec3f, vertex: u32, report: FieldReports) {
    if !all(is_finite_bits_vec3f(value)) { atomicMin(&(*report)[FIRST_BAD], 2u * vertex); }
}

private fn largest(v: vec3f) -> f32 {
    return max(abs(v.x), max(abs(v.y), abs(v.z)));
}

/// Writes a unit vector perpendicular to the surface at each vertex, with zero in the fourth
/// component. Each face contributes in proportion to its area. If the sum is too small to
/// distinguish from rounding error, the vertex gets zero and counts toward `undefined`. A vertex
/// without usable faces gets zero without increasing that count.
///
/// Use `first` from the corner lists, the matching `fans` buffer and its report status as
/// `fan_status`. Reserve one `vec4f` per vertex in both `positions` and `normals`. Only the first
/// three position components are used.
///
/// Dispatch `FIELD_BEGIN` with one workgroup, `FIELD_RUN` with at least one lane per vertex and
/// `FIELD_FINISH` with one workgroup. Keep the same report across dispatches. Every lane calls in
/// uniform control flow with the same `step` per dispatch. Separate dispatches synchronize the
/// stages. No workgroup scratch or explicit barriers are needed.
public fn fan_normals_step(step: FieldStep, positions: FanPositions, first: FanStarts, fans: Fans,
        fan_status: u32, normals: ptr<storage, array<vec4f>, read_write>, report: FieldReports,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let turn = take_turn(step, positions, first, fans, fan_status, arrayLength(normals), report,
                         group, groups, ctx);
    if !turn.run { return; }
    let p = (*positions)[turn.vertex].xyz;
    var area = vec3f();
    var rounding = 0.0;
    var faces = 0u;
    for (var k = turn.first; k < turn.end; k++) {
        let face = read_fan(fans, k);
        if !face.usable { continue; }
        faces++;
        let q = (*positions)[face.next].xyz;
        let r = (*positions)[face.previous].xyz;
        area += triangle_area_vector(p, q, r);
        rounding += largest(q - p) * largest(r - p) / 2097152.0;
    }
    check_finite(area, turn.vertex, report);

    // Nearly opposing faces can leave a sum dominated by rounding error. Scale reliable sums
    // before normalization so squaring tiny components does not round the length to zero.
    let size = largest(area);
    var normal = vec3f();
    if size > rounding {
        normal = normalize(area / size);
    } else if faces != 0u {
        atomicAdd(&(*report)[1], 1u);
    }
    (*normals)[turn.vertex] = vec4f(normal, 0.0);
}

// Sum offsets from one neighbor to preserve small differences far from the coordinate origin. A
// zero count means no average is available.
private struct Mean {
    origin: vec3f,
    count: u32,
    sum: vec3f,
}

// When every edge has two consistently oriented faces, each neighbor appears exactly once as the
// next vertex. A marked entry requests the general calculation instead.
private fn regular_mean(positions: FanPositions, fans: Fans, turn: Turn) -> Mean {
    // Measure offsets from the first neighbor in the buffer's first half.
    let origin = (*positions)[(*fans)[turn.first] & FAN_VERTICES].xyz;
    var sum = vec3f();
    var words = 0u;
    var k = turn.first;
    // Collect edge flags and position offsets for four consecutive corners at a time.
    for (; k + 4u <= turn.end; k += 4u) {
        let row = vec4u((*fans)[k], (*fans)[k + 1u], (*fans)[k + 2u], (*fans)[k + 3u]);
        words |= row.x | row.y | row.z | row.w;
        let near = row & vec4u(FAN_VERTICES);
        let a = (*positions)[near.x].xyz;
        let b = (*positions)[near.y].xyz;
        let c = (*positions)[near.z].xyz;
        let d = (*positions)[near.w].xyz;
        sum += (a - origin) + (b - origin) + (c - origin) + (d - origin);
    }
    for (; k < turn.end; k++) {
        let word = (*fans)[k];
        words |= word;
        sum += (*positions)[word & FAN_VERTICES].xyz - origin;
    }
    // Any high bit invalidates this shortcut, including the mark for a repeated index.
    return Mean(origin, select(turn.end - turn.first, 0u, words > FAN_VERTICES), sum);
}

// Count each neighbor once per shared face. A single border edge keeps the vertex fixed.
private fn weighted_mean(positions: FanPositions, fans: Fans, turn: Turn) -> Mean {
    var mean = Mean();
    for (var k = turn.first; k < turn.end; k++) {
        let face = read_fan(fans, k);
        if !face.usable { continue; }
        if face.borders != 0u { return Mean(); }
        let next = (*positions)[face.next].xyz;
        if mean.count == 0u { mean.origin = next; }
        mean.sum += (next - mean.origin) + ((*positions)[face.previous].xyz - mean.origin);
        mean.count += 2u;
    }
    return mean;
}

/// Writes new positions to `moved` while preserving the fourth component. Each round moves a
/// vertex by `step.factor` times the displacement to the average of its neighbors. Each shared
/// face contributes once to a neighbor's weight.
///
/// A vertex stays fixed if it lies on a border, has no usable faces or has a nonzero `locks`
/// entry. Positions with no listed corners are copied without checking for infinity or NaN.
///
/// Follow the dispatch sequence for [`fan_normals_step`]. Supply one `u32` lock and one row in
/// each of `positions` and `moved` per vertex. Use distinct position buffers. For more rounds,
/// swap the two buffers after each `FIELD_RUN` and repeat that stage before `FIELD_FINISH`.
public fn fan_smooth_step(step: FieldStep, positions: FanPositions, first: FanStarts, fans: Fans,
        fan_status: u32, locks: ptr<storage, array<u32>, read>,
        moved: ptr<storage, array<vec4f>, read_write>, report: FieldReports,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let rows = min(arrayLength(moved), arrayLength(locks));
    let turn = take_turn(step, positions, first, fans, fan_status, rows, report, group, groups, ctx);
    if !turn.run { return; }
    let p = (*positions)[turn.vertex];
    var motion = Motion(vec3f(), p.xyz, true);
    if (*locks)[turn.vertex] == 0u && turn.first != turn.end {
        var mean = regular_mean(positions, fans, turn);
        if mean.count == 0u { mean = weighted_mean(positions, fans, turn); }
        if mean.count != 0u {
            let offset = mean.sum / f32(mean.count);
            motion = Motion((mean.origin - p.xyz) + offset, mean.origin + offset, true);
        }
    }
    let result = displaced_position(p, motion, step.factor);
    // A weld can leave unreferenced rows with arbitrary coordinates. Check only referenced rows.
    if turn.first != turn.end { check_finite(result.xyz, turn.vertex, report); }
    (*moved)[turn.vertex] = result;
}

/// Writes one [curvature estimate](curvature.md#vertexcurvature) per vertex. Vertices without
/// usable faces get `CURVATURE_ISOLATED`. An edge shared by three or more faces makes curvature
/// undefined at both endpoints. A triangle with nonfinite coordinates or unreliable dimensions
/// makes curvature undefined at all three vertices. Each such vertex gets `CURVATURE_UNDEFINED`
/// and counts once toward `undefined`.
///
/// The largest coordinate span of a triangle along any axis must be between 2^-30 and 2^30
/// inclusive. Its shortest altitude must exceed 1/4096 of its longest side. If separate surfaces
/// meet only at a vertex, their angles add together. Split that vertex to measure each surface
/// separately.
///
/// Follow the dispatch sequence for [`fan_normals_step`]. Reserve one row per vertex in both
/// `positions` and `values`.
public fn fan_curvature_step(step: FieldStep, positions: FanPositions, first: FanStarts, fans: Fans,
        fan_status: u32, values: ptr<storage, array<VertexCurvature>, read_write>,
        report: FieldReports, group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let turn = take_turn(step, positions, first, fans, fan_status, arrayLength(values), report,
                         group, groups, ctx);
    if !turn.run { return; }
    let p = (*positions)[turn.vertex].xyz;
    var angles = u64_from_u32(0u);
    var sum = vec3f();
    var area = 0.0;
    var faces = 0u;
    var borders = 0u;
    var measured = true;
    for (var k = turn.first; k < turn.end; k++) {
        let face = read_fan(fans, k);
        if !face.usable { continue; }
        faces++;
        borders += face.borders;
        let q = (*positions)[face.next].xyz;
        let r = (*positions)[face.previous].xyz;
        let row = triangle_cotangents(p, q, r);
        let finite = all(is_finite_bits_vec3f(p)) && all(is_finite_bits_vec3f(q))
            && all(is_finite_bits_vec3f(r));
        measured = measured && finite && !face.crowded && row.w != 0.0;
        // The angle at r weights the edge to q, and the angle at q weights the edge to r.
        sum += 0.5 * (row.z * (p - q) + row.y * (p - r));
        angles = add_u64(angles, angle_ticks(row.x));
        area += row.w / 3.0;
    }

    var value: VertexCurvature;
    // Each face contributes two edge ends at this vertex. Count each border edge once more before
    // halving so it has the same weight as an edge shared by two faces.
    value.valence = (2u * faces + borders) / 2u;
    if faces == 0u {
        value.kind = CURVATURE_ISOLATED;
    } else if !measured {
        value.kind = CURVATURE_UNDEFINED;
        atomicAdd(&(*report)[1], 1u);
    } else {
        value.area = area;
        value.defect = defect(angles, borders != 0u);
        value.kind = CURVATURE_BOUNDARY;
        if borders == 0u {
            value.kind = CURVATURE_INTERIOR;
            value.mean_normal = sum / (2.0 * area);
            value.gaussian = value.defect / area;
        }
    }
    (*values)[turn.vertex] = value;
}
