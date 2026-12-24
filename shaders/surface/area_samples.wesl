//! Draw random points on a triangle mesh in proportion to each triangle's area.
//!
//! Build the area table once with [`surface_areas_step`]. Reuse it with [`draw_samples_step`] until
//! the triangles or vertex positions change. The same table, seed and sample count reproduce the
//! same points in triangle order.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_f32;
import nibe_gpu::device::scan::{ScanStep, inclusive_scan_sum_vec2u};
import nibe_gpu::dispatch::linear_invocation_index;
import nibe_gpu::geom::triangle::triangle_area_vector;
import nibe_gpu::math::integer::wide::{
    U64, add_u64, cmp_u64, mul_hi_u32, mul_u64, mul_wide_u32, mul_wide_u64, sub_u64, u64_from_u32,
};
import nibe_gpu::rand::philox::philox4x32_7;
import nibe_gpu::rand::sample::triangle_weights;
import package::geom::triangle_frame::point_supported;
import package::mesh::layout::INVALID;

/// You can draw points from this table.
public const AREAS_READY = 1u;
/// The triangle, position or table buffer is too short for the supplied counts.
public const AREAS_INPUT = 2u;
/// `first_bad` identifies the first triangle with an out-of-range vertex index.
public const AREAS_VERTEX = 3u;
/// `first_bad` identifies the first triangle with a coordinate that is NaN or outside ±2^30.
public const AREAS_POSITION = 4u;
/// No triangle has enough area to sample.
public const AREAS_EMPTY = 5u;
/// The workgroup needs more scratch memory.
public const AREAS_SCRATCH = 6u;

/// Reset the report and clear the area counts.
public const AREAS_BEGIN = 0u;
/// Validate the triangles and compute their areas.
public const AREAS_MEASURE = 1u;
/// Choose the area represented by one integer step.
public const AREAS_SCALE = 2u;
/// Convert each area to a whole number of steps.
public const AREAS_ROUND = 3u;
/// Store the running total through each triangle.
public const AREAS_SCAN = 4u;
/// Report the total area and whether sampling can proceed.
public const AREAS_FINISH = 5u;

/// Selects one stage of [`surface_areas_step`] and describes the mesh.
public struct AreasStep {
    /// For each `AREAS_SCAN` dispatch, pass its record from Nibe's `ScanPlan::vec2u(faces, lanes)`.
    /// Other stages ignore this field.
    scan: ScanStep,
    /// Which stage to run, starting with `AREAS_BEGIN` and ending with `AREAS_FINISH`.
    action: u32,
    /// Total rows in the triangle list, including unused rows.
    faces: u32,
    /// Number of positions. Each index in a used triangle must be smaller than this count.
    vertices: u32,
    padding: u32,
}

/// Describes the area table. Check for `AREAS_READY` before using it.
public struct AreasReport {
    /// Result code in the range `AREAS_READY` through `AREAS_SCRATCH`.
    status: u32,
    /// Index of the first invalid triangle for `AREAS_VERTEX` or `AREAS_POSITION`.
    /// All other statuses give `INVALID`.
    first_bad: u32,
    /// Sum of the triangle areas, counting duplicates separately. Zero on failure.
    area: f32,
    padding: u32,
}

/// Specifies how many points to draw and how to reproduce them.
public struct DrawStep {
    /// Compute `floor((2^64 - 1) / samples)` on the host and put the low 32 bits first.
    spacing: vec2u,
    /// Any 32-bit seed. Change it to draw a fresh set of points.
    seed: u32,
    /// Number of points to draw. Use at least one.
    samples: u32,
    /// Triangle count used to build the table, including unused rows.
    faces: u32,
    /// Number of vertices supplied when building the table.
    vertices: u32,
    padding0: u32,
    padding1: u32,
}

/// A sampled position and the information needed to interpolate values there.
public struct SurfaceSample {
    point: vec3f,
    /// Triangle row containing the point. `INVALID` means the shader could not place it.
    face: u32,
    /// One weight per corner in triangle order. Multiply each vertex value by its weight and add
    /// the results to get the value at the point. The weights sum to one within rounding error.
    barycentric: vec3f,
}

public alias SampleTriangles = ptr<storage, array<u32>, read>;
public alias SamplePositions = ptr<storage, array<vec4f>, read>;

// Doubling the face index leaves one bit for the error type. With this ordering, atomicMin keeps
// the earliest bad face and gives face errors priority over missing scratch.
private const FIRST_BAD = 1u;
private const NO_SCRATCH = 0xfffffffeu;

// Limit the low bits per face so their sum fits in one 32-bit word across all faces.
private fn low_bits(faces: u32) -> u32 {
    return clamp(countLeadingZeros(faces), 1u, 24u);
}

// Adding the two parts carries any excess bits from the sum of the low words.
private fn join_words(words: vec2u, low: u32) -> U64 {
    return add_u64(U64(vec2u(words.y << low, words.y >> (32u - low))), u64_from_u32(words.x));
}

private fn face_corners(triangles: SampleTriangles, face: u32) -> vec3u {
    let k = 3u * face;
    return vec3u((*triangles)[k], (*triangles)[k + 1u], (*triangles)[k + 2u]);
}

// Unused and collapsed triangles contribute zero area. Invalid triangles also contribute zero and
// record an error.
private fn face_area(step: AreasStep, triangles: SampleTriangles, positions: SamplePositions,
        face: u32, report: ptr<storage, array<atomic<u32>>, read_write>) -> f32 {
    let v = face_corners(triangles, face);
    if all(v == vec3u(INVALID)) { return 0.0; }
    if any(v >= vec3u(step.vertices)) {
        atomicMin(&(*report)[FIRST_BAD], 2u * face);
        return 0.0;
    }
    let a = (*positions)[v.x].xyz;
    let b = (*positions)[v.y].xyz;
    let c = (*positions)[v.z].xyz;
    if !point_supported(a) || !point_supported(b) || !point_supported(c) {
        atomicMin(&(*report)[FIRST_BAD], 2u * face + 1u);
        return 0.0;
    }
    if any(v == v.yzx) { return 0.0; }

    // Scale the vector before taking its length so squaring tiny components preserves their
    // contribution.
    let area = abs(triangle_area_vector(a, b, c));
    let size = max(area.x, max(area.y, area.z));
    if size == 0.0 { return 0.0; }
    return 0.5 * size * length(area / size);
}

// Estimate an upper bound for the total area as a power of two. Each bin counts workgroup sums with
// the same exponent.
private fn total_exponent(tallies: ptr<storage, array<atomic<u32>>, read_write>) -> i32 {
    var top = 255u;
    while top > 1u && atomicLoad(&(*tallies)[top]) == 0u { top--; }
    // Accumulate the top 40 bins relative to the largest occupied bin.
    var sum = 0.0;
    var scale = 1.0;
    for (var k = top; k > 0u && k + 40u > top; k--) {
        sum += scale * f32(atomicLoad(&(*tallies)[k]));
        scale *= 0.5;
    }
    return i32(top) - 126 + (i32(bitcast<u32>(sum) >> 23u) - 126);
}

// Round `area * 2^power` to the nearest integer. The chosen scale leaves room for the result in 56
// bits.
private fn round_area(area: f32, power: i32) -> U64 {
    let bits = bitcast<u32>(area);
    if bits < 0x800000u { return U64(); }
    let digits = (bits & 0x7fffffu) | 0x800000u;
    let shift = i32(bits >> 23u) - 150 + power;
    if shift >= 0 { return mul_wide_u32(digits, 1u << u32(min(shift, 31))); }
    let drop = u32(-shift);
    if drop > 24u { return U64(); }
    return u64_from_u32((digits + (1u << (drop - 1u))) >> drop);
}

/// Builds a table of running area totals and writes an [`AreasReport`]. Keep the same buffers
/// across these ordered dispatches. Every lane must call in uniform control flow with the same
/// `step` for that dispatch. The function supplies the workgroup barriers.
///
/// 1. Clear the report and tallies with `AREAS_BEGIN` using at least 256 lanes in total.
/// 2. Run `AREAS_MEASURE` with at least one lane per triangle row.
/// 3. Run `AREAS_SCALE` in one workgroup.
/// 4. Run `AREAS_ROUND` with at least one lane per triangle row.
/// 5. Run all `AREAS_SCAN` dispatches in plan order, using each dispatch's grid.
/// 6. Run `AREAS_FINISH` in one workgroup.
///
/// For each row, supply three `u32` vertex indices in `triangles` and one `vec2u` slot in `table`.
/// Mark an unused row with three `INVALID` indices. Supply one `vec4f` per vertex in `positions`.
/// Only x, y and z are read. Each must be within ±2^30.
///
/// Allocate `workspace` as specified by the scan plan, 256 words for `tallies`, four words for
/// `report` and four ordinary scratch words per lane. Bind at least one element of every array even
/// for an empty mesh.
///
/// Sampling skips unused rows, triangles with a repeated index and triangles with no measurable
/// area. The measurement threshold is about 1e-38.
///
/// The table rounds areas to whole steps. A triangle smaller than half a step gets no points. At
/// one million faces, an average face spans at least a million steps. At 16 million faces it spans
/// at least 4,096 steps and at 67 million at least 256.
public fn surface_areas_step(step: AreasStep, triangles: SampleTriangles,
        positions: SamplePositions,
        table: ptr<storage, array<vec2u>, read_write>,
        workspace: ptr<storage, array<vec2u>, read_write>,
        tallies: ptr<storage, array<atomic<u32>>, read_write>,
        report: ptr<storage, array<atomic<u32>>, read_write>,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    if step.action == AREAS_BEGIN {
        if i < 256u { atomicStore(&(*tallies)[i], 0u); }
        if i < 4u { atomicStore(&(*report)[i], select(0u, INVALID, i == FIRST_BAD)); }
        return;
    }

    let fits = step.faces <= min(arrayLength(triangles) / 3u, arrayLength(table))
        && step.vertices <= arrayLength(positions);
    let live = fits && i < step.faces;
    if step.action == AREAS_MEASURE {
        var area = 0.0;
        if live {
            area = face_area(step, triangles, positions, i, report);
            (*table)[i] = vec2u(bitcast<u32>(area), 0u);
        }
        let sum = reduce_sum_f32(area, ctx);
        if scratch_max_missing(ctx) != 0u { atomicMin(&(*report)[FIRST_BAD], NO_SCRATCH); }
        if ctx.index == 0u { atomicAdd(&(*tallies)[bitcast<u32>(sum) >> 23u], 1u); }
        return;
    }

    if step.action == AREAS_SCAN {
        inclusive_scan_sum_vec2u(step.scan, table, workspace, group, groups, ctx);
        if scratch_max_missing(ctx) != 0u { atomicMin(&(*report)[FIRST_BAD], NO_SCRATCH); }
        return;
    }

    // After counting, the first bin is free to hold the shared exponent.
    if step.action == AREAS_SCALE {
        if i == 0u {
            let exponent = total_exponent(tallies);
            atomicStore(&(*tallies)[0], bitcast<u32>(exponent));
        }
        return;
    }

    // Reserve one bit for rounding so the total fits in `32 + low` bits.
    let low = low_bits(step.faces);
    let exponent = bitcast<i32>(atomicLoad(&(*tallies)[0]));
    let digits = i32(31u + low);
    if step.action == AREAS_ROUND {
        if live {
            let area = bitcast<f32>((*table)[i].x);
            let words = round_area(area, digits - exponent).words;
            let high = (words.x >> low) | (words.y << (32u - low));
            (*table)[i] = vec2u(words.x & ((1u << low) - 1u), high);
        }
        return;
    }

    if i != 0u { return; }
    let failure = atomicLoad(&(*report)[FIRST_BAD]);
    var status = AREAS_EMPTY;
    var area = 0.0;
    if !fits {
        status = AREAS_INPUT;
    } else if failure == NO_SCRATCH {
        status = AREAS_SCRATCH;
    } else if failure != INVALID {
        status = select(AREAS_VERTEX, AREAS_POSITION, (failure & 1u) != 0u);
    } else if step.faces != 0u {
        let total = join_words((*table)[step.faces - 1u], low).words;
        if any(total != vec2u()) { status = AREAS_READY; }
        // Apply the scale in two parts because the combined factor can exceed the range of `f32`.
        let sum = f32(total.y) * 4294967296.0 + f32(total.x);
        area = ldexp(ldexp(sum, -digits), exponent);
    }
    let named = status == AREAS_VERTEX || status == AREAS_POSITION;
    atomicStore(&(*report)[FIRST_BAD], select(INVALID, failure / 2u, named));
    atomicStore(&(*report)[2], bitcast<u32>(area));
    atomicStore(&(*report)[0], status);
}

/// Writes one random point per equal share of the total area, in triangle order. Each triangle's
/// point count differs by less than two from its proportional share based on the rounded areas.
///
/// After [`surface_areas_step`], reuse its triangles, positions, counts and table. Pass the
/// report's `status`. Reserve `step.samples` entries in `samples` and dispatch at least one lane
/// per point. No workgroup scratch or barriers are needed.
///
/// If `status` differs from `AREAS_READY` or an input buffer is too short, each output gets face
/// `INVALID`. A short output buffer receives only the points that fit.
public fn draw_samples_step(step: DrawStep, triangles: SampleTriangles,
        positions: SamplePositions, table: ptr<storage, array<vec2u>, read>, status: u32,
        samples: ptr<storage, array<SurfaceSample>, read_write>,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    if i >= min(step.samples, arrayLength(samples)) { return; }
    let fits = step.faces != 0u && step.vertices <= arrayLength(positions)
        && step.faces <= min(arrayLength(triangles) / 3u, arrayLength(table));
    if status != AREAS_READY || !fits {
        (*samples)[i] = SurfaceSample(vec3f(), INVALID, vec3f());
        return;
    }

    // Pick an offset in interval `i` on a scale of 2^64, then convert it to an area step.
    let random = philox4x32_7(vec4u(i, 0u, 0u, 0u), vec2u(step.seed, 0u));
    let start = mul_u64(U64(step.spacing), u64_from_u32(i));
    let jitter = mul_wide_u32(step.spacing.y, random.x);
    let carry = mul_hi_u32(step.spacing.x, random.x);
    let fraction = add_u64(start, add_u64(jitter, u64_from_u32(carry)));
    let low = low_bits(step.faces);
    let total = join_words((*table)[step.faces - 1u], low);
    let place = U64(mul_wide_u64(fraction, total).words.zw);

    // Find the first running total strictly above the chosen step. This skips zero-area faces.
    var first = 0u;
    var last = step.faces - 1u;
    while first < last {
        let middle = first + (last - first) / 2u;
        if cmp_u64(join_words((*table)[middle], low), place) > 0 {
            last = middle;
        } else {
            first = middle + 1u;
        }
    }

    // Use the offset within the triangle's interval for one coordinate. A random fraction of a step
    // lets points vary even on a triangle just one step wide.
    var before = U64();
    if first != 0u { before = join_words((*table)[first - 1u], low); }
    let width = sub_u64(join_words((*table)[first], low), before).words;
    let inside = sub_u64(place, before).words;
    let unit = vec3f(random.yzw >> vec3u(8u)) / 16777216.0;
    let across = (f32(inside.y) * 4294967296.0 + (f32(inside.x) + unit.x))
        / (f32(width.y) * 4294967296.0 + f32(width.x));
    let weights = triangle_weights(vec2f(min(across, 0.999999940395355224609375), unit.y));

    let v = face_corners(triangles, first);
    let a = (*positions)[v.x].xyz;
    let b = (*positions)[v.y].xyz;
    let c = (*positions)[v.z].xyz;
    let point = a + (weights.y * (b - a) + weights.z * (c - a));
    (*samples)[i] = SurfaceSample(point, first, weights);
}
