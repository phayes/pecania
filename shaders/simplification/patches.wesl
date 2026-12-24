//! Reduce a mesh's triangle count in place by simplifying groups of nearby
//! triangles, called patches, in parallel.
//!
//! One workgroup simplifies each patch with [`package::simplification::simplify`].
//! Shared positions stay fixed so patches fit together. Moving the boundaries
//! between passes lets later passes simplify vertices along earlier boundaries.
//!
//! Use one [`PatchStep`] for all lanes of a dispatch. Keep the same buffers
//! throughout the sequence. Count triangles in the original index range and
//! reserve `max(1, ceil(triangles / patch_faces))` patches. For one lane per
//! item, dispatch at least `ceil(items / WORKGROUP_SIZE)` workgroups, with
//! at least one workgroup even for an empty range.
//!
//! Start with these dispatches in order.
//!
//! 1. Run [`mark_borders_step`] with `BORDER_RESET` (one lane per vertex),
//!    `BORDER_CHECK` (one per triangle), then `BORDER_BEGIN` (one per patch).
//! 2. [`sort_patches_step`] runs `PATCH_MEASURE` (one lane per triangle),
//!    then `PATCH_COMBINE` (one workgroup).
//!
//! For each pass, choose a new `shift` and lower the triangle `goal`.
//!
//! 1. Run [`sort_patches_step`] with `PATCH_KEYS`, then `PATCH_INDICES` for
//!    every dispatch of the 32-bit sort plan, then `PATCH_GATHER` and
//!    `PATCH_WRITE`. Use the plan's dispatch sizes for `PATCH_INDICES` and
//!    one lane per original triangle for the other steps.
//! 2. Run [`mark_borders_step`] with `BORDER_CLEAR` (one lane per vertex),
//!    `BORDER_MARK` (one per original triangle), then `BORDER_TAG` (one per vertex).
//! 3. For each batch, run [`plan_patches_step`] with `PATCH_JOBS` (one lane
//!    per patch in the batch). Run the simplifier's `begin`, `advance` and
//!    `finish` stages on those patches with the new tags. Then run
//!    `PATCH_TOTAL` (one workgroup). The next batch can reuse the workspace.
//! 4. Run [`plan_patches_step`] with `PATCH_FOLD` (one workgroup).
//!
//! Finally, repeat step 1 with `PATCH_PACK` instead of `PATCH_KEYS` and a
//! sort plan for just the lowest bit. After `PATCH_GATHER` and `PATCH_WRITE`,
//! run [`plan_patches_step`] with `PATCH_REPORT` (one workgroup).
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::collectives::reduce::{reduce_max_f32, reduce_max_u32, reduce_or_u32, reduce_sum_u32};
import nibe_gpu::device::raw::sort::{RawSortStep, radix_sort_indices};
import nibe_gpu::dispatch::linear_invocation_index;
import nibe_gpu::geom::box::{Box_3d_f32, box_empty_3d_f32};
import nibe_gpu::spatial::morton::morton_code_3d;
import package::geom::triangle_frame::point_supported;
import package::mesh::layout::{ClaimWords, EditWords, INVALID};
import package::parallel::bounds::{BOX_WORDS, join_boxes, join_stored_boxes, load_box, store_box};
import package::simplification::simplify::{
    SimplifyJob, SimplifyReport, VERTEX_LOCKED, SIMPLIFY_REACHED, SIMPLIFY_CONSTRAINED,
    SIMPLIFY_BUDGET, SIMPLIFY_BAD_INPUT, SIMPLIFY_RESOURCE, attributes_supported,
};

private alias Indices = ptr<storage, array<u32>, read>;
private alias Points = ptr<storage, array<vec4f>, read>;
private alias Tags = ptr<storage, array<vec2u>, read>;
private alias Values = ptr<storage, array<f32>, read>;

/// Settings for one dispatch. Buffer offsets count 32-bit words from the start.
public struct PatchStep {
    /// For `PATCH_INDICES`, use the matching dispatch record from the arena
    /// sort plan. For all other actions, use that plan's first record.
    sort: RawSortStep,
    /// Offset of the sorting grid along each axis. Use three fractions from 0 to 1.
    shift: vec3f,
    /// The `BORDER_*` or `PATCH_*` constant for this step.
    action: u32,
    /// Number of indices in the original range. Each triangle needs three.
    corners: u32,
    /// Offset of the first index in `indices`.
    first: u32,
    /// Maximum triangles per patch. Use a positive value. Each patch must fit
    /// the simplifier's limit of 4,194,304 indices.
    patch_faces: u32,
    /// Zero-based number of the first patch in this batch.
    first_patch: u32,
    /// Batch size in patches. For `BORDER_BEGIN`, supply the full patch count.
    patches: u32,
    /// Target triangle count for the whole pass. Use the final target for `PATCH_REPORT`.
    goal: u32,
    /// Nonnegative limit on the total estimated error, in the same units as the positions.
    max_error: f32,
    /// Offset in `state` for temporary boxes and indices. Reserve `corners` words
    /// or six per `PATCH_MEASURE` workgroup, whichever is larger. This space
    /// can overlap the sort workspace.
    copy: u32,
}

/// Clear all position flags and the input error flag before checking a new mesh.
public const BORDER_RESET = 0u;
/// Check the indices and the positions, tags and attributes they reference.
/// Combine locks and seam protection across vertices at the same position
/// so they survive even if a later pass removes the vertex that set them.
public const BORDER_CHECK = 1u;
/// Initialize all patches or reject the entire mesh if validation failed.
public const BORDER_BEGIN = 2u;
/// Clear patch membership for the next pass. Keep the original position flags.
public const BORDER_CLEAR = 3u;
/// Record the lowest and highest patch numbers using each position.
public const BORDER_MARK = 4u;
/// Copy the tags to `pinned` and lock positions shared by multiple patches.
public const BORDER_TAG = 5u;

/// Find the box enclosing the triangle centers in each workgroup.
public const PATCH_MEASURE = 0u;
/// Combine the workgroup boxes to bound all triangle centers.
public const PATCH_COMBINE = 1u;
/// Assign sort keys that group nearby triangle centers together.
public const PATCH_KEYS = 2u;
/// Run the current dispatch of the index sort plan.
public const PATCH_INDICES = 3u;
/// Copy surviving triangles into temporary storage in sorted order.
public const PATCH_GATHER = 4u;
/// Move the sorted triangles to the start of the index range.
public const PATCH_WRITE = 5u;
/// Set the low bit to zero for surviving triangles and one for removed triangles.
public const PATCH_PACK = 6u;

/// Set the index range and triangle goal for each patch in the batch.
public const PATCH_JOBS = 0u;
/// Combine one batch of patch reports in a single workgroup.
public const PATCH_TOTAL = 1u;
/// Update the triangle count, total error and round count after a pass.
public const PATCH_FOLD = 2u;
/// Write one report for the mesh using a single workgroup.
public const PATCH_REPORT = 3u;

/// Header size in words. Reserve [`PATCH_STATE`] words in `state` plus one count per patch.
public const PATCH_STATE = 16u;

// Triangle counts at the start of the pass and accumulated across completed batches.
const LIVE = 0u;
const NEXT = 1u;
// Sum of earlier passes' peak errors and the peak so far in this pass.
const ERROR = 2u;
const PEAK = 3u;
// Total rounds from earlier passes and the longest patch run in this pass.
const ROUNDS = 4u;
const LONGEST = 5u;
// Refusal status, or zero while the result is usable.
const REFUSED = 6u;
// Set if any patch in the latest pass exhausted its round limit.
const UNFINISHED = 7u;
const SCENE = 8u;
// Triangle count used to locate patches before the next sort.
const CUT = 14u;

// Each patch has `size` triangles, plus one extra in each of the first `longer` patches.
struct Cut {
    patches: u32,
    size: u32,
    longer: u32,
}

fn cut_evenly(faces: u32, most: u32) -> Cut {
    let patches = max(1u, faces / most + u32(faces % most != 0u));
    return Cut(patches, faces / patches, faces % patches);
}

// Returns the first triangle offset, or the total triangle count past the last patch.
fn patch_start(cut: Cut, patch_index: u32) -> u32 {
    let p = min(patch_index, cut.patches);
    return p * cut.size + min(p, cut.longer);
}

fn patch_of(cut: Cut, face: u32) -> u32 {
    let head = cut.longer * (cut.size + 1u);
    if face < head { return face / (cut.size + 1u); }
    return cut.longer + (face - head) / max(cut.size, 1u);
}

/// Runs one step of sorting triangles into patches or packing the final result.
/// Follow the module's dispatch order and preserve `state` between passes.
///
/// Reserve [`PATCH_STATE`] words, one count per patch and the regions specified
/// by `step.copy` and the sort plan in `state`. The plan needs one key and one
/// index per original triangle, plus its workspace.
///
/// Every lane must call in uniform control flow. Reserve four free scratch words
/// per lane and `16 * ceil(WORKGROUP_SIZE / 32)` free atomic scratch words.
/// The function synchronizes scratch internally. Use separate ordered dispatches
/// so storage writes are visible to the next step.
public fn sort_patches_step(
    step: PatchStep, points: Points, indices: EditWords, state: EditWords,
    group: vec3u, groups: vec3u, ctx: WorkgroupContext,
) {
    if step.action == PATCH_INDICES {
        radix_sort_indices(step.sort, state, group, groups, ctx);
        return;
    }
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    let faces = step.corners / 3u;
    let live = (*state)[LIVE];

    if step.action == PATCH_MEASURE {
        var bounds = box_empty_3d_f32();
        if i < live {
            let middle = face_middle(points, indices, step.first + 3u * i);
            bounds = Box_3d_f32(middle, middle);
        }
        let joined = join_boxes(bounds, ctx);
        let row = linear_invocation_index(group, groups, 0u, 1u);
        if ctx.index == 0u { store_box(state, step.copy + BOX_WORDS * row, joined); }
        return;
    }
    if step.action == PATCH_COMBINE {
        let rows = faces / WORKGROUP_SIZE + u32(faces % WORKGROUP_SIZE != 0u);
        let scene = join_stored_boxes(state, step.copy, rows, ctx);
        if ctx.index == 0u { store_box(state, SCENE, scene); }
        return;
    }

    // Each patch starts with its surviving triangles. Its count tells us where they end.
    if step.action == PATCH_KEYS || step.action == PATCH_PACK {
        if i >= faces { return; }
        var kept = false;
        if i < (*state)[CUT] {
            let cut = cut_evenly((*state)[CUT], step.patch_faces);
            let p = patch_of(cut, i);
            kept = i - patch_start(cut, p) < (*state)[PATCH_STATE + p];
        }
        var key = select(INVALID, 0u, kept);
        if kept && step.action == PATCH_KEYS {
            // The extra half-width lets the grid shift without excluding any centers.
            let scene = load_box(state, SCENE);
            let span = scene.high - scene.low;
            let width = max(max(span.x, max(span.y, span.z)), 1e-30);
            let low = scene.low - 0.5 * width * step.shift;
            key = morton_code_3d(face_middle(points, indices, step.first + 3u * i), low, low + 1.5 * width);
        }
        (*state)[step.sort.keys + i] = key;
        return;
    }

    if i >= live { return; }
    if step.action == PATCH_GATHER {
        let row = (*state)[step.sort.indices + i];
        for (var k = 0u; k < 3u; k++) {
            (*state)[step.copy + 3u * i + k] = (*indices)[step.first + 3u * row + k];
        }
    } else {
        for (var k = 0u; k < 3u; k++) {
            (*indices)[step.first + 3u * i + k] = (*state)[step.copy + 3u * i + k];
        }
    }
}

fn face_middle(points: Points, indices: EditWords, at: u32) -> vec3f {
    var sum = vec3f();
    for (var k = 0u; k < 3u; k++) { sum += (*points)[(*indices)[at + k]].xyz; }
    return sum / 3.0;
}

/// Checks the input or marks shared positions as fixed for this pass.
/// Follow the module's dispatch order. Failed checks leave `indices` unchanged.
///
/// Supply `points`, `tags`, `values` and the first row of `jobs` as for
/// [`package::simplification::simplify::begin_simplify`]. For `n` vertices,
/// allocate exactly `3 * n + 1` words for `marks`. Each tag's first word identifies
/// a position and must be less than `n`. Give `pinned` one row per vertex
/// and use it as the simplifier's tag buffer.
///
/// Uses no scratch or barriers. Run each step in a separate ordered dispatch.
public fn mark_borders_step(
    step: PatchStep, jobs: ptr<storage, array<SimplifyJob>, read>, points: Points, tags: Tags,
    values: Values, indices: Indices, marks: ClaimWords, pinned: ptr<storage, array<vec2u>, read_write>,
    state: EditWords, group: vec3u, groups: vec3u, ctx: WorkgroupContext,
) {
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    // Each position uses three words. The last word of the buffer flags invalid input.
    let vertices = arrayLength(marks) / 3u;
    let fault = 3u * vertices;

    if step.action == BORDER_RESET {
        if i < vertices { atomicStore(&(*marks)[3u * i + 2u], 0u); }
        if i == 0u { atomicStore(&(*marks)[fault], 0u); }
        return;
    }
    if step.action == BORDER_CHECK {
        if i >= step.corners / 3u { return; }
        let job = (*jobs)[0];
        for (var k = 0u; k < 3u; k++) {
            let v = (*indices)[step.first + 3u * i + k];
            if v >= vertices || v >= arrayLength(points) || v >= arrayLength(tags)
                || (*tags)[v].x >= vertices || !point_supported((*points)[v].xyz)
                || !attributes_supported(values, job, v) {
                atomicStore(&(*marks)[fault], 1u);
            } else {
                let tag = (*tags)[v];
                atomicOr(&(*marks)[3u * tag.x + 2u], tag.y);
            }
        }
        return;
    }
    if step.action == BORDER_BEGIN {
        let room = arrayLength(indices);
        let bad = step.corners % 3u != 0u || step.corners > room || step.first > room - step.corners
            || !(step.max_error >= 0.0) || atomicLoad(&(*marks)[fault]) != 0u;
        if i < step.patches { (*state)[PATCH_STATE + i] = select(step.patch_faces, 0u, bad); }
        if i == 0u {
            for (var k = 0u; k < PATCH_STATE; k++) { (*state)[k] = 0u; }
            (*state)[LIVE] = select(step.corners / 3u, 0u, bad);
            (*state)[CUT] = (*state)[LIVE];
            (*state)[REFUSED] = select(0u, SIMPLIFY_BAD_INPUT, bad);
        }
        return;
    }

    if step.action == BORDER_CLEAR {
        if i < vertices {
            atomicStore(&(*marks)[3u * i], INVALID);
            atomicStore(&(*marks)[3u * i + 1u], 0u);
        }
        if i == 0u { (*state)[CUT] = (*state)[LIVE]; }
        return;
    }
    if step.action == BORDER_MARK {
        if i >= (*state)[CUT] { return; }
        let p = patch_of(cut_evenly((*state)[CUT], step.patch_faces), i);
        for (var k = 0u; k < 3u; k++) {
            let place = (*tags)[(*indices)[step.first + 3u * i + k]].x;
            atomicMin(&(*marks)[3u * place], p);
            atomicMax(&(*marks)[3u * place + 1u], p);
        }
        return;
    }
    if i < vertices {
        let tag = (*tags)[i];
        var flags = tag.y;
        if tag.x < vertices {
            let place = 3u * tag.x;
            let border = atomicLoad(&(*marks)[place]) < atomicLoad(&(*marks)[place + 1u]);
            flags = atomicLoad(&(*marks)[place + 2u]) | select(0u, VERTEX_LOCKED, border);
        }
        (*pinned)[i] = vec2u(tag.x, flags);
    }
}

/// Sets patch goals or combines results in the module's dispatch order.
///
/// Provide one `jobs` and one `reports` row per patch in the batch. Set each
/// job's workspace offsets, options, attribute count and weights beforehand.
/// This function fills in the other fields. The final report in `result[0]`
/// sums the highest error and the largest round count from each pass.
/// A patch failure reports `SIMPLIFY_RESOURCE` and does not undo earlier writes.
///
/// Every lane must call in uniform control flow with one free scratch word
/// per lane. The function synchronizes scratch internally. Run each step
/// in a separate ordered dispatch.
public fn plan_patches_step(
    step: PatchStep, state: EditWords, jobs: ptr<storage, array<SimplifyJob>, read_write>,
    reports: ptr<storage, array<SimplifyReport>, read>,
    result: ptr<storage, array<SimplifyReport>, read_write>,
    group: vec3u, groups: vec3u, ctx: WorkgroupContext,
) {
    if step.action == PATCH_TOTAL {
        var kept = 0u;
        var error = 0.0;
        var rounds = 0u;
        var problems = 0u;
        for (var p = ctx.index; p < step.patches; p += WORKGROUP_SIZE) {
            let report = (*reports)[p];
            (*state)[PATCH_STATE + step.first_patch + p] = report.triangles;
            kept += report.triangles;
            error = max(error, report.error);
            rounds = max(rounds, report.rounds);
            problems |= 1u << min(report.status, 31u);
        }
        kept = reduce_sum_u32(kept, ctx);
        error = reduce_max_f32(error, ctx);
        rounds = reduce_max_u32(rounds, ctx);
        problems = reduce_or_u32(problems, ctx);
        if ctx.index == 0u {
            (*state)[NEXT] += kept;
            (*state)[PEAK] = bitcast<u32>(max(bitcast<f32>((*state)[PEAK]), error));
            (*state)[LONGEST] = max((*state)[LONGEST], rounds);
            (*state)[UNFINISHED] |= problems & (1u << SIMPLIFY_BUDGET);
            let done = (1u << SIMPLIFY_REACHED) | (1u << SIMPLIFY_CONSTRAINED) | (1u << SIMPLIFY_BUDGET);
            if (problems & ~done) != 0u { (*state)[REFUSED] = SIMPLIFY_RESOURCE; }
        }
        return;
    }

    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);
    if step.action == PATCH_JOBS {
        if i >= step.patches { return; }
        // Round each patch's proportional share down to a whole number of triangles.
        let live = (*state)[CUT];
        let cut = cut_evenly(live, step.patch_faces);
        let start = patch_start(cut, step.first_patch + i);
        let faces = patch_start(cut, step.first_patch + i + 1u) - start;
        let share = f32(faces) * (f32(step.goal) / f32(max(live, 1u)));
        (*jobs)[i].first = step.first + 3u * start;
        (*jobs)[i].corners = 3u * faces;
        (*jobs)[i].vertices = 3u * faces;
        (*jobs)[i].goal = u32(share);
        (*jobs)[i].max_error = max(0.0, step.max_error - bitcast<f32>((*state)[ERROR]));
        if step.first_patch + i == 0u { (*state)[UNFINISHED] = 0u; }
        return;
    }
    if i != 0u { return; }
    if step.action == PATCH_FOLD {
        (*state)[LIVE] = (*state)[NEXT];
        (*state)[NEXT] = 0u;
        (*state)[ERROR] = bitcast<u32>(bitcast<f32>((*state)[ERROR]) + bitcast<f32>((*state)[PEAK]));
        (*state)[PEAK] = 0u;
        (*state)[ROUNDS] += (*state)[LONGEST];
        (*state)[LONGEST] = 0u;
        return;
    }

    let live = (*state)[LIVE];
    var status = (*state)[REFUSED];
    if status != 0u {
        (*result)[0] = SimplifyReport(status, 0u, 0.0, 0u);
        return;
    }
    status = select(SIMPLIFY_CONSTRAINED, SIMPLIFY_BUDGET, (*state)[UNFINISHED] != 0u);
    if live <= step.goal { status = SIMPLIFY_REACHED; }
    (*result)[0] = SimplifyReport(status, live, bitcast<f32>((*state)[ERROR]), (*state)[ROUNDS]);
}
