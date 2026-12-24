//! Remove triangles that repeat a vertex and optionally discard duplicate faces. The remaining
//! triangles keep their input order and corner order. `source` gives the original row for each.
//! Trailing rows contain `INVALID`, so later passes can use the original row count.
//!
//! Comparisons use vertex indices. To merge vertices at the same position across a seam,
//! [weld](weld_vertices_step) first and supply its `remap`. The output then uses welded indices.
//! A triangle with three distinct indices survives the collapse check even if its area is zero.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import workgroup::scratch::scratch_max_missing;
import nibe_gpu::collectives::reduce::reduce_sum_vec3u;
import nibe_gpu::device::compact::{CompactStep, compact_position};
import nibe_gpu::dispatch::linear_invocation_index;
import nibe_gpu::hash::integer::hash_combine;
import package::mesh::layout::INVALID;

/// Keep duplicates. Remove only faces that repeat a vertex index.
public const REPEATS_KEPT = 0u;
/// Keep the first face in each winding direction. For example, `(a,b,c)` matches `(b,c,a)` but
/// leaves `(a,c,b)` on the other side of a two-sided surface.
public const REPEATS_SAME_WINDING = 1u;
/// Keep only the first face with each set of three indices, in any order.
public const REPEATS_ANY_WINDING = 2u;

/// The cleaned triangles, source rows and counts are ready to use.
public const CLEAN_READY = 1u;
/// The duplicate policy is unknown or a buffer is too small.
public const CLEAN_INPUT = 2u;
/// Face `first_bad` has an out-of-range vertex index before or after remapping.
public const CLEAN_VERTEX = 3u;
/// The duplicate lookup for face `first_bad` reached its search limit.
public const CLEAN_LIMIT = 4u;
/// The workgroup had too little scratch space to copy or count faces.
public const CLEAN_SCRATCH = 5u;

/// Counts the faces kept and removed. Unless `status` is `CLEAN_READY`, all counts are zero and
/// callers must ignore `cleaned` and `source`.
public struct CleanReport {
    /// `CLEAN_READY` on success or a `CLEAN_*` error code.
    status: u32,
    /// Used input rows, equal to `kept + collapsed + repeated`.
    faces: u32,
    /// Rows at the start of `cleaned` that contain triangles.
    kept: u32,
    /// Faces that repeat a vertex index after any remapping.
    collapsed: u32,
    /// Faces that match an earlier face under the selected duplicate policy.
    repeated: u32,
    /// Lowest failing face index, or `INVALID` if no face caused an error.
    first_bad: u32,
    padding: vec2u,
}

/// Reset the face table and report.
public const CLEAN_BEGIN = 0u;
/// Check indices, skip collapsed faces and look up duplicates.
public const CLEAN_INSERT = 1u;
/// Identify the earliest matching row for each surviving triangle.
public const CLEAN_OWNERS = 2u;
/// Copy the selected triangles and their original row indices in input order.
public const CLEAN_COMPACT = 3u;
/// Mark trailing rows unused and tally removed faces.
public const CLEAN_COUNT = 4u;
/// Write the final counts and status.
public const CLEAN_FINISH = 5u;

/// Settings for one dispatch of [`clean_triangles_step`].
public struct CleanStep {
    /// Use Nibe's `CompactPlan::select(faces, lanes)` with all rows, including unused ones.
    /// Supply the matching record for each `CLEAN_COMPACT` dispatch and the final record
    /// otherwise.
    compact: CompactStep,
    /// Stage to run, from `CLEAN_BEGIN` to `CLEAN_FINISH`.
    action: u32,
    /// Duplicate policy. Choose `REPEATS_KEPT`, `REPEATS_SAME_WINDING` or `REPEATS_ANY_WINDING`.
    repeats: u32,
    /// Vertex count. Every index in a used row must be below this count before and after
    /// remapping.
    vertices: u32,
    /// Use zero for the original indices or one to replace each `v` with `remap[v]`.
    remapped: u32,
}

private alias Input = ptr<storage, array<u32>, read>;
private alias Table = ptr<storage, array<atomic<u32>>, read_write>;

// Scratch failure sorts below INVALID but above any face error, so face errors take priority.
private const NO_SCRATCH = 0xfffffffeu;
// Lowest error in the report, 2*face for a bad index or 2*face+1 for a failed lookup.
private const FIRST_BAD = 5u;

// Read the three consecutive vertex indices in the input row.
private fn input_face(triangles: Input, face: u32) -> vec3u {
    return vec3u((*triangles)[3u * face], (*triangles)[3u * face + 1u], (*triangles)[3u * face + 2u]);
}

// Read the original indices or their replacements. Check all input indices against
// `step.vertices` before indexing `remap`.
private fn welded_face(step: CleanStep, triangles: Input, remap: Input, face: u32) -> vec3u {
    let v = input_face(triangles, face);
    if step.remapped == 0u { return v; }
    return vec3u((*remap)[v.x], (*remap)[v.y], (*remap)[v.z]);
}

// A face collapses if any two of its indices match.
private fn is_collapsed(v: vec3u) -> bool {
    return any(v == v.yzx);
}

// Give matching faces the same key regardless of which corner comes first.
private fn face_key(v: vec3u, repeats: u32) -> vec3u {
    // Rotate to the smallest index without changing winding. Sort the other two only if winding
    // is irrelevant.
    var key = v;
    if v.y < v.x && v.y < v.z { key = v.yzx; }
    if v.z < v.x && v.z < v.y { key = v.zxy; }
    if repeats == REPEATS_ANY_WINDING && key.z < key.y { key = key.xzy; }
    return key;
}

// Find or claim a slot for this key. Matching faces leave the lowest row index in the slot.
// Return INVALID after 256 unsuccessful attempts.
private fn claim_slot(step: CleanStep, triangles: Input, remap: Input, face: u32,
        table: Table) -> u32 {
    let key = face_key(welded_face(step, triangles, remap, face), step.repeats);
    let slots = 2u * step.compact.count;
    var slot = hash_combine(hash_combine(key.x, key.y), key.z) % slots;
    for (var attempt = 0u; attempt < 256u; attempt++) {
        let claim = atomicCompareExchangeWeak(&(*table)[slot], INVALID, face);
        if claim.exchanged { return slot; }
        // A weak exchange can fail even when the slot is empty. Retry before moving on.
        if claim.old_value == INVALID { continue; }
        let other = face_key(welded_face(step, triangles, remap, claim.old_value), step.repeats);
        if all(other == key) {
            atomicMin(&(*table)[slot], face);
            return slot;
        }
        slot = select(slot + 1u, 0u, slot + 1u == slots);
    }
    return INVALID;
}

/// Writes a cleaned copy in separate, ordered dispatches. Use the same buffers throughout. Every
/// lane calls in uniform control flow with the same `step` per dispatch. Compaction and counting
/// handle workgroup barriers internally.
///
/// 1. Run `CLEAN_BEGIN` with at least one workgroup and at least one lane per table word.
/// 2. Dispatch `CLEAN_INSERT` and then `CLEAN_OWNERS`, each with at least one lane per row.
/// 3. Run every `CLEAN_COMPACT` dispatch in the selection plan's order with its specified grid.
/// 4. Run `CLEAN_COUNT` with at least one lane per row.
/// 5. Run `CLEAN_FINISH` with one workgroup.
///
/// Per input row, reserve three words each in `triangles` and `cleaned`, two in `table` and one
/// each in `owners` and `source`. Provide the plan's `workspace`, eight words for `report` and
/// four ordinary scratch words per lane. Three `INVALID` indices mark an unused input row.
///
/// Bind at least one word for `remap` when disabled. Otherwise supply one word per vertex. If
/// using a weld, check both reports before using the result.
public fn clean_triangles_step(step: CleanStep, triangles: Input, remap: Input, table: Table,
        owners: ptr<storage, array<u32>, read_write>,
        cleaned: ptr<storage, array<u32>, read_write>,
        source: ptr<storage, array<u32>, read_write>,
        workspace: ptr<storage, array<u32>, read_write>,
        report: ptr<storage, array<atomic<u32>, 8>, read_write>,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let faces = step.compact.count;
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);

    if step.action == CLEAN_BEGIN {
        if i < arrayLength(table) { atomicStore(&(*table)[i], INVALID); }
        if i == 0u {
            for (var word = 0u; word < 8u; word++) { atomicStore(&(*report)[word], 0u); }
            atomicStore(&(*report)[FIRST_BAD], INVALID);
        }
        return;
    }

    let room = min(min(arrayLength(triangles), arrayLength(cleaned)) / 3u,
                   min(arrayLength(table) / 2u, min(arrayLength(owners), arrayLength(source))));
    let fits = step.repeats <= REPEATS_ANY_WINDING && faces <= room
        && (step.remapped == 0u || step.vertices <= arrayLength(remap));
    let failure = atomicLoad(&(*report)[FIRST_BAD]);

    // All lanes participate in the scan, including those with no triangle to copy.
    if step.action == CLEAN_COMPACT {
        let keep = fits && failure == INVALID && i < faces && (*owners)[i] == i;
        let place = compact_position(step.compact, keep, workspace, group, groups, ctx);
        if place.write_item {
            let v = welded_face(step, triangles, remap, i);
            for (var k = 0u; k < 3u; k++) { (*cleaned)[3u * place.destination + k] = v[k]; }
            (*source)[place.destination] = i;
        }
        if scratch_max_missing(ctx) != 0u { atomicMin(&(*report)[FIRST_BAD], NO_SCRATCH); }
        return;
    }

    if step.action == CLEAN_COUNT {
        // Lanes without a row contribute zeros to the workgroup totals.
        var counts = vec3u();
        if fits && i < faces {
            if failure != INVALID || i >= (*workspace)[0] {
                for (var k = 0u; k < 3u; k++) { (*cleaned)[3u * i + k] = INVALID; }
                (*source)[i] = INVALID;
            }
            let used = any(input_face(triangles, i) != vec3u(INVALID));
            let gone = (*owners)[i] == INVALID;
            counts = vec3u(vec3<bool>(used, used && gone, !gone && (*owners)[i] != i));
        }
        let sums = reduce_sum_vec3u(counts, ctx);
        if ctx.index == 0u {
            atomicAdd(&(*report)[1], sums.x);
            atomicAdd(&(*report)[3], sums.y);
            atomicAdd(&(*report)[4], sums.z);
        }
        if scratch_max_missing(ctx) != 0u { atomicMin(&(*report)[FIRST_BAD], NO_SCRATCH); }
        return;
    }

    if step.action == CLEAN_INSERT {
        if !fits || i >= faces { return; }
        (*owners)[i] = INVALID;
        let v = input_face(triangles, i);
        if all(v == vec3u(INVALID)) { return; }
        // Short-circuit on invalid input indices before using them to read the remap.
        let named = all(v < vec3u(step.vertices));
        if !named || any(welded_face(step, triangles, remap, i) >= vec3u(step.vertices)) {
            atomicMin(&(*report)[FIRST_BAD], 2u * i);
            return;
        }
        if is_collapsed(welded_face(step, triangles, remap, i)) { return; }
        var slot = i;
        if step.repeats != REPEATS_KEPT {
            slot = claim_slot(step, triangles, remap, i, table);
            if slot == INVALID { atomicMin(&(*report)[FIRST_BAD], 2u * i + 1u); }
        }
        (*owners)[i] = slot;
        return;
    }

    if step.action == CLEAN_OWNERS {
        if !fits || i >= faces || step.repeats == REPEATS_KEPT || failure != INVALID { return; }
        if (*owners)[i] != INVALID { (*owners)[i] = atomicLoad(&(*table)[(*owners)[i]]); }
        return;
    }

    // One lane writes the kept count on success or clears all counts and decodes the error.
    if i != 0u { return; }
    if fits && failure == INVALID {
        atomicStore(&(*report)[0], CLEAN_READY);
        atomicStore(&(*report)[2], (*workspace)[0]);
        return;
    }
    for (var word = 1u; word < 5u; word++) { atomicStore(&(*report)[word], 0u); }
    var status = CLEAN_INPUT;
    var bad = INVALID;
    if fits && failure == NO_SCRATCH {
        status = CLEAN_SCRATCH;
    } else if fits {
        status = select(CLEAN_VERTEX, CLEAN_LIMIT, (failure & 1u) != 0u);
        bad = failure / 2u;
    }
    atomicStore(&(*report)[0], status);
    atomicStore(&(*report)[FIRST_BAD], bad);
}
