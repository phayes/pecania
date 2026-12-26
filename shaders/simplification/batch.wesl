//! Reduce triangle counts in place by merging the ends of mesh edges. Each dispatch covers the
//! whole batch, whether you give it one large mesh or many small ones. The output uses the
//! original vertex indices. An optional final fit adjusts the remaining positions to better
//! match the input surface.
//!
//! For a small mesh processed inside a single workgroup, see `simplification::simplify`.
//!
//! ### Run a batch
//!
//! Give each [`BatchJob`] a separate range of indices. A corner is one index in a triangle. Let
//! `C` be the total reserved corner slots, `N` the total vertex slots and `J` the number of
//! jobs. Clear `atoms` to zero before starting.
//!
//! Run each action in a separate, ordered dispatch with one `BatchStep` from
//! `simplification::internal::batch_tables`. The numbers below count lanes across the batch.
//! Pass the zero-based lane number across the dispatch as `item`. For each scan, follow
//! [`scan_batch_step`] instead.
//!
//! 1. Call [`prepare_batch_step`] with [`PREPARE_JOBS`] (`J`), [`PREPARE_CORNERS`] (`C`),
//!    [`PREPARE_STATUS`] (`J`), [`PREPARE_PLACES`] (`2N`) and [`PREPARE_FLAGS`] (`2N + 1`).
//! 2. Scan `2N + 1` words at `ranks` with action `0`.
//! 3. Run [`PREPARE_COUNTS`] (`2N`).
//! 4. Scan `N + 1` words at `fans` with action `0`.
//! 5. Run [`PREPARE_FIRST`] (`max(N + 1, J)`), [`PREPARE_WEDGES`] (`2N`), [`PREPARE_ORDER`]
//!    (`N`), [`PREPARE_POINTS`] (`N + 1`) and [`PREPARE_TRIANGLES`] (`C`).
//! 6. Build each position's list of surrounding triangles (its *fan*). Call [`fan_batch_step`]
//!    with [`FANS_COUNT`] (`C / 3`), scan `N + 1` words at `fans` with [`SCAN_ROUND`], then run
//!    [`FANS_FILL`] (`C / 3`).
//! 7. Run the actions in `simplification::internal::batch_shape` once.
//! 8. For each round starting at zero, repeat step 6, then follow
//!    `simplification::internal::batch_rounds`.
//! 9. To adjust positions, follow `simplification::internal::batch_fit`, including its fan and
//!    position lists.
//! 10. Call [`publish_batch_step`] with [`PUBLISH_FLAGS`] (`C / 3 + 1`), scan `C / 3 + 1` words
//!     at `ranks` with action `0`, then run [`PUBLISH_TRIANGLES`] (`C / 3`) and
//!     [`PUBLISH_REPORTS`] (`J`).
import package::geom::triangle_frame::point_supported;
import package::mesh::layout::{ClaimWords, EditWords, INVALID};
import package::simplification::internal::batch_tables::{
    BatchStep, Tables, tables, job_state, job_word, batch_idle, fan_range, fan_entry, set_fan_entry,
    wedge_place, table_insert, table_find, value_word,
    BATCH_FITTING, FINISHED, OVER, STATUS, FAULT, LIVE, GOAL, LIMIT, ROUNDS, WORST, WEDGES, FIRST_PLACE, OPTIONS, EXTENT, LOW, HIGH,
};
import package::simplification::internal::merge_rules::{MAX_ATTRIBUTE, MIN_EXTENT, cost_limit};
import package::simplification::simplify::{
    SimplifyReport, SIMPLIFY_ACTIVE, SIMPLIFY_BUDGET, SIMPLIFY_BAD_INPUT, SIMPLIFY_RESOURCE,
};
import nibe_gpu::collectives::broadcast::broadcast_u32;
import nibe_gpu::device::raw::scan::exclusive_scan_sum_u32;
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

/// Describes one mesh or part of a mesh to simplify independently.
public struct BatchJob {
    /// Offset of the first index, in `u32` entries.
    first: u32,
    /// Length of the index range. Supply three indices per triangle.
    corners: u32,
    /// Slots to reserve for distinct vertex indices. Too few cause `SIMPLIFY_RESOURCE`.
    vertices: u32,
    /// Target triangle count. One merge can take the result below this count.
    goal: u32,
    /// Nonnegative limit on estimated merge error, in the same units as the positions.
    max_error: f32,
    /// Set to zero for the default rules. Combine `SIMPLIFY_PERMISSIVE` and
    /// [`BATCH_AVOID_CONTACTS`] with bitwise OR to enable both.
    options: u32,
    /// Sum of earlier jobs' `corners`, rounding each up to a multiple of three.
    corner_slot: u32,
    /// Sum of earlier jobs' `vertices`. Start both slot offsets at zero.
    vertex_slot: u32,
}

/// Reject merges that would join separate parts of the surface at a point or along an edge. This
/// keeps closed shells intact. For example, a shell reduced to four triangles cannot shrink
/// further, even if the target is lower.
public const BATCH_AVOID_CONTACTS = 2u;

// A job can have both invalid input and too few vertex slots.
const FAULT_INPUT = 1u;
const FAULT_ROOM = 2u;
// Skip sorting when more than this many vertices share a position.
const MAX_SORTED = 4096u;

alias Jobs = ptr<storage, array<BatchJob>, read>;
alias Points = ptr<storage, array<vec4f>, read>;
alias Tags = ptr<storage, array<vec2u>, read>;
alias Values = ptr<storage, array<f32>, read>;
alias Indices = ptr<storage, array<u32>, read>;

/// Initialize each job and check its triangle count and error limit.
public const PREPARE_JOBS = 0u;
/// Check the referenced vertices and measure the bounds of each job.
public const PREPARE_CORNERS = 1u;
/// Accept or reject each job based on its inputs and available slots.
public const PREPARE_STATUS = 2u;
/// Group vertices by position ID within each job.
public const PREPARE_PLACES = 3u;
/// Mark occupied position slots for numbering by the next scan.
public const PREPARE_FLAGS = 4u;
/// Count how many vertices share each position.
public const PREPARE_COUNTS = 5u;
/// Record where each position's vertices and each job's positions begin.
public const PREPARE_FIRST = 6u;
/// Assign each vertex a temporary number within its group.
public const PREPARE_WEDGES = 7u;
/// Order vertices at each position by input index, up to 4,096 vertices.
public const PREPARE_ORDER = 8u;
/// Scale positions to unit size and collect flags and weighted attributes.
public const PREPARE_POINTS = 9u;
/// Translate input indices to the vertex numbers used by the batch.
public const PREPARE_TRIANGLES = 10u;

/// Checks each job and groups its vertices by position. A vertex in a job is a *wedge*. Several
/// wedges can share a position, for example where texture coordinates change abruptly at a seam.
///
/// Supply one `vec4f` point (xyz, padding) and one `vec2u` tag per vertex. Give coincident
/// vertices the same position ID in `tags.x` and distinct positions different IDs. Reserve
/// `0xffffffff`. In `tags.y`, bit 0 locks the position and bit 1 protects seams during
/// permissive merges. Pack `step.attributes` consecutive floats per vertex in `values`.
///
/// Keep coordinates and weighted components finite and at most 2^30 in magnitude. Invalid vertex
/// data, incomplete triangles or a negative error limit give `SIMPLIFY_BAD_INPUT`. Reserve
/// enough space in `indices` for every range before dispatch.
public fn prepare_batch_step(
    step: BatchStep, jobs: Jobs, points: Points, tags: Tags, values: Values, indices: Indices,
    corners: EditWords, words: EditWords, atoms: ClaimWords, item: u32,
) {
    let t = tables(step);
    switch step.action {
        case PREPARE_JOBS: { if item < step.jobs { open_job(jobs, atoms, t, item); } }
        case PREPARE_CORNERS: {
            if item < step.corners { add_corner(step, jobs, points, tags, values, indices, atoms, t, item); }
        }
        case PREPARE_STATUS: { if item < step.jobs { admit_job(jobs, atoms, t, item); } }
        case PREPARE_PLACES: { if item < 2u * step.vertices { add_place(step, jobs, tags, atoms, t, item); } }
        case PREPARE_FLAGS: {
            if item > 2u * step.vertices { return; }
            let used = item < 2u * step.vertices && atomicLoad(&(*atoms)[t.place_slots + item]) != 0u;
            atomicStore(&(*atoms)[t.ranks + item], u32(used));
        }
        case PREPARE_COUNTS: { if item < 2u * step.vertices { count_wedge(step, jobs, tags, words, atoms, t, item); } }
        case PREPARE_FIRST: {
            // Save the vertex offsets before reusing the fan counts for adjacent triangles.
            if item <= step.vertices {
                (*words)[t.first_wedge + item] = atomicLoad(&(*atoms)[t.fans + item]);
            }
            // Record each job's first position independently. Empty jobs can make the job
            // count larger than the number of vertex slots.
            if item < step.jobs {
                let place = atomicLoad(&(*atoms)[t.ranks + 2u * (*jobs)[item].vertex_slot]);
                atomicStore(&(*atoms)[job_word(t, item, FIRST_PLACE)], place);
            }
        }
        case PREPARE_WEDGES: { if item < 2u * step.vertices { number_wedge(step, jobs, tags, words, atoms, t, item); } }
        case PREPARE_ORDER: { if item < step.vertices { order_wedge(step, words, t, item); } }
        case PREPARE_POINTS: {
            if item > step.vertices { return; }
            atomicStore(&(*atoms)[t.fans + item], 0u);
            if item < step.vertices { place_wedges(step, jobs, points, tags, values, indices, words, atoms, t, item); }
        }
        default: { if item < step.corners { set_corner(step, jobs, indices, tags, corners, words, atoms, t, item); } }
    }
}

// Encode coordinates so unsigned atomic minimum and maximum preserve their order.
fn to_ordered(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    return select(bits | 0x80000000u, ~bits, (bits >> 31u) != 0u);
}

fn from_ordered(value: u32) -> f32 {
    return bitcast<f32>(select(~value, value & 0x7fffffffu, (value >> 31u) != 0u));
}

fn open_job(jobs: Jobs, atoms: ClaimWords, t: Tables, j: u32) {
    let job = (*jobs)[j];
    let bad = job.corners % 3u != 0u || !(job.max_error >= 0.0);
    atomicStore(&(*atoms)[job_word(t, j, FAULT)], select(0u, FAULT_INPUT, bad));
    atomicStore(&(*atoms)[job_word(t, j, GOAL)], job.goal);
    atomicStore(&(*atoms)[job_word(t, j, OPTIONS)], job.options);
    for (var k = 0u; k < 3u; k++) { atomicStore(&(*atoms)[job_word(t, j, LOW + k)], 0xffffffffu); }
}

// Find the job that owns this corner, skipping empty ranges at the same offset.
fn job_of_corner(step: BatchStep, jobs: Jobs, corner: u32) -> u32 {
    var low = 0u;
    var high = step.jobs;
    while high - low > 1u {
        let middle = (low + high) / 2u;
        if (*jobs)[middle].corner_slot <= corner { low = middle; } else { high = middle; }
    }
    return low;
}

// Each job has two hash slots per reserved vertex in each table.
fn job_of_slot(step: BatchStep, jobs: Jobs, slot: u32) -> u32 {
    var low = 0u;
    var high = step.jobs;
    while high - low > 1u {
        let middle = (low + high) / 2u;
        if 2u * (*jobs)[middle].vertex_slot <= slot { low = middle; } else { high = middle; }
    }
    return low;
}

fn add_corner(
    step: BatchStep, jobs: Jobs, points: Points, tags: Tags, values: Values, indices: Indices,
    atoms: ClaimWords, t: Tables, item: u32,
) {
    let j = job_of_corner(step, jobs, item);
    let job = (*jobs)[j];
    let c = item - job.corner_slot;
    if c >= job.corners { return; }

    // Check buffer bounds before reading the vertex.
    let v = (*indices)[job.first + c];
    var usable = v < arrayLength(points) && v < arrayLength(tags);
    if usable { usable = point_supported((*points)[v].xyz) && (*tags)[v].x != INVALID && values_supported(step, values, v); }
    if !usable {
        atomicOr(&(*atoms)[job_word(t, j, FAULT)], FAULT_INPUT);
        return;
    }

    // Update the bounding box only when this point extends it.
    let p = (*points)[v].xyz;
    for (var k = 0u; k < 3u; k++) {
        let low = to_ordered(p[k]);
        let at = job_word(t, j, LOW + k);
        if low < atomicLoad(&(*atoms)[at]) { atomicMin(&(*atoms)[at], low); }
        let top = job_word(t, j, HIGH + k);
        if low > atomicLoad(&(*atoms)[top]) { atomicMax(&(*atoms)[top], low); }
    }

    // Once the vertex count exceeds the reservation, the job cannot run.
    if job_state(atoms, t, j, WEDGES) > job.vertices { return; }
    let added = table_insert(atoms, t.vertex_slots + 2u * job.vertex_slot, 2u * job.vertices, v + 1u);
    if added == 1u { atomicAdd(&(*atoms)[job_word(t, j, WEDGES)], 1u); }
    if added == 2u { atomicOr(&(*atoms)[job_word(t, j, FAULT)], FAULT_ROOM); }
}

fn values_supported(step: BatchStep, values: Values, vertex: u32) -> bool {
    if step.attributes == 0u { return true; }
    if vertex >= arrayLength(values) / step.attributes { return false; }
    for (var k = 0u; k < step.attributes; k++) {
        if !(abs(weighted_value(step, values, vertex, k)) <= MAX_ATTRIBUTE) { return false; }
    }
    return true;
}

// Ignore components with zero weight even when the input is NaN.
fn weighted_value(step: BatchStep, values: Values, vertex: u32, k: u32) -> f32 {
    let weight = step.weights[k / 4u][k % 4u];
    return select((*values)[step.attributes * vertex + k] * weight, 0.0, weight == 0.0);
}

fn admit_job(jobs: Jobs, atoms: ClaimWords, t: Tables, j: u32) {
    let job = (*jobs)[j];
    var fault = job_state(atoms, t, j, FAULT);
    if job_state(atoms, t, j, WEDGES) > job.vertices { fault |= FAULT_ROOM; }
    if fault != 0u {
        let status = select(SIMPLIFY_RESOURCE, SIMPLIFY_BAD_INPUT, (fault & FAULT_INPUT) != 0u);
        atomicStore(&(*atoms)[job_word(t, j, STATUS)], status);
        atomicAdd(&(*atoms)[FINISHED], 1u);
        return;
    }

    var extent = select(0.0, 1.0, job.corners == 0u);
    for (var k = 0u; k < 3u && job.corners != 0u; k++) {
        let low = from_ordered(job_state(atoms, t, j, LOW + k));
        extent = max(extent, from_ordered(job_state(atoms, t, j, HIGH + k)) - low);
        atomicStore(&(*atoms)[job_word(t, j, LOW + k)], bitcast<u32>(low));
    }
    atomicStore(&(*atoms)[job_word(t, j, EXTENT)], bitcast<u32>(extent));
    atomicStore(&(*atoms)[job_word(t, j, LIMIT)], bitcast<u32>(cost_limit(job.max_error, extent)));
    atomicStore(&(*atoms)[job_word(t, j, LIVE)], job.corners / 3u);
    atomicStore(&(*atoms)[job_word(t, j, STATUS)], SIMPLIFY_ACTIVE);
}

struct Slot {
    job: u32,
    // Empty slots and rejected jobs both use INVALID.
    vertex: u32,
}

fn load_slot(step: BatchStep, jobs: Jobs, atoms: ClaimWords, t: Tables, slot: u32) -> Slot {
    let key = atomicLoad(&(*atoms)[t.vertex_slots + slot]);
    if key == 0u { return Slot(0u, INVALID); }
    let j = job_of_slot(step, jobs, slot);
    return Slot(j, select(INVALID, key - 1u, job_state(atoms, t, j, STATUS) == SIMPLIFY_ACTIVE));
}

fn add_place(step: BatchStep, jobs: Jobs, tags: Tags, atoms: ClaimWords, t: Tables, item: u32) {
    let slot = load_slot(step, jobs, atoms, t, item);
    if slot.vertex == INVALID { return; }
    let job = (*jobs)[slot.job];
    let key = (*tags)[slot.vertex].x + 1u;
    _ = table_insert(atoms, t.place_slots + 2u * job.vertex_slot, 2u * job.vertices, key);
}

fn place_of_vertex(jobs: Jobs, tags: Tags, atoms: ClaimWords, t: Tables, j: u32, vertex: u32) -> u32 {
    let job = (*jobs)[j];
    let slot = table_find(atoms, t.place_slots + 2u * job.vertex_slot, 2u * job.vertices, (*tags)[vertex].x + 1u);
    return atomicLoad(&(*atoms)[t.ranks + 2u * job.vertex_slot + slot]);
}

fn count_wedge(step: BatchStep, jobs: Jobs, tags: Tags, words: EditWords, atoms: ClaimWords, t: Tables, item: u32) {
    if atomicLoad(&(*atoms)[t.place_slots + item]) != 0u {
        (*words)[t.owner + atomicLoad(&(*atoms)[t.ranks + item])] = job_of_slot(step, jobs, item);
    }
    let slot = load_slot(step, jobs, atoms, t, item);
    if slot.vertex == INVALID { return; }
    atomicAdd(&(*atoms)[t.fans + place_of_vertex(jobs, tags, atoms, t, slot.job, slot.vertex)], 1u);
}

// Number wedges as lanes arrive. Keep each wedge's position and input index for sorting.
fn number_wedge(step: BatchStep, jobs: Jobs, tags: Tags, words: EditWords, atoms: ClaimWords, t: Tables, item: u32) {
    let slot = load_slot(step, jobs, atoms, t, item);
    if slot.vertex == INVALID { return; }
    let place = place_of_vertex(jobs, tags, atoms, t, slot.job, slot.vertex);
    let wedge = atomicAdd(&(*atoms)[t.fans + place], 1u);
    (*words)[t.links + item] = wedge;
    (*words)[t.aim + wedge] = place;
    (*words)[t.lowest + wedge] = slot.vertex;
}

// Use input index order so lane timing does not decide the final wedge numbers.
fn order_wedge(step: BatchStep, words: EditWords, t: Tables, wedge: u32) {
    if wedge >= (*words)[t.first_wedge + step.vertices] { return; }
    let place = (*words)[t.aim + wedge];
    let vertex = (*words)[t.lowest + wedge];
    let first = (*words)[t.first_wedge + place];
    let end = (*words)[t.first_wedge + place + 1u];
    var at = wedge;
    if end - first <= MAX_SORTED {
        at = first;
        for (var v = first; v < end; v++) { at += u32((*words)[t.lowest + v] < vertex); }
    }
    (*words)[t.moved + wedge] = at;
    (*words)[t.source + at] = vertex;
    (*words)[t.place + at] = place;
}

// Combine flags across all vertices that share this position.
fn place_wedges(
    step: BatchStep, jobs: Jobs, points: Points, tags: Tags, values: Values, indices: Indices,
    words: EditWords, atoms: ClaimWords, t: Tables, place: u32,
) {
    let first = (*words)[t.first_wedge + place];
    let end = (*words)[t.first_wedge + place + 1u];
    // Clear any removal left by a previous run, even if this job skips all merge rounds.
    (*words)[t.status + place] = 0u;
    if first == end { return; }
    let j = (*words)[t.owner + place];
    let low = vec3f(
        bitcast<f32>(job_state(atoms, t, j, LOW)),
        bitcast<f32>(job_state(atoms, t, j, LOW + 1u)),
        bitcast<f32>(job_state(atoms, t, j, LOW + 2u)),
    );
    let extent = bitcast<f32>(job_state(atoms, t, j, EXTENT));
    let usable = extent > MIN_EXTENT;
    let scale = select(0.0, 1.0 / select(1.0, extent, usable), usable);
    let point = bitcast<vec3u>(((*points)[(*words)[t.source + first]].xyz - low) * scale);

    // Subtract a common reference value to preserve small differences between large attributes.
    let base = (*indices)[(*jobs)[j].first];
    var flags = 0u;
    var key = INVALID;
    for (var w = first; w < end; w++) {
        let vertex = (*words)[t.source + w];
        flags |= (*tags)[vertex].y;
        key = min(key, vertex);
        for (var k = 0u; k < 3u; k++) { (*words)[t.point + 3u * w + k] = point[k]; }
        for (var k = 0u; k < step.attributes; k++) {
            let value = weighted_value(step, values, vertex, k) - weighted_value(step, values, base, k);
            (*words)[value_word(step, t, w, k)] = bitcast<u32>(value);
        }
    }
    // The shape step replaces these flags with the position's merge rules.
    (*words)[t.kind + place] = flags;
    (*words)[t.key + place] = key;
}

fn set_corner(
    step: BatchStep, jobs: Jobs, indices: Indices, tags: Tags, corners: EditWords, words: EditWords,
    atoms: ClaimWords, t: Tables, item: u32,
) {
    let j = job_of_corner(step, jobs, item);
    let job = (*jobs)[j];
    let c = item - job.corner_slot;
    var wedge = INVALID;
    if c < job.corners && job_state(atoms, t, j, STATUS) == SIMPLIFY_ACTIVE {
        let base = 2u * job.vertex_slot;
        let slot = table_find(atoms, t.vertex_slots + base, 2u * job.vertices, (*indices)[job.first + c] + 1u);
        wedge = (*words)[t.moved + (*words)[t.links + base + slot]];
    }
    (*corners)[t.tri + item] = wedge;
}

/// Replaces each count in `atoms` with the sum of the preceding counts. These sums give the
/// starting offsets for lists of different lengths.
///
/// Use the dispatches and `step.scan` records from `nibe_gpu::device::raw::scan`. Pass the
/// workgroup ID, workgroup counts and `ctx` unchanged. Action `0` always scans. Use
/// [`SCAN_ROUND`] for fan and position lists outside fitting and [`SCAN_TRIM`] for merge
/// selection.
///
/// Every lane must call in uniform control flow with one free scratch word per lane. The scan
/// handles workgroup barriers internally. Use ordered dispatches between scan steps.
public fn scan_batch_step(
    step: BatchStep, atoms: EditWords, group: vec3u, groups: vec3u, ctx: WorkgroupContext,
) {
    if step.action != 0u {
        let idle = (*atoms)[FINISHED] == step.jobs || (step.action == SCAN_TRIM && (*atoms)[OVER] == 0u);
        if broadcast_u32(u32(idle), 0u, ctx) != 0u { return; }
    }
    exclusive_scan_sum_u32(step.scan, atoms, group, groups, ctx);
}

/// Skip this scan if every job has stopped.
public const SCAN_ROUND = 1u;
/// Skip this scan if all jobs have stopped or no job needs to discard merges.
public const SCAN_TRIM = 2u;

/// Count triangle corners at each position.
public const FANS_COUNT = 0u;
/// Fill each position's list using the scanned offsets.
public const FANS_FILL = 1u;

/// Builds a list of adjacent triangles for each position. Use the triangle slot as `item`. Scan
/// the counts between [`FANS_COUNT`] and [`FANS_FILL`] so each list has its own space.
public fn fan_batch_step(step: BatchStep, corners: EditWords, words: EditWords, atoms: ClaimWords, item: u32) {
    if item >= step.corners / 3u || batch_idle(step, atoms) { return; }
    let t = tables(step);
    let at = t.tri + 3u * item;
    if (*corners)[at] == INVALID { return; }
    let tri = vec3u((*corners)[at], (*corners)[at + 1u], (*corners)[at + 2u]);
    let p = vec3u(wedge_place(words, t, tri.x), wedge_place(words, t, tri.y), wedge_place(words, t, tri.z));
    let status = job_state(atoms, t, (*words)[t.owner + p.x], STATUS);
    if status != SIMPLIFY_ACTIVE && step.round != BATCH_FITTING { return; }
    if step.action == FANS_COUNT {
        for (var k = 0u; k < 3u; k++) { atomicAdd(&(*atoms)[t.fans + p[k]], 1u); }
        return;
    }
    set_fan_entry(corners, t, atomicAdd(&(*atoms)[t.fans + p.x], 1u), tri, p.yz);
    set_fan_entry(corners, t, atomicAdd(&(*atoms)[t.fans + p.y], 1u), tri.yzx, p.zx);
    set_fan_entry(corners, t, atomicAdd(&(*atoms)[t.fans + p.z], 1u), tri.zxy, p.xy);
}

/// Mark surviving triangles so the scan can assign output slots.
public const PUBLISH_FLAGS = 0u;
/// Write the original vertex indices of each surviving triangle.
public const PUBLISH_TRIANGLES = 1u;
/// Write one report per job, including jobs rejected during setup.
public const PUBLISH_REPORTS = 2u;

/// Packs the surviving triangles at the start of each input range and writes reports in job
/// order. Scan the flags before writing triangles. For a usable report, read three indices per
/// reported triangle. Rejected jobs keep their original indices. Jobs still active at
/// publication report `SIMPLIFY_BUDGET`.
public fn publish_batch_step(
    step: BatchStep, jobs: Jobs, indices: EditWords, corners: EditWords, words: EditWords, atoms: ClaimWords,
    reports: ptr<storage, array<SimplifyReport>, read_write>, item: u32,
) {
    let t = tables(step);
    let faces = step.corners / 3u;
    if step.action == PUBLISH_REPORTS {
        if item >= step.jobs { return; }
        let status = job_state(atoms, t, item, STATUS);
        if status > SIMPLIFY_BUDGET {
            (*reports)[item] = SimplifyReport(status, 0u, 0.0, 0u);
            return;
        }
        let extent = max(bitcast<f32>(job_state(atoms, t, item, EXTENT)), MIN_EXTENT);
        // Clamp the reported error because converting back to position units can round it up.
        let error = min(sqrt(bitcast<f32>(job_state(atoms, t, item, WORST))) * extent, (*jobs)[item].max_error);
        (*reports)[item] = SimplifyReport(
            select(status, SIMPLIFY_BUDGET, status == SIMPLIFY_ACTIVE),
            job_state(atoms, t, item, LIVE),
            error,
            job_state(atoms, t, item, ROUNDS),
        );
        return;
    }

    var kept = false;
    if item < faces { kept = (*corners)[t.tri + 3u * item] != INVALID; }
    if step.action == PUBLISH_FLAGS {
        if item <= faces { atomicStore(&(*atoms)[t.ranks + item], u32(kept)); }
        return;
    }
    if !kept { return; }
    let job = (*jobs)[(*words)[t.owner + wedge_place(words, t, (*corners)[t.tri + 3u * item])]];
    let rank = atomicLoad(&(*atoms)[t.ranks + item]) - atomicLoad(&(*atoms)[t.ranks + job.corner_slot / 3u]);
    for (var k = 0u; k < 3u; k++) {
        (*indices)[job.first + 3u * rank + k] = (*words)[t.source + (*corners)[t.tri + 3u * item + k]];
    }
}
