//! Adjust surviving positions to reduce the estimated distance to the original surface.
//! Neighboring positions take turns so each move can check the triangles it would change.
//!
//! After merging, set `round` to `BATCH_FITTING` for every step below. Use scan action `0` so
//! jobs that already reached their goals also participate. `N` counts vertex slots and `C`
//! counts corner slots across all jobs.
//!
//! 1. Run `FANS_COUNT` (`C / 3`), scan `N + 1` words at `fans`, then run `FANS_FILL` (`C / 3`).
//! 2. Run `CHOOSE_LIVE` (`N + 1`), scan `N + 1` words at `ranks`, then run `CHOOSE_LIST` (`N`).
//! 3. Call [`fit_batch_step`] with [`FIT_CLEAR`] (`N`).
//! 4. Run two sweeps. In each, run [`FIT_OPEN`] (`N`) once, then repeat [`FIT_LOWEST`] and
//!    [`FIT_MOVE`] (`N` each) eight times.
//! 5. Run [`FIT_WRITE`] (`N`) once after both sweeps.
import package::mesh::layout::{ClaimWords, EditWords, INVALID};
import package::simplification::internal::batch_tables::{
    BatchStep, Tables, tables, job_state, fan_range, fan_entry, fan_places, wedge_point, read_quadric, scatter_bits,
    EXTENT, LOW,
};
import package::simplification::internal::merge_rules::flips;
import package::simplification::kinds::KIND_LOCKED;
import package::simplification::quadric::{Quadric, QUADRIC_WORDS, quadric_error};

/// Reset the record of which positions moved.
public const FIT_CLEAR = 0u;
/// Assign priorities to unlocked positions for this sweep.
public const FIT_OPEN = 1u;
/// Select positions that can move together.
public const FIT_LOWEST = 2u;
/// Try to improve each selected position without flipping triangles.
public const FIT_MOVE = 3u;
/// Write changed coordinates and preserve the fourth component.
public const FIT_WRITE = 4u;

// A small penalty for moving keeps vertices from sliding along nearly flat surfaces.
const HOLD = 0.001;

const WAITING = 0u;
const DONE = 1u;

/// Runs the selected action for entry `item` in the remaining position list. Initialize `fitted`
/// with the input positions. Lock vertices shared between jobs to avoid conflicting writes.
public fn fit_batch_step(
    step: BatchStep, corners: EditWords, words: EditWords, atoms: ClaimWords,
    fitted: ptr<storage, array<vec4f>, read_write>, item: u32,
) {
    if item >= step.vertices { return; }
    let t = tables(step);
    let place = (*words)[t.live + item];
    if place == INVALID { return; }
    switch step.action {
        // Remember moves across both sweeps so the final write can skip unchanged positions.
        case FIT_CLEAR: { (*words)[t.winner + place] = 0u; }
        case FIT_OPEN: {
            (*words)[t.status + place] = select(WAITING, DONE, (*words)[t.kind + place] == KIND_LOCKED);
            (*words)[t.rank + place] = scatter_bits((*words)[t.key + place]);
        }
        case FIT_LOWEST: { (*words)[t.lowest + place] = u32(is_next(corners, words, atoms, t, place)); }
        case FIT_MOVE: {
            if (*words)[t.lowest + place] == 0u { return; }
            (*words)[t.status + place] = DONE;
            move_place(corners, words, atoms, t, place);
        }
        default: { if (*words)[t.winner + place] != 0u { write_place(words, t, fitted, place); } }
    }
}

// Move only when every neighbor still waiting has lower priority.
fn is_next(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) -> bool {
    if (*words)[t.status + place] != WAITING { return false; }
    let range = fan_range(atoms, t, place);
    for (var s = range.x; s < range.y; s++) {
        let ends = fan_places(corners, t, s);
        if waits_before(words, t, ends.x, place) || waits_before(words, t, ends.y, place) { return false; }
    }
    return true;
}

fn waits_before(words: EditWords, t: Tables, a: u32, b: u32) -> bool {
    if (*words)[t.status + a] != WAITING { return false; }
    let x = (*words)[t.rank + a];
    let y = (*words)[t.rank + b];
    if x != y { return x < y; }
    return (*words)[t.key + a] < (*words)[t.key + b];
}

fn move_place(corners: EditWords, words: EditWords, atoms: ClaimWords, t: Tables, place: u32) {
    let first = (*words)[t.first_wedge + place];
    let old = wedge_point(words, t, first);
    let q = read_quadric(words, t.quadric + QUADRIC_WORDS * place);
    let offset = best_offset(q, old);
    let job = (*words)[t.owner + place];
    let extent = bitcast<f32>(job_state(atoms, t, job, EXTENT));
    let low = vec3f(
        bitcast<f32>(job_state(atoms, t, job, LOW)),
        bitcast<f32>(job_state(atoms, t, job, LOW + 1u)),
        bitcast<f32>(job_state(atoms, t, job, LOW + 2u)),
    );

    // Try the full move, then half and a quarter. Accept the first safe improvement.
    let cost = quadric_error(q, old);
    let range = fan_range(atoms, t, place);
    for (var part = 1.0; part > 0.2; part *= 0.5) {
        // Convert to output coordinates and back before checking the move. Far from the
        // origin, rounding alone can flatten a triangle.
        let point = (old + part * offset) * extent + low;
        let moved = (point - low) * (1.0 / extent);
        var allowed = quadric_error(q, moved) < cost;
        for (var s = range.x; allowed && s < range.y; s++) {
            let entry = fan_entry(corners, t, s);
            allowed = !flips(wedge_point(words, t, entry.y), wedge_point(words, t, entry.z), old, moved);
        }
        if !allowed { continue; }
        for (var w = first; w < (*words)[t.first_wedge + place + 1u]; w++) {
            for (var k = 0u; k < 3u; k++) { (*words)[t.point + 3u * w + k] = bitcast<u32>(moved[k]); }
        }
        // Merging is over, so the space for proposals can hold the output position.
        for (var k = 0u; k < 3u; k++) { (*words)[t.pick + 4u * place + k] = bitcast<u32>(point[k]); }
        (*words)[t.winner + place] = 1u;
        return;
    }
}

// Find the displacement that best fits the surrounding planes with a small penalty for distance
// moved.
fn best_offset(q: Quadric, from_point: vec3f) -> vec3f {
    let hold = HOLD * q.weight;
    let x = vec3f(q.squares.x + hold, q.products.x, q.products.y);
    let y = vec3f(q.products.x, q.squares.y + hold, q.products.z);
    let z = vec3f(q.products.y, q.products.z, q.squares.z + hold);
    let slope = vec3f(
        q.squares.x * from_point.x + q.products.x * from_point.y + q.products.y * from_point.z,
        q.products.x * from_point.x + q.squares.y * from_point.y + q.products.z * from_point.z,
        q.products.y * from_point.x + q.products.z * from_point.y + q.squares.z * from_point.z,
    ) + q.linear;
    let size = dot(x, cross(y, z));
    let sides = cross(y, z) * slope.x + cross(z, x) * slope.y + cross(x, y) * slope.z;
    // Keep the current position if the system has no positive determinant.
    return select(vec3f(), -sides / select(size, 1.0, size == 0.0), size > 0.0);
}

// Write the same coordinates to every copy, preserving each vertex's fourth component.
fn write_place(words: EditWords, t: Tables, fitted: ptr<storage, array<vec4f>, read_write>, place: u32) {
    let at = t.pick + 4u * place;
    let point = bitcast<vec3f>(vec3u((*words)[at], (*words)[at + 1u], (*words)[at + 2u]));
    for (var w = (*words)[t.first_wedge + place]; w < (*words)[t.first_wedge + place + 1u]; w++) {
        let vertex = (*words)[t.source + w];
        (*fitted)[vertex] = vec4f(point, (*fitted)[vertex].w);
    }
}
