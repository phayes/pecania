//! Lay out the temporary buffers that hold vertices, triangles and counts for
//! [`package::simplification::batch`]. Each job gets its own copy of every vertex it uses.
//!
//! A *wedge* is one such copy. A *place* groups wedges at the same position. For example, a
//! texture seam can have two vertices at one point, each with different texture coordinates.
//! Their wedges occupy consecutive slots. A *fan* lists the triangle corners at a place.
import package::mesh::layout::{ClaimWords, EditWords, INVALID};
import package::simplification::internal::workspace::shading_words;
import package::simplification::quadric::{Quadric, QUADRIC_WORDS};
import nibe_gpu::device::raw::scan::RawScanStep;

/// Parameters for one dispatch. All buffer offsets count 32-bit words from the start of the
/// buffer.
public struct BatchStep {
    /// Nibe scan parameters. Only `scan_batch_step` reads this field.
    scan: RawScanStep,
    /// Action constant for the kernel being dispatched.
    action: u32,
    /// Zero during setup, then the zero-based merge round. Use [`BATCH_FITTING`] for fitting.
    round: u32,
    /// Total corner slots after rounding each job's index count up to a multiple of three.
    corners: u32,
    /// Total vertex slots reserved across the batch.
    vertices: u32,
    /// Number of entries in the job list.
    jobs: u32,
    /// Number of scalar attribute components per vertex, from 0 to 16.
    attributes: u32,
    /// Start of `vertices + 1` fan counts in `atoms`. Use [`batch_counts`] for this offset.
    fans: u32,
    /// Start of the shared scan array in `atoms`. Reserve `max(corners / 3, 2 * vertices) + 1`
    /// words.
    ranks: u32,
    /// One weight per component, packed four at a time. Zero ignores that component.
    weights: array<vec4f, 4>,
}

// The batch header starts at word zero of the atomic buffer. FINISHED counts stopped jobs.
public const FINISHED = 0u;
// Set when any job needs to discard proposals.
public const OVER = 1u;
// Set when any job needs to maintain border or seam links.
public const LINES = 2u;
const HEAD_WORDS = 4u;

// Offsets within each job's state record.
public const STATUS = 0u;
public const FAULT = 1u;
public const LIVE = 2u;
public const GOAL = 3u;
// Squared error limit stored as the bits of an f32.
public const LIMIT = 4u;
public const ROUNDS = 5u;
// Largest accepted squared error stored as the bits of an f32.
public const WORST = 6u;
// Number of triangles removed so far in this round.
public const DEAD = 7u;
public const CUTOFF = 8u;
public const LAST_BIN = 9u;
public const REST = 10u;
public const WEDGES = 11u;
public const FIRST_PLACE = 12u;
public const OPTIONS = 13u;
public const EXTENT = 14u;
// Cost threshold for deferring expensive merges to a later round.
public const STEEP = 15u;
// Three coordinates per bound. Setup encodes both for atomic comparisons and converts LOW back
// to floating point for scaling.
public const LOW = 16u;
public const HIGH = 19u;
// Subdivision of the final cost range used to break ties near the goal.
public const LAST_PART = 22u;
// Set for the whole job if any interior position has unequal or unverified edge counts in
// opposite directions. Neighbor searches then check both other corners of each triangle.
public const UNEVEN = 23u;
public const JOB_WORDS = 24u;

/// Number of cost ranges in a job's tally. Lower ranges represent smaller errors.
public const BINS = 512u;
// Keep a subtotal for each group so searches can skip several ranges at once.
const GROUP = 32u;
// Words per tally, including one count per range followed by the group subtotals.
public const TALLY_WORDS = BINS + BINS / GROUP;

/// Size of a fan entry in words. Store three wedge IDs and the other two corners' place IDs.
public const FAN_WORDS = 5u;

// Starting word offsets of the arrays in each temporary buffer.
public struct Tables {
    // The corner buffer holds one wedge ID per corner followed by the fan entries.
    tri: u32,
    fan: u32,
    // Vertex data indexed by wedge.
    source: u32,
    place: u32,
    next: u32,
    previous: u32,
    moved: u32,
    links: u32,
    point: u32,
    // Shared data indexed by position.
    first_wedge: u32,
    kind: u32,
    owner: u32,
    key: u32,
    rank: u32,
    status: u32,
    lowest: u32,
    winner: u32,
    aim: u32,
    pick: u32,
    quadric: u32,
    // Positions in use at the last list update, with INVALID in unused slots.
    live: u32,
    // Optional attribute data for each wedge.
    shading: u32,
    // The atomic buffer holds job state, tallies, lookup tables and scan data.
    jobs: u32,
    // Three tallies per job count proposals by cost, triangle removals by cost and removals
    // within the final cost range.
    costs: u32,
    gains: u32,
    parts: u32,
    vertex_slots: u32,
    place_slots: u32,
    fans: u32,
    ranks: u32,
}

public fn tables(step: BatchStep) -> Tables {
    let n = step.vertices;
    let places = 10u * n;
    let jobs = HEAD_WORDS;
    let costs = jobs + JOB_WORDS * step.jobs;
    let gains = costs + TALLY_WORDS * step.jobs;
    let parts = gains + TALLY_WORDS * step.jobs;
    let slots = parts + TALLY_WORDS * step.jobs;
    return Tables(
        0u, step.corners,
        0u, n, 2u * n, 3u * n, 4u * n, 5u * n, 7u * n,
        places + 24u * n, places, places + n, places + 2u * n, places + 3u * n, places + 4u * n, places + 5u * n,
        places + 6u * n, places + 7u * n, places + 8u * n, places + 12u * n, places + 23u * n, places + 25u * n + 1u,
        jobs, costs, gains, parts, slots, slots + 2u * n, step.fans, step.ranks,
    );
}

/// Returns the corner buffer size in words for the batch's reserved corner slots.
public fn batch_corner_words(corners: u32) -> u32 {
    return (1u + FAN_WORDS) * corners;
}

/// Returns the vertex buffer size in words, including optional attribute storage.
public fn batch_vertex_words(vertices: u32, attributes: u32) -> u32 {
    return (35u +shading_words(attributes)) * vertices + 1u;
}

/// Returns the first free word in `atoms` after the fixed tables. Reserve space from here for
/// scan data and workspace.
public fn batch_counts(vertices: u32, jobs: u32) -> u32 {
    return HEAD_WORDS + (JOB_WORDS + 3u * TALLY_WORDS) * jobs + 4u * vertices;
}

/// Adds `amount` to cost range `bin` and its group subtotal in the tally at `first`.
public fn tally_add(atoms: ClaimWords, first: u32, bin: u32, amount: u32) {
    atomicAdd(&(*atoms)[first + bin], amount);
    atomicAdd(&(*atoms)[first + BINS + bin / GROUP], amount);
}

/// Returns the number of entries across all cost ranges in the tally at `first`.
public fn tally_total(atoms: ClaimWords, first: u32) -> u32 {
    var total = 0u;
    for (var g = 0u; g < BINS / GROUP; g++) { total += atomicLoad(&(*atoms)[first + BINS + g]); }
    return total;
}

/// Returns the first range where the cumulative count exceeds `bound` and the count before that
/// range. If no range qualifies, returns (`BINS`, total count).
public fn tally_find(atoms: ClaimWords, first: u32, bound: u32) -> vec2u {
    var sum = 0u;
    var group = 0u;
    for (; group < BINS / GROUP; group++) {
        let amount = atomicLoad(&(*atoms)[first + BINS + group]);
        if sum + amount > bound { break; }
        sum += amount;
    }
    var bin = GROUP * group;
    for (; bin < BINS; bin++) {
        let amount = atomicLoad(&(*atoms)[first + bin]);
        if sum + amount > bound { break; }
        sum += amount;
    }
    return vec2u(bin, sum);
}

/// Returns the first nonempty range at or after `start`, or `BINS` if none remains.
public fn tally_next(atoms: ClaimWords, first: u32, start: u32) -> u32 {
    var bin = start;
    while bin < BINS {
        if bin % GROUP == 0u && atomicLoad(&(*atoms)[first + BINS + bin / GROUP]) == 0u {
            bin += GROUP;
            continue;
        }
        if atomicLoad(&(*atoms)[first + bin]) != 0u { return bin; }
        bin++;
    }
    return BINS;
}

/// Returns the word offset of a job field in the atomic buffer.
public fn job_word(t: Tables, job: u32, field: u32) -> u32 {
    return t.jobs + JOB_WORDS * job + field;
}

/// Reads a single field from the job's state record.
public fn job_state(atoms: ClaimWords, t: Tables, job: u32, field: u32) -> u32 {
    return atomicLoad(&(*atoms)[job_word(t, job, field)]);
}

/// Set `round` to this value during fitting so finished jobs can still adjust their positions.
public const BATCH_FITTING = 0xffffffffu;

/// Returns true when every job has stopped and this step can skip merging.
public fn batch_idle(step: BatchStep, atoms: ClaimWords) -> bool {
    return step.round != BATCH_FITTING && atomicLoad(&(*atoms)[FINISHED]) == step.jobs;
}

/// Returns the start and exclusive end of the adjacent triangle list for `place`.
public fn fan_range(atoms: ClaimWords, t: Tables, place: u32) -> vec2u {
    var first = 0u;
    if place != 0u { first = atomicLoad(&(*atoms)[t.fans + place - 1u]); }
    return vec2u(first, atomicLoad(&(*atoms)[t.fans + place]));
}

/// Returns the wedge IDs of this corner, the next corner and the previous corner in triangle
/// order.
public fn fan_entry(corners: EditWords, t: Tables, slot: u32) -> vec3u {
    let at = t.fan + FAN_WORDS * slot;
    return vec3u((*corners)[at], (*corners)[at + 1u], (*corners)[at + 2u]);
}

/// Returns the position IDs of the next and previous corners in this fan entry.
public fn fan_places(corners: EditWords, t: Tables, slot: u32) -> vec2u {
    let at = t.fan + FAN_WORDS * slot + 3u;
    return vec2u((*corners)[at], (*corners)[at + 1u]);
}

/// Stores a triangle with the current corner first and the other two positions alongside it.
public fn set_fan_entry(corners: EditWords, t: Tables, slot: u32, entry: vec3u, places: vec2u) {
    let at = t.fan + FAN_WORDS * slot;
    for (var k = 0u; k < 3u; k++) { (*corners)[at + k] = entry[k]; }
    (*corners)[at + 3u] = places.x;
    (*corners)[at + 4u] = places.y;
}

/// Returns the offset of the coefficients used to estimate attribute error for this wedge.
public fn shading_word(step: BatchStep, t: Tables, wedge: u32) -> u32 {
    return t.shading + shading_words(step.attributes) * wedge;
}

/// Returns the first of four words describing how component `k` varies around this wedge.
public fn gradient_word(step: BatchStep, t: Tables, wedge: u32, k: u32) -> u32 {
    return shading_word(step, t, wedge) + QUADRIC_WORDS + 4u * k;
}

/// Returns the offset of the weighted component relative to the job's first indexed vertex.
public fn value_word(step: BatchStep, t: Tables, wedge: u32, k: u32) -> u32 {
    return gradient_word(step, t, wedge, step.attributes) + k;
}

/// Returns the position number shared by all wedges at this point.
public fn wedge_place(words: EditWords, t: Tables, wedge: u32) -> u32 {
    return (*words)[t.place + wedge];
}

/// Returns the wedge's coordinates in the job's unit-sized frame.
public fn wedge_point(words: EditWords, t: Tables, wedge: u32) -> vec3f {
    let at = t.point + 3u * wedge;
    return bitcast<vec3f>(vec3u((*words)[at], (*words)[at + 1u], (*words)[at + 2u]));
}

/// Reads the coefficients used to estimate squared error at a proposed position.
public fn read_quadric(words: EditWords, at: u32) -> Quadric {
    var v: array<f32, 11>;
    for (var k = 0u; k < QUADRIC_WORDS; k++) { v[k] = bitcast<f32>((*words)[at + k]); }
    return Quadric(vec3f(v[0], v[1], v[2]), vec3f(v[3], v[4], v[5]), vec3f(v[6], v[7], v[8]), v[9], v[10]);
}

/// Stores the error coefficients starting at word `at`.
public fn write_quadric(words: EditWords, at: u32, q: Quadric) {
    let v = array<f32, 11>(
        q.squares.x, q.squares.y, q.squares.z, q.products.x, q.products.y, q.products.z,
        q.linear.x, q.linear.y, q.linear.z, q.constant, q.weight,
    );
    for (var k = 0u; k < QUADRIC_WORDS; k++) { (*words)[at + k] = bitcast<u32>(v[k]); }
}

/// Spreads consecutive IDs across the table or priority order in a repeatable way.
public fn scatter_bits(value: u32) -> u32 {
    var h = value * 0x9e3779b9u;
    h ^= h >> 15u;
    h *= 0x85ebca6bu;
    return h ^ (h >> 13u);
}

/// Inserts a nonzero key into a table initialized to zero. Returns 1 for a new key, 0 for an
/// existing key and 2 when there is no room.
///
/// When keys compete for a slot, the larger one stays and the smaller one moves on. This keeps
/// the final layout independent of lane timing when the keys fit.
public fn table_insert(atoms: ClaimWords, base: u32, size: u32, new_key: u32) -> u32 {
    if size == 0u { return 2u; }
    var key = new_key;
    var slot = scatter_bits(key) % size;
    for (var i = 0u; i < size; i++) {
        let found = atomicMax(&(*atoms)[base + slot], key);
        if found == 0u { return 1u; }
        if found == key { return 0u; }
        key = min(key, found);
        slot = select(slot + 1u, 0u, slot + 1u == size);
    }
    return 2u;
}

/// Returns the key's slot relative to `base`, or `INVALID` if the key is absent.
public fn table_find(atoms: ClaimWords, base: u32, size: u32, key: u32) -> u32 {
    var slot = scatter_bits(key) % max(size, 1u);
    for (var i = 0u; i < size; i++) {
        if atomicLoad(&(*atoms)[base + slot]) == key { return slot; }
        slot = select(slot + 1u, 0u, slot + 1u == size);
    }
    return INVALID;
}
