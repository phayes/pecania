//! List the triangle corners that use each vertex. A corner is an entry in the index list. Divide
//! its index by three to get the face index. For vertex `v`, the slice
//! `corners[first[v]..first[v + 1]]` lists corners in ascending order. Equal offsets mean
//! no face uses that vertex.
//!
//! No cleanup is required. Each occurrence counts, even when a face repeats a vertex. To group
//! different indices at the same position across a seam, [weld](weld_vertices_step) first.
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};
import nibe_gpu::dispatch::linear_invocation_index;
import package::mesh::layout::INVALID;
import package::topology::edge_ring::{Triangles, face_in_use};

/// The corner lists and their offsets are ready to use.
public const CORNERS_READY = 1u;
/// The face count is too large or a buffer is too small.
public const CORNERS_INPUT = 2u;
/// Face `first_bad` contains an out-of-range vertex index.
public const CORNERS_VERTEX = 3u;

/// Reports how many corners belong to used rows. Ignore `first` and `corners` unless `status` is
/// `CORNERS_READY`.
public struct CornerReport {
    /// `CORNERS_READY` on success or a `CORNERS_*` error code.
    status: u32,
    /// Three corners per used row, or zero if the pass failed.
    corners: u32,
    /// First row containing an out-of-range index, or `INVALID` if none was found.
    first_bad: u32,
    padding: u32,
}

/// Reset the status, count and failing row.
public const CORNER_BEGIN = 0u;
/// Validate the vertex indices in each used row.
public const CORNER_CHECK = 1u;
/// Locate each vertex's range in the sorted corners and write the report.
public const CORNER_FIRST = 2u;

/// Settings for one dispatch of [`vertex_corners_step`].
public struct CornerStep {
    /// Stage to run, from `CORNER_BEGIN` to `CORNER_FIRST`.
    action: u32,
    /// Total triangle rows, including unused rows.
    faces: u32,
    /// Vertex count. Each index in a used row must be less than `vertices`.
    vertices: u32,
    padding: u32,
}

/// Computes offsets into a sorted list of corners. Keep the same buffers across these ordered
/// dispatches. Every lane calls with the same `step` per dispatch. This function needs no scratch
/// or barriers. Run the sort separately.
///
/// 1. Run `CORNER_BEGIN` with one workgroup.
/// 2. Run `CORNER_CHECK` with at least one lane per row.
/// 3. Sort corner indices `0..3 * faces` into `corners` by increasing `triangles[corner]`,
///    breaking ties by increasing corner index. A radix sort needs only the low bits required to
///    represent `vertices` (at least one bit).
/// 4. Run `CORNER_FIRST` with at least `vertices + 1` lanes, one per offset.
///
/// Skip validation and sorting for zero faces. `3 * faces` must fit in a `u32`. Reserve three
/// words per row in each of `triangles` and `corners`, `vertices + 1` words in `first` and four
/// in `report`. Rows with three `INVALID` indices sort to the end, starting at `first[vertices]`.
public fn vertex_corners_step(step: CornerStep, triangles: Triangles,
        corners: ptr<storage, array<u32>, read>, first: ptr<storage, array<u32>, read_write>,
        report: ptr<storage, array<atomic<u32>, 4>, read_write>,
        group: vec3u, groups: vec3u, ctx: WorkgroupContext) {
    let count = 3u * step.faces;
    let i = linear_invocation_index(group, groups, ctx.index, WORKGROUP_SIZE);

    if step.action == CORNER_BEGIN {
        if i == 0u {
            atomicStore(&(*report)[0], 0u);
            atomicStore(&(*report)[1], 0u);
            atomicStore(&(*report)[2], INVALID);
            atomicStore(&(*report)[3], 0u);
        }
        return;
    }

    let room = min(arrayLength(triangles), arrayLength(corners));
    let fits = step.faces <= 0x55555555u && count <= room && step.vertices < arrayLength(first);
    if step.action == CORNER_CHECK {
        if !fits || i >= step.faces || !face_in_use(triangles, i) { return; }
        let v = vec3u((*triangles)[3u * i], (*triangles)[3u * i + 1u], (*triangles)[3u * i + 2u]);
        if any(v >= vec3u(step.vertices)) { atomicMin(&(*report)[2], i); }
        return;
    }

    // Find the first corner whose vertex index is at least i. The extra offset ends the last
    // list.
    let bad = atomicLoad(&(*report)[2]);
    if !fits || bad != INVALID {
        if i == 0u { atomicStore(&(*report)[0], select(CORNERS_VERTEX, CORNERS_INPUT, !fits)); }
        return;
    }
    if i > step.vertices { return; }
    var low = 0u;
    var high = count;
    while low < high {
        let middle = low + (high - low) / 2u;
        if (*triangles)[(*corners)[middle]] < i {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    (*first)[i] = low;
    if i == step.vertices {
        atomicStore(&(*report)[0], CORNERS_READY);
        atomicStore(&(*report)[1], low);
    }
}
