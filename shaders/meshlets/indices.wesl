//! Write an index buffer for the visible meshlets, so each vertex is processed once per
//! meshlet instead of once per triangle corner. This makes scenes with thousands of
//! visible meshlets much cheaper to draw. With fewer than about a thousand, use
//! `meshlets::draw` instead.
//!
//! 1. List the visible meshlets. A meshlet's place in that list is its slot.
//! 2. Run one workgroup per slot. One thread calls [`reserve_triangles`], then all
//!    threads store the result of [`triangle_indices`] for each triangle.
//! 3. Call `draw_indexed_indirect` with the [`IndexedDraw`] and that index buffer.
//! 4. In the vertex shader, call [`unpack_index`] on the vertex index.
//!
//! ```wgsl
//! if thread == 0u {
//!     place = reserve_triangles(&draw, meshlet.triangle_count);
//!     if place == NO_ROOM { /* add the slot to a second list */ }
//! }
//! let start = workgroupUniformLoad(&place);
//! if start == NO_ROOM { return; }
//! for (var t = thread; t < meshlet.triangle_count; t += 64u) {
//!     let corners = triangle_indices(&triangles, meshlet, t, slot);
//!     let first = draw.first_index + 3u * (start + t);
//!     for (var k = 0u; k < 3u; k++) { indices[first + k] = corners[k]; }
//! }
//! ```
//!
//! All threads must reach `workgroupUniformLoad`, so don't return before it.
//!
//! Each triangle takes 12 bytes. When the buffer is full, [`reserve_triangles`] returns
//! [`NO_ROOM`]. Draw those meshlets with `meshlets::draw` so they don't go missing.
//!
//! One dispatch can fill the index buffers of many meshes. Give each its own
//! [`IndexedDraw`] and its own part of the buffer. Many small dispatches can cost more
//! time than they save. Set a mesh's `capacity` to 0 to draw it without indices.

import package::meshlets::layout::{Meshlet, unpack_triangle};

/// Value returned by [`reserve_triangles`] when the meshlet doesn't fit.
public const NO_ROOM = 0xffffffffu;

/// Largest `slot` that [`triangle_indices`] accepts.
public const MAX_INDEX_SLOT = 0xfffffeu;

/// Arguments for one indexed indirect draw, followed by the space it can use. Each takes
/// 28 bytes, and the first 20 are the draw arguments.
///
/// Before each frame, set `index_count` and `reserved` to 0 and `instance_count` to 1.
/// The index buffer needs room for `first_index + 3 * capacity` words.
public struct IndexedDraw {
    /// Number of indices to draw. [`reserve_triangles`] keeps it up to date.
    index_count: atomic<u32>,
    /// Set this to 1.
    instance_count: u32,
    /// First word of the index buffer that this draw can use.
    first_index: u32,
    /// Set this to 0.
    base_vertex: i32,
    /// Set this to 0.
    first_instance: u32,
    /// Number of triangles requested so far, including those that didn't fit.
    reserved: atomic<u32>,
    /// Largest number of triangles this draw can hold.
    capacity: u32,
}

/// Names a vertex by its meshlet's slot and its place in that meshlet's vertex list.
public struct IndexedVertex {
    /// Value passed to [`triangle_indices`].
    slot: u32,
    /// Position in the meshlet's vertex list. Add the meshlet's `first_vertex` to find its
    /// entry in the vertex buffer.
    vertex: u32,
}

/// Reserves space for a meshlet's triangles in `draw`. Returns the number of triangles
/// before it in the draw, or [`NO_ROOM`]. Call it once per meshlet.
///
/// If it returns a number, write all `count` triangles before drawing. Store triangle `t`
/// at word `first_index + 3 * (result + t)`. Once a meshlet doesn't fit, later ones don't
/// either, even if they are smaller.
///
/// `count` can be at most 256. Use at most [`MAX_INDEX_SLOT`] + 1 meshlets per draw, or the
/// count of reserved triangles can overflow.
public fn reserve_triangles(draw: ptr<storage, IndexedDraw, read_write>, count: u32) -> u32 {
    let start = atomicAdd(&(*draw).reserved, count);
    let capacity = (*draw).capacity;
    if start > capacity || count > capacity - start { return NO_ROOM; }

    // Every later request starts beyond the first one that fails, so the meshlets that fit
    // leave no holes and the largest end is the number of triangles to draw.
    atomicMax(&(*draw).index_count, 3u * (start + count));
    return start;
}

/// Returns the three indices to store for a triangle, in winding order. `triangle` must be
/// less than the meshlet's triangle count and `slot` at most [`MAX_INDEX_SLOT`].
///
/// Mirroring an instance turns its triangles inside out. To keep their front faces
/// visible, store `.xzy` instead.
public fn triangle_indices(
    triangles: ptr<storage, array<u32>, read>, meshlet: Meshlet, triangle: u32, slot: u32,
) -> vec3u {
    return unpack_triangle((*triangles)[meshlet.first_triangle + triangle]) | vec3u(slot << 8u);
}

/// Decodes an index from [`triangle_indices`]. Pass the vertex shader's `vertex_index`.
public fn unpack_index(index: u32) -> IndexedVertex {
    return IndexedVertex(index >> 8u, index & 255u);
}
