//! Draw meshlets without an index buffer and identify the triangle at each pixel for
//! later shading.
//!
//! Draw one instance per meshlet, starting at vertex 0. Allow
//! `3 * MESHLET_MAX_TRIANGLES` vertices per instance. For smaller meshlets, three
//! times the largest triangle count is enough. Use the instance index to find the
//! meshlet and pass the vertex index to [`corner_vertex`].
//!
//! ```wgsl
//! let vertex = corner_vertex(&vertices, &triangles, meshlet, vertex_index);
//! if vertex == NO_VERTEX { return NO_POSITION; }
//! return clip_from_mesh * vec4f(positions[vertex].xyz, 1.0);
//! ```
//!
//! To shade later, clear an `r32uint` target to zero and write the result of
//! [`pack_triangle_id`] for each visible triangle. In the shading pass, skip zero
//! pixels, decode the rest with [`unpack_triangle_id`] and fetch the vertex indices
//! with [`triangle_vertices`].

import package::meshlets::layout::{Meshlet, unpack_triangle};

/// Value returned by [`corner_vertex`] for unused corners after the last triangle.
public const NO_VERTEX = 0xffffffffu;

/// Clip position for [`NO_VERTEX`]. It puts unused triangles outside the view.
public const NO_POSITION = vec4f(2.0, 2.0, 0.0, 1.0);

/// Largest `slot` that [`pack_triangle_id`] accepts.
public const MAX_TRIANGLE_SLOT = 0xfffffeu;

/// Identifies a triangle by its draw list entry and its index within a meshlet.
public struct TriangleId {
    /// Value passed to [`pack_triangle_id`], typically an index into the draw list.
    slot: u32,
    /// Triangle number within the meshlet.
    triangle: u32,
}

/// Returns the mesh vertex index for a corner, or [`NO_VERTEX`] past the last triangle.
/// Corners 0, 1 and 2 form the first triangle.
public fn corner_vertex(
    vertices: ptr<storage, array<u32>, read>, triangles: ptr<storage, array<u32>, read>, meshlet: Meshlet, corner: u32,
) -> u32 {
    let triangle = corner / 3u;
    if triangle >= meshlet.triangle_count { return NO_VERTEX; }
    let local = unpack_triangle((*triangles)[meshlet.first_triangle + triangle])[corner % 3u];
    return (*vertices)[meshlet.first_vertex + local];
}

/// Returns the triangle's three mesh vertex indices in winding order. `triangle` must
/// be less than the meshlet's triangle count.
public fn triangle_vertices(
    vertices: ptr<storage, array<u32>, read>, triangles: ptr<storage, array<u32>, read>, meshlet: Meshlet, triangle: u32,
) -> vec3u {
    let local = unpack_triangle((*triangles)[meshlet.first_triangle + triangle]) + meshlet.first_vertex;
    return vec3u((*vertices)[local.x], (*vertices)[local.y], (*vertices)[local.z]);
}

/// Packs a triangle ID into one nonzero word, reserving zero for empty pixels. Use a
/// `slot` up to [`MAX_TRIANGLE_SLOT`] and a `triangle` index below 256. Typically,
/// `slot` indexes a draw list entry that identifies both the instance and the meshlet.
public fn pack_triangle_id(slot: u32, triangle: u32) -> u32 {
    return ((slot + 1u) << 8u) | triangle;
}

/// Decodes a nonzero word from [`pack_triangle_id`]. Check for zero first.
public fn unpack_triangle_id(packed: u32) -> TriangleId {
    return TriangleId((packed >> 8u) - 1u, packed & 255u);
}
