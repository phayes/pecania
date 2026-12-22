//! Draw meshlets without an index buffer, and find out later which triangle covers a
//! pixel.
//!
//! Draw one instance per meshlet with `3 * MESHLET_MAX_TRIANGLES` vertices, or fewer if
//! you build smaller meshlets. Start the draw at vertex 0. In the vertex shader, use the
//! instance index to look up the meshlet and pass the vertex index to [`corner_vertex`]:
//!
//! ```wgsl
//! let vertex = corner_vertex(&vertices, &triangles, meshlet, vertex_index);
//! if vertex == NO_VERTEX { return NO_POSITION; }
//! return clip_from_mesh * vec4f(positions[vertex].xyz, 1.0);
//! ```
//!
//! To shade in a later pass, write [`pack_triangle_id`] to an `r32uint` target cleared to
//! zero. The later pass reads it with [`unpack_triangle_id`] and gets the vertices from
//! [`triangle_vertices`].

import package::meshlets::layout::{Meshlet, unpack_triangle};

/// Returned by [`corner_vertex`] past the last triangle of a meshlet.
public const NO_VERTEX = 0xffffffffu;

/// Position to output for [`NO_VERTEX`]. It draws nothing.
public const NO_POSITION = vec4f(2.0, 2.0, 0.0, 1.0);

/// Largest `slot` that [`pack_triangle_id`] accepts.
public const MAX_TRIANGLE_SLOT = 0xfffffeu;

/// A triangle found in the image.
public struct TriangleId {
    /// The number passed to [`pack_triangle_id`], such as a place in the draw list.
    slot: u32,
    /// Triangle number within the meshlet.
    triangle: u32,
}

/// Returns the mesh vertex for one corner of a meshlet, or [`NO_VERTEX`] past its last
/// triangle. Corners 0, 1 and 2 belong to the first triangle.
public fn corner_vertex(
    vertices: ptr<storage, array<u32>, read>, triangles: ptr<storage, array<u32>, read>, meshlet: Meshlet, corner: u32,
) -> u32 {
    let triangle = corner / 3u;
    if triangle >= meshlet.triangle_count { return NO_VERTEX; }
    let local = unpack_triangle((*triangles)[meshlet.first_triangle + triangle])[corner % 3u];
    return (*vertices)[meshlet.first_vertex + local];
}

/// Returns the three mesh vertices of a triangle in winding order. `triangle` must be
/// less than the meshlet's triangle count.
public fn triangle_vertices(
    vertices: ptr<storage, array<u32>, read>, triangles: ptr<storage, array<u32>, read>, meshlet: Meshlet, triangle: u32,
) -> vec3u {
    let local = unpack_triangle((*triangles)[meshlet.first_triangle + triangle]) + meshlet.first_vertex;
    return vec3u((*vertices)[local.x], (*vertices)[local.y], (*vertices)[local.z]);
}

/// Packs a triangle into one nonzero word, so zero can mean that a pixel is empty.
/// `slot` must be at most [`MAX_TRIANGLE_SLOT`] and `triangle` less than 256. The slot
/// usually tells you both the instance and the meshlet, through a list of what was drawn.
public fn pack_triangle_id(slot: u32, triangle: u32) -> u32 {
    return ((slot + 1u) << 8u) | triangle;
}

/// Reads a nonzero word from [`pack_triangle_id`]. Check for zero first.
public fn unpack_triangle_id(packed: u32) -> TriangleId {
    return TriangleId((packed >> 8u) - 1u, packed & 255u);
}
