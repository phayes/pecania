//! A meshlet is a small piece of a surface. Each triangle indexes the meshlet's own
//! vertex list. Each entry in that list indexes the original mesh.

/// Maximum number of vertex entries per meshlet.
public const MESHLET_MAX_VERTICES = 256u;
/// Maximum number of triangles per meshlet.
public const MESHLET_MAX_TRIANGLES = 256u;

/// Ranges in the vertex and triangle buffers and links to groups at two levels of
/// detail.
public struct Meshlet {
    /// Index of the first vertex entry, in u32 words.
    first_vertex: u32,
    /// Length of its vertex list.
    vertex_count: u32,
    /// Index of the first packed triangle, in u32 words.
    first_triangle: u32,
    /// Number of triangles.
    triangle_count: u32,
    /// Group that simplifies this meshlet together with its neighbors, or `0xffffffffu`
    /// for none.
    group: u32,
    /// Finer group that produced this meshlet, or `0xffffffffu` for an original
    /// meshlet.
    source: u32,
}

/// Returns three indices into the meshlet's vertex list, starting with the low byte.
/// For example, `0x00020100u` gives indices 0, 1 and 2.
public fn unpack_triangle(packed: u32) -> vec3u {
    return vec3u(packed, packed >> 8u, packed >> 16u) & vec3u(255u);
}
