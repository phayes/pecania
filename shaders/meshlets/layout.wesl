//! How meshlets are stored. A meshlet is a small piece of a surface with its own
//! short vertex list. Its triangles refer to that list with 8-bit numbers.

/// Most vertices in one meshlet.
public const MESHLET_MAX_VERTICES = 256u;
/// Most triangles in one meshlet.
public const MESHLET_MAX_TRIANGLES = 256u;

/// One meshlet.
public struct Meshlet {
    /// First entry of its vertex list. Each entry is a vertex number in the mesh.
    first_vertex: u32,
    /// Length of its vertex list.
    vertex_count: u32,
    /// First of its packed triangles.
    first_triangle: u32,
    /// Number of triangles.
    triangle_count: u32,
    /// The group it is simplified with, or all ones for none.
    group: u32,
    /// The group of finer meshlets it was made from, or all ones for none.
    source: u32,
}

/// Returns the three corners of a packed triangle, as positions in the vertex
/// list of its meshlet.
public fn unpack_triangle(packed: u32) -> vec3u {
    return vec3u(packed, packed >> 8u, packed >> 16u) & vec3u(255u);
}
