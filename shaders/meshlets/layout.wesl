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
    /// Group that simplifies this meshlet together with its neighbors, or [`NO_GROUP`].
    group: u32,
    /// Finer group that produced this meshlet, or [`NO_GROUP`] for an original meshlet.
    source: u32,
}

/// Marks a missing group in [`Meshlet`] and an internal [`MeshletNode`].
public const NO_GROUP = 0xffffffffu;

/// Meshlets that a renderer replaces together when less detail is enough. One row of the
/// group table, 48 bytes.
public struct MeshletGroup {
    /// Center and radius of a sphere around the group, in mesh space.
    sphere: vec4f,
    /// Estimated distance between the group's replacement and the original surface. At
    /// least `1e30` if it has no replacement.
    error: f32,
    /// First meshlet of the group. The others follow it.
    first_meshlet: u32,
    /// Number of meshlets.
    meshlet_count: u32,
    /// Level of detail, from 0 for the original triangles.
    level: u32,
    /// Fraction of the group's triangles that its last simplification kept.
    kept: f32,
    /// 0 if the group has a replacement, 1 if it could not be simplified enough and 2 if
    /// it is the last meshlet left.
    status: u32,
    /// Unused.
    padding: vec2u,
}

/// Part of the tree for finding groups quickly. One row of the node table, 32 bytes.
/// Node 0 is the root. A mesh without triangles has no nodes.
public struct MeshletNode {
    /// Center and radius of a sphere around everything below the node, in mesh space.
    sphere: vec4f,
    /// Largest error of the groups below.
    error: f32,
    /// First child node. The others follow it.
    first_child: u32,
    /// Number of children, at most 8. Zero for a leaf.
    child_count: u32,
    /// Group of a leaf, or [`NO_GROUP`] for other nodes.
    group: u32,
}

/// Returns three indices into the meshlet's vertex list, starting with the low byte.
/// For example, `0x00020100u` gives indices 0, 1 and 2.
public fn unpack_triangle(packed: u32) -> vec3u {
    return vec3u(packed, packed >> 8u, packed >> 16u) & vec3u(255u);
}
