//! Look up a meshlet’s vertex and triangle ranges and unpack triangle indices.
//! Each triangle indexes the meshlet's own vertex list. Each entry in that
//! list indexes the original mesh.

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

/// Marks an absent group in [`Meshlet`] or a [`MeshletNode`] with children.
public const NO_GROUP = 0xffffffffu;

/// A set of meshlets that switch to a coarser surface together. Each group occupies 48
/// bytes in the group table.
public struct MeshletGroup {
    /// Bounding sphere in mesh space, with center in `xyz` and radius in `w`.
    sphere: vec4f,
    /// Estimated distance from the replacement to the original surface. A value of at
    /// least `1e30` means there is no replacement.
    error: f32,
    /// Index of the first meshlet in the group's consecutive range.
    first_meshlet: u32,
    /// Number of meshlets.
    meshlet_count: u32,
    /// Level of detail. Level 0 contains the original triangles.
    level: u32,
    /// Fraction of the group's triangles retained in the last simplification.
    kept: f32,
    /// 0 means the group has a replacement. 1 means the group or its entire level could
    /// not be simplified enough. 2 marks the last remaining meshlet.
    status: u32,
    /// Fraction of the original surface area that the group's replacement retains.
    /// If there is no replacement, this measures the group's own meshlets. A low
    /// value can mean that small parts disappeared or a rough surface flattened.
    /// The group average can hide local losses. The fraction can exceed 1 and is
    /// 1 if the original area was zero.
    area_left: f32,
    /// Unused.
    padding: u32,
}

/// A 32-byte entry in the tree used to find groups. Start at node 0 and follow children
/// to the leaves. A mesh without triangles has no nodes.
public struct MeshletNode {
    /// Sphere enclosing the subtree in mesh space, with center in `xyz` and radius in
    /// `w`.
    sphere: vec4f,
    /// Upper bound on all group errors in this subtree. A leaf stores its group's exact
    /// error value.
    error: f32,
    /// Index of the first child in a consecutive range of nodes.
    first_child: u32,
    /// Number of children, at most 8. Zero for a leaf.
    child_count: u32,
    /// Group index for a leaf, or [`NO_GROUP`] for a node with children.
    group: u32,
}

/// Returns three indices into the meshlet's vertex list, starting with the low byte.
/// For example, `0x00020100u` gives indices 0, 1 and 2.
public fn unpack_triangle(packed: u32) -> vec3u {
    return vec3u(packed, packed >> 8u, packed >> 16u) & vec3u(255u);
}
