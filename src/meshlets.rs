//! Meshlet records, encoded list offsets and CPU validation for a level-of-detail tree.
//! [MeshletHierarchy::validate] checks the relationships between tables without
//! decompressing the vertex or triangle lists. These types also back the GPU bindings.

#[cfg(any(feature = "workgroup-gpu", test))]
pub(crate) mod build;

/// One row of the compressed meshlet table. Use the counts to size the decoded lists.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct EncodedMeshlet {
    /// Index of the first u32 word in the compressed stream.
    pub first_word: u32,
    /// Exact byte count, excluding up to three unused bytes in the last word.
    pub bytes: u32,
    /// Length of its vertex list.
    pub vertex_count: u32,
    /// Number of triangles.
    pub triangle_count: u32,
}

/// One meshlet's list ranges and links to groups in the level-of-detail hierarchy.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Meshlet {
    /// Offset in u32 entries into the vertex buffer of meshlet lists. Each entry indexes the
    /// original mesh.
    pub first_vertex: u32,
    /// Length of its vertex list.
    pub vertex_count: u32,
    /// Offset in u32 words into the packed triangle buffer. Read the low three bytes of each
    /// word in order as indices into this meshlet's vertex list. For example, `0x00020100` uses
    /// entries 0, 1 and 2.
    pub first_triangle: u32,
    /// Number of triangles.
    pub triangle_count: u32,
    /// Index of the group that simplifies this meshlet with its neighbors, or `u32::MAX` for
    /// none.
    pub group: u32,
    /// Index of the finer group that produced this meshlet, or `u32::MAX` for an original
    /// meshlet.
    pub source: u32,
}

/// A meshlet's surface area and bounds. Use the bounds to skip meshlets outside the view
/// or facing away from the camera.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshletBounds {
    /// Center of a sphere around the meshlet, then its radius.
    pub sphere: [f32; 4],
    /// Cone axis in the first three components and cutoff in the fourth. Let `d` point from the
    /// camera to the sphere center. With counterclockwise front faces, skip the meshlet when
    /// `dot(d, axis) > cutoff * length(d) + radius`. A cutoff of 1 disables this test. Compute
    /// the length in f64 if it can be below about 1e-19, since squaring can underflow in f32.
    pub cone: [f32; 4],
    /// Smallest x, y and z coordinates among the meshlet's vertices.
    pub low: [f32; 3],
    /// Sum of the triangle areas in square mesh units. The GPU may round areas below
    /// about 1e-38 to zero.
    pub area: f32,
    /// Componentwise maximum of the vertex positions. The fourth value is unused.
    pub high: [f32; 4],
}

/// Whether a group has a coarser replacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MeshletGroupStatus {
    /// Coarser meshlets can replace the group.
    Simplified,
    /// No replacement. Either the group or the level lost too few triangles. Inspect
    /// [`MeshletGroup::kept`] to see how much the last attempt retained. These meshlets remain
    /// available even at the coarsest detail.
    Stalled,
    /// The build ended with a single remaining meshlet in this group.
    Root,
}

/// A contiguous range of meshlets that switch to a coarser representation together.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshletGroup {
    /// Sphere center and radius in position units. Encloses this group's original meshlets and
    /// the source spheres of its coarser meshlets.
    pub sphere: [f32; 4],
    /// Estimated replacement error in position units, including weighted attribute changes. A
    /// value of `f32::MAX` means the group has no replacement.
    pub error: f32,
    /// Index of the first meshlet in this group's contiguous range.
    pub first_meshlet: u32,
    /// Number of meshlets in this group.
    pub meshlet_count: u32,
    /// Zero-based build level. Each source group belongs to an earlier level.
    pub level: u32,
    /// Fraction of triangles retained, from 0 to 1. For a stalled group this describes the last
    /// attempt. An attempt that removed the whole group counts as keeping it all.
    pub kept: f32,
    status: u32,
    /// Fraction of the original surface area that the group's replacement retains.
    /// For example, 0.8 means the replacement has 80% of the area this group represents
    /// in the input mesh. This includes losses at earlier levels. If the group has no
    /// replacement, the fraction measures its own meshlets.
    ///
    /// A low value can mean that small parts such as leaves disappeared or that a rough
    /// surface flattened. Use it to decide when to switch the whole mesh to another
    /// representation, such as voxels. The group average can hide losses in a small patch.
    ///
    /// The fraction can exceed 1 if simplification increases the area. If the original
    /// area was zero, the fraction is 1.
    pub area_left: f32,
    padding: u32,
}

impl MeshletGroup {
    /// Returns the group's replacement status.
    pub fn status(&self) -> MeshletGroupStatus {
        match self.status {
            0 => MeshletGroupStatus::Simplified,
            1 => MeshletGroupStatus::Stalled,
            _ => MeshletGroupStatus::Root,
        }
    }
}

/// A node in the tree used to find visible levels of detail. Skip the entire subtree when the
/// node's projected error is at most the pixel threshold.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshletNode {
    /// Sphere enclosing the groups below this node, with center first and radius last.
    pub sphere: [f32; 4],
    /// Upper bound on the error below this node. A leaf copies its group's error.
    pub error: f32,
    /// First child node. Zero for a leaf.
    pub first_child: u32,
    /// Number of children, at most 8. Zero for a leaf.
    pub child_count: u32,
    /// Group index for a leaf, or `u32::MAX` for an internal node.
    pub group: u32,
}

/// CPU tables for choosing what to draw. Vertex lists and packed triangles live in separate
/// buffers.
///
/// Project each group's error using its own sphere and the same camera throughout the view.
/// Draw a meshlet when its [`Meshlet::source`] meets the pixel threshold and its
/// [`Meshlet::group`] exceeds it. Treat a missing source as zero error. Use one threshold for
/// every meshlet so the selected pieces fit together.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshletHierarchy {
    /// The meshlets of all levels, ordered by group.
    pub meshlets: Vec<Meshlet>,
    /// Bounds in meshlet order.
    pub bounds: Vec<MeshletBounds>,
    /// Groups in build order, finest first.
    pub groups: Vec<MeshletGroup>,
    /// The tree. Node 0 is the root. Empty if there are no meshlets.
    pub nodes: Vec<MeshletNode>,
}

/// First problem found by [`MeshletHierarchy::validate`]. Each index identifies the affected
/// meshlet, group or node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HierarchyFault {
    /// Meshlet and bounds counts differ, or only one of the group and node tables is empty.
    Tables,
    /// A group's range is empty, out of bounds or breaks the continuous coverage of the meshlet
    /// table.
    Range(u32),
    /// Invalid meshlet counts, group index or bounding sphere, or a gap or overlap in the
    /// vertex or triangle lists.
    Meshlet(u32),
    /// A meshlet's source group is missing, has no replacement or belongs to the same or a
    /// later level.
    Source(u32),
    /// A group has an unknown status, more than one root meshlet, or invalid
    /// retained triangle or area fractions.
    Group(u32),
    /// Invalid group error or insufficient margin above a source error. The margin keeps
    /// rounding from reversing their order in a shader.
    Error(u32),
    /// A group sphere is invalid or lacks the required margin around an original meshlet or
    /// source sphere.
    Sphere(u32),
    /// No meshlet replaces a simplified group.
    Unreplaced(u32),
    /// A node has invalid children, bounds or error, or a leaf disagrees with its group.
    Node(u32),
    /// The tree does not reach this group exactly once.
    Unreached(u32),
}

impl MeshletHierarchy {
    /// Checks table sizes, list ranges, group links, bounding spheres, error ordering and tree
    /// structure. Returns the first fault. The separate vertex and triangle buffers are outside
    /// this check.
    pub fn validate(&self) -> Result<(), HierarchyFault> {
        use HierarchyFault::*;
        if self.meshlets.len() != self.bounds.len()
            || self.groups.is_empty() != self.nodes.is_empty()
        {
            return Err(Tables);
        }
        let mut replaced = vec![false; self.groups.len()];
        let mut next = 0u32;
        for (g, group) in (0..).zip(&self.groups) {
            let end = group.first_meshlet.checked_add(group.meshlet_count);
            let end = end.filter(|&end| end as usize <= self.meshlets.len());
            let Some(end) = end.filter(|&end| group.first_meshlet == next && end > next) else {
                return Err(Range(g));
            };
            if group.status > MeshletGroupStatus::Root as u32
                || (group.status() == MeshletGroupStatus::Root && group.meshlet_count != 1)
                || !(0. ..=1.).contains(&group.kept)
                || !group.area_left.is_finite()
                || group.area_left < 0.
            {
                return Err(Group(g));
            }
            let last = group.status() != MeshletGroupStatus::Simplified;
            if !(group.error.is_finite() && group.error >= 0. && (group.error == f32::MAX) == last)
            {
                return Err(Error(g));
            }
            if !is_sphere(group.sphere) {
                return Err(Sphere(g));
            }
            for m in next..end {
                let meshlet = self.meshlets[m as usize];
                let own = self.bounds[m as usize].sphere;
                let sized = (1..=256).contains(&meshlet.triangle_count)
                    && (1..=256u32.min(3 * meshlet.triangle_count)).contains(&meshlet.vertex_count);
                if meshlet.group != g || !sized || !is_sphere(own) {
                    return Err(Meshlet(m));
                }
                let inner = if meshlet.source == u32::MAX {
                    own
                } else {
                    let source = self.groups.get(meshlet.source as usize);
                    let finer = |s: &&MeshletGroup| s.level < group.level && s.error != f32::MAX;
                    let source = source.filter(finer).ok_or(Source(m))?;
                    if !exceeds(group.error, source.error) {
                        return Err(Error(g));
                    }
                    replaced[meshlet.source as usize] = true;
                    source.sphere
                };
                if !encloses(group.sphere, inner) {
                    return Err(Sphere(g));
                }
            }
            next = end;
        }
        if next as usize != self.meshlets.len() {
            return Err(Range(self.groups.len() as u32));
        }
        for (g, group) in (0..).zip(&self.groups) {
            if !replaced[g as usize] && group.error != f32::MAX {
                return Err(Unreplaced(g));
            }
        }
        let vertices = |m: &self::Meshlet| (m.first_vertex, m.vertex_count);
        let triangles = |m: &self::Meshlet| (m.first_triangle, m.triangle_count);
        let misplaced = first_misplaced(self.meshlets.iter().map(vertices))
            .or_else(|| first_misplaced(self.meshlets.iter().map(triangles)));
        if let Some(m) = misplaced {
            return Err(Meshlet(m));
        }
        self.validate_tree()
    }

    fn validate_tree(&self) -> Result<(), HierarchyFault> {
        use HierarchyFault::*;
        let mut visits = vec![0u32; self.groups.len()];
        let mut parents = vec![0u32; self.nodes.len()];
        for (n, node) in (0..).zip(&self.nodes) {
            if !is_sphere(node.sphere) || !node.error.is_finite() {
                return Err(Node(n));
            }
            if node.child_count == 0 {
                let group = self.groups.get(node.group as usize).ok_or(Node(n))?;
                let same = (node.sphere, node.error) == (group.sphere, group.error);
                if !same || node.first_child != 0 {
                    return Err(Node(n));
                }
                visits[node.group as usize] += 1;
                continue;
            }
            // Children come after their parent, so there can be no loop.
            let first = node.first_child as usize;
            let end = first.checked_add(node.child_count as usize);
            let children = end.and_then(|end| self.nodes.get(first..end));
            let valid = |children: &&[MeshletNode]| {
                node.first_child > n
                    && node.group == u32::MAX
                    && children.len() <= 8
                    && children.iter().all(|child| {
                        encloses(node.sphere, child.sphere) && exceeds(node.error, child.error)
                    })
            };
            let children = children.filter(valid).ok_or(Node(n))?.len();
            for parent in &mut parents[first..first + children] {
                *parent += 1;
            }
        }
        // With parents preceding children, a single parent per nonroot node guarantees
        // reachability.
        for (n, &count) in (0..).zip(&parents) {
            if count != u32::from(n != 0) {
                return Err(Node(n));
            }
        }
        match visits.iter().position(|&count| count != 1) {
            Some(g) => Err(Unreached(g as u32)),
            None => Ok(()),
        }
    }
}

// Expand radii and errors to keep projected errors ordered after f32 rounding. Extra radius
// matters most near the sphere. Extra error protects distant views.
const MARGIN: f64 = 1. / 65536.;

// Check for half the build margin, allowing for tiny values and the no-replacement sentinel.
fn exceeds(a: f32, b: f32) -> bool {
    let room = f64::from(a) - f64::from(b) + f64::from(f32::MIN_POSITIVE);
    a == f32::MAX || (a >= b && room >= f64::from(b) * MARGIN / 2.)
}

// Test containment in f64 with at least half the build margin.
fn encloses(a: [f32; 4], b: [f32; 4]) -> bool {
    distance(a, b) + f64::from(b[3]) <= f64::from(a[3]) * (1. - MARGIN / 2.)
}

fn is_sphere(sphere: [f32; 4]) -> bool {
    sphere.iter().all(|x| x.is_finite()) && sphere[3] >= 0.
}

// Find the first gap or overlap after sorting ranges by starting offset.
fn first_misplaced(ranges: impl Iterator<Item = (u32, u32)>) -> Option<u32> {
    let mut sorted: Vec<_> = ranges.zip(0u32..).collect();
    sorted.sort_unstable();
    let mut next = 0;
    for ((first, count), m) in sorted {
        let Some(end) = first.checked_add(count).filter(|_| first == next) else {
            return Some(m);
        };
        next = end;
    }
    None
}

fn distance(a: [f32; 4], b: [f32; 4]) -> f64 {
    let squared = |k: usize| (f64::from(a[k]) - f64::from(b[k])).powi(2);
    (squared(0) + squared(1) + squared(2)).sqrt()
}
