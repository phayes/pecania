//! Build settings and drawing tables for [`super::gpu::Runtime::build_meshlet_lod`].
use super::{Meshlet, MeshletBounds, MeshletOptions};

/// Controls meshlet size, group size and how simplification treats seams.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletLodOptions {
    /// Meshlet limits used at every level.
    pub meshlets: MeshletOptions,
    /// Target number of meshlets per group, from 2 to 64. Merging can raise this by up to one
    /// third. Larger groups leave more room to simplify, but the renderer switches detail for a
    /// whole group at once.
    pub group_size: u32,
    /// Retry groups that lose too few triangles, allowing the retry to break seams. UVs can
    /// jump or stretch even though the surface stays joined. Disable retries or protect
    /// individual seams where this would be visible.
    pub permissive: bool,
    /// Fraction of the original surface area to aim for at every level, from 0 to 1. Leaves and
    /// needles that remain in a coarse level grow to make up for those that are gone, so a tree
    /// doesn't look bare from afar. Try 0.9. 0 turns this off.
    ///
    /// Use this only for meshes made entirely of small separate pieces. Build trunks and
    /// branches as a separate mesh without it. In a shared mesh their area hides the loss, so
    /// the leaves still disappear, and the trunk itself can grow.
    ///
    /// Growing adds vertices. See [`MeshletLod::grown`](super::gpu::MeshletLod::grown). It also
    /// raises the errors of coarse levels.
    pub keep_area: f32,
    /// How far vertices may move in one step when pieces grow, as a multiple of the group's
    /// error before that step. Use a value below 1 to keep pieces closer to their original size,
    /// at the cost of area. `f32::INFINITY` sets no limit.
    pub growth_limit: f32,
}

impl Default for MeshletLodOptions {
    /// Uses default meshlet limits, targets 16 meshlets per group and allows permissive
    /// retries. Pieces don't grow.
    fn default() -> Self {
        Self {
            meshlets: MeshletOptions::default(),
            group_size: 16,
            permissive: true,
            keep_area: 0.,
            growth_limit: 1.,
        }
    }
}

impl MeshletLodOptions {
    pub(super) fn valid(&self) -> bool {
        self.meshlets.valid()
            && (2..=64).contains(&self.group_size)
            && (0. ..=1.).contains(&self.keep_area)
            && self.growth_limit >= 0.
    }

    /// Returns the group size limit including the allowance for merging.
    pub(super) fn most_in_group(&self) -> u32 {
        self.group_size + self.group_size / 3
    }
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
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "workgroup-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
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
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "workgroup-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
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
            let last = group.status() != MeshletGroupStatus::Simplified;
            if !(group.error >= 0. && (group.error == f32::MAX) == last) {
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
        let vertices = |m: &crate::workgroup::Meshlet| (m.first_vertex, m.vertex_count);
        let triangles = |m: &crate::workgroup::Meshlet| (m.first_triangle, m.triangle_count);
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
            if !is_sphere(node.sphere) {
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

/// Applies the relative error margin for the next coarser level.
pub(super) fn raise(error: f32) -> f32 {
    ((f64::from(error) * (1. + MARGIN)) as f32).min(f32::MAX)
}

/// Widens a sphere from [`enclose`] by `distance`, with a new margin.
pub(super) fn widen([x, y, z, radius]: [f32; 4], distance: f32) -> [f32; 4] {
    let wider = (f64::from(radius) + f64::from(distance)) * (1. + MARGIN);
    [x, y, z, (wider as f32).next_up()]
}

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
    let mut next = Some(0);
    for ((first, count), m) in sorted {
        if Some(first) != next {
            return Some(m);
        }
        next = first.checked_add(count);
    }
    None
}

fn distance(a: [f32; 4], b: [f32; 4]) -> f64 {
    let squared = |k: usize| (f64::from(a[k]) - f64::from(b[k])).powi(2);
    (squared(0) + squared(1) + squared(2)).sqrt()
}

/// Returns a sphere enclosing a nonempty slice of spheres with the margin required by
/// [`MeshletHierarchy::validate`].
pub(super) fn enclose(spheres: &[[f32; 4]]) -> [f32; 4] {
    // Start with the two spheres that reach furthest apart along one axis.
    let reach = |s: &[f32; 4], axis: usize, side: f32| side * s[axis] + s[3];
    let furthest = |axis, side| {
        let key = |s: &&[f32; 4]| reach(s, axis, side);
        *spheres
            .iter()
            .max_by(|a, b| key(a).total_cmp(&key(b)))
            .expect("at least one sphere")
    };
    let ends = [0, 1, 2].map(|axis| [furthest(axis, -1.), furthest(axis, 1.)]);
    let extent = |axis: usize| reach(&ends[axis][0], axis, -1.) + reach(&ends[axis][1], axis, 1.);
    let widest = (0..3)
        .max_by(|&a, &b| extent(a).total_cmp(&extent(b)))
        .expect("three axes");
    let mut center = ends[widest][0];

    // Grow it to hold each of the others, moving the center only as far as needed.
    for &other in [ends[widest][1]].iter().chain(spheres) {
        let apart = distance(center, other);
        let (radius, more) = (f64::from(center[3]), f64::from(other[3]));
        if apart + more <= radius {
            continue;
        }
        if apart + radius <= more {
            center = other;
            continue;
        }
        let grown = (apart + radius + more) / 2.;
        let step = (grown - radius) / apart;
        for k in 0..3 {
            center[k] += (step * (f64::from(other[k]) - f64::from(center[k]))) as f32;
        }
        center[3] = grown as f32;
    }

    // Rounding moved the center, so measure the radius again and round it up.
    let needed = spheres
        .iter()
        .map(|&s| distance(center, s) + f64::from(s[3]))
        .fold(0., f64::max);
    center[3] = ((needed * (1. + MARGIN)) as f32).next_up();
    center
}

/// Group data before the final table order is known.
#[derive(Clone, Debug)]
pub(super) struct Draft {
    pub sphere: [f32; 4],
    pub error: f32,
    pub level: u32,
    pub kept: f32,
    pub area_left: f32,
    pub status: MeshletGroupStatus,
    /// Meshlet numbers in the order that they were built.
    pub members: Vec<u32>,
}

/// Orders meshlets by group and builds the tree. Set each meshlet's `source` first and assign
/// every meshlet to exactly one group.
pub(super) fn assemble(
    meshlets: &[Meshlet],
    bounds: &[MeshletBounds],
    drafts: &[Draft],
) -> MeshletHierarchy {
    let mut result = MeshletHierarchy::default();
    for (g, draft) in (0..).zip(drafts) {
        result.groups.push(MeshletGroup {
            sphere: draft.sphere,
            error: draft.error,
            first_meshlet: result.meshlets.len() as u32,
            meshlet_count: draft.members.len() as u32,
            level: draft.level,
            kept: draft.kept,
            status: draft.status as u32,
            area_left: draft.area_left,
            padding: 0,
        });
        for &m in &draft.members {
            result.meshlets.push(Meshlet {
                group: g,
                ..meshlets[m as usize]
            });
            result.bounds.push(bounds[m as usize]);
        }
    }
    result.nodes = tree(&result.groups);
    result
}

// Build a subtree per level before joining their roots. Keeping coarse groups separate lets a
// renderer skip whole finer levels.
fn tree(groups: &[MeshletGroup]) -> Vec<MeshletNode> {
    let mut nodes: Vec<MeshletNode> = Vec::new();
    let mut tops = Vec::new();
    let mut first = 0;
    while first < groups.len() {
        let level = groups[first].level;
        let same = groups[first..].iter().take_while(|g| g.level == level);
        let end = first + same.count();
        let mut leaves: Vec<_> = (first..end)
            .map(|g| MeshletNode {
                sphere: groups[g].sphere,
                error: groups[g].error,
                first_child: 0,
                child_count: 0,
                group: g as u32,
            })
            .collect();
        sort_along_curve(&mut leaves);
        tops.push(join(leaves, &mut nodes));
        first = end;
    }
    if tops.is_empty() {
        return nodes;
    }
    let root = join(tops, &mut nodes);
    nodes.push(root);

    // Nodes were added from the bottom up. Turn them around to put the root first.
    let last = nodes.len() as u32 - 1;
    nodes.reverse();
    for node in &mut nodes {
        if node.child_count != 0 {
            node.first_child = last - (node.first_child + node.child_count - 1);
        }
    }
    nodes
}

// Join up to eight consecutive nodes at a time. Return the final root and append its
// descendants to `nodes`.
fn join(mut row: Vec<MeshletNode>, nodes: &mut Vec<MeshletNode>) -> MeshletNode {
    while row.len() > 1 {
        let first = nodes.len();
        nodes.extend_from_slice(&row);
        row = row
            .chunks(8)
            .enumerate()
            .map(|(i, children)| {
                let spheres: Vec<_> = children.iter().map(|child| child.sphere).collect();
                MeshletNode {
                    sphere: enclose(&spheres),
                    error: raise(children.iter().map(|child| child.error).fold(0., f32::max)),
                    first_child: (first + 8 * i) as u32,
                    child_count: children.len() as u32,
                    group: u32::MAX,
                }
            })
            .collect();
    }
    row[0]
}

// Sorts nodes so that ones close together in space are close in the list.
fn sort_along_curve(nodes: &mut [MeshletNode]) {
    let mut low = [f32::MAX; 3];
    let mut size = 0f32;
    for k in 0..3 {
        low[k] = nodes.iter().map(|n| n.sphere[k]).fold(f32::MAX, f32::min);
        let high = nodes.iter().map(|n| n.sphere[k]).fold(f32::MIN, f32::max);
        size = size.max(high - low[k]);
    }
    // Interleave the bits of ten-bit coordinates.
    let spread = |value: u32| (0..10).fold(0, |bits, i| bits | (value >> i & 1) << (3 * i));
    nodes.sort_by_cached_key(|node| {
        let cell = |k: usize| {
            let share = (node.sphere[k] - low[k]) / size.max(f32::MIN_POSITIVE);
            spread((share * 1023.) as u32)
        };
        (cell(0) | cell(1) << 1 | cell(2) << 2, node.group)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enclosing_spheres_are_tight() {
        // Two unit spheres that are ten apart need a radius of six.
        let pair = enclose(&[[-5., 1., 2., 1.], [5., 1., 2., 1.]]);
        assert!(distance(pair, [0., 1., 2., 0.]) < 1e-5);
        assert!((6. ..6.001).contains(&pair[3]));
        // One of them holds all the others.
        let inside = [[1., 0., 0., 1.], [0., 0., 0., 4.], [0., -2., 0., 1.]];
        let one = enclose(&inside);
        assert_eq!(one[..3], [0., 0., 0.]);
        assert!((4. ..4.001).contains(&one[3]));
        assert!((2. ..2.001).contains(&enclose(&[[7., 8., 9., 2.]])[3]));
        // The corners of a cube, where rounding matters.
        let corners: Vec<_> = (0..8)
            .map(|i| [i & 1, i >> 1 & 1, i >> 2].map(|bit| 1000.1 + 0.3 * bit as f32))
            .map(|p| [p[0], p[1], p[2], 0.01])
            .collect();
        let cube = enclose(&corners);
        assert!(corners.iter().all(|&corner| encloses(cube, corner)));
        assert!(cube[3] < 1.3 * (0.15 * 3f32.sqrt() + 0.01));
    }

    // Meshlet `m` has triangle `m` and its own three vertices.
    fn meshlet(m: u32, source: u32) -> Meshlet {
        Meshlet {
            first_vertex: 3 * m,
            vertex_count: 3,
            first_triangle: m,
            triangle_count: 1,
            group: u32::MAX,
            source,
        }
    }

    fn bounds(x: f32) -> MeshletBounds {
        MeshletBounds {
            sphere: [x, 0., 0., 1.],
            cone: [0.; 4],
            low: [0.; 3],
            area: 0.,
            high: [0.; 4],
        }
    }

    // Twenty adjacent pairs of meshlets with a single stalled group at the next level.
    fn sample() -> MeshletHierarchy {
        use MeshletGroupStatus::*;
        let mut meshlets = Vec::new();
        let mut boxes = Vec::new();
        let mut drafts = Vec::new();
        for g in 0..20 {
            for m in 2 * g..2 * g + 2 {
                meshlets.push(meshlet(m as u32, u32::MAX));
                boxes.push(bounds(m as f32));
            }
            drafts.push(Draft {
                sphere: enclose(&[boxes[2 * g].sphere, boxes[2 * g + 1].sphere]),
                error: 0.1 + g as f32,
                level: 0,
                kept: 0.5,
                area_left: 1.,
                status: Simplified,
                members: vec![2 * g as u32 + 1, 2 * g as u32],
            });
        }
        let spheres: Vec<_> = drafts.iter().map(|draft| draft.sphere).collect();
        for g in 0..20 {
            meshlets.push(meshlet(40 + g, g));
            boxes.push(bounds(2. * g as f32));
        }
        drafts.push(Draft {
            sphere: enclose(&spheres),
            error: f32::MAX,
            level: 1,
            kept: 0.9,
            area_left: 1.,
            status: Stalled,
            members: (40..60).collect(),
        });
        assemble(&meshlets, &boxes, &drafts)
    }

    #[test]
    fn a_hierarchy_is_ordered_by_group_and_has_a_tree() {
        let sample = sample();
        assert_eq!(sample.validate(), Ok(()));
        assert_eq!(sample.groups[3].first_meshlet, 6);
        assert_eq!(sample.bounds[6].sphere[0], 7.);
        assert_eq!(sample.groups[20].status(), MeshletGroupStatus::Stalled);
        // The 20 leaves need three parents and a root. The last group forms a one-node subtree.
        assert_eq!(sample.nodes.len(), 20 + 3 + 1 + 1 + 1);
        assert_eq!(sample.nodes[0].error, f32::MAX);
        assert_eq!(MeshletHierarchy::default().validate(), Ok(()));
    }

    #[test]
    fn validation_finds_each_kind_of_damage() {
        use HierarchyFault::*;
        let damaged = |damage: fn(&mut MeshletHierarchy)| {
            let mut copy = sample();
            damage(&mut copy);
            copy.validate().unwrap_err()
        };
        assert_eq!(damaged(|h| _ = h.bounds.pop()), Tables);
        assert_eq!(damaged(|h| h.nodes.clear()), Tables);
        assert_eq!(damaged(|h| h.groups[4].meshlet_count = 1), Range(5));
        assert_eq!(damaged(|h| h.groups[20].meshlet_count = 21), Range(20));
        assert_eq!(damaged(|h| h.groups[20].meshlet_count = 19), Range(21));
        assert_eq!(damaged(|h| h.meshlets[9].group = 5), Meshlet(9));
        assert_eq!(damaged(|h| h.meshlets[9].triangle_count = 0), Meshlet(9));
        assert_eq!(damaged(|h| h.meshlets[9].vertex_count = 257), Meshlet(9));
        assert_eq!(damaged(|h| h.meshlets[9].vertex_count = 4), Meshlet(9));
        assert_eq!(
            damaged(|h| h.meshlets[59].first_vertex = u32::MAX),
            Meshlet(59)
        );
        assert_eq!(damaged(|h| h.meshlets[59].first_triangle = 58), Meshlet(59));
        assert_eq!(damaged(|h| h.bounds[45].sphere[0] = f32::NAN), Meshlet(45));
        assert_eq!(damaged(|h| h.bounds[9].sphere[3] = -1.), Meshlet(9));
        assert_eq!(damaged(|h| h.nodes[0].sphere[3] = f32::INFINITY), Node(0));
        assert_eq!(damaged(|h| h.nodes[0].first_child = u32::MAX), Node(0));
        assert_eq!(damaged(|h| h.nodes[0].group = 3), Node(0));
        assert_eq!(damaged(|h| h.meshlets[9].source = 20), Source(9));
        assert_eq!(damaged(|h| h.meshlets[41].source = 99), Source(41));
        assert_eq!(damaged(|h| h.groups[2].error = f32::NAN), Error(2));
        assert_eq!(damaged(|h| h.groups[2].error = f32::MAX), Error(2));
        assert_eq!(damaged(|h| h.groups[20].error = 5.), Error(20));
        assert_eq!(damaged(|h| h.groups[2].sphere[3] = 1.4), Sphere(2));
        assert_eq!(damaged(|h| h.groups[20].sphere[3] -= 0.01), Sphere(20));
        assert_eq!(damaged(|h| h.meshlets[45].source = 6), Unreplaced(5));
        assert_eq!(damaged(|h| h.nodes[0].sphere[3] -= 0.01), Node(0));
        assert_eq!(damaged(|h| h.nodes[0].child_count = 1), Node(2));
        assert_eq!(damaged(|h| h.nodes[0].first_child = 0), Node(0));

        // A leaf that repeats the one beside it, below the same parent.
        let mut copy = sample();
        let above = |n: &&MeshletNode| n.child_count == 8;
        let parent = *copy.nodes.iter().find(above).unwrap();
        let first = parent.first_child as usize;
        let lost = copy.nodes[first + 1].group;
        assert!(lost < copy.nodes[first].group);
        copy.nodes[first + 1] = copy.nodes[first];
        assert_eq!(copy.validate(), Err(Unreached(lost)));
        let mut copy = sample();
        copy.nodes[first].error = 0.;
        assert_eq!(copy.validate(), Err(Node(first as u32)));
    }

    // Only comparison with the source group reveals the incorrect intermediate error.
    #[test]
    fn an_error_may_not_fall_from_level_to_level() {
        let mut sample = sample();
        let coarse = Draft {
            sphere: sample.groups[20].sphere,
            error: 30.,
            level: 1,
            kept: 0.5,
            area_left: 1.,
            status: MeshletGroupStatus::Simplified,
            members: vec![0],
        };
        let last = Draft {
            sphere: enclose(&[coarse.sphere]),
            error: f32::MAX,
            level: 2,
            status: MeshletGroupStatus::Root,
            members: vec![1],
            ..coarse.clone()
        };
        let first = Draft {
            sphere: enclose(&[bounds(3.).sphere]),
            error: 29.9,
            level: 0,
            members: vec![2],
            ..coarse.clone()
        };
        let rows = [meshlet(0, 0), meshlet(1, 1), meshlet(2, u32::MAX)];
        let boxes = [bounds(1.), bounds(2.), bounds(3.)];
        sample = assemble(&rows, &boxes, &[first, coarse, last]);
        assert_eq!(sample.validate(), Ok(()));
        // An equal error leaves no room for rounding.
        for error in [29., 29.9] {
            sample.groups[1].error = error;
            assert_eq!(sample.validate(), Err(HierarchyFault::Error(1)));
        }
    }

    // The formula of the shader's `seen_error`.
    fn seen(sphere: [f32; 4], error: f32, eye: [f32; 3], near: f32) -> f32 {
        let apart = [0, 1, 2].map(|k| sphere[k] - eye[k]);
        let squared = apart[0] * apart[0] + apart[1] * apart[1] + apart[2] * apart[2];
        error / (squared.sqrt() - sphere[3]).max(near) * 540.
    }

    // Internally tangent spheres give nearly equal projected errors. Without a margin, rounding
    // can make the coarser level look more accurate.
    #[test]
    fn rounding_never_makes_a_coarser_error_look_smaller() {
        let mut close = 0;
        for i in 0..20000u32 {
            let part = |k: u32| (i.wrapping_mul(2654435761).rotate_left(11 * k) >> 12) as f32;
            let child = [part(0) * 1e-6, part(1) * 1e-6, 0.3, 0.1 + part(2) * 1e-6];
            let next = [child[0] - 1.1, child[1], child[2], child[3] + 0.7];
            let parent = enclose(&[child, next]);
            let far = 1.1 + 2f32.powi(i as i32 % 24 - 4);
            let eye = [child[0] + child[3] * far, child[1], child[2]];
            let (fine, coarse) = (
                seen(child, 0.7, eye, 1e-4),
                seen(parent, raise(0.7), eye, 1e-4),
            );
            assert!(coarse >= fine, "{i}: {coarse} < {fine}");
            close += u32::from(coarse < fine * 1.001);
        }
        assert!(close > 5000, "only {close} close pairs");
    }
}
