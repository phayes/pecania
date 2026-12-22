//! Settings and tables for [`super::gpu::Runtime::build_meshlet_lod`].
use super::{Meshlet, MeshletBounds, MeshletOptions};

/// How to build a level-of-detail hierarchy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletLodOptions {
    /// The size of the meshlets at every level.
    pub meshlets: MeshletOptions,
    /// About how many meshlets to simplify together, from 2 to 64. A group can end
    /// up a third larger. Larger groups simplify better, but a renderer switches
    /// detail for a whole group at once.
    pub group_size: u32,
    /// Where a group cannot be simplified otherwise, allow edits that break seams.
    /// Attributes such as UV coordinates can jump or stretch there, but no gaps open.
    /// Turn this off, or protect some of the vertices, if that would show.
    pub permissive: bool,
}

impl Default for MeshletLodOptions {
    /// Default meshlets in groups of about 16, with permissive edits where needed.
    fn default() -> Self {
        Self {
            meshlets: MeshletOptions::default(),
            group_size: 16,
            permissive: true,
        }
    }
}

impl MeshletLodOptions {
    pub(super) fn valid(&self) -> bool {
        self.meshlets.valid() && (2..=64).contains(&self.group_size)
    }

    /// The most meshlets in one group.
    pub(super) fn most_in_group(&self) -> u32 {
        self.group_size + self.group_size / 3
    }
}

/// What became of a group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MeshletGroupStatus {
    /// Coarser meshlets can replace the group.
    Simplified,
    /// The group has no coarser version, because simplifying it or its whole level
    /// removed too few triangles. [`MeshletGroup::kept`] tells which. Where the
    /// surface must get much coarser, consider another representation.
    Stalled,
    /// The last meshlet of the hierarchy.
    Root,
}

/// Meshlets that are replaced together by coarser ones, as stored in the output
/// buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "workgroup-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct MeshletGroup {
    /// Center of a sphere, then its radius. It encloses the meshlets of the group
    /// and the spheres of all finer groups they were made from.
    pub sphere: [f32; 4],
    /// Estimated distance between the original surface and the meshlets that
    /// replace this group. It is larger where attributes changed, and `f32::MAX` if
    /// nothing replaces the group.
    pub error: f32,
    /// First of its meshlets, which follow each other.
    pub first_meshlet: u32,
    /// Number of its meshlets.
    pub meshlet_count: u32,
    /// The step of the build that made this group, counting from 0. It is always
    /// higher than that of the groups its meshlets were made from.
    pub level: u32,
    /// Share of its triangles that simplifying kept, from 0 to 1. For a stalled
    /// group, what the last attempt would have kept.
    pub kept: f32,
    status: u32,
    padding: [u32; 2],
}

impl MeshletGroup {
    /// Returns what became of the group.
    pub fn status(&self) -> MeshletGroupStatus {
        match self.status {
            0 => MeshletGroupStatus::Simplified,
            1 => MeshletGroupStatus::Stalled,
            _ => MeshletGroupStatus::Root,
        }
    }
}

/// One node of a tree over the groups, as stored in the output buffer. A renderer
/// can skip a node when its error, seen from the camera, is small enough: every
/// group below it is then finer than needed.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "workgroup-gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct MeshletNode {
    /// Encloses the spheres of all groups below.
    pub sphere: [f32; 4],
    /// Slightly more than the largest error of those groups, or the error of the
    /// group of a leaf.
    pub error: f32,
    /// First child node. Zero for a leaf.
    pub first_child: u32,
    /// Number of children, at most 8. Zero for a leaf.
    pub child_count: u32,
    /// The group of a leaf, or `u32::MAX`.
    pub group: u32,
}

/// The tables of a hierarchy. Meshlets refer to vertex lists and triangles that
/// are stored separately.
///
/// Draw a meshlet when the error of its [`Meshlet::source`] is small enough to
/// accept, or it has no source, and the error of its [`Meshlet::group`] is not.
/// Measure each error against the sphere of the same group. All meshlets of a group
/// then agree, and the drawn meshlets fit together without gaps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshletHierarchy {
    /// The meshlets of all levels, ordered by group.
    pub meshlets: Vec<Meshlet>,
    /// One row per meshlet.
    pub bounds: Vec<MeshletBounds>,
    /// The finest groups come first.
    pub groups: Vec<MeshletGroup>,
    /// The tree. Node 0 is the root. Empty if there are no meshlets.
    pub nodes: Vec<MeshletNode>,
}

/// The first broken rule that [`MeshletHierarchy::validate`] found. Each number is
/// that of the group, meshlet or node at fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HierarchyFault {
    /// Meshlets and bounds differ in number, or there are groups without a tree.
    Tables,
    /// A group's meshlets do not start where the previous group's end.
    Range(u32),
    /// A meshlet is empty, has too many triangles or vertices, names the wrong
    /// group, or has invalid bounds. Or its lists overlap those of another meshlet
    /// or leave a gap.
    Meshlet(u32),
    /// A meshlet was made from a group that does not exist, that nothing replaces,
    /// or that is not finer.
    Source(u32),
    /// A group's error is invalid, or not slightly larger than that of each group it
    /// was made from. Without a margin, rounding in a shader could reverse them.
    Error(u32),
    /// A group's sphere is invalid, or does not enclose something with a small
    /// margin.
    Sphere(u32),
    /// No meshlet replaces a simplified group.
    Unreplaced(u32),
    /// A node has bad children, or a sphere or error that is too small.
    Node(u32),
    /// The tree does not reach this group exactly once.
    Unreached(u32),
}

impl MeshletHierarchy {
    /// Checks the rules that drawing depends on.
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
        // With one parent each, every node hangs below the root.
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

// How much larger than necessary each error and sphere is made, as a share of its
// size. A shader computes the error seen from a camera in f32. For a camera near a
// sphere, a larger radius makes up for its rounding. For one far away, where the
// radius hardly matters, a larger error does. The margin covers more than ten units
// in the last place in each step.
const MARGIN: f64 = 1. / 65536.;

/// Returns an error for something that replaces a surface with this error.
pub(super) fn raise(error: f32) -> f32 {
    ((f64::from(error) * (1. + MARGIN)) as f32).min(f32::MAX)
}

// Whether error `a` is larger than `b` by at least half the margin. The largest
// value stands for no limit.
fn exceeds(a: f32, b: f32) -> bool {
    let room = f64::from(a) - f64::from(b) + f64::from(f32::MIN_POSITIVE);
    a == f32::MAX || (a >= b && room >= f64::from(b) * MARGIN / 2.)
}

// Whether sphere `a` encloses sphere `b` with at least half the margin. In f64 the
// test is almost exact.
fn encloses(a: [f32; 4], b: [f32; 4]) -> bool {
    distance(a, b) + f64::from(b[3]) <= f64::from(a[3]) * (1. - MARGIN / 2.)
}

fn is_sphere(sphere: [f32; 4]) -> bool {
    sphere.iter().all(|x| x.is_finite()) && sphere[3] >= 0.
}

// The first range, given by its start and length, that does not continue where the
// one before it in memory ends.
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

/// Returns a small sphere around the given ones, of which there is at least one, with
/// the margin that [`MeshletHierarchy::validate`] expects.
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

/// A group before its place in the final tables is known.
#[derive(Clone, Debug)]
pub(super) struct Draft {
    pub sphere: [f32; 4],
    pub error: f32,
    pub level: u32,
    pub kept: f32,
    pub status: MeshletGroupStatus,
    /// Meshlet numbers in the order that they were built.
    pub members: Vec<u32>,
}

/// Orders the meshlets by group and builds the tree. `source` of each meshlet must
/// already be set, and every meshlet must be in one group.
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
            padding: [0; 2],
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

// Groups of one level become the leaves of a subtree. A few nodes at the top join
// the subtrees. Coarse groups have large errors, so keeping levels apart lets a
// renderer skip whole levels.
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

// Joins nodes in runs of eight until one is left. That one is returned, and the
// others are added to `nodes`.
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
            low: [0.; 4],
            high: [0.; 4],
        }
    }

    // Twenty groups of two meshlets in a row, which one stalled group replaces.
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
        // 20 leaves need 3 parents and a top. The last group is a leaf and a top.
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

    // A group between two levels: its error is wrong only because of its source.
    #[test]
    fn an_error_may_not_fall_from_level_to_level() {
        let mut sample = sample();
        let coarse = Draft {
            sphere: sample.groups[20].sphere,
            error: 30.,
            level: 1,
            kept: 0.5,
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

    // The spheres touch on the inside, so both errors are equal but for rounding.
    // Without the margin, some cameras see the coarser one as smaller.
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
