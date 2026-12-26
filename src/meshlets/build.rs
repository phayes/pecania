//! Assemble the group tree used by the GPU builder and by hierarchy validation tests.
use super::*;

/// Applies the relative error margin for the next coarser level.
pub(crate) fn raise(error: f32) -> f32 {
    ((f64::from(error) * (1. + MARGIN)) as f32).min(f32::MAX)
}

/// Widens a sphere from [`enclose`] by `distance`, with a new margin.
pub(crate) fn widen([x, y, z, radius]: [f32; 4], distance: f32) -> [f32; 4] {
    let wider = (f64::from(radius) + f64::from(distance)) * (1. + MARGIN);
    [x, y, z, (wider as f32).next_up()]
}

/// Returns a sphere enclosing a nonempty slice of spheres with the margin required by
/// [`MeshletHierarchy::validate`].
pub(crate) fn enclose(spheres: &[[f32; 4]]) -> [f32; 4] {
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
pub(crate) struct Draft {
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
pub(crate) fn assemble(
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
        let wider = widen(pair, 2.);
        assert_eq!(wider[..3], pair[..3]);
        assert!((8. ..8.002).contains(&wider[3]));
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
        assert_eq!(damaged(|h| h.groups[2].error = f32::INFINITY), Error(2));
        assert_eq!(damaged(|h| h.groups[20].status = 3), Group(20));
        assert_eq!(damaged(|h| h.groups[20].status = 2), Group(20));
        assert_eq!(damaged(|h| h.groups[1].kept = 1.1), Group(1));
        assert_eq!(damaged(|h| h.groups[2].area_left = f32::NAN), Group(2));
        assert_eq!(damaged(|h| h.nodes[0].error = f32::INFINITY), Node(0));
        assert_eq!(
            first_misplaced([(0, u32::MAX), (u32::MAX, 1)].into_iter()),
            Some(1)
        );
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
