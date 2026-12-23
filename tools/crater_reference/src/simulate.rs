//! Compare search trees on the CPU by counting node reads and triangle tests per query.
use crate::meshes::{self, Bounds, Shape};

const COUNT: usize = 1 << 12;
/// A set high bit identifies a leaf containing triangles.
const LEAF: u32 = 1 << 31;

type V = [f32; 3];

fn sub(a: V, b: V) -> V {
    std::array::from_fn(|k| a[k] - b[k])
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Rule for dividing triangles between two child boxes.
#[derive(Clone, Copy)]
enum Split {
    /// Split by list position, as when all triangles have the same key.
    Place,
    /// Split at the highest bit where the position keys differ. Break ties by list position.
    Key,
    /// Choose a cut that minimizes box surface area weighted by triangle count.
    Area,
}

struct Node {
    boxes: [Bounds; 2],
    children: [u32; 2],
}

struct Tree<'a> {
    shape: &'a Shape,
    keys: &'a [u32],
    boxes: &'a [Bounds],
    split: Split,
    leaf_size: usize,
    order: Vec<u32>,
    nodes: Vec<Node>,
    /// Each leaf stores a starting index in `order` and the number of triangles to read.
    leaves: Vec<(usize, usize)>,
}

fn area(b: Bounds) -> f32 {
    let d = sub(b.high, b.low);
    if d[0] < 0.0 {
        0.0
    } else {
        d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
    }
}

impl Tree<'_> {
    fn grow(&mut self, first: usize, count: usize) -> (u32, Bounds) {
        if count <= self.leaf_size {
            let faces = &self.order[first..first + count];
            let bounds = faces
                .iter()
                .fold(Bounds::EMPTY, |b, &f| b.join(self.boxes[f as usize]));
            self.leaves.push((first, count));
            return (LEAF | (self.leaves.len() as u32 - 1), bounds);
        }
        let left = self.divide(first, count);
        let id = self.nodes.len();
        self.nodes.push(Node {
            boxes: [Bounds::EMPTY; 2],
            children: [0; 2],
        });
        let a = self.grow(first, left);
        let b = self.grow(first + left, count - left);
        self.nodes[id] = Node {
            boxes: [a.1, b.1],
            children: [a.0, b.0],
        };
        (id as u32, a.1.join(b.1))
    }

    /// Return the left child's triangle count. The area rule can rearrange the triangles.
    fn divide(&mut self, first: usize, count: usize) -> usize {
        let last = first + count - 1;
        let by_place = || {
            let bit = (first ^ last).ilog2();
            ((last >> bit) << bit) - first
        };
        match self.split {
            Split::Place => by_place(),
            Split::Key => {
                let key = |face: &u32| self.keys[*face as usize];
                let group = &self.order[first..=last];
                let differ = key(&group[0]) ^ key(&group[count - 1]);
                if differ == 0 {
                    return by_place();
                }
                let bit = 1 << differ.ilog2();
                group.partition_point(|face| key(face) & bit == 0)
            }
            Split::Area => self.divide_by_area(first, count),
        }
    }

    fn divide_by_area(&mut self, first: usize, count: usize) -> usize {
        const BINS: usize = 32;
        let boxes = self.boxes;
        let group = &mut self.order[first..first + count];
        let middles = Bounds::of(group.iter().map(|&f| boxes[f as usize].middle()));
        let bin = |face: u32, axis: usize| {
            let part = (boxes[face as usize].middle()[axis] - middles.low[axis])
                / (middles.high[axis] - middles.low[axis]);
            (part * BINS as f32).min(BINS as f32 - 1.0) as usize
        };
        let mut best = (f32::MAX, 0, 0);
        for axis in (0..3).filter(|&k| middles.high[k] > middles.low[k]) {
            let mut bins = [(Bounds::EMPTY, 0usize); BINS];
            for &face in group.iter() {
                let slot = &mut bins[bin(face, axis)];
                *slot = (slot.0.join(boxes[face as usize]), slot.1 + 1);
            }
            for cut in 1..BINS {
                let side = |bins: &[(Bounds, usize)]| {
                    bins.iter()
                        .fold((Bounds::EMPTY, 0), |a, b| (a.0.join(b.0), a.1 + b.1))
                };
                let (l, r) = (side(&bins[..cut]), side(&bins[cut..]));
                let cost = area(l.0) * l.1 as f32 + area(r.0) * r.1 as f32;
                if l.1 > 0 && r.1 > 0 && cost < best.0 {
                    best = (cost, axis, cut);
                }
            }
        }
        if best.0 == f32::MAX {
            return count / 2;
        }
        group.sort_by_key(|&face| bin(face, best.1) >= best.2);
        group.partition_point(|&face| bin(face, best.1) < best.2)
    }
}

fn point_box(p: V, b: Bounds) -> f32 {
    (0..3)
        .map(|k| (b.low[k] - p[k]).max(p[k] - b.high[k]).max(0.0).powi(2))
        .sum()
}
fn ray_box(from: V, inverse: V, b: Bounds, end: f32) -> Option<f32> {
    let (mut near, mut far) = (0.0f32, end);
    for k in 0..3 {
        let (x, y) = (
            (b.low[k] - from[k]) * inverse[k],
            (b.high[k] - from[k]) * inverse[k],
        );
        near = near.max(x.min(y));
        far = far.min(x.max(y));
    }
    (near <= far).then_some(near)
}
fn point_triangle(p: V, [a, b, c]: [V; 3]) -> f32 {
    let edge = |a: V, b: V| {
        let d = sub(b, a);
        let length = dot(d, d);
        let t = if length > 0.0 {
            (dot(sub(p, a), d) / length).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gap = sub(p, std::array::from_fn(|k| a[k] + d[k] * t));
        dot(gap, gap)
    };
    let normal = cross(sub(b, a), sub(c, a));
    let inside = |a: V, b: V| dot(cross(sub(b, a), sub(p, a)), normal) >= 0.0;
    if dot(normal, normal) > 0.0 && inside(a, b) && inside(b, c) && inside(c, a) {
        dot(sub(p, a), normal).powi(2) / dot(normal, normal)
    } else {
        edge(a, b).min(edge(b, c)).min(edge(c, a))
    }
}
fn ray_triangle(from: V, along: V, [a, b, c]: [V; 3]) -> Option<f32> {
    let (e, f) = (sub(b, a), sub(c, a));
    let h = cross(along, f);
    let det = dot(e, h);
    if det == 0.0 {
        return None;
    }
    let s = sub(from, a);
    let q = cross(s, e);
    let (u, v, t) = (dot(s, h) / det, dot(along, q) / det, dot(f, q) / det);
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t >= 0.0).then_some(t)
}

#[derive(Clone, Copy, Default)]
struct Work {
    /// Node reads when a stack stores branches to visit later.
    stack: u32,
    /// Estimated node reads when the search follows parent links to backtrack.
    climb: u32,
    triangles: u32,
}

/// Return work counts and either the squared distance to the mesh or the
/// first ray hit parameter. A missed ray returns `f32::MAX`.
fn search(tree: &Tree, root: u32, from: V, along: Option<V>) -> (Work, f32) {
    let inverse = along.map(|d| d.map(|x| 1.0 / x));
    let mut work = Work::default();
    let mut best = f32::MAX;
    let mut waiting = vec![(root, 0.0f32)];
    while let Some((id, bound)) = waiting.pop() {
        if bound > best {
            continue;
        }
        if id & LEAF != 0 {
            // Count the return to the parent after checking this leaf.
            work.climb += 1;
            let (first, count) = tree.leaves[(id ^ LEAF) as usize];
            for &face in &tree.order[first..first + count] {
                let corners = tree.shape.corners(face as usize);
                work.triangles += 1;
                let value = match along {
                    None => Some(point_triangle(from, corners)),
                    Some(along) => ray_triangle(from, along, corners),
                };
                best = best.min(value.unwrap_or(f32::MAX));
            }
            continue;
        }
        work.stack += 1;
        work.climb += 1 + u32::from(id != root);
        let node = &tree.nodes[id as usize];
        let mut children: Vec<_> = (0..2)
            .filter_map(|k| {
                let bound = match inverse {
                    None => Some(point_box(from, node.boxes[k])),
                    Some(inverse) => ray_box(from, inverse, node.boxes[k], best),
                };
                bound.filter(|&b| b <= best).map(|b| (node.children[k], b))
            })
            .collect();
        // Push the nearer box last so the stack returns it first.
        children.sort_by(|a, b| b.1.total_cmp(&a.1));
        waiting.extend(children);
    }
    (work, best)
}

pub fn run(name: &str) {
    let shape = meshes::load(name);
    let queries = meshes::queries(&shape, COUNT);
    let keys = meshes::position_keys(&shape);
    let boxes: Vec<_> = (0..shape.faces.len())
        .map(|f| Bounds::of(shape.corners(f)))
        .collect();
    println!("{name}: {} triangles, mean per search", shape.faces.len());
    println!("{:<34}{:^30} | {:^30}", "", "nearest point", "ray");
    println!(
        "{:<34}{:>10}{:>10}{:>10} | {:>10}{:>10}{:>10}",
        "tree", "climbing", "stack", "triangles", "climbing", "stack", "triangles"
    );
    let mut first: Option<Vec<f32>> = None;
    for (label, sorted, split, leaf_size) in [
        ("file order", false, Split::Place, 1),
        ("sorted, equal keys", true, Split::Place, 1),
        ("sorted, position keys", true, Split::Key, 1),
        ("surface area", true, Split::Area, 1),
        ("surface area, 4 per leaf", true, Split::Area, 4),
    ] {
        let mut order: Vec<_> = (0..shape.faces.len() as u32).collect();
        if sorted {
            order.sort_by_key(|&face| (keys[face as usize], face));
        }
        let mut tree = Tree {
            shape: &shape,
            keys: &keys,
            boxes: &boxes,
            split,
            leaf_size,
            order,
            nodes: vec![],
            leaves: vec![],
        };
        let root = tree.grow(0, shape.faces.len()).0;
        let near: Vec<_> = queries
            .points
            .iter()
            .map(|&p| search(&tree, root, p, None))
            .collect();
        let rays: Vec<_> = queries
            .rays
            .iter()
            .map(|&(from, along)| search(&tree, root, from, Some(along)))
            .collect();
        let show = |all: &[(Work, f32)]| {
            let mean = |part: fn(&Work) -> u32| {
                all.iter()
                    .map(|(work, _)| f64::from(part(work)))
                    .sum::<f64>()
                    / COUNT as f64
            };
            format!(
                "{:>10.1}{:>10.1}{:>10.1}",
                mean(|w| w.climb),
                mean(|w| w.stack),
                mean(|w| w.triangles)
            )
        };
        println!("{label:<34}{} | {}", show(&near), show(&rays));

        // Use the file-order tree as the reference for distances and ray hits.
        let answers: Vec<_> = near.iter().chain(&rays).map(|(_, best)| *best).collect();
        match &first {
            Some(first) => assert!(*first == answers, "the trees disagree"),
            None => first = Some(answers),
        }
    }
}
