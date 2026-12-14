//! Independent sizes for proper transverse intersections on the
//! research corpus. Reconstruct the directed loops on the CPU from
//! exact input coordinates. Never form or round a cut position.
use super::{Shape, Tri, Vec3, boxes_overlap, dot, normal, sub, triangles};
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
};

// One source edge and the opposite face. Kind 2 denotes an original corner.
type Key = (usize, [u32; 2], usize);

#[derive(Default)]
struct Face {
    links: BTreeMap<Key, Vec<Key>>,
    edges: [Vec<Hit>; 3],
}

struct Hit {
    key: Key,
    inside: bool,
    ratio: (i128, i128),
}

// Compare positive fractions by continued fractions. Two plane
// determinants fit in i128 individually. Their product need not.
fn compare(mut a: (i128, i128), mut b: (i128, i128)) -> Ordering {
    let mut reversed = false;
    loop {
        let mut result = (a.0 / a.1).cmp(&(b.0 / b.1));
        let x = a.0 % a.1;
        let y = b.0 % b.1;
        if result == Ordering::Equal && x != 0 && y != 0 {
            a = (a.1, x);
            b = (b.1, y);
            reversed = !reversed;
            continue;
        }
        if result == Ordering::Equal {
            result = x.cmp(&y);
        }
        return if reversed { result.reverse() } else { result };
    }
}

fn side(t: Tri, p: Vec3) -> i128 {
    dot(normal(t), sub(p, t[0]))
}

pub struct Rings {
    pub row: usize,
    pub side: usize,
    pub width: usize,
    pub boundary: usize,
    // Maximum ring outside and inside the other operand.
    pub peak: [usize; 2],
    pub rings: usize,
    pub islands: Vec<usize>,
}

impl Face {
    fn walk(mut self, row: usize, side: usize) -> Rings {
        let mut order = vec![];
        let mut before = BTreeMap::new();
        for (i, line) in self.edges.iter_mut().enumerate() {
            order.push((2, [0, 0], i));
            line.sort_by(|a, b| compare(a.ratio, b.ratio));
            assert!(
                line.windows(2)
                    .all(|w| compare(w[0].ratio, w[1].ratio) == Ordering::Less)
            );
            for h in line {
                order.push(h.key);
                assert!(before.insert(h.key, h.inside).is_none());
            }
        }
        let edge: BTreeMap<_, _> = order
            .iter()
            .copied()
            .zip(order.iter().copied().cycle().skip(1))
            .collect();
        let mut pending: BTreeSet<_> = order.iter().copied().collect();
        let mut interior: BTreeSet<_> = self.links.keys().copied().collect();
        for (vertex, neighbors) in &self.links {
            assert_eq!(
                neighbors.len(),
                if before.contains_key(vertex) { 1 } else { 2 }
            );
        }
        let mut peak = [0; 2];
        let mut rings = 0;
        while let Some(&start) = pending.first() {
            let mut v = start;
            let mut inside = None;
            let mut ring = BTreeSet::new();
            loop {
                assert!(pending.remove(&v) && ring.insert(v));
                v = edge[&v];
                if let Some(&vote) = before.get(&v) {
                    assert!(inside.is_none_or(|s| s == vote));
                    inside = Some(vote);
                    let mut prior = None;
                    loop {
                        assert!(ring.insert(v));
                        interior.remove(&v);
                        let mut rest = self.links[&v].iter().copied().filter(|&x| Some(x) != prior);
                        let next = rest.next().unwrap();
                        assert!(rest.next().is_none());
                        prior = Some(v);
                        v = next;
                        if before.contains_key(&v) {
                            interior.remove(&v);
                            break;
                        }
                    }
                }
                if v == start {
                    break;
                }
            }
            rings += 1;
            if let Some(label) = inside {
                let i = usize::from(label);
                peak[i] = peak[i].max(ring.len());
            } else {
                assert_eq!(order.len(), 3);
            }
        }
        // Any unused edges must form closed interior contours.
        let mut islands = vec![];
        while let Some(&start) = interior.first() {
            let mut v = start;
            let mut prior = None;
            let mut count = 0;
            loop {
                assert!(interior.remove(&v));
                count += 1;
                let next = self.links[&v]
                    .iter()
                    .copied()
                    .find(|&u| Some(u) != prior)
                    .unwrap();
                prior = Some(v);
                v = next;
                if v == start {
                    break;
                }
            }
            assert!(count >= 3);
            islands.push(count);
        }
        Rings {
            row,
            side,
            width: self.links.len() + 3,
            boundary: order.len(),
            peak,
            rings,
            islands,
        }
    }
}

pub fn inspect(shapes: &[Shape; 2]) -> Vec<Rings> {
    let [a, b] = shapes.each_ref().map(triangles);
    let mut rows = BTreeMap::<(usize, usize), Face>::new();
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            if !boxes_overlap(x, y) {
                continue;
            }
            let mut keys = vec![];
            for (s, face, other, p, t) in [(0, i, j, x, y), (1, j, i, y, x)] {
                let ids = shapes[s].faces[face];
                let d = p.map(|v| side(t, v));
                for u in 0..3 {
                    let v = (u + 1) % 3;
                    if d[u].signum() * d[v].signum() != -1 {
                        continue;
                    }
                    let signs =
                        [0, 1, 2].map(|k| side([p[u], p[v], t[k]], t[(k + 1) % 3]).signum());
                    if signs != [1; 3] && signs != [-1; 3] {
                        continue;
                    }
                    let key = (s, [ids[u].min(ids[v]), ids[u].max(ids[v])], other);
                    keys.push(key);
                    rows.entry((s, face)).or_default().edges[u].push(Hit {
                        key,
                        inside: d[u] < 0,
                        ratio: (d[u].abs(), d[u].abs() + d[v].abs()),
                    });
                }
            }
            if keys.is_empty() {
                continue;
            }
            let [u, v]: [Key; 2] = keys.try_into().expect("proper transverse segments");
            for f in [(0, i), (1, j)] {
                let row = rows.entry(f).or_default();
                row.links.entry(u).or_default().push(v);
                row.links.entry(v).or_default().push(u);
            }
        }
    }
    rows.into_iter()
        .filter(|(_, face)| face.links.len() > 21)
        .map(|((side, row), face)| face.walk(row, side))
        .collect()
}
