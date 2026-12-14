//! Independent exact contact check for the small positive-coordinate
//! chain fixtures. The common grid has at most 28 bits per axis.
//! The largest expressions have degree four and fit in signed i128.
use super::pairs::Shape;
#[cfg(feature = "workgroup-bench")]
#[path = "audit.rs"]
pub mod audit;
#[cfg(feature = "workgroup-bench")]
#[path = "cut_rings.rs"]
pub mod cut_rings;
type Vec3 = [i128; 3];
type Tri = [Vec3; 3];
fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: Vec3, b: Vec3) -> i128 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross([x, y, z]: Vec3, [a, b, c]: Vec3) -> Vec3 {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
fn normal(t: Tri) -> Vec3 {
    cross(sub(t[1], t[0]), sub(t[2], t[0]))
}
fn edges(t: Tri) -> Tri {
    std::array::from_fn(|i| sub(t[(i + 1) % 3], t[i]))
}
fn separated(a: Tri, b: Tri, n: Vec3) -> bool {
    let x = a.map(|v| dot(n, v));
    let y = b.map(|v| dot(n, v));
    x.iter().max() < y.iter().min() || y.iter().max() < x.iter().min()
}

// At a common vertex, a second contact exists iff the two incident
// cones have a nonzero ray in common. Equivalently, the two edge rays
// of A and the two reversed rays of B have a nonnegative dependency.
fn cones_meet(r: [Vec3; 4]) -> bool {
    let det = |i: usize, j: usize, k: usize| dot(r[i], cross(r[j], r[k]));
    let cof = [det(1, 2, 3), -det(0, 2, 3), det(0, 1, 3), -det(0, 1, 2)];
    if cof != [0; 4] {
        return cof.iter().all(|&x| x >= 0) || cof.iter().all(|&x| x <= 0);
    }
    // Coplanar. A strictly separating direction exists exactly when
    // some ray bounds a half-plane with no opposite ray on its edge.
    let n = cross(r[0], r[1]);
    !r.iter().any(|&v| {
        let sides = r.map(|w| dot(cross(v, w), n));
        (sides.iter().all(|&s| s >= 0) || sides.iter().all(|&s| s <= 0))
            && (0..4).all(|i| sides[i] != 0 || dot(v, r[i]) > 0)
    })
}

fn legal(a: Tri, b: Tri, common: &[Vec3]) -> bool {
    let n = normal(a);
    let m = normal(b);
    match common {
        [] => {
            if separated(a, b, n) || separated(a, b, m) {
                return true;
            }
            // Add in-plane axes for the parallel coplanar case.
            edges(a).iter().any(|&e| {
                separated(a, b, cross(n, e))
                    || edges(b).iter().any(|&f| separated(a, b, cross(e, f)))
            }) || edges(b).iter().any(|&f| separated(a, b, cross(m, f)))
        }
        &[v] => {
            let mut r = a
                .into_iter()
                .filter(|&p| p != v)
                .map(|p| sub(p, v))
                .chain(b.into_iter().filter(|&p| p != v).map(|p| sub(v, p)));
            !cones_meet(std::array::from_fn(|_| r.next().unwrap()))
        }
        &[v, w] => {
            let side = |t: Tri| {
                let third = t.into_iter().find(|&x| x != v && x != w).unwrap();
                cross(sub(w, v), sub(third, v))
            };
            b.iter().any(|&p| dot(n, sub(p, v)) != 0) || dot(side(a), side(b)) < 0
        }
        _ => false,
    }
}

fn triangles(s: &Shape) -> Vec<Tri> {
    let xyz = s
        .xyz
        .iter()
        .map(|p| {
            [0, 1, 2].map(|k| {
                let x = f64::from(p[k]) * 2097152.;
                assert!(
                    x.abs() < (1u32 << 27) as f64 && x.fract() == 0.,
                    "off test grid {p:?}"
                );
                x as i128
            })
        })
        .collect::<Vec<_>>();
    s.faces.iter().map(|f| f.map(|v| xyz[v as usize])).collect()
}

fn boxes_overlap(a: Tri, b: Tri) -> bool {
    (0..3).all(|k| {
        let x = a.map(|p| p[k]);
        let y = b.map(|p| p[k]);
        x.iter().max() >= y.iter().min() && y.iter().max() >= x.iter().min()
    })
}

// Count components of the bipartite face-contact graph independently
// of the shader. Two crossings on the same face belong to one strip.
#[cfg(feature = "workgroup-bench")]
pub fn contacts(a: &Shape, b: &Shape) -> (u32, u32, u32) {
    fn root(links: &[usize], mut i: usize) -> usize {
        while links[i] != i {
            i = links[i];
        }
        i
    }
    let (a, b) = (triangles(a), triangles(b));
    let mut links: Vec<_> = (0..a.len() + b.len()).collect();
    let mut touched = vec![false; a.len()];
    let (mut boxes, mut hits) = (0, 0);
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            if !boxes_overlap(x, y) {
                continue;
            }
            boxes += 1;
            if !legal(x, y, &[]) {
                hits += 1;
                touched[i] = true;
                let (s, t) = (root(&links, i), root(&links, a.len() + j));
                links[s.max(t)] = s.min(t);
            }
        }
    }
    // A's face IDs precede B's, so each nontrivial component has one root on A.
    let strips = (0..a.len())
        .filter(|&i| touched[i] && links[i] == i)
        .count();
    (boxes, hits, strips as u32)
}

pub fn check(s: &Shape) {
    let ts = triangles(s);
    for (i, &a) in ts.iter().enumerate() {
        assert_ne!(normal(a), [0; 3]);
        for (j, &b) in ts[..i].iter().enumerate() {
            if !boxes_overlap(a, b) {
                continue;
            }
            let common = s.faces[i]
                .iter()
                .zip(a)
                .filter_map(|(v, p)| s.faces[j].contains(v).then_some(p))
                .collect::<Vec<_>>();
            assert!(
                legal(a, b, &common),
                "unexpected contact at faces {i} and {j}"
            );
        }
    }
}

#[test]
fn contact_oracle() {
    let o = [0; 3];
    let x = [1, 0, 0];
    let y = [0, 1, 0];
    let z = [0, 0, 1];
    let a = [o, x, y];
    assert!(!legal(a, a, &[]));
    assert!(!legal(
        [[0; 3], [4, 0, 0], [0, 4, 0]],
        [[1, 1, -1], [1, 1, 1], [3, 1, 1]],
        &[]
    ));
    assert!(!legal(a, [o, x, [1, 1, 0]], &[o, x]));
    assert!(!legal(a, a, &[o]));
    assert!(legal(a, [x, o, z], &[o, x]));
    assert!(!legal(a, [x, o, [1, 1, 0]], &[o, x]));
    assert!(legal(a, [x, o, [0, -1, 0]], &[o, x]));
    assert!(legal(a, [o, z, [0, -1, 0]], &[o]));
    assert!(!legal(a, [o, z, [1, 1, -1]], &[o]));
    assert!(legal(a, [o, [-1, 0, 0], [0, -1, 0]], &[o]));
    assert!(!legal(a, [o, [-1, 0, 0], [1, 1, 0]], &[o]));
    assert!(legal(a, [[1, 1, 0], [1, 2, 0], [2, 1, 0]], &[]));
}
