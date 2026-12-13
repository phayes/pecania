//! Independent exact contact check for the small positive-coordinate
//! chain fixtures. The common grid has at most 28 bits per axis.
//! The largest expressions have degree four and fit in signed i128.
use super::pairs::Shape;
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

pub fn check(s: &Shape) {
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
    let ts = s
        .faces
        .iter()
        .map(|f| f.map(|v| xyz[v as usize]))
        .collect::<Vec<_>>();
    for (i, &a) in ts.iter().enumerate() {
        assert_ne!(normal(a), [0; 3]);
        for (j, &b) in ts[..i].iter().enumerate() {
            if (0..3).any(|k| {
                let x = a.map(|p| p[k]);
                let y = b.map(|p| p[k]);
                x.iter().max() < y.iter().min() || y.iter().max() < x.iter().min()
            }) {
                continue;
            }
            let common = s.faces[i]
                .iter()
                .filter(|v| s.faces[j].contains(v))
                .map(|&v| xyz[v as usize])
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
