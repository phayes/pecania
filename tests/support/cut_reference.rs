//! Intersect two triangles by solving triples of their eight bounding
//! planes. This does not use the shader's traversal of triangle edges.
//! Restricted to the small integer fixtures in flat_cuts.
use std::cmp::Ordering;
pub type P = [i128; 3];
pub type Tri = [P; 3];

fn sub(a: P, b: P) -> P {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: P, b: P) -> i128 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn cross([x, y, z]: P, [a, b, c]: P) -> P {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
fn normal(t: Tri) -> P {
    cross(sub(t[1], t[0]), sub(t[2], t[0]))
}
pub fn valid(t: Tri) -> bool {
    normal(t) != [0; 3]
}

#[derive(Clone, Copy, Debug)]
struct Plane {
    n: P,
    h: i128,
}

impl Plane {
    fn through(n: P, p: P) -> Self {
        Self { n, h: dot(n, p) }
    }
    fn eval(self, p: Point) -> i128 {
        dot(self.n, p.xyz) - self.h * p.d
    }
}

// First equality then one inward halfspace opposite each vertex.
// Extrude the three edges in the direction of a signed coordinate axis.
fn planes(t: Tri) -> [Plane; 4] {
    let n = normal(t);
    let axis = n.iter().position(|&x| x != 0).unwrap();
    let mut dir = [0; 3];
    dir[axis] = n[axis].signum();
    let mut out = [Plane::through(n, t[0]); 4];
    for i in 0..3 {
        let a = t[(i + 1) % 3];
        let b = t[(i + 2) % 3];
        out[i + 1] = Plane::through(cross(dir, sub(b, a)), a);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub xyz: P,
    pub d: i128,
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

impl Point {
    pub fn reduced(self) -> Self {
        assert_ne!(self.d, 0);
        let g = self.xyz.into_iter().fold(self.d, gcd) * self.d.signum();
        Self {
            xyz: self.xyz.map(|x| x / g),
            d: self.d / g,
        }
    }
    fn compare(&self, r: &Self) -> Ordering {
        self.xyz.map(|x| x * r.d).cmp(&r.xyz.map(|x| x * self.d))
    }
    pub fn rounded(self, units: [u32; 3]) -> [u32; 3] {
        std::array::from_fn(|i| super::nearest(super::xpoint(self.xyz[i], self.d), units[i]))
    }
}

fn solve(a: Plane, b: Plane, c: Plane) -> Option<Point> {
    let x = cross(b.n, c.n);
    let d = dot(a.n, x);
    if d == 0 {
        return None;
    }
    let y = cross(c.n, a.n);
    let z = cross(a.n, b.n);
    let xyz = std::array::from_fn(|i| a.h * x[i] + b.h * y[i] + c.h * z[i]);
    Some(Point { xyz, d }.reduced())
}

pub fn reference(a: Tri, b: Tri) -> (bool, Vec<(Point, [u32; 2])>) {
    let p = [planes(a), planes(b)].concat();
    let flat = b.iter().all(|&v| p[0].eval(Point { xyz: v, d: 1 }) == 0);
    let mut hits = Vec::new();
    for i in 0..8 {
        for j in i + 1..8 {
            for k in j + 1..8 {
                let Some(q) = solve(p[i], p[j], p[k]) else {
                    continue;
                };
                if p[0].eval(q) != 0 || p[4].eval(q) != 0 || p.iter().any(|&h| h.eval(q) < 0) {
                    continue;
                }
                let masks = [0usize, 4].map(|base| {
                    (0..3).fold(0u32, |m, r| m | ((p[base + r + 1].eval(q) > 0) as u32) << r)
                });
                hits.push((q, masks));
            }
        }
    }
    hits.sort_unstable_by(|a, b| a.0.compare(&b.0));
    hits.dedup();
    assert!(hits.len() <= if flat { 6 } else { 2 });
    (flat, hits)
}

// Independent signed base-2^16 expansion of a 3 by 3 determinant.
// Accumulate all six scalar triple products before propagating carries.
pub fn turn(t: [Point; 3], axis: usize) -> i32 {
    let mut total = [0i64; 24];
    let digit = |x: i128, i: usize| ((x.abs() >> (16 * i)) & 65535) as i64 * x.signum() as i64;
    for (i, j, sign) in [(1, 2, 1), (2, 1, -1)] {
        for r in 0..3 {
            let x = t[r].xyz[(axis + i) % 3];
            let y = t[(r + 1) % 3].xyz[(axis + j) % 3];
            let z = t[(r + 2) % 3].d;
            for a in 0..8 {
                for b in 0..8 {
                    let ab = sign * digit(x, a) * digit(y, b);
                    for c in 0..6 {
                        total[a + b + c] += ab * digit(z, c);
                    }
                }
            }
        }
    }
    for i in 0..23 {
        total[i + 1] += total[i] >> 16;
        total[i] &= 65535;
    }
    if total[23] < 0 {
        -1
    } else {
        i32::from(total != [0; 24])
    }
}
