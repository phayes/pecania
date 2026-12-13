//! Independent double-precision distance reference for well-scaled f32 fixtures.
//! Project to the supporting plane. Outside the face, minimize over all sides.
pub type Point = [f64; 3];

pub fn minus(a: Point, b: Point) -> Point {
    [0, 1, 2].map(|i| a[i] - b[i])
}

pub fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Point, b: Point) -> Point {
    [0, 1, 2].map(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j] * b[k] - a[k] * b[j]
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    points: [Point; 3],
    normal: Point,
    pub area2: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Hit {
    pub barycentric: Point,
    pub squared: f64,
}

impl Triangle {
    pub fn new(points: [Point; 3]) -> Option<Self> {
        let [a, b, c] = points;
        let normal = cross(minus(b, a), minus(c, a));
        let area2 = dot(normal, normal).sqrt();
        (area2.is_finite() && area2 > 0.).then_some(Self {
            points,
            normal,
            area2,
        })
    }

    pub fn at(&self, bary: Point) -> Point {
        // Anchor at the most heavily weighted vertex. This keeps constant
        // coordinates exact even if the weights sum to 1 + one ulp.
        let i = (0..3).max_by(|&i, &j| bary[i].total_cmp(&bary[j])).unwrap();
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let a = self.points[i];
        let ab = minus(self.points[j], a);
        let ac = minus(self.points[k], a);
        [0, 1, 2].map(|axis| a[axis] + (ab[axis] * bary[j] + ac[axis] * bary[k]))
    }

    pub fn closest(&self, p: Point) -> Hit {
        let [a, b, c] = self.points;
        let n = self.normal;
        let inv = 1. / dot(n, n);
        let ap = minus(p, a);
        let u = dot(cross(ap, minus(c, a)), n) * inv;
        let v = dot(cross(minus(b, a), ap), n) * inv;
        let evaluate = |barycentric| {
            let d = minus(p, self.at(barycentric));
            Hit {
                squared: dot(d, d),
                barycentric,
            }
        };
        if u >= 0. && v >= 0. && u + v <= 1. {
            return evaluate([1. - u - v, u, v]);
        }
        let mut best = Hit {
            squared: f64::INFINITY,
            barycentric: [0.; 3],
        };
        for i in 0..3 {
            let j = (i + 1) % 3;
            let ab = minus(self.points[j], self.points[i]);
            let t = (dot(minus(p, self.points[i]), ab) / dot(ab, ab)).clamp(0., 1.);
            let mut bary = [0.; 3];
            bary[i] = 1. - t;
            bary[j] = t;
            let hit = evaluate(bary);
            if hit.squared < best.squared {
                best = hit;
            }
        }
        best
    }
}
