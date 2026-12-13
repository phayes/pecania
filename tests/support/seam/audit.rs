//! Independent support planes and projected areas of the known difference.
//! The dyadic positions, products and accumulated areas fit exactly in f64.
use super::Shape;

const HALF: f64 = 27. / 16.;
const HEIGHT: f64 = 11. / 8.;
const DEPTH: f64 = 33. / 32.;
const SHOULDER: f64 = 5. / 32.;

pub(super) fn boundary(s: &Shape, radius: f32) -> (usize, f64) {
    let r = f64::from(radius);
    let mut areas = [0.; 5];
    let mut edges = 0;
    let mut shortest = f64::INFINITY;
    for face in &s.faces {
        let points = face.map(|i| s.xyz[i as usize].map(f64::from));
        let [p, q, t] = points;
        let normal = [0, 1, 2].map(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            (q[j] - p[j]) * (t[k] - p[k]) - (q[k] - p[k]) * (t[j] - p[j])
        });
        let in_plane = |z| points.iter().all(|v| v[2] == z);
        let (patch, twice) = if in_plane(0.) {
            // Count rim edges from their top incident triangle only.
            for i in 0..3 {
                let (a, b) = (points[i], points[(i + 1) % 3]);
                if (0..2).any(|k| {
                    a[k] == b[k] && a[k].abs() == r && a[1 - k].abs() <= r && b[1 - k].abs() <= r
                }) {
                    edges += 1;
                    shortest = shortest.min((a[0] - b[0]).abs() + (a[1] - b[1]).abs());
                }
            }
            (0, normal[2])
        } else if in_plane(-HEIGHT) {
            (1, -normal[2])
        } else if in_plane(-DEPTH) {
            (2, normal[2])
        } else {
            let mut side = None;
            for i in [0, 1] {
                for sign in [-1., 1.] {
                    if points.iter().all(|v| v[i] == sign * HALF) {
                        side = Some((3, sign * normal[i]));
                    }
                    // B stays straight below the shoulder. Above it the
                    // permitted waist has a linear side profile.
                    if points
                        .iter()
                        .all(|v| v[i] == sign && (r == 1. || v[2] <= -SHOULDER))
                        || points.iter().all(|v| {
                            v[2] >= -SHOULDER
                                && v[2] <= 0.
                                && (sign * v[i] - r) * SHOULDER == (r - 1.) * v[2]
                        })
                    {
                        side = Some((4, -sign * normal[i]));
                    }
                }
            }
            side.unwrap_or_else(|| panic!("off the pocket surface: {points:?}"))
        };
        assert!(twice > 0., "wrong winding on {points:?}");
        areas[patch] += twice * 0.5;
    }
    assert_eq!(
        areas,
        [
            4. * (HALF * HALF - r * r),
            4. * HALF * HALF,
            4.,
            8. * HALF * HEIGHT,
            4. * (2. * (DEPTH - SHOULDER) + (1. + r) * SHOULDER)
        ]
    );
    assert!(edges >= 4 && shortest > 0.);
    (edges, shortest)
}

// Count each undirected edge once on these closed meshes. Quality is
// 4 sqrt(3) area / sum(edge^2), equal to one for an equilateral triangle.
// These diagnostics run after stopping the timer.
pub(super) fn quality(m: &Shape, n: i32) -> (usize, f64, f64) {
    let mut small = 0;
    let mut shortest = f64::INFINITY;
    let mut worst = f64::INFINITY;
    for f in &m.faces {
        let delta: [[_; 3]; 3] = std::array::from_fn(|i| {
            let a = m.xyz[f[i] as usize];
            let b = m.xyz[f[(i + 1) % 3] as usize];
            std::array::from_fn(|j| f64::from(b[j]) - f64::from(a[j]))
        });
        let square = |v: [f64; 3]| v.into_iter().map(|x| x * x).sum::<f64>();
        let d2 = delta.map(square);
        for i in 0..3 {
            if f[i] < f[(i + 1) % 3] {
                small += usize::from(d2[i] <= (0.5 / f64::from(n)).powi(2));
            }
            shortest = shortest.min(d2[i]);
        }
        let [a, b, _] = delta;
        let cross = std::array::from_fn(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            a[j] * b[k] - a[k] * b[j]
        });
        worst = worst.min((12. * square(cross)).sqrt() / d2.iter().sum::<f64>());
    }
    (small, shortest.sqrt(), worst)
}
