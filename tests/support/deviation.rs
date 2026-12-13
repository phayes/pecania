//! Sampled point-to-surface and scalar errors, independent of endpoint scores.
//! Both surfaces use original vertex IDs and fixed endpoint positions.
use super::decimate::{Faces, Vertex};

#[path = "closest.rs"]
mod closest;
use closest::{Point, Triangle, dot};

#[derive(Clone, Copy)]
struct SampleFace {
    triangle: Triangle,
    scalar: Point,
}

fn triangles(vertices: &[Vertex], faces: &Faces) -> Vec<SampleFace> {
    assert!(!faces.is_empty());
    faces
        .values()
        .map(|f| {
            let points = f.tri.map(|v| vertices[v as usize].position.map(f64::from));
            let scalar = f.tri.map(|v| f64::from(vertices[v as usize].scalar));
            SampleFace {
                triangle: Triangle::new(points).unwrap(),
                scalar,
            }
        })
        .collect()
}

impl SampleFace {
    fn closest(&self, p: Point) -> (f64, f64) {
        let hit = self.triangle.closest(p);
        (hit.squared, dot(self.scalar, hit.barycentric))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Error {
    pub rms: f64,
    pub max: f64,
    pub scalar_rms: f64,
}

// Build one sampling pattern in barycentric coordinates. Each level
// quarters every source triangle at its edge midpoints. Zero weights
// contribute only to sampled maxima.
fn stencil(depth: u32) -> Vec<(Point, f64)> {
    let mut cells = vec![[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]];
    for _ in 0..depth {
        let mid = |a: Point, b: Point| [0, 1, 2].map(|k| (a[k] + b[k]) * 0.5);
        cells = cells
            .into_iter()
            .flat_map(|[a, b, c]| {
                let (x, y, z) = (mid(a, b), mid(b, c), mid(c, a));
                [[a, x, z], [x, b, y], [z, y, c], [x, y, z]]
            })
            .collect();
    }
    let mut pattern = Vec::new();
    let weight = 1. / (3. * cells.len() as f64);
    for cell in cells {
        let at = |bary| [0, 1, 2].map(|k| dot(cell.map(|v| v[k]), bary));
        for i in 0..3 {
            let mut bary = [1. / 6.; 3];
            bary[i] = 2. / 3.;
            pattern.push((at(bary), weight));
            pattern.push((cell[i], 0.));
            let mut midpoint = [0.5; 3];
            midpoint[i] = 0.;
            pattern.push((at(midpoint), 0.));
        }
        pattern.push((at([1. / 3.; 3]), 0.));
    }
    pattern
}

/// One direction. Area-weighted three-point quadrature for the mean
/// squares. Also sample vertices, edge midpoints and centroids for maxima.
pub fn measure(vertices: &[Vertex], source: &Faces, target: &Faces, depth: u32) -> Error {
    let pattern = stencil(depth);
    let target = triangles(vertices, target);
    let mut total = 0.;
    let mut distance = 0.;
    let mut scalar = 0.;
    let mut worst = 0f64;
    for t in triangles(vertices, source) {
        for &(bary, portion) in &pattern {
            let weight = t.triangle.area2 * 0.5 * portion;
            let p = t.triangle.at(bary);
            // BTreeMap visits original face IDs in increasing order.
            let (d2, value) = target
                .iter()
                .map(|f| f.closest(p))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            worst = worst.max(d2);
            distance += weight * d2;
            scalar += weight * (value - dot(t.scalar, bary)).powi(2);
            total += weight;
        }
    }
    let result = Error {
        rms: (distance / total).sqrt(),
        max: worst.sqrt(),
        scalar_rms: (scalar / total).sqrt(),
    };
    assert!(result.rms.is_finite() && result.max.is_finite() && result.scalar_rms.is_finite());
    result
}

#[test]
fn projection_interpolates_at_faces_edges_and_vertices() {
    use super::Surface;
    let mut s = Surface::new(&[[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]], &[[0, 1, 2]]);
    s.vertices[1].scalar = 2.;
    s.vertices[2].scalar = 4.;
    let t = triangles(&s.vertices, &s.faces)[0];
    assert_eq!(t.closest([0.5, 0.5, 1.]), (1., 1.5));
    assert_eq!(t.closest([2., 2., 1.]), (3., 3.));
    assert_eq!(t.closest([-2., 3., 0.]), (5., 4.));
}

#[test]
fn directed_error_uses_area_and_separates_attribute_from_distance() {
    use super::Surface;
    // The second triangle has three times the area of the first.
    // Its target is two units below. Only the first has a scalar error.
    let mut s = Surface::new(
        &[
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [4., 0., 2.],
            [7., 0., 2.],
            [4., 1., 2.],
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [4., 0., 0.],
            [7., 0., 0.],
            [4., 1., 0.],
        ],
        &[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
    );
    s.vertices[7].scalar = 1.;
    let mut a = s.faces;
    let b = a.split_off(&2);
    for depth in 0..=3 {
        let check = measure(&s.vertices, &a, &b, depth);
        assert!((check.rms.powi(2) - 3.).abs() < 1e-12);
        assert!((check.max - 2.).abs() < 1e-12);
        // Mean x² is 1/6 on the first triangle, zero on the other.
        assert!((check.scalar_rms.powi(2) - 1. / 24.).abs() < 1e-12);
    }
    let mut subset = a.clone();
    subset.remove(&1);
    assert!(measure(&s.vertices, &subset, &a, 1).max < 1e-12);
    assert!(measure(&s.vertices, &a, &subset, 1).max > 6.);
}
