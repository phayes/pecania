//! Enlarge separate pieces of a simplified group to make up for the surface area that it lost.
use std::collections::HashMap;

// Largest factor by which one step may stretch a piece along any axis. Beyond this, rounding
// errors in a nearly flat piece would become visible.
const MOST_STRETCH: f64 = 64.;
// Halvings of the search range for the distance. Leaves an error of about one part in 10⁶.
const HALVINGS: u32 = 20;
// Share of the target area that may be missing without growing anything. The target comes from
// single-precision sums, so rounding alone can leave a small gap.
const TOLERANCE: f64 = 1e-4;
// Largest coordinate that the level builder accepts, 2³⁰.
const MOST_COORDINATE: f64 = 1073741824.;

/// The surface that replaces a group.
pub(super) struct Surface<'a> {
    pub positions: &'a [[f32; 4]],
    /// A position ID per vertex. Vertices on both sides of a seam share one.
    pub places: &'a [u32],
    /// Whether each vertex must stay where it is.
    pub fixed: &'a dyn Fn(u32) -> bool,
}

/// A vertex to add to the mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct GrownVertex {
    /// The vertex it replaces.
    pub from: u32,
    pub position: [f32; 3],
}

#[derive(Debug, Default)]
pub(super) struct Growth {
    /// New vertices. The triangles refer to them by number, continuing after the existing ones.
    pub vertices: Vec<GrownVertex>,
    /// The farthest distance between a new vertex and the one it replaces.
    pub moved: f32,
}

// A connected part of the surface with none of its vertices fixed.
struct Piece {
    triangles: Vec<u32>,
    center: [f64; 3],
    // Unit vectors, longest extent first.
    axes: [[f64; 3]; 3],
    // Farthest vertex from the center along the first axis, and farthest from that axis.
    reach: [f64; 2],
    // Double-area normals of the triangles in the frame of `axes`, stored as the squared parts
    // along the first axis and across it.
    normals: Vec<[f64; 2]>,
}

impl Piece {
    // Factors along and across the long axis that move the sides outward by about `distance`.
    fn stretch(&self, distance: f64) -> [f64; 2] {
        self.reach
            .map(|reach| (1. + distance / reach).min(MOST_STRETCH))
    }

    fn area(&self, distance: f64) -> f64 {
        let [long, cross] = self.stretch(distance);
        let [a, b] = [(cross * cross).powi(2), (long * cross).powi(2)];
        let double: f64 = self
            .normals
            .iter()
            .map(|[x, y]| (a * x + b * y).sqrt())
            .sum();
        double / 2.
    }

    // Whether every coordinate stays small enough for the next level, with room for rounding.
    fn fits(&self, distance: f64) -> bool {
        let [long, cross] = self.stretch(distance);
        let reach = (long * self.reach[0]).hypot(cross * self.reach[1]);
        let most = MOST_COORDINATE * (1. - f64::from(f32::EPSILON));
        self.center.iter().all(|x| x.abs() + reach <= most)
    }
}

/// Grows the separate pieces of `triangles` until the surface has `target` area or some vertex
/// has moved by `limit`. Changes nothing if less than 0.01% is missing. Triangles that
/// grow get new vertices, numbered from `next`.
pub(super) fn grow(
    surface: &Surface<'_>,
    triangles: &mut [[u32; 3]],
    target: f64,
    limit: f64,
    next: u32,
) -> Growth {
    let mut growth = Growth::default();
    let area: f64 = triangles
        .iter()
        .map(|&v| length(normal(surface, v)) / 2.)
        .sum();
    if area >= target * (1. - TOLERANCE) || limit <= 0. {
        return growth;
    }
    let pieces = pieces(surface, triangles);
    let loose: f64 = pieces.iter().map(|piece| piece.area(0.)).sum();
    let wanted = target - (area - loose);

    // A corner can move along both the long axis and across it, each by at most the distance.
    let reaches = pieces.iter().flat_map(|piece| piece.reach);
    let widest = reaches.clone().fold(0., f64::max);
    let narrowest = reaches.fold(f64::INFINITY, f64::min);
    let longest = (limit / std::f64::consts::SQRT_2).min(MOST_STRETCH * widest);
    let total = |distance: f64| -> f64 { pieces.iter().map(|piece| piece.area(distance)).sum() };

    // Start small, since one wide piece can make the longest distance far too coarse a range.
    let (mut least, mut most) = (0., longest.min(narrowest / 16.));
    while most < longest && total(most) < wanted {
        least = most;
        most = longest.min(2. * most);
    }
    if total(most) > wanted {
        for _ in 0..HALVINGS {
            let middle = (least + most) / 2.;
            if total(middle) < wanted {
                least = middle;
            } else {
                most = middle;
            }
        }
    }

    for piece in pieces.iter().filter(|piece| piece.fits(most)) {
        let stretch = piece.stretch(most);
        let mut added = HashMap::new();
        for &t in &piece.triangles {
            for v in &mut triangles[t as usize] {
                *v = *added.entry(*v).or_insert_with(|| {
                    let old = point(surface, *v);
                    let position = stretched(piece, old, stretch);
                    let apart = length(minus(position.map(f64::from), old));
                    growth.moved = growth.moved.max((apart as f32).next_up());
                    growth.vertices.push(GrownVertex { from: *v, position });
                    next + growth.vertices.len() as u32 - 1
                });
            }
        }
    }
    growth
}

fn stretched(piece: &Piece, p: [f64; 3], [long, cross]: [f64; 2]) -> [f32; 3] {
    let from = minus(p, piece.center);
    let mut moved = p;
    for (axis, factor) in piece.axes.iter().zip([long, cross, cross]) {
        let along = dot(from, *axis) * (factor - 1.);
        for k in 0..3 {
            moved[k] += along * axis[k];
        }
    }
    moved.map(|x| x as f32)
}

// Find the connected pieces that have area and no fixed vertex, in triangle order.
fn pieces(surface: &Surface<'_>, triangles: &[[u32; 3]]) -> Vec<Piece> {
    // Join the triangles at each position.
    let mut parents: Vec<u32> = (0..triangles.len() as u32).collect();
    let mut owners = HashMap::new();
    for (t, corners) in (0..).zip(triangles) {
        for &v in corners {
            let owner = *owners.entry(surface.places[v as usize]).or_insert(t);
            let (a, b) = (root(&mut parents, t), root(&mut parents, owner));
            parents[a.max(b) as usize] = a.min(b);
        }
    }

    let mut numbers = HashMap::new();
    let mut members: Vec<Vec<u32>> = Vec::new();
    for t in 0..triangles.len() as u32 {
        let first = root(&mut parents, t);
        let piece = *numbers.entry(first).or_insert_with(|| {
            members.push(Vec::new());
            members.len() - 1
        });
        members[piece].push(t);
    }
    let loose = |piece: &Vec<u32>| {
        let mut corners = piece.iter().flat_map(|&t| triangles[t as usize]);
        !corners.any(|v| (surface.fixed)(v))
    };
    let pieces = members.into_iter().filter(loose);
    pieces
        .filter_map(|piece| measure(surface, triangles, piece))
        .collect()
}

fn root(parents: &mut [u32], mut at: u32) -> u32 {
    while parents[at as usize] != at {
        parents[at as usize] = parents[parents[at as usize] as usize];
        at = parents[at as usize];
    }
    at
}

// Fit axes to the surface of a piece. Returns `None` if it has no area.
fn measure(surface: &Surface<'_>, triangles: &[[u32; 3]], members: Vec<u32>) -> Option<Piece> {
    let rows: Vec<_> = members.iter().map(|&t| triangles[t as usize]).collect();
    let normals: Vec<_> = rows.iter().map(|&v| normal(surface, v)).collect();

    // Center of the area, and the spread of the area around it.
    let origin = point(surface, rows[0][0]);
    let (mut total, mut center) = (0., [0.; 3]);
    for (v, n) in rows.iter().zip(&normals) {
        let area = length(*n);
        total += area;
        for p in v.map(|v| minus(point(surface, v), origin)) {
            for k in 0..3 {
                center[k] += area * p[k] / 3.;
            }
        }
    }
    if total <= 0. {
        return None;
    }
    let center = [0, 1, 2].map(|k| origin[k] + center[k] / total);
    let mut spread = [[0.; 3]; 3];
    for (v, n) in rows.iter().zip(&normals) {
        let corners = v.map(|v| minus(point(surface, v), center));
        let sum = [0, 1, 2].map(|k| corners.iter().map(|p| p[k]).sum::<f64>());
        for (i, row) in spread.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                let own: f64 = corners.iter().map(|p| p[i] * p[j]).sum();
                *value += length(*n) / total * (own + sum[i] * sum[j]);
            }
        }
    }
    let axes = axes(spread);

    let mut reach = [0f64; 2];
    for p in rows
        .as_flattened()
        .iter()
        .map(|&v| minus(point(surface, v), center))
    {
        let [x, y, z] = axes.map(|axis| dot(p, axis));
        reach = [reach[0].max(x.abs()), reach[1].max(y.hypot(z))];
    }
    let normals = normals
        .iter()
        .map(|&n| {
            let [x, y, z] = axes.map(|axis| dot(n, axis));
            [x * x, y * y + z * z]
        })
        .collect();
    reach.iter().all(|&reach| reach > 0.).then_some(Piece {
        triangles: members,
        center,
        axes,
        reach,
        normals,
    })
}

// Eigenvectors of a symmetric matrix, largest eigenvalue first, by Jacobi rotations.
fn axes(mut m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut axes = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if m[p][q] == 0. {
                continue;
            }
            let angle = (2. * m[p][q]).atan2(m[p][p] - m[q][q]) / 2.;
            let (s, c) = angle.sin_cos();
            // Rotate rows p and q, then columns p and q.
            for k in 0..3 {
                let (a, b) = (m[p][k], m[q][k]);
                (m[p][k], m[q][k]) = (c * a + s * b, c * b - s * a);
                let (a, b) = (axes[p][k], axes[q][k]);
                (axes[p][k], axes[q][k]) = (c * a + s * b, c * b - s * a);
            }
            for row in &mut m {
                let (a, b) = (row[p], row[q]);
                (row[p], row[q]) = (c * a + s * b, c * b - s * a);
            }
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| m[b][b].total_cmp(&m[a][a]));
    order.map(|k| axes[k])
}

fn point(surface: &Surface<'_>, v: u32) -> [f64; 3] {
    let [x, y, z, _] = surface.positions[v as usize];
    [x, y, z].map(f64::from)
}

// Perpendicular to the triangle, with twice its area as length.
fn normal(surface: &Surface<'_>, corners: [u32; 3]) -> [f64; 3] {
    let [a, b, c] = corners.map(|v| point(surface, v));
    let (u, v) = (minus(b, a), minus(c, a));
    [(1, 2), (2, 0), (0, 1)].map(|(i, j)| u[i] * v[j] - u[j] * v[i])
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| a[k] - b[k])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default)]
    struct Mesh {
        positions: Vec<[f32; 4]>,
        places: Vec<u32>,
        triangles: Vec<[u32; 3]>,
    }

    impl Mesh {
        // A closed box with half extents `half`, turned around two axes by `angle`.
        fn with_box(mut self, center: [f32; 3], half: [f32; 3], angle: f32) -> Self {
            let (s, c) = angle.sin_cos();
            let first = self.positions.len() as u32;
            for corner in 0..8 {
                let [x, y, z] = [0, 1, 2].map(|k| [-half[k], half[k]][corner >> k & 1]);
                let (x, y) = (c * x - s * y, s * x + c * y);
                let (y, z) = (c * y - s * z, s * y + c * z);
                self.positions
                    .push([center[0] + x, center[1] + y, center[2] + z, 7.]);
                self.places.push(first + corner as u32);
            }
            for [a, b, c, d] in [
                [0, 2, 3, 1],
                [4, 5, 7, 6],
                [0, 1, 5, 4],
                [2, 6, 7, 3],
                [0, 4, 6, 2],
                [1, 3, 7, 5],
            ] {
                let [a, b, c, d] = [a, b, c, d].map(|v| first + v);
                self.triangles.extend([[a, b, c], [a, c, d]]);
            }
            self
        }

        // A flat rectangle in the xy plane.
        fn with_rectangle(mut self, [x, y]: [f32; 2]) -> Self {
            let first = self.positions.len() as u32;
            for [x, y] in [[-x, -y], [x, -y], [x, y], [-x, y]] {
                self.places.push(self.positions.len() as u32);
                self.positions.push([x, y, 0., 0.]);
            }
            self.triangles
                .extend([[0, 1, 2], [0, 2, 3]].map(|v| v.map(|v| first + v)));
            self
        }

        // Grows the mesh and adds the new vertices to it.
        fn grow(&mut self, target: f64, limit: f64, fixed: &[u32]) -> Growth {
            let surface = Surface {
                positions: &self.positions,
                places: &self.places,
                fixed: &|v| fixed.contains(&v),
            };
            let next = self.positions.len() as u32;
            let growth = grow(&surface, &mut self.triangles, target, limit, next);
            for vertex in &growth.vertices {
                let [x, y, z] = vertex.position;
                self.positions.push([x, y, z, 7.]);
            }
            growth
        }

        fn normals(&self) -> Vec<[f64; 3]> {
            let corner = |v: u32| self.positions[v as usize].map(f64::from);
            let turned = |v: &[u32; 3]| {
                let [a, b, c] = v.map(corner);
                let [ux, uy, uz] = [0, 1, 2].map(|k| b[k] - a[k]);
                let [vx, vy, vz] = [0, 1, 2].map(|k| c[k] - a[k]);
                [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx]
            };
            self.triangles.iter().map(turned).collect()
        }

        fn area(&self) -> f64 {
            let double: f64 = self
                .normals()
                .iter()
                .map(|n| (n[0].powi(2) + n[1].powi(2) + n[2].powi(2)).sqrt())
                .sum();
            double / 2.
        }

        // How far the growth moved each vertex.
        fn distances(&self, growth: &Growth) -> Vec<f64> {
            let moved = |vertex: &GrownVertex| {
                let old = self.positions[vertex.from as usize];
                let squared =
                    |k: usize| (f64::from(vertex.position[k]) - f64::from(old[k])).powi(2);
                (squared(0) + squared(1) + squared(2)).sqrt()
            };
            growth.vertices.iter().map(moved).collect()
        }
    }

    // Moving the sides out by 1 turns the 8 by 2 rectangle into one of 10 by 4.
    #[test]
    fn sides_of_a_rectangle_move_by_one_distance() {
        let mut mesh = Mesh::default().with_rectangle([4., 1.]);
        let growth = mesh.grow(40., f64::INFINITY, &[]);
        assert_eq!(growth.vertices.len(), 4);
        for vertex in &growth.vertices {
            let old = mesh.positions[vertex.from as usize];
            let [x, y, z] = vertex.position;
            let expected = [5. * old[0].signum(), 2. * old[1].signum()];
            assert!((x - expected[0]).abs() < 1e-5 && (y - expected[1]).abs() < 1e-5);
            assert_eq!(z, 0.);
        }
        assert!((f64::from(growth.moved) - 2f64.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn pieces_reach_the_wanted_area_without_turning_over() {
        // A needle, a small block and a thin plate at different angles.
        let old = Mesh::default()
            .with_box([3., 0., 0.], [10., 0.5, 0.5], 0.4)
            .with_box([-30., 9., 2.], [1., 1.2, 0.8], 1.1)
            .with_box([5., 40., 1.], [4., 3., 0.001], 2.3);
        for factor in [1.01, 1.5, 6.] {
            let mut new = old.clone();
            let growth = new.grow(factor * old.area(), f64::INFINITY, &[]);
            assert_eq!(growth.vertices.len(), 24);
            let found = new.area() / old.area();
            assert!((found - factor).abs() < 1e-4, "{found}, not {factor}");
            for (a, b) in old.normals().iter().zip(new.normals()) {
                assert!(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] > 0.);
            }
            let farthest = new.distances(&growth).into_iter().fold(0., f64::max);
            let reported = f64::from(growth.moved);
            assert!(farthest <= reported && reported < 1.0001 * farthest);
        }
    }

    // The corners of an upright box move the full limit, along the box and across it.
    #[test]
    fn no_vertex_moves_beyond_the_limit() {
        let mut mesh = Mesh::default()
            .with_box([0.; 3], [10., 1., 1.], 0.)
            .with_box([0., 9., 0.], [2., 0.1, 0.1], 0.7);
        let before = mesh.area();
        let growth = mesh.grow(1e6, 0.25, &[]);
        let distances = mesh.distances(&growth);
        assert!(distances.iter().all(|&d| d < 0.25 + 1e-5));
        let first = growth
            .vertices
            .iter()
            .zip(&distances)
            .filter(|(v, _)| v.from < 8);
        assert!(first.clone().count() == 8 && first.clone().all(|(_, d)| *d > 0.249));
        // Moving the sides by 0.25 / √2 gives 1.17 times the area.
        assert!(mesh.area() > 1.16 * before);
    }

    #[test]
    fn a_piece_with_a_fixed_vertex_keeps_its_place() {
        let mut mesh = Mesh::default()
            .with_box([0.; 3], [3., 1., 1.], 0.2)
            .with_box([9., 0., 0.], [3., 1., 1.], 0.9);
        let old = mesh.clone();
        let growth = mesh.grow(1.5 * old.area(), f64::INFINITY, &[5]);
        assert_eq!(mesh.triangles[..12], old.triangles[..12]);
        assert!(growth.vertices.iter().all(|v| (8..16).contains(&v.from)));
        // The other one makes up for all of the missing area.
        assert!((mesh.area() / old.area() - 1.5).abs() < 1e-4);
    }

    #[test]
    fn both_sides_of_a_seam_move_together() {
        // Give every triangle vertices of its own.
        let smooth = Mesh::default().with_box([1., 2., 3.], [5., 1., 0.4], 0.6);
        let mut split = Mesh::default();
        for (t, corners) in (0..).zip(&smooth.triangles) {
            for &v in corners {
                split.positions.push(smooth.positions[v as usize]);
                split.places.push(v);
            }
            split.triangles.push([3 * t, 3 * t + 1, 3 * t + 2]);
        }
        let growth = split.grow(2. * smooth.area(), f64::INFINITY, &[]);
        assert_eq!(growth.vertices.len(), 36);
        let mut seen = HashMap::new();
        for vertex in &growth.vertices {
            let place = split.places[vertex.from as usize];
            let position = vertex.position.map(f32::to_bits);
            assert_eq!(*seen.entry(place).or_insert(position), position);
        }
        assert_eq!(seen.len(), 8);
        assert!((split.area() / smooth.area() - 2.).abs() < 1e-4);
    }

    // A long blade allows huge distances, but the leaves need a tiny one.
    #[test]
    fn a_wide_piece_does_not_spoil_the_search() {
        let mut mesh = Mesh::default().with_rectangle([1000., 0.0005]);
        for _ in 0..100 {
            mesh = mesh.with_rectangle([0.005, 0.005]);
        }
        let old = mesh.area();
        mesh.grow(1.005 * old, f64::INFINITY, &[]);
        let found = mesh.area() / old;
        assert!((found - 1.005).abs() < 1e-4, "{found}");
    }

    // The target is out of reach. The sliver must not turn into a huge triangle.
    #[test]
    fn a_sliver_grows_by_a_bounded_factor() {
        let mut mesh = Mesh::default().with_rectangle([1., 1e-6]);
        mesh.grow(1e9, f64::INFINITY, &[]);
        let far = mesh.positions[4..].iter().flat_map(|p| p[..3].to_vec());
        let far = far.fold(0f32, |most, x| most.max(x.abs()));
        assert!(far <= 64.001, "{far}");
    }

    #[test]
    fn nothing_changes_without_need_or_room() {
        let old = Mesh::default().with_box([0.; 3], [3., 1., 1.], 0.2);
        let line = Mesh::default().with_rectangle([4., 0.]);
        let point = Mesh::default().with_rectangle([0., 0.]);
        let huge = Mesh::default().with_box([1.07e9, 0., 0.], [3e6, 1e6, 1e6], 0.);
        for (mesh, target, limit) in [
            (&old, 0.999 * old.area(), f64::INFINITY),
            // Rounding alone can cause a gap this small.
            (&old, 1.000_01 * old.area(), f64::INFINITY),
            (&old, 0., 1.),
            (&old, 2. * old.area(), 0.),
            (&line, 1., f64::INFINITY),
            (&point, 1., f64::INFINITY),
            // Growing would move a corner beyond the largest coordinate allowed.
            (&huge, 9. * huge.area(), f64::INFINITY),
        ] {
            let mut new = mesh.clone();
            let growth = new.grow(target, limit, &[]);
            assert!(growth.vertices.is_empty() && growth.moved == 0.);
            assert_eq!(new.triangles, mesh.triangles);
        }
        // With room, the same shape does grow.
        let mut near = Mesh::default().with_box([0.; 3], [3e6, 1e6, 1e6], 0.);
        assert_eq!(
            near.grow(9. * huge.area(), f64::INFINITY, &[])
                .vertices
                .len(),
            8
        );
    }
}
