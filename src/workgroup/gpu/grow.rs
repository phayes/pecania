//! Enlarge separate pieces of a simplified group to make up for the surface area that it lost.
use std::collections::HashMap;

// Largest factor by which one step may stretch a piece along any axis. Beyond this, rounding
// errors in a nearly flat piece would become visible.
const MOST_STRETCH: f64 = 64.;
// Halvings of the search range for the distance. Leaves an error of about one part in 10⁷.
const HALVINGS: u32 = 24;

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
}

/// Grows the separate pieces of `triangles` until the surface has `target` area or some vertex
/// has moved by `limit`. Changes nothing if the area is already large enough. Triangles that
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
    if area >= target || limit <= 0. {
        return growth;
    }
    let pieces = pieces(surface, triangles);
    let loose: f64 = pieces.iter().map(|piece| piece.area(0.)).sum();
    let wanted = target - (area - loose);

    // A corner can move along both the long axis and across it, each by at most the distance.
    let widest = pieces
        .iter()
        .flat_map(|piece| piece.reach)
        .fold(0., f64::max);
    let mut most = (limit / std::f64::consts::SQRT_2).min(MOST_STRETCH * widest);
    let total = |distance: f64| -> f64 { pieces.iter().map(|piece| piece.area(distance)).sum() };
    let mut least = 0.;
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

    for piece in &pieces {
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
