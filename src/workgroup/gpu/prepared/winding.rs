//! Compute winding numbers on the GPU to identify points inside a closed mesh.
use super::{DEFAULT_LANES, Input, PreparedSurface, ReportPass, SetupError, Stage, input, params};
use crate::workgroup::{PointJob, PointWinding};

impl PreparedSurface {
    /// Creates a pass that writes one [`PointWinding`] for each of the first `count` [`PointJob`]
    /// rows in `jobs`. A nonzero winding means the point is [inside](PointWinding::is_inside). The
    /// pass uses the search index if available and scans every triangle otherwise.
    ///
    /// The mesh must be closed. Each edge needs a matching edge running in the opposite direction.
    /// The pass does not check this, so results for open meshes are unreliable. Closed surfaces can
    /// overlap or nest. To make a cavity, orient its triangles opposite to the outer surface.
    ///
    /// Use the mesh's current nonzero epoch and finite coordinates within ±2^30. The pass ignores
    /// each job's distance limit, so you can reuse the same buffer for [`nearest`](Self::nearest).
    /// With default device limits, one pass accepts up to 4,194,240 points. Buffer or device limit
    /// errors return [`SetupError`]. Check each result's status for query errors.
    ///
    /// Rounding can change the answer within about a millionth of the distance from the point to
    /// the farthest corner of the nearest triangle. A point on the surface can count as inside or
    /// outside. On an edge or corner, the count can differ from the counts on both sides.
    ///
    /// Preparation skips triangles with three distinct corners on a straight line. A point almost
    /// directly below one of these triangles can get the wrong count, even far from the mesh.
    pub fn winding(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<PointWinding>, SetupError> {
        self.winding_with(jobs, count, !self.build.is_empty())
    }

    /// Returns a pass that tests every triangle, even when an index is available. It has the same
    /// requirements and gives the same counts as [`winding`](Self::winding).
    pub fn winding_scan(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<PointWinding>, SetupError> {
        self.winding_with(jobs, count, false)
    }

    fn winding_with(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        indexed: bool,
    ) -> Result<ReportPass<PointWinding>, SetupError> {
        let mode = params(&self.defaults.device, &[u32::from(indexed), count]);
        let bytes = u64::from(count.max(1)) * PointJob::BYTES as u64;
        Stage::Winding.kernel(&self.defaults)?.bind_rows(
            count,
            u64::from(count.div_ceil(DEFAULT_LANES)),
            [
                input("descriptors", self.descriptors()),
                input("triangles", self.triangles()),
                input("BVH nodes", self.nodes()),
                Input::bound("point jobs", jobs, bytes),
                input("query parameters", &mode),
            ],
            None,
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workgroup::{
        QueryStatus,
        gpu::{
            Preparation,
            testing::{
                Face, Gpu, device, indexed_surface, prepared_surface, read, scramble, upload,
            },
        },
    };

    type Mesh = (Vec<[f32; 4]>, Vec<Face>);

    fn add(scene: &mut Mesh, (points, faces): Mesh) {
        let first = scene.0.len() as u32;
        scene.0.extend(points);
        let shifted = faces.iter().map(|face| face.map(|v| v + first));
        scene.1.extend(shifted);
    }

    fn reversed((points, faces): Mesh) -> Mesh {
        (points, faces.iter().map(|&[a, b, c]| [a, c, b]).collect())
    }

    /// Builds an outward-facing torus around the z axis. `ring` counts subdivisions around the
    /// central hole and `tube` counts subdivisions around the tube's cross section.
    fn torus(center: [f32; 3], radii: [f32; 2], ring: u32, tube: u32) -> Mesh {
        let angle = |i: u32, n: u32| (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
        let points = (0..ring * tube).map(|v| {
            let ((s, c), (up, out)) = (angle(v / tube, ring), angle(v % tube, tube));
            let r = radii[0] + radii[1] * out;
            let [x, y, z] = center;
            [x + r * c, y + r * s, z + radii[1] * up, 0.]
        });
        let faces = (0..ring * tube).flat_map(|v| {
            let (i, j) = (v / tube, v % tube);
            let at = |i: u32, j: u32| i % ring * tube + j % tube;
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            [[a, b, c], [a, c, d]]
        });
        (points.collect(), faces.collect())
    }

    /// Divides each face of a cube into an `n` by `n` grid and splits each square into two
    /// outward-facing triangles.
    fn cube(low: [f32; 3], size: f32, n: u32) -> Mesh {
        let mut mesh = Mesh::default();
        for side in 0..6 {
            let axis = side % 3;
            let row = n + 1;
            let points = (0..row * row).map(|v| {
                let mut p = [0.; 4];
                let place = |k: usize, i: u32| low[k] + size * (i as f32 / n as f32);
                p[axis] = place(axis, n * (side as u32 / 3));
                p[(axis + 1) % 3] = place((axis + 1) % 3, v % row);
                p[(axis + 2) % 3] = place((axis + 2) % 3, v / row);
                p
            });
            let faces = (0..n * n).flat_map(|q| {
                let v = q % n + q / n * row;
                [[v, v + 1, v + row + 1], [v, v + row + 1, v + row]]
            });
            let part = (points.collect(), faces.collect());
            add(&mut mesh, if side < 3 { reversed(part) } else { part });
        }
        mesh
    }

    /// Computes the winding independently of the GPU ray test. Each triangle contributes the
    /// fraction of a full sphere it covers as seen from `p`, with a sign determined by its
    /// orientation.
    fn turns((points, faces): &Mesh, p: [f32; 3]) -> f64 {
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let half: f64 = faces
            .iter()
            .map(|face| {
                let [a, b, c] = face
                    .map(|v| [0, 1, 2].map(|k| f64::from(points[v as usize][k]) - f64::from(p[k])));
                let [x, y, z] = [a, b, c].map(|v| dot(v, v).sqrt());
                let cross = [0, 1, 2].map(|k| {
                    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                    b[i] * c[j] - b[j] * c[i]
                });
                let below = x * y * z + dot(a, b) * z + dot(b, c) * x + dot(c, a) * y;
                dot(a, cross).atan2(below)
            })
            .sum();
        half / std::f64::consts::TAU
    }

    /// Returns the indexed results after checking that a full scan agrees on every field except the
    /// number of tree visits.
    fn count(gpu: &Gpu, meshes: &[Mesh], jobs: &[PointJob]) -> Vec<PointWinding> {
        let sizes: Vec<_> = meshes
            .iter()
            .map(|(points, faces)| [points.len() as u32, faces.len() as u32])
            .collect();
        let points: Vec<_> = meshes.iter().flat_map(|mesh| mesh.0.clone()).collect();
        let faces: Vec<_> = meshes.iter().flat_map(|mesh| mesh.1.clone()).collect();
        let (surface, mut encoder) = indexed_surface(gpu, &sizes, &points, &faces);
        let rows = upload(gpu, &jobs.iter().map(|job| job.words()).collect::<Vec<_>>());
        let count = jobs.len() as u32;
        let passes = [
            surface.winding(&rows, count).unwrap(),
            surface.winding_scan(&rows, count).unwrap(),
        ];
        passes.iter().for_each(|pass| pass.encode(&mut encoder));
        let [indexed, scan] =
            read(gpu, encoder, [passes[0].reports(), passes[1].reports()]).map(decode);
        for ((hit, scan), job) in indexed.iter().zip(&scan).zip(jobs) {
            let visits = hit.visits;
            assert_eq!(scan.visits, 0);
            assert_eq!(visits > 0, hit.status == QueryStatus::Hit, "{job:?}");
            assert_eq!(*hit, PointWinding { visits, ..*scan }, "{job:?}");
        }
        indexed
    }

    fn decode(bytes: Vec<u8>) -> Vec<PointWinding> {
        let rows = bytes.chunks(PointWinding::BYTES);
        rows.map(|row| PointWinding::from_bytes(row).unwrap())
            .collect()
    }

    /// Checks each GPU result against the sum of signed solid angles and tallies points by winding.
    fn check(gpu: &Gpu, mesh: Mesh, points: &[[f32; 3]]) -> Vec<(i32, usize)> {
        let jobs: Vec<_> = points.iter().map(|&p| PointJob::new(0, 1, p)).collect();
        let hits = count(gpu, std::slice::from_ref(&mesh), &jobs);
        let mut seen = std::collections::BTreeMap::new();
        for (hit, &p) in hits.iter().zip(points) {
            let expected = turns(&mesh, p);
            assert!(
                (expected - expected.round()).abs() < 1e-6,
                "{p:?} is on the surface"
            );
            assert_eq!(hit.status, QueryStatus::Hit);
            assert_eq!(f64::from(hit.winding), expected.round(), "at {p:?}");
            *seen.entry(hit.winding).or_default() += 1;
        }
        seen.into_iter().collect()
    }

    fn random(i: u32, low: f32, high: f32) -> [f32; 3] {
        [0, 1, 2].map(|k| {
            let share = (scramble(3 * i + k + 1) & 0xffff) as f32 / 65536.;
            low + (high - low) * share
        })
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn overlaps_cavities_and_reversed_shells_add_up() {
        let gpu = device();

        // The smaller reversed torus makes a cavity in the first of two overlapping tori. The
        // separate cube faces inward, so its interior has winding −1.
        let mut scene = torus([0.; 3], [1., 0.4], 40, 20);
        add(&mut scene, torus([0.9, 0.1, 0.05], [1., 0.45], 36, 18));
        add(&mut scene, reversed(torus([0.; 3], [1., 0.15], 30, 12)));
        add(&mut scene, reversed(cube([-2.3, -2.2, -0.4], 0.9, 3)));
        let points: Vec<_> = (0..4000).map(|i| random(i, -2.4, 2.4)).collect();
        let flat: Vec<_> = points.iter().map(|&[x, y, z]| [x, y, z / 5.]).collect();
        let seen = check(&gpu, scene, &flat);

        // Require more than 20 samples for each expected winding.
        let windings: Vec<_> = seen.iter().map(|pair| pair.0).collect();
        assert_eq!(windings, [-1, 0, 1, 2]);
        assert!(seen.iter().all(|pair| pair.1 > 20), "{seen:?}");
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn rays_through_corners_and_edges_count_once() {
        let gpu = device();

        // Aim vertical rays through grid corners, edges and diagonals. Skip points on the cube's
        // side walls because either classification is valid there.
        let grid = |offset: f32, step: f32| -> Vec<[f32; 3]> {
            (0..13 * 13 * 7)
                .map(|i| [i % 13, i / 13 % 13, i / 169])
                .filter(|&[x, y, z]| {
                    let on_wall = [x, y].iter().any(|k| [2, 10].contains(k));
                    !(on_wall && (2..=5).contains(&z))
                })
                .map(|cell| {
                    let [x, y, z] = cell.map(|k| k as f32);
                    [
                        offset + step * (x - 2.) / 2.,
                        offset + step * (y - 2.) / 2.,
                        offset + step * (z - 1.25),
                    ]
                })
                .collect()
        };
        let seen = check(&gpu, cube([0.; 3], 4., 4), &grid(0., 1.));
        assert!(seen.iter().all(|pair| pair.1 > 100), "{seen:?}");

        // Vary the scale and offset so rounding can shift the grid corners.
        for (offset, step) in [(0.1, 0.1), (1000.3, 0.7), (-3.3e-4, 1e-4)] {
            let points = grid(offset, step);
            let seen = check(&gpu, cube([offset; 3], 4. * step, 4), &points);
            assert!(seen.iter().all(|pair| pair.1 > 100), "{seen:?}");
        }

        // Align the rays with the torus vertices and try two starting heights.
        let round = torus([0.2, 0.3, 0.1], [1., 0.4], 24, 12);
        for z in [-1., 0.17] {
            let below: Vec<_> = round.0.iter().map(|p| [p[0], p[1], z]).collect();
            check(&gpu, round.clone(), &below);
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn points_near_a_thin_wall_fall_on_the_right_side() {
        let gpu = device();

        // Sample just above and below each broad face of a thin, tilted box.
        let mut sheet = cube([0.; 3], 1., 3);
        for p in &mut sheet.0 {
            let [x, y, z, _] = *p;
            *p = [8. * x, y, 0.02 * z + 6. * x, 0.];
        }
        let points: Vec<_> = (0..2000)
            .map(|i| {
                let [x, y, _] = random(i, 0.05, 0.95);
                let z = [-2e-5, 2e-5, 0.02 - 2e-5, 0.02 + 2e-5][i as usize % 4];
                [8. * x, y, z + 6. * x]
            })
            .collect();
        let seen = check(&gpu, sheet, &points);
        assert_eq!(seen, [(0, 1000), (1, 1000)]);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn almost_vertical_walls_do_not_reach_past_their_edges() {
        let gpu = device();

        // Rounding can tilt a vertical face slightly. Test points in the original vertical plane
        // beyond the triangle's edges, where the face should contribute nothing.
        const EACH: u32 = 40;
        let (mut meshes, mut jobs, mut expected) = (vec![], vec![], vec![]);
        for m in 0..200 {
            let (s, c) = (random(m, 0., 6.)[0]).sin_cos();
            let along = |[t, z]: [f32; 2]| [c * t, s * t, z];
            let flat = [0, 1, 2].map(|k| {
                let [t, z, _] = random(3 * m + k + 1000, -1., 1.);
                [t, z]
            });
            // Skip small areas to avoid very thin triangles that preparation can reject.
            let turn = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
                (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            };
            let area = turn(flat[0], flat[1], flat[2]);
            if area.abs() < 0.1 {
                continue;
            }
            let [a, b, d] = flat.map(along);
            let corners = [a, b, d, [-s * 0.7, c * 0.7, 0.1]].map(|[x, y, z]| [x, y, z, 0.]);
            let mesh = (
                corners.to_vec(),
                vec![[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]],
            );
            for i in 0..EACH {
                let [t, z, _] = random(m * EACH + i + 5000, -1., 1.);
                let weights =
                    [0, 1, 2].map(|k| turn([t, z], flat[(k + 1) % 3], flat[(k + 2) % 3]) / area);
                if weights.iter().all(|w| *w > -0.02) {
                    continue;
                }
                let p = along([t, z]);
                jobs.push(PointJob::new(meshes.len() as u32, 1, p));
                expected.push(turns(&mesh, p).round() as i32);
            }
            meshes.push(mesh);
        }
        assert!(jobs.len() > 3000, "{}", jobs.len());
        let hits = count(&gpu, &meshes, &jobs);
        for ((hit, job), expected) in hits.iter().zip(&jobs).zip(expected) {
            assert_eq!(hit.winding, expected, "{job:?}");
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn collapsed_triangles_and_missing_indexes_change_nothing() {
        let gpu = device();

        // Merge adjacent grid layers on each axis. This collapses triangles without changing the
        // cube's shape.
        let mut mesh = cube([0.; 3], 1., 4);
        for p in &mut mesh.0 {
            for x in &mut p[..3] {
                *x = if *x == 0.25 { 0.5 } else { *x };
            }
        }
        let points: Vec<_> = (0..500).map(|i| random(i, -0.4, 1.4)).collect();
        let seen = check(&gpu, mesh.clone(), &points);
        assert!(seen.iter().all(|pair| pair.1 > 50), "{seen:?}");

        // Without an index, the default pass should match the full scan and report no tree visits.
        let size = [mesh.0.len() as u32, mesh.1.len() as u32];
        let options = Preparation::new(size[1]);
        let (surface, mut encoder) = prepared_surface(&gpu, &[size], &mesh.0, &mesh.1, options);
        let rows = points.iter().map(|&p| PointJob::new(0, 1, p).words());
        let rows = upload(&gpu, &rows.collect::<Vec<_>>());
        let pass = surface.winding(&rows, 500).unwrap();
        pass.encode(&mut encoder);
        let [hits] = read(&gpu, encoder, [pass.reports()]).map(decode);
        let inside = hits.iter().filter(|hit| hit.is_inside()).count();
        assert!(hits.iter().all(|hit| hit.visits == 0));
        assert_eq!(seen, [(0, 500 - inside), (1, inside)]);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn each_job_names_its_mesh_and_reports_its_own_error() {
        let gpu = device();
        let meshes = [
            cube([0.; 3], 1., 2),
            cube([5.; 3], 1., 2),
            // All three corners coincide, leaving this mesh with no usable triangles.
            (vec![[0.; 4]; 3], vec![[0, 1, 2]]),
        ];
        let inside = [[0.5; 3], [5.5; 3]];
        let jobs = [
            PointJob::new(0, 1, inside[0]),
            PointJob::new(1, 1, inside[0]),
            PointJob::new(0, 1, inside[1]),
            PointJob::new(1, 1, inside[1]),
            PointJob::new(2, 1, inside[0]),
            PointJob::new(3, 1, inside[0]),
            PointJob::new(0, 2, inside[0]),
            PointJob::new(0, 1, [0.5, f32::NAN, 0.5]),
        ];
        let hits = count(&gpu, &meshes, &jobs);
        use QueryStatus::*;
        let expected = [
            (Hit, 1),
            (Hit, 0),
            (Hit, 0),
            (Hit, 1),
            (Empty, 0),
            (Resource, 0),
            (Stale, 0),
            (BadInput, 0),
        ];
        let found: Vec<_> = hits.iter().map(|hit| (hit.status, hit.winding)).collect();
        assert_eq!(found, expected);
        assert_eq!(hits.iter().filter(|hit| hit.is_inside()).count(), 2);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn meshes_can_exceed_the_limit_for_signed_distances() {
        let gpu = device();

        // This torus has 160,000 triangles, beyond the 65,536 allowed for signed distances. Use
        // only the index to keep the test fast.
        let (corners, faces) = torus([0.; 3], [1., 0.4], 400, 200);
        let size = [corners.len() as u32, faces.len() as u32];
        let (surface, mut encoder) = indexed_surface(&gpu, &[size], &corners, &faces);
        let points: Vec<_> = (0..20_000)
            .map(|i| random(i, -1.5, 1.5))
            .map(|[x, y, z]| [x, y, z / 3.])
            .collect();
        let jobs: Vec<_> = points
            .iter()
            .map(|&p| PointJob::new(0, 1, p).words())
            .collect();
        let pass = surface.winding(&upload(&gpu, &jobs), 20_000).unwrap();
        pass.encode(&mut encoder);
        let [hits] = read(&gpu, encoder, [pass.reports()]).map(decode);

        let mut inside = 0;
        for (hit, [x, y, z]) in hits.iter().zip(points) {
            assert_eq!(hit.status, QueryStatus::Hit);
            // The flat faces can deviate from the smooth torus by up to 1.2e-4. Skip points within
            // 2e-4 of the smooth surface so the two shapes agree on which side to expect.
            let depth = 0.4 - (x.hypot(y) - 1.).hypot(z);
            if depth.abs() > 2e-4 {
                assert_eq!(hit.winding, i32::from(depth > 0.), "{:?}", [x, y, z]);
                inside += hit.winding;
            }
        }
        assert!(inside > 5000, "{inside}");
    }
}
