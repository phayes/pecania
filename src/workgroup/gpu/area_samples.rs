//! Prepare a triangle mesh on the GPU and draw random points in proportion to triangle area.
use super::{
    DevicePass, IndexList, Input, Kernel, ReportReadback, Runtime, SetupError, binding,
    device::{Record, grid, plan_limits},
    input, require, storage, storage_limit,
};
use crate::workgroup::{SurfaceAreaReport, SurfaceSample};
use nibe_gpu::plan::{Element, Layout, ScanPlan};

impl Runtime {
    /// Creates a pass that measures the triangles so larger faces receive a proportionally larger
    /// share of the points. Supply one `vec4f` position per vertex, with at least one row even for
    /// an empty mesh. Only x, y and z are used. Each must be within ±2³⁰.
    ///
    /// Unused rows and triangles with no measurable area receive no points. Duplicate triangles
    /// count separately. [Clean the list](Self::clean_triangles) first to avoid counting the same
    /// surface twice.
    ///
    /// The sampler rounds areas to whole steps. The effect is usually negligible up to about 16
    /// million triangles. At 67 million, tiny triangles can round to zero and up to 0.4% of the
    /// area can be attributed to the wrong triangle.
    pub fn surface_sampler(
        &self,
        list: IndexList<'_>,
        positions: &wgpu::Buffer,
    ) -> Result<SurfaceSamplerPass, SetupError> {
        let device = &self.0.device;
        let limits = device.limits();
        let IndexList {
            faces, vertices, ..
        } = list;
        let triangles = list.check(&limits, 3)?;
        let size = 16 * u64::from(vertices.max(1));
        binding("positions", positions, size, &limits)?;

        let table = storage(device, "area table", 8 * u64::from(faces.max(1)));
        let reports = storage(device, "area report", SurfaceAreaReport::BYTES as u64);
        let lanes = self.0.lanes_up_to(256, &[Kernel::SurfaceAreas]);
        let limit = plan_limits(&limits, lanes);
        let plan = ScanPlan::new(faces, lanes, Element::Vec2u, Layout::Separate, limit)
            .map_err(SetupError::Plan)?;

        // Match `AreasStep` in `area_samples.wesl`. Four scan words come before the action and mesh
        // counts. Actions 0 through 5 correspond to `AREAS_BEGIN` through `AREAS_FINISH`.
        let step = |scan: [u32; 4], action, workgroups| -> Record<8> {
            let [count, first, other, flags] = scan;
            let words = [count, first, other, flags, action, faces, vertices, 0];
            (words, workgroups)
        };
        let over = |items| grid(&limits, lanes, items);
        let mut steps = vec![
            step([0; 4], 0, over(256)),
            step([0; 4], 1, over(faces)),
            step([0; 4], 2, [1; 3]),
            step([0; 4], 3, over(faces)),
        ];
        steps.extend(plan.dispatches().iter().map(|dispatch| {
            let record = &plan.parameters()[dispatch.parameter_offset as usize..][..16];
            step(bytemuck::pod_read_unaligned(record), 4, dispatch.workgroups)
        }));
        steps.push(step([0; 4], 5, [1; 3]));

        let scratch = |name, bytes| Input {
            name,
            buffer: None,
            bytes,
        };
        let pass = DevicePass::from_records(
            &self.0,
            Kernel::SurfaceAreas,
            lanes,
            &steps,
            [
                triangles,
                Input::bound("positions", positions, size),
                input("area table", &table),
                scratch("area workspace", plan.workspace_bytes()),
                scratch("area tallies", 1024),
                input("area report", &reports),
            ],
        )?;
        Ok(SurfaceSamplerPass {
            runtime: self.clone(),
            pass,
            triangles: list.triangles.clone(),
            positions: positions.clone(),
            table,
            reports,
            faces,
            vertices,
        })
    }
}

/// Builds an area table that [`draw`](Self::draw) passes can share. Encode this pass before the
/// first draw and again whenever triangle indices or vertex positions change.
#[derive(Debug)]
#[must_use = "encode the pass before the passes made from it"]
pub struct SurfaceSamplerPass {
    runtime: Runtime,
    pass: DevicePass,
    triangles: wgpu::Buffer,
    positions: wgpu::Buffer,
    table: wgpu::Buffer,
    reports: wgpu::Buffer,
    faces: u32,
    vertices: u32,
}

impl SurfaceSamplerPass {
    /// Records the commands to build the area table and write its report.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }
    /// Returns the GPU buffer containing a single [`SurfaceAreaReport`].
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Sets up an asynchronous copy of the area report to the CPU. Record the copy after
    /// [`Self::encode`].
    pub fn prepare_readback(&self) -> Result<ReportReadback<SurfaceAreaReport>, SetupError> {
        ReportReadback::for_rows(&self.runtime.0.device, &self.reports, 1)
    }

    /// Creates a pass that draws `count` points in triangle order. A zero count returns
    /// [`SetupError::NoSamples`]. On the same device, the same mesh, count and seed reproduce the
    /// same points. Change the seed for a fresh set.
    ///
    /// The sampler divides the running total of triangle areas into equal shares and picks one
    /// random point per share. This helps spread points evenly across the surface.
    pub fn draw(&self, count: u32, seed: u32) -> Result<SurfacePointsPass, SetupError> {
        if count == 0 {
            return Err(SetupError::NoSamples);
        }
        let device = &self.runtime.0.device;
        let limits = device.limits();
        let size = SurfaceSample::BYTES as u64 * u64::from(count);
        require("surface samples", size, storage_limit(&limits))?;
        let samples = storage(device, "surface samples", size);

        // Express the width of one share in units of 2^-64 of the total area.
        let spacing = u64::MAX / u64::from(count);
        let [low, high] = [spacing as u32, (spacing >> 32) as u32];
        let words = [low, high, seed, count, self.faces, self.vertices, 0, 0];
        let lanes = self.runtime.0.lanes_up_to(256, &[Kernel::DrawSamples]);
        let pass = DevicePass::from_records(
            &self.runtime.0,
            Kernel::DrawSamples,
            lanes,
            &[(words, grid(&limits, lanes, count))],
            [
                input("triangles", &self.triangles),
                input("positions", &self.positions),
                input("area table", &self.table),
                input("area report", &self.reports),
                input("surface samples", &samples),
            ],
        )?;
        Ok(SurfacePointsPass {
            device: device.clone(),
            pass,
            samples,
            count,
        })
    }
}

/// Writes a repeatable set of surface points. Running the pass again gives the same points unless
/// the [sampler](SurfaceSamplerPass) has measured a changed mesh.
#[derive(Debug)]
#[must_use = "encode the pass before using the points"]
pub struct SurfacePointsPass {
    device: wgpu::Device,
    pass: DevicePass,
    samples: wgpu::Buffer,
    count: u32,
}

impl SurfacePointsPass {
    /// Records the commands to draw the points. [Measure the mesh](SurfaceSamplerPass::encode)
    /// first.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }
    /// Returns the GPU buffer with one 32-byte [`SurfaceSample`] per point. In WESL, read each row
    /// as `surface::area_samples::SurfaceSample`. If the area report has any status other than
    /// `Ready`, every row has face `u32::MAX`.
    pub fn points(&self) -> &wgpu::Buffer {
        &self.samples
    }
    /// Returns the requested sample count.
    pub fn count(&self) -> u32 {
        self.count
    }
    /// Sets up an asynchronous copy of the points to the CPU. Record the copy after
    /// [`Self::encode`].
    pub fn prepare_readback(&self) -> Result<ReportReadback<SurfaceSample>, SetupError> {
        ReportReadback::for_rows(&self.device, &self.samples, self.count)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{
        Face, Gpu, UNUSED, bound, collapsed, device, device_with, encode_after_others, read,
        scramble, tangle, torus, upload,
    };
    use super::*;
    use crate::workgroup::SurfaceAreaStatus as Status;

    type Point = [f32; 4];

    /// Reuses buffers from two earlier runs to measure `list` and draw its samples.
    fn sample(
        gpu: &Gpu,
        list: &[Face],
        points: &[Point],
        count: u32,
        seed: u32,
    ) -> (SurfaceAreaReport, Vec<Option<SurfaceSample>>) {
        let triangles = bound(gpu, list);
        let rows = IndexList {
            triangles: &triangles,
            faces: list.len() as u32,
            vertices: points.len() as u32,
        };
        let positions = upload(
            gpu,
            if points.is_empty() {
                &[[0.; 4]]
            } else {
                points
            },
        );
        let sampler = Runtime::new(&gpu.0)
            .surface_sampler(rows, &positions)
            .unwrap();
        let samples = sampler.draw(count, seed).unwrap();
        let encoder = encode_after_others(gpu, list, &triangles, |encoder| {
            sampler.encode(encoder);
            samples.encode(encoder);
        });
        let [report, samples] = read(gpu, encoder, [sampler.reports(), samples.points()]);
        let samples = samples.chunks(SurfaceSample::BYTES);
        (
            SurfaceAreaReport::from_bytes(&report).unwrap(),
            samples.map(SurfaceSample::from_bytes).collect(),
        )
    }

    fn corners(list: &[Face], points: &[Point], face: usize) -> [[f64; 3]; 3] {
        list[face].map(|v| [0, 1, 2].map(|k| f64::from(points[v as usize][k])))
    }

    fn area(list: &[Face], points: &[Point], face: usize) -> f64 {
        if collapsed(list[face]) {
            return 0.;
        }
        let [a, b, c] = corners(list, points, face);
        let [u, v] = [b, c].map(|p| [0, 1, 2].map(|k| p[k] - a[k]));
        let cross = [0, 1, 2].map(|k| {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            u[i] * v[j] - u[j] * v[i]
        });
        cross.iter().map(|x| x * x).sum::<f64>().sqrt() / 2.
    }

    /// Checks the GPU's total area and each sample against triangle areas computed on the CPU.
    fn check(gpu: &Gpu, list: &[Face], points: &[Point], count: u32) {
        let (report, samples) = sample(gpu, list, points, count, 7);
        let areas: Vec<_> = (0..list.len()).map(|f| area(list, points, f)).collect();
        let total: f64 = areas.iter().sum();
        assert_eq!(report.status, Status::Ready);
        let gap = (f64::from(report.area) / total - 1.).abs();
        assert!(gap < 1e-6, "{} against {total}", report.area);

        // Scale the total area to the sample count. The face chosen for sample `i` must overlap
        // the interval from `i` to `i + 1`. Allow for rounding in the GPU's area sums.
        let mut ends = areas.clone();
        (1..ends.len()).for_each(|f| ends[f] += ends[f - 1]);
        for (i, sample) in samples.iter().enumerate() {
            let sample = sample.unwrap();
            let face = sample.face as usize;
            assert!(areas[face] > 0., "point {i} is on face {face} with no area");
            let share = |area: f64| area / total * f64::from(count);
            let (start, end) = (share(ends[face] - areas[face]), share(ends[face]));
            let slack = 1e-6 * f64::from(count) + 1e-6;
            assert!(
                start < i as f64 + 1. + slack && end > i as f64 - slack,
                "point {i} is on face {face}, which covers {start} to {end}"
            );

            // Reconstruct the point from its corner weights and allow for rounding at the
            // triangle's scale.
            let weights = sample.barycentric.map(f64::from);
            assert!(weights.iter().all(|w| (0. ..=1.).contains(w)));
            assert!((weights.iter().sum::<f64>() - 1.).abs() < 1e-6);
            let [a, b, c] = corners(list, points, face);
            for k in 0..3 {
                let expected = weights[0] * a[k] + weights[1] * b[k] + weights[2] * c[k];
                let size = [a, b, c].iter().fold(0f64, |most, p| most.max(p[k].abs()));
                let gap = (f64::from(sample.point[k]) - expected).abs();
                assert!(gap <= 1e-6 * size, "point {i} is off by {gap}");
            }
        }
    }

    /// Generates a repeatable mix of nearby and widely separated vertices.
    fn scatter(count: u32) -> Vec<Point> {
        let place = |i| (scramble(i) % 65_536) as f32 / 65_536.;
        (0..count)
            .map(|i| {
                let size = [0.01, 1., 30.][i as usize % 3];
                [0, 1, 2].map(|k| size * place(3 * i + k + 1))
            })
            .map(|[x, y, z]| [x, y, z, f32::NAN])
            .collect()
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn each_equal_share_of_the_surface_gets_one_point() {
        let gpu = device();
        let (points, list) = torus();
        for count in [1, 255, 5_000, 100_001] {
            check(&gpu, &list, &points, count);
        }

        // Include unused, collapsed and duplicate triangles in lists that need one, two or many
        // scan groups.
        for faces in [1, 40, 2_049, 70_000] {
            let points = scatter(500);
            check(&gpu, &tangle(faces, 500), &points, 3_000);
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn narrow_workgroups_draw_the_same_points() {
        let (points, list) = torus();
        let draw = |lanes| {
            let gpu = device_with(wgpu::Limits {
                max_compute_invocations_per_workgroup: lanes,
                max_compute_workgroup_size_x: lanes,
                ..Default::default()
            });
            sample(&gpu, &list, &points, 4_000, 3)
        };
        let expected = draw(256);
        assert_eq!(expected.0.status, Status::Ready);
        assert_eq!(draw(128), expected);
        assert_eq!(draw(64), expected);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn tiny_faces_keep_their_share_beside_a_huge_one() {
        // The 100,000 small triangles together cover as much area as the large triangle.
        const SMALL: u32 = 100_000;
        let side = (1. / SMALL as f32).sqrt();
        let mut points: Vec<Point> = vec![[0., 0., 0., 0.], [1., 0., 0., 0.], [0., 1., 0., 0.]];
        let mut list = vec![[0, 1, 2]];
        for face in 0..SMALL {
            let first = 3 * face + 3;
            list.push([first, first + 1, first + 2]);
            points.extend([[0., 0., 1., 0.], [side, 0., 1., 0.], [0., side, 1., 0.]]);
        }
        check(&device(), &list, &points, 20_000);

        // The small triangles now cover 40/41 of the area (about 97.6%). Each workgroup of small
        // triangles still contributes much less than the large triangle.
        let mut points: Vec<Point> = vec![[0., 0., 0., 0.], [1., 0., 0., 0.], [0., 1., 0., 0.]];
        let mut list = vec![[0, 1, 2]];
        for face in 0..2 * SMALL {
            let first = 3 * face + 3;
            list.push([first, first + 1, first + 2]);
            points.extend([[0., 0., 1., 0.], [0.02, 0., 1., 0.], [0., 0.01, 1., 0.]]);
        }
        check(&device(), &list, &points, 20_000);
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn scale_changes_only_the_area() {
        let gpu = device();
        let points = scatter(300);
        let list = tangle(5_000, 300);
        let (report, expected) = sample(&gpu, &list, &points, 2_000, 1);
        for power in [-40, 25] {
            let scale = 2f32.powi(power);
            let scaled: Vec<_> = points.iter().map(|p| p.map(|x| x * scale)).collect();
            let (other, samples) = sample(&gpu, &list, &scaled, 2_000, 1);
            assert_eq!(other.status, Status::Ready);
            assert_eq!(other.area, report.area * scale * scale);
            for (a, b) in expected.iter().zip(samples) {
                let (a, b) = (a.unwrap(), b.unwrap());
                assert_eq!((a.face, a.barycentric), (b.face, b.barycentric));
                assert_eq!(a.point.map(|x| x * scale), b.point);
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn measuring_again_forgets_the_last_positions() {
        let gpu = device();
        let points = scatter(300);
        let list = tangle(5_000, 300);
        let expected = sample(&gpu, &list, &points, 500, 1);

        // Reuse the passes on a much larger mesh first to expose any leftover area data.
        let huge: Vec<_> = points.iter().map(|p| p.map(|x| x * 1e7)).collect();
        let triangles = upload(&gpu, &list);
        let rows = IndexList {
            triangles: &triangles,
            faces: list.len() as u32,
            vertices: 300,
        };
        let positions = storage(&gpu.0, "positions", 16 * 300);
        let sampler = Runtime::new(&gpu.0)
            .surface_sampler(rows, &positions)
            .unwrap();
        let samples = sampler.draw(500, 1).unwrap();
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        for points in [huge, points] {
            let source = upload(&gpu, &points);
            encoder.copy_buffer_to_buffer(&source, 0, &positions, 0, source.size());
            sampler.encode(&mut encoder);
            samples.encode(&mut encoder);
        }
        let [report, found] = read(&gpu, encoder, [sampler.reports(), samples.points()]);
        let found = found
            .chunks(SurfaceSample::BYTES)
            .map(SurfaceSample::from_bytes);
        assert_eq!(SurfaceAreaReport::from_bytes(&report), Some(expected.0));
        assert!(found.eq(expected.1));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn points_spread_evenly_within_a_face() {
        const COUNT: u32 = 1 << 16;
        let gpu = device();
        let points = [[0., 0., 0., 0.], [1., 0., 0., 0.], [0., 1., 0., 0.]];
        let [first, second] = [1, 2].map(|seed| {
            let (_, samples) = sample(&gpu, &[[0, 1, 2]], &points, COUNT, seed);
            samples.into_iter().map(Option::unwrap).collect::<Vec<_>>()
        });
        let repeated = first.iter().zip(&second).filter(|(a, b)| a == b).count();
        assert!(repeated < 10, "{repeated} points do not depend on the seed");

        // For a uniform distribution, check the expected means of weights, squared weights and
        // products of two different weights.
        let mean = |value: &dyn Fn([f64; 3]) -> f64| {
            let sum: f64 = first
                .iter()
                .map(|s| value(s.barycentric.map(f64::from)))
                .sum();
            sum / f64::from(COUNT)
        };
        for k in 0..3 {
            let averages = [
                (mean(&|w| w[k]), 1. / 3.),
                (mean(&|w| w[k] * w[k]), 1. / 6.),
                (mean(&|w| w[k] * w[(k + 1) % 3]), 1. / 12.),
            ];
            for (found, expected) in averages {
                assert!(
                    (found - expected).abs() < 4e-3,
                    "{found} against {expected}"
                );
            }
        }

        // Map each point back to the unit square. The first coordinate should vary randomly within
        // the interval assigned to sample `i`.
        let offsets = first.iter().enumerate().map(|(i, s)| {
            let [a, b, _] = s.barycentric.map(f64::from);
            let across = if a < b { 2. * a } else { a + b };
            across * f64::from(COUNT) - i as f64
        });
        let offsets: Vec<_> = offsets.collect();
        assert!(offsets.iter().all(|x| (-0.01..=1.01).contains(x)));
        let average = |power| {
            let sum: f64 = offsets.iter().map(|x| x.powi(power)).sum();
            sum / f64::from(COUNT)
        };
        assert!((average(1) - 1. / 2.).abs() < 0.01, "{}", average(1));
        assert!((average(2) - 1. / 3.).abs() < 0.01, "{}", average(2));

        // A full cell in this 32 by 32 grid covers 1/512 of the triangle, which fills half the
        // square. Expect 128 of the 65,536 samples per full cell.
        let mut cells = [[0u32; 32]; 32];
        for s in &first {
            let [x, y] = [s.point[0], s.point[1]].map(|v| ((v * 32.) as usize).min(31));
            cells[y][x] += 1;
        }
        for (y, row) in cells.iter().enumerate() {
            for (x, &found) in row.iter().enumerate().filter(|(x, _)| x + y < 31) {
                assert!(
                    (64..=192).contains(&found),
                    "cell {x}, {y} has {found} points"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn failures_name_the_first_bad_face_and_give_no_points() {
        let gpu = device();
        let good = [[0., 0., 0., 0.], [1., 0., 0., 0.], [0., 1., 0., 0.]];
        let with = |bad: f32| [good[0], good[1], good[2], [0., 0., bad, 0.]];
        let mut far = vec![[0, 1, 2]; 1_000];
        far[700] = [0, 1, 9];
        far[900] = [0, 3, 2];
        let mut near = far.clone();
        near[300] = [1, 2, 3];

        let beyond = 2f32.powi(30).next_up();
        let vertex = |face| Status::VertexOutOfRange { face };
        let position = |face| Status::PositionOutOfRange { face };
        let cases: [(&[Face], &[Point], Status); 8] = [
            (&far, &with(f32::NAN), vertex(700)),
            (&near, &with(f32::NAN), position(300)),
            (&near, &with(beyond), position(300)),
            (&near, &with(-f32::INFINITY), position(300)),
            (&[], &good, Status::Empty),
            (&[], &[], Status::Empty),
            (&[UNUSED, [1, 1, 2]], &good, Status::Empty),
            (&[[0, 1, 2]], &[good[0]; 3], Status::Empty),
        ];
        for (list, points, status) in cases {
            let (report, samples) = sample(&gpu, list, points, 300, 0);
            assert_eq!(report, SurfaceAreaReport { status, area: 0. });
            assert!(
                samples.iter().all(Option::is_none),
                "{status:?} left points"
            );
        }

        // Coordinates exactly at ±2³⁰ are valid.
        let (report, _) = sample(&gpu, &[[0, 1, 3]], &with(2f32.powi(30)), 10, 0);
        assert_eq!(report.status, Status::Ready);
        assert_eq!(report.area, 2f32.powi(29));
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn unusable_buffers_and_counts_are_refused() {
        let gpu = device();
        let triangles = upload(&gpu, &[[0u32, 1, 2]]);
        let list = IndexList {
            triangles: &triangles,
            faces: 1,
            vertices: 3,
        };
        let runtime = Runtime::new(&gpu.0);
        let short = upload(&gpu, &[[0f32; 4]; 2]);
        let error = runtime.surface_sampler(list, &short).unwrap_err();
        assert!(matches!(error, SetupError::TooShort { .. }), "{error}");

        let positions = upload(&gpu, &[[0f32; 4]; 3]);
        let sampler = runtime.surface_sampler(list, &positions).unwrap();
        assert_eq!(sampler.draw(0, 0).unwrap_err(), SetupError::NoSamples);
        let error = sampler.draw(u32::MAX, 0).unwrap_err();
        assert!(matches!(error, SetupError::Limit { .. }), "{error}");
    }
}
