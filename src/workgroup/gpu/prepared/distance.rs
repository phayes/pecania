//! Estimate distances from points on one mesh to the surface of another.
use super::super::SurfacePointsPass;
use super::{
    Defaults, DevicePass, PreparedSurface, ReportPass, ReportReadback, SetupError, Stage, grid,
    input, require, storage, storage_limit,
};
use crate::workgroup::{PointJob, QueryHit, SurfaceDistanceReport};

impl PreparedSurface {
    /// Creates a pass that finds the nearest point on `mesh` for each sample in `points`. Use the
    /// same coordinate system for both meshes. A target index outside this batch returns
    /// [`SetupError::InvalidMeshRange`].
    ///
    /// The report gives the mean, root mean square and largest distance. More samples improve the
    /// chances of finding small gaps. An extra piece on the target can go undetected because only
    /// the source supplies samples. To estimate the largest gap in either direction, swap the
    /// meshes, repeat the measurement and keep the larger maximum.
    ///
    /// With default device limits, one pass accepts up to 2,796,202 samples. Devices with larger
    /// buffers can accept up to 16,776,960.
    pub fn distance_from(
        &self,
        points: &SurfacePointsPass,
        mesh: u32,
    ) -> Result<SurfaceDistancePass, SetupError> {
        if mesh >= self.begin.len() {
            return Err(SetupError::InvalidMeshRange);
        }
        let defaults = &self.defaults;
        let device = &defaults.device;
        let limits = device.limits();
        let count = points.count();
        let size = |bytes: usize| bytes as u64 * u64::from(count);
        require(
            "surface hits",
            size(QueryHit::BYTES),
            storage_limit(&limits),
        )?;

        // Read the snapshot version on the GPU at execution time so the same pass can use later
        // captures.
        let jobs = storage(device, "sample jobs", size(PointJob::BYTES));
        let lanes = defaults.lanes_up_to(256, &[Stage::SampleJobs]);
        let prepare = DevicePass::from_records(
            defaults,
            Stage::SampleJobs,
            lanes,
            &[([count, mesh, 0, 0], grid(&limits, lanes, count))],
            [
                input("descriptors", self.descriptors()),
                input("surface samples", points.points()),
                input("sample jobs", &jobs),
            ],
        )?;
        let nearest = self.nearest(&jobs, count)?;

        let (combine, reports) = combine(defaults, nearest.reports(), count)?;
        Ok(SurfaceDistancePass {
            prepare,
            nearest,
            combine,
            reports,
        })
    }
}

/// Returns the pass that combines `count` search results and the buffer for its single report.
fn combine(
    defaults: &Defaults,
    hits: &wgpu::Buffer,
    count: u32,
) -> Result<(DevicePass, wgpu::Buffer), SetupError> {
    let device = &defaults.device;
    let lanes = defaults.lanes_up_to(256, &[Stage::SurfaceDistance]);
    let parts = 16 * u64::from(count.div_ceil(lanes));
    let parts = storage(device, "distance parts", parts);
    let size = SurfaceDistanceReport::BYTES as u64;
    let reports = storage(device, "distance report", size);

    // Action 0 summarizes each workgroup (`DISTANCE_RUN`). Action 1 merges those summaries
    // (`DISTANCE_FINISH`).
    let pass = DevicePass::from_records(
        defaults,
        Stage::SurfaceDistance,
        lanes,
        &[
            ([0, count, 0, 0], grid(&device.limits(), lanes, count)),
            ([1, count, 0, 0], [1; 3]),
        ],
        [
            input("nearest hits", hits),
            input("distance parts", &parts),
            input("distance report", &reports),
        ],
    )?;
    Ok((pass, reports))
}

/// Measures distances to a prepared mesh. Each run overwrites the individual search results and the
/// summary.
#[derive(Debug)]
#[must_use = "encode the pass before using the distances"]
pub struct SurfaceDistancePass {
    prepare: DevicePass,
    nearest: ReportPass<QueryHit>,
    combine: DevicePass,
    reports: wgpu::Buffer,
}

impl SurfaceDistancePass {
    /// Records the searches and the summary. First [draw the samples](SurfacePointsPass::encode)
    /// and [capture the target mesh](PreparedSurface::encode).
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.prepare.encode(encoder);
        self.nearest.encode(encoder);
        self.combine.encode(encoder);
    }
    /// Returns one [`QueryHit`] per sample in the original order. Use the results to identify the
    /// closest faces or color the surface by distance.
    pub fn hits(&self) -> &wgpu::Buffer {
        self.nearest.reports()
    }
    /// Returns the GPU buffer containing a single [`SurfaceDistanceReport`].
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Sets up an asynchronous copy of the distance report to the CPU. Record the copy after
    /// [`Self::encode`].
    pub fn prepare_readback(&self) -> Result<ReportReadback<SurfaceDistanceReport>, SetupError> {
        ReportReadback::for_rows(&self.nearest.device, &self.reports, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::testing::{Face, Gpu, device, indexed_surface, read, torus, upload};
    use super::super::super::{IndexList, Runtime, SurfaceSamplerPass};
    use super::*;
    use crate::workgroup::{QueryStatus, SurfaceDistanceReport as Report};

    type Point = [f32; 4];

    fn sampler(gpu: &Gpu, points: &[Point], faces: &[Face]) -> SurfaceSamplerPass {
        let list = IndexList {
            triangles: &upload(gpu, faces),
            faces: faces.len() as u32,
            vertices: points.len() as u32,
        };
        Runtime::new(&gpu.0)
            .surface_sampler(list, &upload(gpu, points))
            .unwrap()
    }

    /// Builds a square from two triangles. Both x and y range from `low` to `high`, and `z(x)` sets
    /// the height at each corner.
    fn square(low: f32, high: f32, z: impl Fn(f32) -> f32) -> (Vec<Point>, Vec<Face>) {
        let corners = [[low, low], [high, low], [high, high], [low, high]];
        let points = corners.map(|[x, y]| [x, y, z(x), 0.]);
        (points.to_vec(), vec![[0, 1, 2], [0, 2, 3]])
    }

    /// Samples the source and measures distances to `mesh` in the target batch. Recomputes the
    /// summary on the CPU from the individual hits.
    fn distance(
        gpu: &Gpu,
        (points, faces): &(Vec<Point>, Vec<Face>),
        batch: &[(Vec<Point>, Vec<Face>)],
        mesh: u32,
        count: u32,
    ) -> [f64; 3] {
        let sizes: Vec<_> = batch
            .iter()
            .map(|(points, faces)| [points.len() as u32, faces.len() as u32])
            .collect();
        let all_points: Vec<_> = batch
            .iter()
            .flat_map(|(points, _)| points.clone())
            .collect();
        let all_faces: Vec<_> = batch.iter().flat_map(|(_, faces)| faces.clone()).collect();
        let (surface, mut encoder) = indexed_surface(gpu, &sizes, &all_points, &all_faces);
        let sampler = sampler(gpu, points, faces);
        let samples = sampler.draw(count, 11).unwrap();
        let pass = surface.distance_from(&samples, mesh).unwrap();

        // Capture a new snapshot to check that the existing pass picks up its version.
        surface.encode(&mut encoder);
        sampler.encode(&mut encoder);
        samples.encode(&mut encoder);
        pass.encode(&mut encoder);
        let [report, hits] = read(gpu, encoder, [pass.reports(), pass.hits()]);
        let report = Report::from_bytes(&report).unwrap();
        let Report::Measured {
            mean,
            rms,
            largest,
            farthest,
        } = report
        else {
            panic!("{report:?}");
        };

        let squared: Vec<_> = hits
            .chunks(QueryHit::BYTES)
            .map(|row| f64::from(QueryHit::from_bytes(row).unwrap().distance_squared))
            .collect();
        assert_eq!(squared.len(), count as usize);
        let average =
            |values: &mut dyn Iterator<Item = f64>| values.sum::<f64>() / squared.len() as f64;
        let most = squared.iter().copied().fold(0., f64::max);
        let expected = [
            average(&mut squared.iter().map(|d| d.sqrt())),
            average(&mut squared.iter().copied()).sqrt(),
            most.sqrt(),
        ];
        let found = [mean, rms, largest].map(f64::from);
        for (found, expected) in found.iter().zip(expected) {
            assert!(
                (found - expected).abs() <= 2e-6 * expected,
                "{found} against {expected}"
            );
        }
        assert_eq!(
            Some(farthest as usize),
            squared.iter().position(|&d| d == most)
        );
        found
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn a_tilted_square_gives_the_exact_averages() {
        let gpu = device();
        let floor = square(-9., 9., |_| 0.);
        let tilted = square(0., 1., |x| x);
        let decoy = square(-9., 9., |_| 0.5);
        let batch = [decoy, floor];
        let [mean, rms, largest] = distance(&gpu, &tilted, &batch, 1, 100_000);
        // Distance equals x on the tilted square. Allow for sampling variation of about 6e-4
        // between seeds.
        assert!((mean - 0.5).abs() < 3e-3, "{mean}");
        assert!((rms - (1f64 / 3.).sqrt()).abs() < 3e-3, "{rms}");
        assert!((0.99..=1.).contains(&largest), "{largest}");

        // Exercise partial and full workgroups and counts just above one workgroup.
        for count in [1, 255, 256, 257, 511] {
            distance(&gpu, &tilted, &batch, 1, count);
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn each_direction_measures_its_own_mesh() {
        // Sampling the single ring should give zero distance. Sampling the pair also measures the
        // gap from the distant ring.
        let gpu = device();
        let one = torus();
        let (mut points, mut faces) = one.clone();
        let base = points.len() as u32;
        points.extend(one.0.iter().map(|&[x, y, z, w]| [x + 10., y, z, w]));
        faces.extend(one.1.iter().map(|v| v.map(|v| v + base)));
        let both = (points, faces);

        let [_, _, there] = distance(&gpu, &one, std::slice::from_ref(&both), 0, 20_000);
        assert!(there < 1e-5, "{there}");
        let [mean, _, back] = distance(&gpu, &both, std::slice::from_ref(&one), 0, 20_000);
        assert!(back > 9.5, "{back}");
        assert!(mean > 3.5, "{mean}");
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn missing_points_and_meshes_are_reported() {
        let gpu = device();
        let (points, faces) = square(0., 1., |_| 0.);

        // Check both a draw with no usable triangle and a sample buffer left unwritten.
        for (list, drawn) in [(vec![[1, 1, 2]], true), (faces.clone(), false)] {
            let (surface, mut encoder) = indexed_surface(&gpu, &[[4, 2]], &points, &faces);
            let sampler = sampler(&gpu, &points, &list);
            let samples = sampler.draw(1_000, 0).unwrap();
            let error = surface.distance_from(&samples, 1).unwrap_err();
            assert_eq!(error, SetupError::InvalidMeshRange);
            let pass = surface.distance_from(&samples, 0).unwrap();
            sampler.encode(&mut encoder);
            if drawn {
                samples.encode(&mut encoder);
            }
            pass.encode(&mut encoder);
            let [report] = read(&gpu, encoder, [pass.reports()]);
            let expected = Report::Failed {
                status: QueryStatus::Resource,
                sample: Some(0),
            };
            assert_eq!(Report::from_bytes(&report), Some(expected));
        }
    }

    #[test]
    #[ignore = "requires a GPU adapter"]
    fn the_first_failure_or_the_first_farthest_point_wins() {
        const COUNT: usize = 70_000;
        let gpu = device();
        let defaults = &Runtime::new(&gpu.0).0;
        let hit = |squared: f32, status: u32| {
            let mut row = [0u32; 12];
            row[3] = squared.to_bits();
            row[8] = status;
            row
        };
        let run = |hits: &[[u32; 12]]| {
            let (pass, reports) = combine(defaults, &upload(&gpu, hits), COUNT as u32).unwrap();
            let mut encoder = gpu.0.create_command_encoder(&Default::default());
            pass.encode(&mut encoder);
            let [report] = read(&gpu, encoder, [&reports]);
            Report::from_bytes(&report).unwrap()
        };

        // Tie four samples for the maximum. With 256 lanes, the final pass assigns groups 65,536
        // samples apart to the same lane.
        let mut hits = vec![hit(4., 1); COUNT];
        for i in [69_999, 66_000 + 200, 66_000, 700] {
            hits[i] = hit(9., 1);
        }
        let measured = run(&hits);
        let Report::Measured {
            mean,
            largest,
            farthest,
            ..
        } = measured
        else {
            panic!("{measured:?}");
        };
        assert!((mean - 2.).abs() < 1e-4, "{mean}");
        assert_eq!((largest, farthest), (3., 700));

        // Even with valid distances, the earliest failed search determines the report's status.
        hits[69_998] = hit(0., 5);
        hits[1_300 + 65_536] = hit(0., 5);
        hits[1_300] = hit(0., 6);
        let failed = Report::Failed {
            status: QueryStatus::Stale,
            sample: Some(1_300),
        };
        assert_eq!(run(&hits), failed);
    }
}
