//! Use the triangles around each vertex to compute normals, smooth positions or estimate
//! curvature.
use super::{
    DevicePass, EdgeRingPass, IndexList, Input, Kernel, ReportReadback, Runtime, SetupError,
    VertexCornersPass, bytes, device::grid, input, require, storage, storage_limit,
};
use crate::workgroup::VertexFieldReport;

/// Controls how far vertices move toward their neighbors and how many rounds to run. Vertices on
/// an edge used by only one face stay fixed. Use [`Self::lock`] to hold additional vertices in
/// place.
#[derive(Clone, Copy, Debug)]
pub struct FanSmoothing<'a> {
    // Alternate factors, starting with the first on round one.
    factors: [f32; 2],
    rounds: u32,
    locks: Option<&'a wgpu::Buffer>,
}

impl<'a> FanSmoothing<'a> {
    /// Moves each free vertex a fraction of the way toward its neighbors' average each round. Use
    /// `0.0` to leave positions unchanged or `1.0` to move to the average. Repeated rounds can
    /// shrink the mesh. [`VertexFansPass::smooth`] rejects factors outside this range.
    pub fn laplacian(factor: f32, rounds: u16) -> Self {
        Self {
            factors: [factor; 2],
            rounds: rounds.into(),
            locks: None,
        }
    }

    /// Limits shrinkage by alternating two rounds per pair. The first moves halfway toward the
    /// neighbor average. The second recomputes the average and moves away from it with a factor of
    /// 0.53.
    pub fn taubin(pairs: u16) -> Self {
        Self {
            factors: [0.5, -0.53],
            rounds: 2 * u32::from(pairs),
            locks: None,
        }
    }

    /// Keeps vertices with nonzero lock values fixed. Supply a storage buffer with one `u32` per
    /// vertex and at least one word even for an empty mesh.
    pub fn lock(mut self, locks: &'a wgpu::Buffer) -> Self {
        self.locks = Some(locks);
        self
    }
}

impl Runtime {
    /// Prepares a list of neighboring vertices for each triangle corner. Reuse these lists for
    /// [normals](VertexFansPass::normals), [smoothing](VertexFansPass::smooth) and
    /// [curvature](VertexFansPass::curvature).
    ///
    /// Used rows must contain valid vertex indices. The calculations skip triangles that repeat an
    /// index. Duplicate triangles count separately, and several triangles can share an edge.
    ///
    /// After a [weld](Self::weld), use the remapped triangles and the original vertex count.
    /// Supply [the unique positions](super::WeldPass::unique) to the calculations. No triangle
    /// refers to the unused rows at the end.
    ///
    /// Reuse the [edge ring](VertexFansPass::edges) and [corner lists](VertexFansPass::corners)
    /// that this pass builds along the way.
    pub fn vertex_fans(&self, list: IndexList<'_>) -> Result<VertexFansPass, SetupError> {
        let device = &self.0.device;
        let limits = device.limits();
        let IndexList {
            faces, vertices, ..
        } = list;
        let triangles = list.check(&limits, 6)?;
        let edges = self.edge_ring(list)?;
        let corners = self.vertex_corners(list)?;
        let fans = storage(device, "vertex fans", 24 * u64::from(faces.max(1)));
        let reports = storage(device, "fan report", 16);
        let lanes = self.0.lanes_up_to(256, &[Kernel::VertexFans]);
        let step = ([faces, vertices, 0, 0], grid(&limits, lanes, 3 * faces));
        let pass = DevicePass::from_records(
            &self.0,
            Kernel::VertexFans,
            lanes,
            &[step],
            [
                triangles,
                input("edge ring", edges.ring()),
                input("edge report", edges.reports()),
                input("vertex corners", corners.corners()),
                input("corner report", corners.reports()),
                input("vertex fans", &fans),
                input("fan report", &reports),
            ],
        )?;
        Ok(VertexFansPass {
            runtime: self.clone(),
            edges,
            corners,
            pass,
            fans,
            reports,
            faces,
            vertices,
        })
    }
}

/// Groups the triangles around each vertex into a fan. Each entry identifies the other two
/// vertices in one triangle. Encode the pass before the first calculation and again if the
/// triangle indices change. Moving vertices alone leaves the fans valid.
#[derive(Debug)]
#[must_use = "encode the pass before the passes made from it"]
pub struct VertexFansPass {
    runtime: Runtime,
    edges: EdgeRingPass,
    corners: VertexCornersPass,
    pass: DevicePass,
    fans: wgpu::Buffer,
    reports: wgpu::Buffer,
    faces: u32,
    vertices: u32,
}

impl VertexFansPass {
    /// Records commands to build the edge ring, group corners by vertex and fill the fans.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.edges.encode(encoder);
        self.corners.encode(encoder);
        self.pass.encode(encoder);
    }
    /// Returns the edge ring built by [`Self::encode`]. Its report counts edges used by just one
    /// face and edges shared by three or more faces.
    pub fn edges(&self) -> &EdgeRingPass {
        &self.edges
    }
    /// Returns the corner lists and vertex offsets built by [`Self::encode`].
    pub fn corners(&self) -> &VertexCornersPass {
        &self.corners
    }
    /// Returns the neighbor buffer for custom shaders. Each triangle row needs six `u32` words.
    /// Bind the whole buffer and use `topology::vertex_fans::read_fan` with the offsets from
    /// [`Self::corners`].
    pub fn fans(&self) -> &wgpu::Buffer {
        &self.fans
    }
    /// Returns the GPU buffer containing the WESL `FanReport`. Read the fans only when the first
    /// word is `1` (`FANS_READY`).
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }

    /// Prepares a unit normal at each vertex. Corner order determines each face's direction and
    /// area determines its weight. The result is zero if the vertex has no usable faces or the
    /// combined direction is too small to distinguish from rounding error.
    ///
    /// Supply one `vec4f` position per vertex, with at least one row. The output uses the same
    /// layout with zero in the fourth component.
    pub fn normals(&self, positions: &wgpu::Buffer) -> Result<VertexFieldPass, SetupError> {
        let values = self.rows("vertex normals", 16)?;
        self.field(Kernel::FanNormals, positions, values)
    }

    /// Prepares one [curvature estimate](crate::workgroup::VertexCurvature) per vertex. Supply one
    /// `vec4f` position per vertex, with at least one row.
    ///
    /// An edge shared by at least three faces gives `Undefined` at both ends. A triangle gives
    /// `Undefined` at all three vertices if any coordinate is nonfinite, its largest span along
    /// any coordinate axis falls outside 2⁻³⁰ through 2³⁰, or its shortest altitude is at most
    /// 1/4096 of its longest side.
    ///
    /// When separate surfaces share only a vertex, the calculation combines angles from both.
    /// Split the vertex first to measure the surfaces separately.
    pub fn curvature(&self, positions: &wgpu::Buffer) -> Result<VertexFieldPass, SetupError> {
        let values = self.rows("vertex curvature", 32)?;
        self.field(Kernel::FanCurvature, positions, values)
    }

    /// Prepares a new position buffer without changing the input. Supply one `vec4f` per vertex,
    /// with at least one row. Each round preserves the fourth component. Zero rounds copy the
    /// input.
    ///
    /// Each neighbor counts once per shared triangle. This gives all neighbors equal weight where
    /// every edge belongs to two triangles. Border vertices, locked vertices and vertices without
    /// usable faces stay fixed.
    pub fn smooth(
        &self,
        positions: &wgpu::Buffer,
        rule: FanSmoothing<'_>,
    ) -> Result<VertexFieldPass, SetupError> {
        if !(0. ..=1.).contains(&rule.factors[0]) {
            return Err(SetupError::InvalidFactor);
        }
        let locks = match rule.locks {
            Some(locks) => locks,
            None => &self.rows("no locks", 4)?,
        };
        let locks = Input::bound("locks", locks, bytes(self.vertices));
        let reports = self.report();
        let values = self.rows("smoothed positions", 16)?;
        // Use one zero-displacement round to copy the input when no rounds were requested.
        let rounds = rule.rounds.max(1);
        let factors = if rule.rounds == 0 {
            [0.; 2]
        } else {
            rule.factors
        };

        // Choose which buffer to write first so the last round always writes to values.
        let other = match rounds {
            1 => &values,
            _ => &self.rows("smoothing work", 16)?,
        };
        let (odd, even) = match rounds % 2 {
            1 => (&values, other),
            _ => (other, &values),
        };
        let pass = |factor, from, to, actions: &[u32]| {
            let [first, fans, status] = self.shared();
            let moved = input("moved positions", to);
            let report = input("vertex field report", &reports);
            self.steps(
                Kernel::FanSmooth,
                factor,
                actions,
                [
                    self.positions(from),
                    first,
                    fans,
                    status,
                    locks,
                    moved,
                    report,
                ],
            )
        };

        let [odd_factor, even_factor] = factors;
        let mut passes = vec![pass(odd_factor, positions, odd, &[BEGIN, RUN])?];
        let mut order = vec![0];
        if rounds > 1 {
            passes.push(pass(even_factor, odd, even, &[RUN])?);
            passes.push(pass(odd_factor, even, odd, &[RUN])?);
            order.extend((2..=rounds as usize).map(|round| 1 + round % 2));
        }
        order.push(passes.len());
        passes.push(pass(0., positions, &values, &[FINISH])?);
        Ok(VertexFieldPass {
            device: self.runtime.0.device.clone(),
            passes,
            order,
            values,
            reports,
        })
    }

    /// Builds the three stages shared by the normal and curvature passes.
    fn field(
        &self,
        op: Kernel,
        positions: &wgpu::Buffer,
        values: wgpu::Buffer,
    ) -> Result<VertexFieldPass, SetupError> {
        let reports = self.report();
        let [first, fans, status] = self.shared();
        let pass = self.steps(
            op,
            0.,
            &[BEGIN, RUN, FINISH],
            [
                self.positions(positions),
                first,
                fans,
                status,
                input("vertex field", &values),
                input("vertex field report", &reports),
            ],
        )?;
        Ok(VertexFieldPass {
            device: self.runtime.0.device.clone(),
            passes: vec![pass],
            order: vec![0],
            values,
            reports,
        })
    }

    fn steps<const N: usize>(
        &self,
        op: Kernel,
        factor: f32,
        actions: &[u32],
        inputs: [Input<'_>; N],
    ) -> Result<DevicePass, SetupError> {
        let limits = self.runtime.0.device.limits();
        let lanes = self.runtime.0.lanes_up_to(256, &[op]);
        let records: Vec<_> = actions
            .iter()
            .map(|&action| {
                let items = if action == RUN { self.vertices } else { 1 };
                let words = [action, self.vertices, self.faces, factor.to_bits()];
                (words, grid(&limits, lanes, items))
            })
            .collect();
        DevicePass::from_records(&self.runtime.0, op, lanes, &records, inputs)
    }

    fn positions<'a>(&self, positions: &'a wgpu::Buffer) -> Input<'a> {
        let size = 16 * u64::from(self.vertices.max(1));
        Input::bound("positions", positions, size)
    }

    fn shared(&self) -> [Input<'_>; 3] {
        [
            input("vertex starts", self.corners.first()),
            input("vertex fans", &self.fans),
            input("fan report", &self.reports),
        ]
    }

    /// Reserves one row of `stride` bytes per vertex, with a minimum of one bindable row.
    fn rows(&self, label: &'static str, stride: u64) -> Result<wgpu::Buffer, SetupError> {
        let device = &self.runtime.0.device;
        let size = stride * u64::from(self.vertices.max(1));
        require(label, size, storage_limit(&device.limits()))?;
        Ok(storage(device, label, size))
    }

    fn report(&self) -> wgpu::Buffer {
        let size = VertexFieldReport::BYTES as u64;
        storage(&self.runtime.0.device, "vertex field report", size)
    }
}

// These action codes correspond to FIELD_BEGIN, FIELD_RUN and FIELD_FINISH in fan_fields.wesl.
const BEGIN: u32 = 0;
const RUN: u32 = 1;
const FINISH: u32 = 2;

/// Computes one result per vertex from the bound positions. Each run replaces the previous output
/// and report.
#[derive(Debug)]
#[must_use = "encode the pass before using the values"]
pub struct VertexFieldPass {
    device: wgpu::Device,
    passes: Vec<DevicePass>,
    // Indices into passes, in execution order. Smoothing reuses the same passes across rounds.
    order: Vec<usize>,
    values: wgpu::Buffer,
    reports: wgpu::Buffer,
}

impl VertexFieldPass {
    /// Records the calculation. First [build the fans](VertexFansPass::encode) for the current
    /// triangle list.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        for &i in &self.order {
            self.passes[i].record(&mut pass);
        }
    }
    /// Returns the output in vertex index order. Normals and smoothed positions use `vec4f` rows.
    /// Curvature uses 32-byte [`VertexCurvature`](crate::workgroup::VertexCurvature) rows.
    pub fn values(&self) -> &wgpu::Buffer {
        &self.values
    }
    /// Returns the buffer holding one [`VertexFieldReport`]. Check for `Ready` before reading
    /// [`Self::values`].
    pub fn reports(&self) -> &wgpu::Buffer {
        &self.reports
    }
    /// Prepares to copy the report to the CPU asynchronously. Record the copy after
    /// [`Self::encode`].
    pub fn prepare_readback(&self) -> Result<ReportReadback<VertexFieldReport>, SetupError> {
        ReportReadback::for_rows(&self.device, &self.reports, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{
        Face, Gpu, UNUSED, bound, collapsed, device, device_with, encode_after_others, read,
        scramble, tangle, torus, upload,
    };
    use super::*;
    use crate::workgroup::{VertexCurvature, VertexFieldStatus as Status};
    use std::{collections::HashMap, f64::consts::PI};

    type Point = [f32; 4];
    type Wide = [f64; 3];

    fn wide(p: Point) -> Wide {
        [0, 1, 2].map(|k| f64::from(p[k]))
    }
    fn sub(a: Wide, b: Wide) -> Wide {
        [0, 1, 2].map(|k| a[k] - b[k])
    }
    fn add_scaled(sum: &mut Wide, factor: f64, a: Wide) {
        (0..3).for_each(|k| sum[k] += factor * a[k]);
    }
    fn dot(a: Wide, b: Wide) -> f64 {
        (0..3).map(|k| a[k] * b[k]).sum()
    }
    fn cross(a: Wide, b: Wide) -> Wide {
        [0, 1, 2].map(|k| {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            a[i] * b[j] - a[j] * b[i]
        })
    }

    /// CPU reference data for each vertex. Each pair lists the next and previous vertices in one
    /// triangle, preserving its orientation.
    struct Around {
        sides: Vec<Vec<[u32; 2]>>,
        faces_on: HashMap<[u32; 2], u32>,
    }

    impl Around {
        fn new(list: &[Face], vertices: usize) -> Self {
            let mut sides = vec![Vec::new(); vertices];
            let mut faces_on = HashMap::new();
            for &v in list.iter().filter(|&&v| !collapsed(v)) {
                for [a, b, c] in [v, [v[1], v[2], v[0]], [v[2], v[0], v[1]]] {
                    sides[a as usize].push([b, c]);
                    *faces_on.entry([a.min(b), a.max(b)]).or_default() += 1;
                }
            }
            Self { sides, faces_on }
        }

        /// Counts faces sharing this edge in either direction.
        fn faces_on(&self, a: usize, b: u32) -> u32 {
            let a = a as u32;
            self.faces_on[&[a.min(b), a.max(b)]]
        }

        fn on_border(&self, v: usize) -> bool {
            let mut ends = self.sides[v].iter().flatten();
            ends.any(|&far| self.faces_on(v, far) == 1)
        }

        fn normals(&self, points: &[Point]) -> Vec<Wide> {
            let normal = |(v, sides): (usize, &Vec<[u32; 2]>)| {
                let p = wide(points[v]);
                let mut sum = [0.; 3];
                for far in sides {
                    let [q, r] = far.map(|far| sub(wide(points[far as usize]), p));
                    add_scaled(&mut sum, 1., cross(q, r));
                }
                let length = dot(sum, sum).sqrt();
                sum.map(|x| if length == 0. { 0. } else { x / length })
            };
            self.sides.iter().enumerate().map(normal).collect()
        }

        /// Computes one smoothing round by adding each neighbor's displacement once per shared
        /// face.
        fn smooth(&self, points: &[Wide], factor: f64, locks: &[u32]) -> Vec<Wide> {
            let moved = |(v, &p): (usize, &Wide)| {
                let sides = &self.sides[v];
                if locks[v] != 0 || sides.is_empty() || self.on_border(v) {
                    return p;
                }
                let mut result = p;
                for &far in sides.iter().flatten() {
                    let toward = sub(points[far as usize], p);
                    add_scaled(&mut result, factor / (2 * sides.len()) as f64, toward);
                }
                result
            };
            points.iter().enumerate().map(moved).collect()
        }

        /// Computes each angle directly from the cross product length and dot product, then sums
        /// the angles in double precision.
        fn curvature(&self, points: &[Point], v: usize) -> Curvature {
            let sides = &self.sides[v];
            if sides.is_empty() {
                return Curvature::Isolated;
            }
            let p = wide(points[v]);
            let (mut normal, mut area, mut angles) = ([0.; 3], 0., 0.);
            let mut usable = true;
            for far in sides {
                let [q, r] = far.map(|far| wide(points[far as usize]));
                let [pq, pr, qr] = [sub(q, p), sub(r, p), sub(r, q)];
                let n = cross(pq, pr);
                let twice = dot(n, n).sqrt();
                let longest = [pq, pr, qr]
                    .map(|e| dot(e, e))
                    .into_iter()
                    .fold(0., f64::max);
                usable &=
                    twice > longest / 4096. && far.iter().all(|&far| self.faces_on(v, far) < 3);
                // The dot product divided by twice the area gives the cotangent opposite each
                // edge.
                add_scaled(&mut normal, 0.5 * dot(pr, qr) / twice, sub(p, q));
                add_scaled(&mut normal, -0.5 * dot(pq, qr) / twice, sub(p, r));
                area += twice / 6.;
                angles += twice.atan2(dot(pq, pr));
            }
            if !usable {
                return Curvature::Undefined;
            }
            if self.on_border(v) {
                let turn = PI - angles;
                return Curvature::Boundary { area, turn };
            }
            let normal = normal.map(|x| x / (2. * area));
            let defect = 2. * PI - angles;
            Curvature::Interior {
                normal,
                area,
                defect,
            }
        }
    }

    #[derive(Debug)]
    enum Curvature {
        Interior {
            normal: Wide,
            area: f64,
            defect: f64,
        },
        Boundary {
            area: f64,
            turn: f64,
        },
        Isolated,
        Undefined,
    }

    fn close(a: impl Into<f64>, b: f64, tolerance: f64) -> bool {
        (a.into() - b).abs() <= tolerance * b.abs().max(1.)
    }

    fn near(a: Point, b: Wide, tolerance: f64) -> bool {
        (0..3).all(|k| close(a[k], b[k], tolerance))
    }

    fn rows<T: bytemuck::AnyBitPattern + bytemuck::NoUninit>(bytes: &[u8]) -> Vec<T> {
        bytemuck::pod_collect_to_vec(bytes)
    }

    fn report(bytes: &[u8]) -> VertexFieldReport {
        VertexFieldReport::from_bytes(bytes).unwrap()
    }

    fn list(triangles: &wgpu::Buffer, faces: usize, vertices: usize) -> IndexList<'_> {
        IndexList {
            triangles,
            faces: faces as u32,
            vertices: vertices as u32,
        }
    }

    /// Checks GPU results against independent CPU calculations after reusing the buffers for other
    /// triangle lists.
    fn check(gpu: &Gpu, triangles: &[Face], points: &[Point], context: &str) {
        let target = bound(gpu, triangles);
        let source = upload(gpu, points);
        let locks: Vec<_> = (0..points.len() as u32)
            .map(|v| u32::from(v % 7 == 3))
            .collect();
        let lock_rows = upload(gpu, &locks);

        let rule = FanSmoothing::laplacian(0.75, 1);
        let fans = Runtime::new(&gpu.0)
            .vertex_fans(list(&target, triangles.len(), points.len()))
            .unwrap();
        let normals = fans.normals(&source).unwrap();
        let curvature = fans.curvature(&source).unwrap();
        let once = fans.smooth(&source, rule.lock(&lock_rows)).unwrap();
        let pairs = fans.smooth(&source, FanSmoothing::taubin(2)).unwrap();
        let thrice = fans
            .smooth(&source, FanSmoothing::laplacian(0.75, 3))
            .unwrap();
        let fields = [&normals, &curvature, &once, &pairs, &thrice];
        let encoder = encode_after_others(gpu, triangles, &target, |encoder| {
            fans.encode(encoder);
            fields.iter().for_each(|field| field.encode(encoder));
        });
        let reports = read(gpu, encoder, fields.map(VertexFieldPass::reports));
        let encoder = gpu.0.create_command_encoder(&Default::default());
        let values = read(gpu, encoder, fields.map(VertexFieldPass::values));
        let reports = reports.map(|bytes| report(&bytes));
        for report in reports {
            assert_eq!(report.status, Status::Ready, "{context}");
        }

        // A zero normal counts as undefined only when the vertex has faces. Allow for rounding
        // when nearly opposing faces cancel before normalization.
        let around = Around::new(triangles, points.len());
        let expected = around.normals(points);
        let canceled = expected.iter().zip(&around.sides);
        let canceled = canceled.filter(|&(&n, sides)| n == [0.; 3] && !sides.is_empty());
        assert_eq!(reports[0].undefined as usize, canceled.count(), "{context}");
        for (v, (&n, &e)) in rows::<Point>(&values[0]).iter().zip(&expected).enumerate() {
            assert!(
                near(n, e, 2e-4) && n[3] == 0.,
                "{context}, normal {v}: {n:?} {e:?}"
            );
        }

        // Compare locked, odd-round and even-round results. Allow for rounding across rounds but
        // require the fourth component to match exactly.
        let start: Vec<_> = points.iter().map(|&p| wide(p)).collect();
        let free = vec![0; points.len()];
        let single = around.smooth(&start, 0.75, &locks);
        let repeat = |factors: &[f64]| {
            let rounds = factors.iter();
            rounds.fold(start.clone(), |points, &factor| {
                around.smooth(&points, factor, &free)
            })
        };
        let pairs = repeat(&[0.5, -0.53, 0.5, -0.53]);
        let thrice = repeat(&[0.75; 3]);
        for (bytes, expected) in [
            (&values[2], single),
            (&values[3], pairs),
            (&values[4], thrice),
        ] {
            for (v, (&p, &e)) in rows::<Point>(bytes).iter().zip(&expected).enumerate() {
                let kept = p[3] == points[v][3];
                assert!(
                    near(p, e, 1e-5) && kept,
                    "{context}, moved {v}: {p:?} {e:?}"
                );
            }
        }

        // Compare the curvature category and measurements at each vertex, then check the total
        // number of undefined results.
        let mut undefined = 0;
        for (v, row) in values[1].as_chunks::<32>().0[..points.len()]
            .iter()
            .enumerate()
        {
            let row = VertexCurvature::from_bytes(row).unwrap();
            let expected = around.curvature(points, v);
            let mut neighbors: Vec<_> = around.sides[v].iter().flatten().collect();
            neighbors.sort();
            neighbors.dedup();
            let ok = match (row, &expected) {
                (
                    VertexCurvature::Interior {
                        mean_normal: [x, y, z],
                        area,
                        angle_defect,
                        gaussian,
                        valence,
                    },
                    &Curvature::Interior {
                        normal,
                        area: a,
                        defect,
                    },
                ) => {
                    // Dividing by a small area amplifies errors in the angle sum and in the
                    // weighted edge vectors. Scale the angle tolerance by the same divisor for
                    // Gaussian curvature.
                    near([x, y, z, 0.], normal, 3e-3)
                        && close(area, a, 1e-5)
                        && close(angle_defect, defect, 1e-5)
                        && (f64::from(gaussian) - defect / a).abs() <= 1e-5 / a.min(1.) + 1e-3
                        && valence as usize == neighbors.len()
                }
                (
                    VertexCurvature::Boundary {
                        area,
                        turn,
                        valence,
                    },
                    &Curvature::Boundary { area: a, turn: t },
                ) => {
                    let same = valence as usize == neighbors.len();
                    close(area, a, 1e-5) && close(turn, t, 1e-5) && same
                }
                (VertexCurvature::Isolated, Curvature::Isolated) => true,
                (VertexCurvature::Undefined { .. }, Curvature::Undefined) => {
                    undefined += 1;
                    true
                }
                _ => false,
            };
            assert!(ok, "{context}, curvature {v}: {row:?} {expected:?}");
        }
        assert_eq!(reports[1].undefined, undefined, "{context}");
    }

    fn scattered(vertices: u32) -> Vec<Point> {
        let coordinate = |seed| (scramble(seed) % 20_011) as f32 / 10_000. - 1.;
        (0..vertices)
            .map(|v| {
                let [x, y, z] = [0, 1, 2].map(|k| coordinate(3 * v + k + 91));
                [x, y, z, v as f32]
            })
            .collect()
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn fields_match_a_cpu_calculation() {
        let gpu = device();
        let (points, mut faces) = torus();
        check(&gpu, &faces, &points, "closed torus");
        // Remove groups of triangles to test borders and isolated vertices on the same mesh.
        for block in faces.chunks_mut(97) {
            let holes = block.len().min(13);
            block[..holes].fill(UNUSED);
        }
        check(&gpu, &faces, &points, "torus with holes");
        for (faces, vertices) in [(1, 3), (60, 12), (400, 300), (5_000, 900)] {
            let context = format!("{faces} mixed faces");
            check(
                &gpu,
                &tangle(faces, vertices),
                &scattered(vertices),
                &context,
            );
        }
        check(&gpu, &[UNUSED; 4], &scattered(5), "only unused rows");
        check(&gpu, &[], &scattered(5), "no rows");
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn narrow_dispatches_match_a_cpu_calculation() {
        // Limit the dispatch width so even the vertex calculation spans multiple rows of
        // workgroups.
        for (lanes, groups) in [(256, 7), (128, 14), (64, 28)] {
            let gpu = device_with(wgpu::Limits {
                max_compute_workgroups_per_dimension: groups,
                max_compute_invocations_per_workgroup: lanes,
                max_compute_workgroup_size_x: lanes,
                ..Default::default()
            });
            let context = format!("{lanes} lanes");
            check(&gpu, &tangle(900, 2_000), &scattered(2_000), &context);
        }
    }

    /// Builds the fans, runs one calculation and reads back its report and output bytes.
    fn run(
        gpu: &Gpu,
        fans: &VertexFansPass,
        field: &VertexFieldPass,
    ) -> (VertexFieldReport, Vec<u8>) {
        let mut encoder = gpu.0.create_command_encoder(&Default::default());
        fans.encode(&mut encoder);
        field.encode(&mut encoder);
        let [bytes, values] = read(gpu, encoder, [field.reports(), field.values()]);
        (report(&bytes), values)
    }

    fn octahedron(scale: f32) -> (Vec<Point>, Vec<Face>) {
        let points = [0, 1, 2, 3, 4, 5].map(|v: usize| {
            let mut p = [0., 0., 0., v as f32];
            p[v / 2] = if v.is_multiple_of(2) { scale } else { -scale };
            p
        });
        let faces = vec![
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        (points.to_vec(), faces)
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn an_octahedron_has_known_values_at_any_scale() {
        let gpu = device();
        // At the smallest scale, squaring an area directly would underflow in f32.
        for scale in [1e-12f32, 1e-8, 1., 1e8] {
            let (points, faces) = octahedron(scale);
            let triangles = upload(&gpu, &faces);
            let source = upload(&gpu, &points);
            let fans = Runtime::new(&gpu.0)
                .vertex_fans(list(&triangles, 8, 6))
                .unwrap();

            let (report, values) = run(&gpu, &fans, &fans.normals(&source).unwrap());
            assert_eq!((report.status, report.undefined), (Status::Ready, 0));
            for (n, p) in rows::<Point>(&values).into_iter().zip(&points) {
                assert!(
                    near(n, wide(*p).map(|x| x / f64::from(scale)), 1e-6),
                    "{scale}: {n:?}"
                );
            }

            // Four 60-degree corners leave a 120-degree deficit at each vertex. Only the smallest
            // mesh falls below the minimum coordinate span for curvature.
            let (report, values) = run(&gpu, &fans, &fans.curvature(&source).unwrap());
            if scale < 1e-9 {
                assert_eq!((report.status, report.undefined), (Status::Ready, 6));
                continue;
            }
            assert_eq!((report.status, report.undefined), (Status::Ready, 0));
            for row in values.as_chunks::<32>().0 {
                let Some(VertexCurvature::Interior {
                    area,
                    angle_defect,
                    valence: 4,
                    ..
                }) = VertexCurvature::from_bytes(row)
                else {
                    panic!("{scale}: {:?}", VertexCurvature::from_bytes(row));
                };
                let unit = f64::from(area) / f64::from(scale).powi(2);
                assert!(close(unit, 2. / 3f64.sqrt(), 1e-5), "{scale}: {unit}");
                assert!(
                    close(angle_defect, 2. * PI / 3., 1e-6),
                    "{scale}: {angle_defect}"
                );
            }

            // Each vertex has four neighbors in two opposite pairs. Their average is the center,
            // so a full step moves every vertex there. Zero rounds must preserve the original
            // positions.
            let center = fans
                .smooth(&source, FanSmoothing::laplacian(1., 1))
                .unwrap();
            let (_, values) = run(&gpu, &fans, &center);
            for (v, p) in rows::<Point>(&values).into_iter().enumerate() {
                let centered = p[..3].iter().all(|x| x.abs() <= 1e-6 * scale);
                assert!(centered && p[3] == v as f32, "{scale}: {p:?}");
            }
            let copy = fans
                .smooth(&source, FanSmoothing::laplacian(1., 0))
                .unwrap();
            let (_, values) = run(&gpu, &fans, &copy);
            assert_eq!(rows::<Point>(&values), points);
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn failures_name_the_first_vertex() {
        let gpu = device();
        let (mut points, faces) = octahedron(1.);
        points.push([f32::NAN; 4]);
        let triangles = upload(&gpu, &faces);
        let source = upload(&gpu, &points);
        let runtime = Runtime::new(&gpu.0);
        let fans = runtime.vertex_fans(list(&triangles, 8, 7)).unwrap();

        // An unreferenced row containing NaNs must leave all three calculations usable.
        for field in [
            fans.normals(&source).unwrap(),
            fans.curvature(&source).unwrap(),
            fans.smooth(&source, FanSmoothing::taubin(1)).unwrap(),
        ] {
            let (report, _) = run(&gpu, &fans, &field);
            assert_eq!((report.status, report.undefined), (Status::Ready, 0));
        }

        points[3][1] = f32::NAN;
        points[5][2] = f32::INFINITY;
        let source = upload(&gpu, &points);
        // Vertex 0 uses both invalid neighbors for its normal. Locking every vertex prevents
        // smoothing from spreading invalid coordinates but still exposes the first bad input at
        // vertex 3.
        let bad = |vertex| Status::NonFinite { vertex };
        let (report, _) = run(&gpu, &fans, &fans.normals(&source).unwrap());
        assert_eq!((report.status, report.undefined), (bad(0), 0));
        let locks = upload(&gpu, &[1; 7]);
        let rule = FanSmoothing::laplacian(0.5, 3).lock(&locks);
        let (report, _) = run(&gpu, &fans, &fans.smooth(&source, rule).unwrap());
        assert_eq!(report.status, bad(3));

        // Invalid coordinates affect all six vertices of the octahedron. The extra vertex remains
        // isolated and the curvature report still succeeds.
        let (report, values) = run(&gpu, &fans, &fans.curvature(&source).unwrap());
        assert_eq!((report.status, report.undefined), (Status::Ready, 6));
        let last = VertexCurvature::from_bytes(&values[6 * 32..]);
        assert_eq!(last, Some(VertexCurvature::Isolated));

        // Declaring only five vertices makes index 5 invalid for every calculation.
        let short = runtime.vertex_fans(list(&triangles, 8, 5)).unwrap();
        for field in [
            short.normals(&source).unwrap(),
            short.curvature(&source).unwrap(),
            short.smooth(&source, FanSmoothing::taubin(1)).unwrap(),
        ] {
            let (report, _) = run(&gpu, &short, &field);
            assert_eq!(report.status, Status::InvalidInput);
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn one_vertex_can_have_a_million_faces() {
        let gpu = device();
        const MOST: u32 = 1 << 20;
        // Every triangle shares vertex 1 at the center of a circular arc. Test the exact corner
        // limit and then exceed it by one.
        for faces in [MOST, MOST + 1] {
            let vertices = faces + 3;
            let fan: Vec<Face> = (0..faces).map(|i| [1, 2 + i, 3 + i]).collect();
            let points: Vec<Point> = (0..vertices)
                .map(|v| {
                    let angle = 6. * f64::from(v) / f64::from(vertices);
                    let radius = if v == 1 { 0. } else { 1. };
                    [
                        angle.cos() as f32 * radius,
                        angle.sin() as f32 * radius,
                        0.,
                        1.,
                    ]
                })
                .collect();
            let triangles = upload(&gpu, &fan);
            let source = upload(&gpu, &points);
            let fans = Runtime::new(&gpu.0)
                .vertex_fans(list(&triangles, fan.len(), points.len()))
                .unwrap();
            let (report, values) = run(&gpu, &fans, &fans.normals(&source).unwrap());
            if faces == MOST {
                assert_eq!(report.status, Status::Ready);
                assert_eq!(rows::<Point>(&values)[1], [0., 0., 1., 0.]);
            } else {
                assert_eq!(report.status, Status::TooManyFaces { vertex: 1 });
            }
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn bad_settings_are_refused() {
        let gpu = device();
        let (points, faces) = octahedron(1.);
        let triangles = upload(&gpu, &faces);
        let source = upload(&gpu, &points);
        let fans = Runtime::new(&gpu.0)
            .vertex_fans(list(&triangles, 8, 6))
            .unwrap();
        for factor in [-0.1, 1.1, f32::NAN] {
            let result = fans.smooth(&source, FanSmoothing::laplacian(factor, 1));
            assert_eq!(result.unwrap_err(), SetupError::InvalidFactor);
        }
        let short = upload(&gpu, &points[..5]);
        for result in [
            fans.normals(&short),
            fans.curvature(&short),
            fans.smooth(&short, FanSmoothing::taubin(1)),
            fans.smooth(
                &source,
                FanSmoothing::taubin(1).lock(&upload(&gpu, &[0; 5])),
            ),
        ] {
            assert!(matches!(result, Err(SetupError::TooShort { .. })));
        }

        // At 100,000 vertices the 2 MiB limit admits 16-byte normals but rules out 32-byte
        // curvature rows.
        let small = device_with(wgpu::Limits {
            max_buffer_size: 1 << 21,
            max_storage_buffer_binding_size: 1 << 21,
            ..Default::default()
        });
        let points = upload(&small, &vec![[0f32; 4]; 100_000]);
        let triangles = upload(&small, &[[0u32, 1, 2]]);
        let fans = Runtime::new(&small.0)
            .vertex_fans(list(&triangles, 1, 100_000))
            .unwrap();
        assert!(fans.normals(&points).is_ok());
        let result = fans.curvature(&points);
        assert!(matches!(result, Err(SetupError::Limit { .. })));
    }
}
