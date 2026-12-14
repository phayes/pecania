//! Small direct Boolean experiments. Queue completion, report readback,
//! CPU topology adoption and the reference volume are part of the cost.
use super::{app, pairs::Shape};
use mopmesh::{
    wgpu,
    workgroup::{
        Batch, BooleanOp, BooleanReport, BooleanStatus, ClassificationReport, PairJob, PairReport,
        RefinementReport, SplitPolicy,
        gpu::{
            CheckedMesh, Intersections, Positions, Preparation, PreparedPair, PreparedSolid,
            Refinement, Runtime,
        },
    },
};

pub struct Lab {
    pub d: wgpu::Device,
    pub q: wgpu::Queue,
    pub runtime: Runtime,
}
pub struct Operands {
    pub positions: Positions,
    pub solid: PreparedSolid,
    pub(crate) candidates: u32,
    pub slots: u32,
    jobs: wgpu::Buffer,
}
pub struct Classified {
    jobs: u32,
    cuts: Intersections,
    pub split: Refinement,
    pub pair: PreparedPair,
}
#[cfg(feature = "workgroup-bench")]
impl Classified {
    /// Drop compact face storage before allocating the retry. Only
    /// the original intersection buffers need to survive the readback.
    pub fn retry_wide(self, slots: u32, e: &mut wgpu::CommandEncoder) -> Self {
        let Self {
            jobs,
            cuts,
            split,
            pair,
        } = self;
        drop((split, pair));
        let split = cuts.corefine_with_policy(slots, SplitPolicy::Wide).unwrap();
        let pair = split.classify().unwrap();
        split.encode(e);
        pair.encode(e);
        Self {
            jobs,
            cuts,
            split,
            pair,
        }
    }
}

pub struct Output {
    pub boolean: BooleanReport,
    pub pairs: PairReport,
    pub split: RefinementReport,
    pub labels: ClassificationReport,
    pub shape: Shape,
    pub origins: Vec<u32>,
    pub weights: Vec<[[f64; 3]; 3]>,
    pub cut_vertices: usize,
    pub split_faces: usize,
    pub components: u32,
    pub genus: u32,
    pub volume: f64,
    // Reserved by selected retained buffers over all jobs (see experiment).
    pub pair_bytes: u64,
}

impl Lab {
    pub fn new() -> Self {
        let (d, q) = app::device();
        let runtime = Runtime::new(&d);
        Self { d, q, runtime }
    }
    pub fn certify(&self, shape: &Shape) {
        self.certify_genus(shape, 1);
    }
    pub fn certify_genus(&self, shape: &Shape, genus: u32) {
        use mopmesh::workgroup::{SolidReport, SolidStatus};
        let batch = Batch::build(&[shape.input()]).unwrap();
        let view = batch.mesh(0).unwrap();
        let topo = view.surface_topology().unwrap();
        assert_eq!(
            (topo.components(), topo.total_genus(), topo.boundary_loops()),
            (1, genus, 0)
        );
        let gpu = self.runtime.upload(&batch).unwrap();
        let positions = gpu
            .positions(&app::storage(&self.d, "simplified", &shape.xyz))
            .unwrap();
        let solid = gpu
            .prepare_geometry(&positions, Preparation::new(shape.faces.len() as u32))
            .unwrap()
            .validate_solid()
            .unwrap();
        let mut encoder = self.d.create_command_encoder(&Default::default());
        positions.mark_written(&mut encoder);
        solid.encode_capture(&mut encoder);
        solid.encode_validation(&mut encoder);
        let words = app::finish(&self.d, &self.q, encoder, &[solid.reports()]);
        let report = SolidReport::from_bytes(bytemuck::cast_slice(&words)).unwrap();
        assert_eq!(report.status, SolidStatus::Solid, "{report:?}");
    }
    pub fn operands(&self, shapes: &[Shape], jobs: &[(u32, u32)], candidates: u32) -> Operands {
        let batch = Batch::build(&shapes.iter().map(Shape::input).collect::<Vec<_>>()).unwrap();
        let gpu = self.runtime.upload(&batch).unwrap();
        let xyz = shapes
            .iter()
            .flat_map(|s| s.xyz.iter().copied())
            .collect::<Vec<_>>();
        let points = app::storage(&self.d, "source", &xyz);
        let positions = gpu.positions(&points).unwrap();
        let limit = shapes.iter().map(|s| s.faces.len() as u32).max().unwrap();
        let solid = gpu
            .prepare_geometry(&positions, Preparation::new(limit))
            .unwrap()
            .validate_solid()
            .unwrap();
        let slots = jobs
            .iter()
            .map(|&(a, b)| (shapes[a as usize].faces.len() + shapes[b as usize].faces.len()) as u32)
            .max()
            .unwrap();
        let jobs = app::storage(
            &self.d,
            "jobs",
            &jobs
                .iter()
                .map(|&(a, b)| PairJob::new(a, b, 1, 1).words())
                .collect::<Vec<_>>(),
        );
        Operands {
            positions,
            solid,
            candidates,
            slots,
            jobs,
        }
    }

    pub fn run(&self, src: &Operands, op: BooleanOp, capacity: u32, capture: bool) -> Vec<Output> {
        let mut e = self.d.create_command_encoder(&Default::default());
        let classified = self.classify(src, capture, &mut e);
        self.select(&classified, op, capacity, e)
    }

    pub fn classify(
        &self,
        src: &Operands,
        capture: bool,
        e: &mut wgpu::CommandEncoder,
    ) -> Classified {
        if capture {
            src.positions.mark_written(e);
            src.solid.encode_capture(e);
            src.solid.encode_validation(e);
        }
        self.classify_with(src, SplitPolicy::Compact, e)
    }

    pub fn refine(
        &self,
        cuts: Intersections,
        jobs: u32,
        slots: u32,
        e: &mut wgpu::CommandEncoder,
    ) -> Classified {
        self.refine_with(cuts, jobs, slots, SplitPolicy::Compact, e)
    }

    pub fn classify_with(
        &self,
        src: &Operands,
        policy: SplitPolicy,
        e: &mut wgpu::CommandEncoder,
    ) -> Classified {
        let jobs = (src.jobs.size() / 16) as u32;
        let cuts = src
            .solid
            .intersections(&src.jobs, jobs, src.candidates)
            .unwrap();
        self.refine_with(cuts, jobs, src.slots, policy, e)
    }

    fn refine_with(
        &self,
        cuts: Intersections,
        jobs: u32,
        slots: u32,
        policy: SplitPolicy,
        e: &mut wgpu::CommandEncoder,
    ) -> Classified {
        let split = cuts.corefine_with_policy(slots, policy).unwrap();
        let pair = split.classify().unwrap();
        cuts.encode(e);
        split.encode(e);
        pair.encode(e);
        Classified {
            jobs,
            cuts,
            split,
            pair,
        }
    }

    pub fn select(
        &self,
        set: &Classified,
        op: BooleanOp,
        capacity: u32,
        e: wgpu::CommandEncoder,
    ) -> Vec<Output> {
        self.publish(set, op, capacity, e, false).0
    }
    pub fn publish(
        &self,
        set: &Classified,
        op: BooleanOp,
        capacity: u32,
        mut e: wgpu::CommandEncoder,
        with_origins: bool,
    ) -> (Vec<Output>, CheckedMesh) {
        assert_ne!(op, BooleanOp::Xor);
        let Classified {
            jobs,
            cuts,
            split,
            pair,
        } = set;
        let jobs = *jobs;
        let out = pair
            .construct(op, capacity)
            .unwrap()
            .encode(&mut e)
            .prepare_geometry()
            .unwrap()
            .validate_solid()
            .unwrap()
            .encode(&mut e);
        let format = split.layout();
        assert_eq!(format, pair.layout());
        assert_eq!(format, out.layout());
        let mut buffers = vec![
            cuts.reports(),
            split.reports(),
            pair.reports(),
            out.reports(),
            out.positions().values(),
            out.batch().mesh(),
        ];
        if with_origins {
            buffers.extend([out.origins(), out.triangles(), split.faces()]);
        }
        let raw = app::finish(&self.d, &self.q, e, &buffers);
        let n = 16 * jobs as usize;
        let (reports, raw) = raw.split_at(4 * n);
        let (points, raw) = raw.split_at(out.positions().values().size() as usize / 4);
        let (words, extra) = raw.split_at(out.batch().mesh().size() as usize / 4);
        let batch = Batch::from_words(words.to_vec()).unwrap();
        let results = (0..jobs as usize)
            .map(|j| {
                let at = |stage: usize| {
                    bytemuck::cast_slice::<u32, u8>(&reports[stage * n + 16 * j..][..16])
                };
                let boolean = BooleanReport::from_bytes_with_layout(at(3), format).unwrap();
                let layout = batch.layout().meshes()[j];
                let view = batch.mesh(j).unwrap();
                let topology = view.surface_topology().unwrap();
                assert_eq!(topology.boundary_loops(), 0);
                if boolean.status == BooleanStatus::Valid {
                    assert_eq!(boolean.faces, layout.face_count);
                    assert_eq!(boolean.vertices, layout.vertex_count);
                } else {
                    assert_eq!((layout.face_count, layout.vertex_count), (0, 0));
                }
                let shape = Shape {
                    faces: (0..layout.face_count)
                        .map(|i| view.face_vertices(i).unwrap())
                        .collect(),
                    xyz: (0..layout.vertex_count)
                        .map(|v| {
                            std::array::from_fn(|k| {
                                f32::from_bits(points[4 * (layout.vertex_base + v) as usize + k])
                            })
                        })
                        .collect(),
                };
                let mut added = std::collections::BTreeSet::new();
                let mut split_faces = 0;
                let mut weights = Vec::new();
                let origins = if with_origins {
                    let (origins, indices) = extra.split_at(out.origins().size() as usize / 4);
                    let base = layout.face_base as usize;
                    let n = layout.face_count as usize;
                    assert_eq!(&indices[3 * base..][..3 * n], shape.faces.as_flattened());
                    let faces = &indices[out.triangles().size() as usize / 4..];
                    let stride = format.face_bytes() as usize / 4;
                    let pieces = 8 * format.corners() as usize;
                    let row =
                        |id: u32| &faces[stride * (boolean.source_base + id) as usize..][..stride];
                    if boolean.status == BooleanStatus::Valid {
                        for id in 0..boolean.source_faces.iter().sum() {
                            let r = row(id);
                            split_faces += usize::from(r[stride - 3] > 1);
                            for k in 3..r[stride - 4] as usize {
                                added.insert([r[8 * k], r[8 * k + 1], r[8 * k + 2]]);
                            }
                        }
                    }
                    for &o in &origins[base..][..n] {
                        let r = row((o & 0x7fffffff) >> 6);
                        let k = (o & 63) as usize;
                        assert!(k < r[stride - 3] as usize);
                        weights.push([0, 1, 2].map(|j| {
                            let c = if o >> 31 != 0 && j != 0 { 3 - j } else { j };
                            let v = r[pieces + 4 * k + c] as usize;
                            [0, 1, 2].map(|i| f64::from(f32::from_bits(r[8 * v + 4 + i])))
                        }));
                    }
                    origins[base..][..n].to_vec()
                } else {
                    vec![]
                };
                Output {
                    origins,
                    weights,
                    cut_vertices: added.len(),
                    split_faces,
                    boolean,
                    pairs: PairReport::from_bytes(at(0)).unwrap(),
                    split: RefinementReport::from_bytes_with_layout(at(1), format).unwrap(),
                    labels: ClassificationReport::from_bytes_with_layout(at(2), format).unwrap(),
                    components: topology.components(),
                    genus: topology.total_genus(),
                    volume: volume(&shape),
                    pair_bytes: [
                        cuts.reports(),
                        cuts.faces(),
                        cuts.cuts(),
                        split.reports(),
                        split.faces(),
                        split.links(),
                        pair.reports(),
                        pair.labels(),
                        pair.sides(),
                    ]
                    .iter()
                    .map(|b| b.size())
                    .sum(),
                    shape,
                }
            })
            .collect();
        (results, out)
    }
}
pub fn volume(shape: &Shape) -> f64 {
    shape
        .faces
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| shape.xyz[i as usize].map(f64::from));
            (0..3)
                .map(|i| {
                    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                    a[i] * (b[j] * c[k] - b[k] * c[j])
                })
                .sum::<f64>()
        })
        .sum::<f64>()
        / 6.
}
