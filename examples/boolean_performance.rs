//! Reproduce the prepared bunny minus teapot comparison in docs/boolean_performance.md.
//! Supply the directory with the two prepared OFF files. Nothing is downloaded.
#[allow(dead_code)]
#[path = "support/buffers.rs"]
mod buffers;
use pecania::wgpu::{self, util::DeviceExt};
use pecania::workgroup::{
    BooleanOp, BooleanReport, BooleanStatus, Checks, Counts, MeshCheckReport, PairJob, SolidReport,
    SolidStatus, SplitLayout,
    gpu::{BooleanOptions, GpuBatch, Preparation, PreparedSolid, TriangleBuilder},
};
use std::{env, path::Path, time::Instant};

const SLOTS: u32 = 2150;
const CAPACITY: u32 = 4096;
const OPS: [BooleanOp; 4] = [
    BooleanOp::Difference,
    BooleanOp::Intersection,
    BooleanOp::ReverseDifference,
    BooleanOp::Union,
];

struct Shape {
    xyz: Vec<[f32; 4]>,
    faces: Vec<[u32; 3]>,
}
struct Model {
    xyz: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    extent: [f64; 3],
}

impl Model {
    // The fixture generator writes plain triangular OFF, without attributes.
    fn read(dir: &Path, name: &str, fingerprint: u64) -> Self {
        let text = std::fs::read_to_string(dir.join(format!("{name}.off"))).unwrap();
        // Catch mismatched fixtures before timing a different workload.
        let hash = text.bytes().fold(0xcbf29ce484222325u64, |a, b| {
            (a ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        assert_eq!(hash, fingerprint, "unexpected {name}.off");
        let mut fields = text.split_whitespace();
        assert_eq!(fields.next(), Some("OFF"));
        let mut number = || fields.next().unwrap().parse::<usize>().unwrap();
        let (nv, nf, _) = (number(), number(), number());
        assert!((4..=1000).contains(&nv) && (4..=1500).contains(&nf));
        let mut xyz: Vec<[f64; 3]> = (0..nv)
            .map(|_| std::array::from_fn(|_| fields.next().unwrap().parse().unwrap()))
            .collect();
        let mut faces = Vec::with_capacity(nf);
        for _ in 0..nf {
            assert_eq!(fields.next(), Some("3"));
            faces.push(std::array::from_fn(|_| {
                let v = fields.next().unwrap().parse::<u32>().unwrap();
                assert!(v < nv as u32);
                v
            }));
        }
        assert!(fields.next().is_none());
        // Center the bounds and give the longest axis extent one.
        let mut lo = xyz[0];
        let mut hi = lo;
        for p in &xyz {
            for k in 0..3 {
                assert!(p[k].is_finite());
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let size = [0, 1, 2].map(|k| hi[k] - lo[k]);
        let longest = size.into_iter().fold(0., f64::max);
        assert!(longest > 0.);
        for p in &mut xyz {
            for k in 0..3 {
                p[k] = (p[k] - (hi[k] + lo[k]) * 0.5) / longest;
            }
        }
        Self {
            xyz,
            faces,
            extent: size.map(|x| x / longest),
        }
    }

    fn place(&self, delta: [f64; 3]) -> Shape {
        // Round the model and translation separately. All placements
        // then have identical edge vectors, even for very thin teeth.
        let size = 3.;
        let grid = 1048576.;
        let origin = delta.map(|d| 4. * size + (d * grid).round_ties_even() / grid);
        let xyz = self
            .xyz
            .iter()
            .map(|p| {
                let [x, y, z] = [0, 1, 2].map(|k| {
                    let x = origin[k] + (p[k] * size * grid).round_ties_even() / grid;
                    assert_eq!(f64::from(x as f32), x);
                    x as f32
                });
                [x, y, z, 1.]
            })
            .collect();
        Shape {
            xyz,
            faces: self.faces.clone(),
        }
    }
}

fn storage<T: bytemuck::Pod>(d: &wgpu::Device, words: &[T]) -> wgpu::Buffer {
    d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        usage: wgpu::BufferUsages::STORAGE,
        contents: bytemuck::cast_slice(words),
    })
}
fn prepare(d: &wgpu::Device, q: &wgpu::Queue, shapes: &[Shape]) -> PreparedSolid {
    let caps = shapes
        .iter()
        .map(|s| Counts {
            vertices: s.xyz.len() as u32,
            edges: 3 * s.faces.len() as u32 / 2,
            faces: s.faces.len() as u32,
        })
        .collect::<Vec<_>>();
    let mut e = d.create_command_encoder(&Default::default());
    let gpu = GpuBatch::allocate_empty(d, &mut e, &caps).unwrap();
    let n = caps
        .iter()
        .map(|c| [c.vertices, c.faces])
        .collect::<Vec<_>>();
    let f = shapes
        .iter()
        .flat_map(|s| &s.faces)
        .copied()
        .collect::<Vec<_>>();
    let v = shapes
        .iter()
        .flat_map(|s| &s.xyz)
        .copied()
        .collect::<Vec<_>>();
    let build = TriangleBuilder::new(d, 256)
        .unwrap()
        .for_batch(&gpu, &storage(d, &n), &storage(d, &f))
        .unwrap();
    build.encode(&mut e);
    let pos = gpu.positions(&storage(d, &v)).unwrap();
    pos.mark_written(&mut e);
    let solid = gpu
        .prepare_geometry(
            &pos,
            Preparation::new(caps.iter().map(|c| c.faces).max().unwrap()),
        )
        .unwrap()
        .validate_solid()
        .unwrap();
    solid.encode_capture(&mut e);
    solid.encode_validation(&mut e);
    let data = buffers::finish(d, q, e, &[solid.reports()]).unwrap();
    for b in bytemuck::cast_slice::<u32, u8>(&data)
        .as_chunks::<{ SolidReport::BYTES }>()
        .0
    {
        let r = SolidReport::from_bytes(b).unwrap();
        assert_eq!(r.status, SolidStatus::Solid, "{r:?}");
    }
    solid
}
#[derive(Clone, Copy, Debug)]
enum Schedule {
    Fresh,
    Reused,
    Geometry,
    ReusedGeometry,
    Complete,
    Verified,
    RetainedFour,
    IndependentFour,
}

fn main() {
    use Schedule::*;
    let mut args = env::args_os().skip(1);
    let dir = args
        .next()
        .expect("expected prepared OFF directory and optional --portable");
    let portable = args.next().is_some_and(|flag| {
        assert_eq!(flag, "--portable");
        true
    });
    assert!(args.next().is_none());
    let a = Model::read(Path::new(&dir), "bunny", 0xf3cada02e1dd9b9e);
    let b = Model::read(Path::new(&dir), "teapot", 0xdd4f5291b43ae3d5);
    let delta =
        [0, 1, 2].map(|k| [0.47, 0.043, -0.029][k] * 3. * (a.extent[k] + b.extent[k]) * 0.5);
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    println!("{:?}, portable={portable}", adapter.get_info());
    let features = if portable {
        wgpu::Features::empty()
    } else {
        wgpu::Features::SUBGROUP
    };
    let (d, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_storage_buffers_per_shader_stage: 20,
            ..Default::default()
        },
        required_features: features,
        ..Default::default()
    }))
    .unwrap();
    let solid = prepare(&d, &q, &[a.place([0.; 3]), b.place(delta)]);
    let input = storage(&d, &[PairJob::new(0, 1, 1, 1).words()]);
    let plan = || solid.intersections(&input, 1, 1024).unwrap();
    let mut workspace = plan().into_workspace();
    let fast = BooleanOptions::fast();
    let schedules = [
        Fresh,
        Reused,
        Geometry,
        ReusedGeometry,
        Complete,
        Verified,
        RetainedFour,
        IndependentFour,
    ];
    let mut samples = schedules.map(|_| Vec::new());
    // Rotate and reverse the order to distribute any systematic drift.
    for round in 0..28 {
        for j in 0..schedules.len() {
            let k = (round + j) % schedules.len();
            let i = if round % 2 == 0 {
                k
            } else {
                schedules.len() - 1 - k
            };
            let mode = schedules[i];
            let op = OPS[0];
            let start = Instant::now();
            let mut e = d.create_command_encoder(&Default::default());
            let mut out = Vec::with_capacity(4);
            match mode {
                Complete | Verified | RetainedFour => {
                    let options = BooleanOptions {
                        verify_contacts: Some(matches!(mode, Verified)),
                        ..fast
                    };
                    let pair = plan().encode_pair(&mut e, SLOTS, options).unwrap();
                    let count = if matches!(mode, RetainedFour) { 4 } else { 1 };
                    for op in &OPS[..count] {
                        out.push(pair.construct(*op, CAPACITY).unwrap().encode(&mut e));
                    }
                }
                Fresh | Reused | IndependentFour => {
                    let count = if matches!(mode, IndependentFour) {
                        4
                    } else {
                        1
                    };
                    for op in &OPS[..count] {
                        let result = if matches!(mode, Reused) {
                            workspace.encode_one(&mut e, SLOTS, fast, *op, CAPACITY)
                        } else {
                            plan().encode_one(&mut e, SLOTS, fast, *op, CAPACITY)
                        }
                        .unwrap();
                        assert!(result.is_single_dispatch());
                        out.push(result.into_mesh());
                    }
                }
                Geometry => out.push(
                    plan()
                        .encode_geometry(&mut e, SLOTS, fast, op, CAPACITY)
                        .unwrap(),
                ),
                ReusedGeometry => out.push(
                    workspace
                        .encode_geometry(&mut e, SLOTS, fast, op, CAPACITY)
                        .unwrap(),
                ),
            }
            let reports = out.iter().map(|m| m.reports()).collect::<Vec<_>>();
            let raw = buffers::finish(&d, &q, e, &reports).unwrap();
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            if round >= 4 {
                samples[i].push(elapsed);
            }
            let bytes = bytemuck::cast_slice::<_, u8>(&raw);
            assert_eq!(bytes.len(), out.len() * BooleanReport::BYTES);
            for (k, rep) in bytes
                .as_chunks::<{ BooleanReport::BYTES }>()
                .0
                .iter()
                .enumerate()
            {
                let r = BooleanReport::from_bytes_with_layout(rep, SplitLayout::Wide).unwrap();
                assert_eq!(r.status, BooleanStatus::Indexed, "{mode:?} {r:?}");
                assert_eq!(r.operation, OPS[k]);
                assert_eq!(
                    (r.vertices, r.faces),
                    [(781, 1562), (339, 670), (742, 1480), (1184, 2372)][k]
                );
            }
            if round == 0 {
                // Check every output once, outside the timed region.
                for mesh in &out {
                    let mut e = d.create_command_encoder(&Default::default());
                    let check = mesh.validate(Checks::ALL).unwrap();
                    check.encode(&mut e);
                    let raw = buffers::finish(&d, &q, e, &[check.reports()]).unwrap();
                    let report = MeshCheckReport::from_bytes(bytemuck::cast_slice(&raw)).unwrap();
                    assert_eq!(report.passed(), Checks::ALL, "{mode:?} {report:?}");
                }
                let mut e = d.create_command_encoder(&Default::default());
                let checked = out[0]
                    .prepare_geometry()
                    .unwrap()
                    .validate_solid()
                    .unwrap()
                    .encode(&mut e);
                let words = buffers::finish(&d, &q, e, &[checked.reports()]).unwrap();
                let r = BooleanReport::from_bytes_with_layout(
                    bytemuck::cast_slice(&words),
                    SplitLayout::Wide,
                )
                .unwrap();
                assert_eq!(r.status, BooleanStatus::Valid, "{mode:?} {r:?}");
            }
        }
    }
    println!("schedule,median_ms,p95_ms");
    for (mode, mut values) in schedules.into_iter().zip(samples) {
        values.sort_by(f64::total_cmp);
        let mid = values.len() / 2;
        let median = (values[mid - 1] + values[mid]) / 2.;
        let p95 = values[(values.len() * 95).div_ceil(100) - 1];
        println!("{mode:?},{median:.4},{p95:.4}");
    }
}
