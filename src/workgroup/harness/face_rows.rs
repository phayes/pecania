//! How much do we gain by sharing only read-only work across groups?
use super::kernel::read_words;
use super::layout::{DESC_WORDS, FlatBatch, HEADER_WORDS};
use super::query::UNWRITTEN;
use super::query_tests::{assert_close, cross, normalize_or_zero};
use super::tests::{Input, build, mixed};
use super::{spike_mesh, timing::PassTimer};
use crate::{compute as pipeline, test_support};
use wgpu::{BufferUsages as Usage, util::DeviceExt};
use workgroup::config::WorkgroupConfig;

pub(super) fn wgsl() -> String {
    super::validation::packaged("faces")
}

struct Kernels {
    direct: wgpu::ComputePipeline,
    striped: wgpu::ComputePipeline,
    lanes: u32,
}
impl Kernels {
    fn new(device: &wgpu::Device, lanes: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("face query"),
            source: wgpu::ShaderSource::Wgsl(wgsl().into()),
        });
        let constants = super::WorkgroupConstants::new(WorkgroupConfig::linear(lanes));
        let entry = |name| {
            pipeline::compute_pipeline_with(
                device,
                "face query",
                &module,
                name,
                None,
                wgpu::PipelineCompilationOptions {
                    constants: &constants.as_wgpu(),
                    ..Default::default()
                },
            )
        };
        Self {
            direct: entry("by_mesh"),
            striped: entry("by_job"),
            lanes,
        }
    }
}

struct Run<'a> {
    kernel: &'a wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    groups: u32,
    rows: wgpu::Buffer,
    reports: wgpu::Buffer,
}
impl Run<'_> {
    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        pipeline::dispatch(
            encoder,
            "face rows",
            self.kernel,
            &self.bindings,
            self.groups,
        );
    }
    fn check(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        batch: &FlatBatch,
        inputs: &[Input],
        refused: Option<usize>,
    ) {
        let reports = read_words(device, queue, &self.reports);
        let rows = read_words(device, queue, &self.rows);
        let floats: &[[f32; 4]] = bytemuck::cast_slice(&rows);
        for (m, (d, input)) in batch.descs.iter().zip(inputs).enumerate() {
            if refused == Some(m) {
                assert_eq!(&reports[4 * m..4 * m + 4], &[2, 0, 0, 0]);
                let start = 8 * d.face_base as usize;
                let end = start + 8 * d.face_capacity as usize;
                assert!(rows[start..end].iter().all(|&word| word == UNWRITTEN));
                continue;
            }
            assert_eq!(
                &reports[4 * m..4 * m + 4],
                &[1, d.revision, d.face_count, 0]
            );
            for (f, triangle) in input.triangles.iter().enumerate() {
                let row = 2 * (d.face_base as usize + f);
                check_face(
                    &input.name,
                    triangle.map(|v| input.positions[v as usize]),
                    floats[row],
                    floats[row + 1],
                );
            }
            let end = d.face_base + d.face_capacity;
            let first = d.face_base + d.face_count;
            assert!(
                rows[(8 * first) as usize..(8 * end) as usize]
                    .iter()
                    .all(|&w| w == UNWRITTEN)
            );
        }
    }
}

pub(crate) fn check_face(
    name: &str,
    points: [[f32; 3]; 3],
    centroid_area: [f32; 4],
    normal: [f32; 4],
) {
    let sub = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|k| a[k] - b[k]);
    let [a, b, c] = points.map(|p| p.map(f64::from));
    let n = cross(sub(b, a), sub(c, a));
    let area = n.iter().map(|x| x * x).sum::<f64>().sqrt() * 0.5;
    let [x, y, z] = [0, 1, 2].map(|k| (a[k] + b[k] + c[k]) / 3.);
    assert_close(centroid_area, [x, y, z, area], name);
    let [x, y, z] = normalize_or_zero(n);
    assert_close(normal, [x, y, z, 0.], name);
}

fn prepare<'a>(device: &wgpu::Device, batch: &FlatBatch, kernels: &'a Kernels) -> [Run<'a>; 3] {
    let storage = |words: &[u32]| {
        assert!(size_of_val(words) as u64 <= device.limits().max_buffer_size);
        assert!(size_of_val(words) <= device.limits().max_storage_buffer_binding_size as usize);
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("face query"),
            usage: Usage::STORAGE | Usage::COPY_SRC,
            contents: bytemuck::cast_slice(words),
        })
    };
    let mesh = storage(&batch.words);
    let positions = storage(bytemuck::cast_slice(&batch.positions));
    let capacity: usize = batch.descs.iter().map(|d| d.face_capacity as usize).sum();
    [1, 16, u32::MAX].map(|cap| {
        let rows = storage(&vec![UNWRITTEN; 8 * capacity]);
        let reports = storage(&vec![UNWRITTEN; 4 * batch.descs.len()]);
        let mut buffers = vec![(0, &mesh), (1, &positions), (2, &rows), (3, &reports)];
        let jobs;
        let (kernel, groups) = if cap == 1 {
            (&kernels.direct, batch.descs.len() as u32)
        } else {
            let plan: Vec<_> = batch
                .descs
                .iter()
                .enumerate()
                .flat_map(|(m, d)| {
                    let n = d.face_capacity.div_ceil(kernels.lanes).clamp(1, cap);
                    (0..n).map(move |i| [m as u32, i, n])
                })
                .collect();
            jobs = storage(bytemuck::cast_slice(&plan));
            buffers.push((4, &jobs));
            (&kernels.striped, plan.len() as u32)
        };
        assert!(groups <= device.limits().max_compute_workgroups_per_dimension);
        let bindings = pipeline::bind_buffers_at(
            device,
            "face query",
            &kernel.get_bind_group_layout(0),
            &buffers,
        );
        Run {
            kernel,
            groups,
            bindings,
            rows,
            reports,
        }
    })
}

#[test]
#[ignore = "requires a GPU adapter"]
fn face_schedules_match_cpu() {
    let (device, queue) = test_support::device(wgpu::Limits::default());
    for lanes in [1, 3, 64, 128, 256] {
        let mut inputs = mixed();
        let index = inputs.len() + 1;
        for capacity in [16 * lanes - 1, 16 * lanes, 16 * lanes + 1] {
            inputs.push(Input {
                name: format!("single face with {capacity} capacity"),
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                triangles: vec![[0, 1, 2]],
                spare: [0, 0, capacity - 1],
            });
        }
        let mut batch = build(&inputs);
        batch.words[HEADER_WORDS + DESC_WORDS * index + 5] = 16 * lanes + 1;
        let kernels = Kernels::new(&device, lanes);
        for run in prepare(&device, &batch, &kernels) {
            let mut encoder = device.create_command_encoder(&Default::default());
            run.encode(&mut encoder);
            queue.submit([encoder.finish()]);
            run.check(&device, &queue, &batch, &inputs, Some(index));
        }
    }
}

#[test]
#[ignore = "benchmark; requires timestamp queries and MOPMESH_BENCH=1"]
fn flat_face_rows_benchmark() {
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .unwrap();
    let info = adapter.get_info();
    println!("{} {:?} face queries", info.name, info.backend);
    let timer = PassTimer::new(&device, &queue);
    let kernels = [128, 256].map(|lanes| Kernels::new(&device, lanes));
    println!("case,meshes,faces,lanes,plan,groups,passes,min_us,median_us,max_us");
    let grid = |faces: u32, count: usize, slack: u32| {
        let base = &spike_mesh::inputs(faces)[0];
        assert_eq!(base.triangles.len(), faces as usize);
        (0..count)
            .map(|i| {
                let m = spike_mesh::varied(base, i as u32);
                Input {
                    name: m.name,
                    positions: m.positions,
                    triangles: m.triangles,
                    spare: [0, 0, faces * slack],
                }
            })
            .collect::<Vec<_>>()
    };
    let mut skewed = grid(128, 112, 0);
    // 112 x 128 + 18,432 = 32,768.
    skewed.extend(grid(18432, 1, 0));
    for (label, inputs) in [
        ("tiny", grid(128, 256, 0)),
        ("small", grid(512, 64, 0)),
        ("medium", grid(2048, 16, 0)),
        ("large", grid(8192, 4, 0)),
        ("one", grid(32768, 1, 0)),
        ("skewed", skewed),
        ("slack", grid(512, 64, 7)),
        ("sparse", grid(128, 1, 0)),
        ("many", grid(8192, 64, 0)),
    ] {
        let count = inputs.len();
        let faces: usize = inputs.iter().map(|i| i.triangles.len()).sum();
        let batch = build(&inputs);
        for k in &kernels {
            let runs = prepare(&device, &batch, k);
            let sample = |i: usize, n: u32| {
                let s = timer.sample(&device, &queue, |encoder| {
                    for _ in 0..n {
                        runs[i].encode(encoder);
                    }
                });
                assert_eq!(s.passes, n);
                s.gpu.as_secs_f64() * 1e6 / f64::from(n)
            };
            let passes = [0, 1, 2].map(|i| {
                let mut pilot = [0; 3].map(|_| sample(i, 8));
                pilot.sort_by(f64::total_cmp);
                (4000. / pilot[1]).ceil().clamp(1., 256.) as u32
            });
            // Equal dispatch counts. Aim for 4 ms even for the fastest.
            let passes = passes.into_iter().max().unwrap();
            let mut samples = [[0.; 9]; 3];
            for round in 0..11 {
                for j in 0..3 {
                    let i = (round + j) % 3;
                    let t = sample(i, passes);
                    if round >= 2 {
                        samples[i][round - 2] = t;
                    }
                }
            }
            for (i, name) in ["mesh", "cap16", "full"].into_iter().enumerate() {
                runs[i].check(&device, &queue, &batch, &inputs, None);
                samples[i].sort_by(f64::total_cmp);
                let s = &samples[i];
                assert!(s[4] > 0.);
                println!(
                    "{label},{count},{faces},{},{name},{},{},{:.3},{:.3},{:.3}",
                    k.lanes, runs[i].groups, passes, s[0], s[4], s[8]
                );
            }
        }
    }
}

#[test]
fn face_strides_leave_room_for_the_last_increment() {
    // Even an all-FE buffer can supply at most u32::MAX / 3 faces.
    for lanes in [1u32, 3, 64, 128, 256] {
        for capacity in [
            0,
            1,
            16 * lanes - 1,
            16 * lanes,
            16 * lanes + 1,
            u32::MAX / 3,
        ] {
            for limit in [1, 16, u32::MAX] {
                let parts = capacity.div_ceil(lanes).clamp(1, limit);
                let stride = parts.checked_mul(lanes).unwrap();
                assert!(stride <= i32::MAX as u32);
                if capacity > 0 {
                    let last = capacity - 1;
                    let round = last / stride;
                    let part = last % stride / lanes;
                    let lane = last % lanes;
                    assert!(part < parts);
                    assert_eq!(round * stride + part * lanes + lane, last);
                    assert!(last.checked_add(stride).is_some());
                }
            }
        }
    }
}
