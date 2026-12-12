//! Same face geometry on the workgroup and legacy patch layouts.
//! Run a correctness case without timestamps, then opt into timing.
use super::{BaselineInput, BenchMesh, PassTimer, mixed, packed, read_words, spike_mesh};
use crate::gpu::{
    FaceAreaQuery, FaceCentroidQuery, FaceNormalQuery, GpuFaceAttribute, GpuMesh, pipeline,
};
use crate::workgroup::{
    BatchLayout, FaceGeometry, FaceReport,
    gpu::{FacePass, FaceQuery},
    harness::{check_face, link_test_shader, timing::Sample},
};
use wgpu::util::DeviceExt;

const LANES: u32 = 64;
const NAMES: [&str; 5] = ["mesh", "default", "budget", "patch-fused", "patch-api"];

struct Queries {
    direct: FaceQuery,
    default: FaceQuery,
    fused: wgpu::ComputePipeline,
    centers: FaceCentroidQuery,
    areas: FaceAreaQuery,
    normals: FaceNormalQuery,
}

impl Queries {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fused patch control"),
            source: wgpu::ShaderSource::Wgsl(link_test_shader("flat_patch_faces").into()),
        });
        Self {
            direct: FaceQuery::new(device, LANES).unwrap().with_extra_groups(0),
            default: FaceQuery::new(device, LANES).unwrap(),
            fused: pipeline::compute_pipeline_no_zero_fill(
                device,
                "patch faces",
                &module,
                "patch_faces",
                None,
            ),
            centers: FaceCentroidQuery::new(device),
            areas: FaceAreaQuery::new(device),
            normals: FaceNormalQuery::new(device),
        }
    }

    fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: &[BenchMesh],
        timing: Option<(&PassTimer, &str)>,
    ) {
        // Join the same inputs as disconnected components for the old
        // runtime. Both layouts use input order and dense face ranges.
        let joined = BaselineInput::new(inputs);
        let patches = GpuMesh::upload(device, &joined.mesh).unwrap();
        let positions = patches
            .upload_attribute(device, &joined.mesh.position_attribute())
            .unwrap();
        let batch = packed(inputs);
        let layout = BatchLayout::from_words(&batch.words).unwrap();
        let count = layout.sizes().rows.faces as usize;
        assert_eq!(count, joined.mesh.face_count());
        let storage = |name: &str, contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                contents,
            })
        };
        let topology = storage("workgroup topology", bytemuck::cast_slice(&batch.words));
        let xyz = storage(
            "workgroup positions",
            bytemuck::cast_slice(&batch.positions),
        );
        let rows = NAMES[..4]
            .iter()
            .map(|name| storage(name, bytemuck::cast_slice(&vec![f32::NAN; 8 * count])))
            .collect::<Vec<_>>();

        // On one large mesh this supplies the same group count as the
        // patch control, up to lane rounding. Report actual counts.
        let budget = FaceQuery::new(device, LANES)
            .unwrap()
            .with_extra_groups(patches.patch_count());
        let passes = [&self.direct, &self.default, &budget]
            .into_iter()
            .zip(&rows)
            .map(|(query, out)| query.prepare(&layout, &topology, &xyz, out).unwrap())
            .collect::<Vec<_>>();
        let grid =
            pipeline::group_grid(&device.limits(), patches.patch_count(), "patch faces").unwrap();
        let bind = |group, buffers: &[&wgpu::Buffer]| {
            pipeline::bind_buffers(
                device,
                "patch faces",
                &self.fused.get_bind_group_layout(group),
                buffers,
            )
        };
        let attributes = bind(0, &[positions.buffer(), &rows[3]]);
        let arena = bind(1, &[patches.arena(), patches.masks()]);
        let mut separate = None;
        let encode = |i: usize, enc: &mut wgpu::CommandEncoder| {
            match i {
                0..=2 => passes[i].encode(enc),
                3 => pipeline::dispatch_grid_groups(
                    enc,
                    "patch faces",
                    &self.fused,
                    &[&attributes, &arena],
                    grid,
                ),
                4 => {
                    // The public patch queries each gather corners and
                    // allocate fresh output. Keep the last set for validation.
                    separate = Some((
                        self.centers
                            .encode(device, enc, &patches, &positions)
                            .unwrap(),
                        self.areas
                            .encode(device, enc, &patches, &positions)
                            .unwrap(),
                        self.normals
                            .encode(device, enc, &patches, &positions)
                            .unwrap(),
                    ));
                }
                _ => unreachable!(),
            }
        };

        let samples = exercise(device, queue, timing.map(|t| t.0), encode);
        verify(
            device,
            queue,
            inputs,
            &layout,
            &passes,
            &rows,
            separate.unwrap(),
        );

        if let Some((_, case)) = timing {
            let groups = [
                passes[0].workgroups(),
                passes[1].workgroups(),
                passes[2].workgroups(),
                grid[0] * grid[1],
                3 * (grid[0] * grid[1] + (count as u32).div_ceil(LANES)),
            ];
            for (i, s) in samples.iter().enumerate() {
                let stats = |metric: fn(&Sample) -> std::time::Duration| {
                    let mut us: Vec<_> = s.iter().map(|x| metric(x).as_secs_f64() * 1e6).collect();
                    us.sort_by(f64::total_cmp);
                    let n = us.len();
                    let median = (us[(n - 1) / 2] + us[n / 2]) / 2.;
                    assert!(median > 0.);
                    [us[0], median, us[n - 1]]
                };
                let gpu = stats(|x| x.gpu)[1];
                let [low, span, high] = stats(|x| x.span);
                let wall = stats(|x| x.wall)[1];
                println!(
                    "{case},{},{count},{},{},{},{},{low:.2},{span:.2},{high:.2},{gpu:.2},{wall:.2}",
                    inputs.len(),
                    patches.patch_count(),
                    NAMES[i],
                    groups[i],
                    s[0].passes
                );
            }
        }
    }
}

// Five warmups with stride four, then five starts at each stride
// from one to four. Include round boundaries when balancing predecessors.
fn order(round: usize) -> [usize; NAMES.len()] {
    let n = NAMES.len();
    let stride = if round < n { n - 1 } else { round / n };
    std::array::from_fn(|offset| ((round % n + offset) * stride) % n)
}

#[test]
fn every_method_follows_each_other_method_equally_often() {
    const N: usize = NAMES.len();
    let mut transitions = [[0; N]; N];
    let mut positions = [[0; N]; N];
    let mut previous = order(N - 1)[N - 1];
    for round in N..N * N {
        let order = order(round);
        let mut sorted = order;
        sorted.sort_unstable();
        assert_eq!(sorted, std::array::from_fn(|i| i));
        for (slot, i) in order.into_iter().enumerate() {
            positions[i][slot] += 1;
            transitions[previous][i] += 1;
            previous = i;
        }
    }
    assert_eq!(positions, [[N - 1; N]; N]);
    for (i, row) in transitions.iter().enumerate() {
        for (j, &count) in row.iter().enumerate() {
            assert_eq!(count, if i == j { 0 } else { N });
        }
    }
}

fn exercise(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    timer: Option<&PassTimer>,
    mut encode: impl FnMut(usize, &mut wgpu::CommandEncoder),
) -> [Vec<Sample>; NAMES.len()] {
    let mut samples: [Vec<Sample>; NAMES.len()] = std::array::from_fn(|_| Vec::new());
    if let Some(timer) = timer {
        for round in 0..NAMES.len() * NAMES.len() {
            for i in order(round) {
                let sample = timer.sample(device, queue, |enc| encode(i, enc));
                assert_eq!(sample.passes, if i == 4 { 6 } else { 1 });
                if round >= NAMES.len() {
                    samples[i].push(sample);
                }
            }
        }
    } else {
        let mut enc = device.create_command_encoder(&Default::default());
        for i in 0..NAMES.len() {
            encode(i, &mut enc);
        }
        queue
            .submit([enc.finish()])
            .expect("native face submission failed");
    }

    samples
}

type Separate = (
    GpuFaceAttribute<[f32; 4]>,
    GpuFaceAttribute<f32>,
    GpuFaceAttribute<[f32; 4]>,
);

fn verify(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    inputs: &[BenchMesh],
    layout: &BatchLayout,
    passes: &[FacePass],
    rows: &[wgpu::Buffer],
    separate: Separate,
) {
    let count = layout.sizes().rows.faces as usize;
    // Check every live row and success report, outside the timer.
    for pass in passes {
        let reports = read_words(device, queue, pass.reports());
        assert_eq!(reports.len(), inputs.len() * FaceReport::WORDS);
        for (r, d) in reports
            .as_chunks::<{ FaceReport::WORDS }>()
            .0
            .iter()
            .zip(layout.meshes())
        {
            assert_eq!(
                FaceReport::from_words(r),
                Some(FaceReport::Ready {
                    revision: d.revision,
                    faces: d.face_count,
                })
            );
        }
    }
    for (i, output) in rows.iter().enumerate() {
        let words = read_words(device, queue, output);
        assert_eq!(words.len() * 4, count * FaceGeometry::BYTES);
        let floats: &[[f32; 4]] = bytemuck::cast_slice(&words);
        check(inputs, NAMES[i], |f| (floats[2 * f], floats[2 * f + 1]));
    }
    let (centers, areas, normals) = separate;
    let read = |buf| read_words(device, queue, buf);
    let (centers, areas, normals) = (
        read(centers.buffer()),
        read(areas.buffer()),
        read(normals.buffer()),
    );
    assert_eq!(
        [centers.len(), areas.len(), normals.len()],
        [4 * count, count, 4 * count]
    );
    let centers: &[[f32; 4]] = bytemuck::cast_slice(&centers);
    let normals: &[[f32; 4]] = bytemuck::cast_slice(&normals);
    check(inputs, NAMES[4], |f| {
        let [x, y, z, w] = centers[f];
        assert_eq!(w, 0.);
        ([x, y, z, f32::from_bits(areas[f])], normals[f])
    });
}

fn check(inputs: &[BenchMesh], method: &str, row: impl Fn(usize) -> ([f32; 4], [f32; 4])) {
    let mut index = 0;
    for input in inputs {
        let name = format!("{method} {}", input.name);
        for triangle in &input.triangles {
            let (centroid_area, normal) = row(index);
            check_face(
                &name,
                triangle.map(|v| input.positions[v as usize]),
                centroid_area,
                normal,
            );
            index += 1;
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn cross_tier_face_queries_match_input_order_and_geometry() {
    let (device, queue) = crate::test_support::device(wgpu::Limits::default());
    let q = Queries::new(&device);
    q.run(&device, &queue, &mixed(2048), None);
}

#[test]
#[ignore = "benchmark, requires timestamps and MOPMESH_BENCH=1"]
fn cross_tier_face_benchmark() {
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let adapter =
        pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    let info = adapter.get_info();
    println!(
        "{} {:?} lanes={LANES}, 20 timed runs after 5 warmups",
        info.name, info.backend
    );
    let timer = PassTimer::new(&device, &queue);
    let queries = Queries::new(&device);
    println!(
        "case,meshes,faces,patches,path,groups,passes,span_min_us,span_us,span_max_us,gpu_sum_us,wall_us"
    );
    for (case, faces, n, shape) in [
        ("small", 2048, 1, 0),
        ("many", 512, 64, 0),
        ("grid", 32768, 1, 0),
        ("shuffled", 32768, 1, 2),
        ("sphere", 32768, 1, 1),
        ("medium", 131072, 1, 0),
        ("batch", 8192, 64, 0),
        ("large", 524288, 1, 0),
        ("largest", 2097152, 1, 0),
    ] {
        let mesh = spike_mesh::inputs(faces).swap_remove(shape);
        let inputs = (0..n)
            .map(|i| spike_mesh::varied(&mesh, i))
            .collect::<Vec<_>>();
        queries.run(&device, &queue, &inputs, Some((&timer, case)));
    }
}
