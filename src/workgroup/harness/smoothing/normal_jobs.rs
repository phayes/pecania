//! Test-only comparison with the public one-group normal query. Both
//! schedules read the second half-step and write the same output fields.
use super::{
    Case, DEFAULT_LANES, PassTimer, Prepared, Shape, VertexReport, cases, read_buffer, wait,
};
use crate::compute;
use crate::workgroup::harness::{WorkgroupConstants, tests::link_test_shader};
use wgpu::util::DeviceExt;
use workgroup::config::WorkgroupConfig;

mod fan;

struct Schedule {
    jobs: Vec<[u32; 3]>,
    spans: Vec<[u32; 2]>,
}

impl Schedule {
    // Zero means one job per mesh, to isolate the cost of publishing.
    fn new(capacities: impl Iterator<Item = u32>, rows: u32) -> Self {
        let mut jobs = Vec::new();
        let spans = capacities
            .enumerate()
            .map(|(m, n)| {
                let first = jobs.len() as u32;
                let width = if rows == 0 { n.max(1) } else { rows };
                for j in 0..n.div_ceil(width).max(1) {
                    let start = j * width;
                    jobs.push([m as u32, start, start.saturating_add(width).min(n)]);
                }
                [first, jobs.len() as u32]
            })
            .collect();
        Self { jobs, spans }
    }

    fn bytes(&self) -> usize {
        // Three words per job, two per mesh, one failure count per job.
        16 * self.jobs.len() + 8 * self.spans.len()
    }
}

#[test]
fn jobs_partition_every_capacity() {
    let capacities = [0, 1, 63, 64, 65, 128, 257, 16384];
    for width in [0, 64, 256, 1024] {
        let schedule = Schedule::new(capacities.into_iter(), width);
        let mut index = 0;
        for (m, n) in capacities.into_iter().enumerate() {
            let [start, end] = schedule.spans[m];
            assert_eq!(start, index);
            assert!(end > start);
            let mut v = 0;
            for &[mesh, first, last] in &schedule.jobs[start as usize..end as usize] {
                assert_eq!((mesh, first), (m as u32, v));
                assert!(last >= first && last <= n);
                if width != 0 {
                    assert!(last - first <= width);
                }
                v = last;
            }
            assert_eq!(v, n);
            index = end;
        }
        assert_eq!(index as usize, schedule.jobs.len());
    }
}

struct Kernels {
    measure: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(device: &wgpu::Device, measure_words: u32) -> Self {
        let source = link_test_shader("flat_normal_jobs");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("split normals"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let build = |name, words| {
            let config = WorkgroupConstants::new(
                WorkgroupConfig::linear(DEFAULT_LANES).with_scratch_words(words),
            );
            compute::compute_pipeline_with(
                device,
                name,
                &module,
                name,
                None,
                wgpu::PipelineCompilationOptions {
                    constants: &config.as_wgpu(),
                    ..Default::default()
                },
            )
        };
        Self {
            measure: build("measure", measure_words),
            publish: build("publish", DEFAULT_LANES),
        }
    }

    fn bind(&self, device: &wgpu::Device, data: &Prepared, rows: u32, limit: u32) -> Split {
        let plan = Schedule::new(
            data.gpu.layout().meshes().iter().map(|m| m.vertex_capacity),
            rows,
        );
        let jobs = u32::try_from(plan.jobs.len()).unwrap();
        let meshes = u32::try_from(plan.spans.len()).unwrap();
        assert!(jobs > 0 && jobs <= device.limits().max_compute_workgroups_per_dimension);
        let upload = |label, words: &[u32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(words),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let counts = upload("failures", &vec![u32::MAX; plan.jobs.len()]);
        let common = [
            data.gpu.mesh(),
            data.result.values(),
            data.result.reports(),
            data.normals.values(),
            data.normals.reports(),
            &counts,
        ];
        let mut measure = common.to_vec();
        let list = upload("jobs", plan.jobs.as_flattened());
        let bound = upload("limit", &[limit]);
        measure.extend([&list, &bound]);
        let measure = compute::bind_buffers(
            device,
            "measure",
            &self.measure.get_bind_group_layout(0),
            &measure,
        );
        let mut publish = common
            .into_iter()
            .enumerate()
            .map(|(i, b)| (i as u32, b))
            .collect::<Vec<_>>();
        let spans = upload("mesh job ranges", plan.spans.as_flattened());
        publish.push((8, &spans));
        let publish = compute::bind_buffers_at(
            device,
            "publish",
            &self.publish.get_bind_group_layout(0),
            &publish,
        );
        Split {
            measure,
            publish,
            counts,
            jobs,
            meshes,
            bytes: plan.bytes(),
        }
    }
}

struct Split {
    measure: wgpu::BindGroup,
    publish: wgpu::BindGroup,
    counts: wgpu::Buffer,
    jobs: u32,
    meshes: u32,
    bytes: usize,
}

impl Split {
    fn together(&self, k: &Kernels, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = compute::begin_pass(encoder, "normal jobs and publication");
        pass.set_pipeline(&k.measure);
        pass.set_bind_group(0, &self.measure, &[]);
        pass.dispatch_workgroups(self.jobs, 1, 1);
        pass.set_pipeline(&k.publish);
        pass.set_bind_group(0, &self.publish, &[]);
        pass.dispatch_workgroups(self.meshes, 1, 1);
    }

    fn encode(&self, k: &Kernels, encoder: &mut wgpu::CommandEncoder) {
        compute::dispatch(encoder, "normal jobs", &k.measure, &self.measure, self.jobs);
        compute::dispatch(
            encoder,
            "publish normals",
            &k.publish,
            &self.publish,
            self.meshes,
        );
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn split_publishes_the_same_rows_and_isolates_failed_walks() {
    let (device, queue) = crate::test_support::device(wgpu::Limits::default());
    let k = Kernels::new(&device, DEFAULT_LANES);
    let case = Case::new(&[Shape::Disc(128), Shape::Torus(9), Shape::Disc(6)], false);
    let data = Prepared::new(&device, &queue, &case);
    let reference = read_buffer(&device, &queue, data.normals.values());
    let statuses = |k: &Kernels, limit, paired| {
        let plan = k.bind(&device, &data, 64, limit);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(data.normals.values(), 0, None);
        if paired {
            plan.together(k, &mut encoder);
        } else {
            plan.encode(k, &mut encoder);
        }
        let words =
            crate::test_support::read_words(&device, &queue, encoder, data.normals.reports());
        words
            .as_chunks::<{ VertexReport::WORDS }>()
            .0
            .iter()
            .map(|s| VertexReport::from_words(s).unwrap())
            .collect::<Vec<_>>()
    };
    for paired in [true, false] {
        for bound in [u32::MAX, 6, 5, 6, u32::MAX] {
            let reports = statuses(&k, bound, paired);
            if bound == u32::MAX {
                data.check(&device, &queue, &case);
                assert_eq!(
                    read_buffer(&device, &queue, data.normals.values()),
                    reference
                );
            } else {
                let mut expected = reference.clone();
                expected[..4].fill(0); // 128-valence pole
                if bound == 5 {
                    // Every torus vertex and the second disc's pole have six neighbors.
                    let start = case.batch.layout().meshes()[1].vertex_base as usize;
                    expected[4 * start..4 * (start + 82)].fill(0);
                }
                assert_eq!(
                    read_buffer(&device, &queue, data.normals.values()),
                    expected
                );
                assert_eq!(reports[0], VertexReport::Incomplete { failed: 1 });
                if bound == 5 {
                    assert_eq!(reports[1], VertexReport::Incomplete { failed: 81 });
                    assert_eq!(reports[2], VertexReport::Incomplete { failed: 1 });
                } else {
                    assert!(matches!(reports[1], VertexReport::Normals(_)));
                    assert!(matches!(reports[2], VertexReport::Normals(_)));
                }
            }
        }
    }
    let short = Kernels::new(&device, DEFAULT_LANES - 1);
    for paired in [true, false] {
        assert_eq!(
            statuses(&short, 6, paired),
            [VertexReport::InsufficientScratch; 3]
        );
    }
    queue.write_buffer(data.result.reports(), 0, bytemuck::bytes_of(&4u32));
    for paired in [true, false] {
        let reports = statuses(&k, u32::MAX, paired);
        assert_eq!(reports[0], VertexReport::Stale);
        assert!(matches!(reports[1], VertexReport::Normals(_)));
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn prepared_ranges_follow_live_counts_and_preserve_spare_rows() {
    use crate::workgroup::{Batch, Counts, HEADER_WORDS, MeshInput};
    let (device, queue) = crate::test_support::device(wgpu::Limits::default());
    let case = Case::new(&[Shape::Torus(16)], false);
    let data = Prepared::new(&device, &queue, &case);
    let k = Kernels::new(&device, DEFAULT_LANES);
    let plan = k.bind(&device, &data, 64, u32::MAX);
    assert_eq!(plan.jobs, 4);
    for (revision, side) in [9, 16, 0, 12].into_iter().enumerate() {
        let mut rows = Vec::new();
        let triangles = Shape::Torus(side).append(0, &mut rows);
        let n = rows.len() as u32;
        let spare = 256 - n;
        let batch = Batch::build(&[MeshInput::new(n, &triangles).with_spare(Counts {
            vertices: spare,
            edges: spare * 3,
            faces: spare * 2,
        })])
        .unwrap();
        let mut words = batch.into_words();
        let revision = revision as u32 + 1;
        words[HEADER_WORDS + 12] = revision;
        assert_eq!(words.len(), case.batch.words().len());
        queue.write_buffer(data.gpu.mesh(), 0, bytemuck::cast_slice(&words));
        rows.resize(256, [f32::NAN; 4]);
        queue.write_buffer(data.result.values(), 0, bytemuck::cast_slice(&rows));
        let poison = [0xdead_beefu32; 256 * 4];
        let run = |split_passes| {
            // Empty ranges still owe a fresh failure count and report.
            queue.write_buffer(
                data.normals.reports(),
                0,
                bytemuck::cast_slice(&[0u32; VertexReport::WORDS]),
            );
            queue.write_buffer(&plan.counts, 0, bytemuck::cast_slice(&[u32::MAX; 4]));
            queue.write_buffer(data.normals.values(), 0, bytemuck::cast_slice(&poison));
            let mut encoder = device.create_command_encoder(&Default::default());
            if split_passes == 1 {
                plan.together(&k, &mut encoder);
            } else if split_passes == 2 {
                plan.encode(&k, &mut encoder);
            } else {
                data.result.mark_written(&mut encoder);
                data.normals.encode(&mut encoder);
            }
            let words =
                crate::test_support::read_words(&device, &queue, encoder, data.normals.reports());
            let report = VertexReport::from_words(&words).unwrap();
            assert!(
                matches!(report,VertexReport::Normals(p) if p.vertices==n && p.revision==revision)
            );
            let output = read_buffer(&device, &queue, data.normals.values());
            let end = n as usize * 4;
            assert_eq!(output[end..], poison[end..]);
            assert!(output[..end].iter().all(|&w| f32::from_bits(w).is_finite()));
            (report, output)
        };
        let expected = run(0);
        assert_eq!(run(1), expected);
        assert_eq!(run(2), expected);
    }
}

const WIDTHS: [(&str, u32); 4] = [
    ("unsplit", 0),
    ("rows1024", 1024),
    ("rows256", 256),
    ("rows64", 64),
];

#[test]
#[ignore = "benchmark; requires timestamp queries and MOPMESH_BENCH=1"]
fn split_normal_benchmark() {
    if std::env::var("MOPMESH_BENCH").as_deref() != Ok("1") {
        return;
    }
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .unwrap();
    let timer = PassTimer::new(&device, &queue);
    let k = Kernels::new(&device, DEFAULT_LANES);
    let runs = cases()
        .into_iter()
        .filter(|(name, _, pin)| !*pin && *name != "largest")
        .map(|(name, shapes, _)| {
            let case = Case::new(&shapes, false);
            let data = Prepared::new(&device, &queue, &case);
            let baseline = read_buffer(&device, &queue, data.normals.values());
            let plans =
                WIDTHS.map(|(label, width)| (label, k.bind(&device, &data, width, u32::MAX)));
            (name, case, data, plans, baseline)
        })
        .collect::<Vec<_>>();
    println!(
        "{} {:?} split normals with {DEFAULT_LANES} lanes",
        info.name, info.backend
    );
    println!(
        "case,meshes,vertices,max_degree,mode,passes,jobs,extra_bytes,seed,round,span_us,passes_us,max_error"
    );
    let mut order = (0..runs.len())
        .flat_map(|c| (0..=2 * WIDTHS.len()).map(move |p| (c, p)))
        .collect::<Vec<_>>();
    let initial = std::env::var("MOPMESH_SEED").map_or(0x730edad7_u32, |v| v.parse().unwrap());
    assert_ne!(initial, 0);
    let mut seed = initial;
    for round in 0..12 {
        for i in (1..order.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            order.swap(i, seed as usize % (i + 1));
        }
        for &(c, p) in &order {
            let (name, case, data, plans, baseline) = &runs[c];
            let meshes = case.batch.layout().meshes().len();
            let vertices = case.initial.len();
            // Two orderings for every range size and one direct query.
            let plan = plans.get(p / 2);
            let together = p % 2 == 1;
            let (mode, jobs, bytes) = match plan {
                None => ("direct", meshes, 0),
                Some((label, split)) => {
                    queue.write_buffer(
                        &split.counts,
                        0,
                        bytemuck::cast_slice(&vec![u32::MAX; split.jobs as usize]),
                    );
                    (*label, split.jobs as usize, split.bytes)
                }
            };
            // Make skipped writes visible. Finish all uploads before
            // timestamping one normal query including its publication.
            queue.write_buffer(
                data.normals.reports(),
                0,
                bytemuck::cast_slice(&vec![0u32; VertexReport::WORDS * meshes]),
            );
            queue.write_buffer(
                data.normals.values(),
                0,
                bytemuck::cast_slice(&vec![[f32::NAN; 4]; vertices]),
            );
            queue.submit([]).unwrap();
            wait(&device);
            let t = timer.sample(&device, &queue, |encoder| match plan {
                None => data.normals.encode(encoder),
                Some((_, split)) if together => split.together(&k, encoder),
                Some((_, split)) => split.encode(&k, encoder),
            });
            assert_eq!(t.passes, 1 + u32::from(plan.is_some() && !together));
            let span = t.span.as_secs_f64() * 1e6;
            let gpu = t.gpu.as_secs_f64() * 1e6;
            assert!(span > 0. && gpu > 0.);
            let error = data.check(&device, &queue, case).normals;
            assert_eq!(
                read_buffer(&device, &queue, data.normals.values()),
                *baseline
            );
            if round >= 3 {
                println!(
                    "{name},{meshes},{vertices},{},{mode},{},{jobs},{bytes},{initial},{},{span:.4},{gpu:.4},{error:.8e}",
                    case.max_degree,
                    t.passes,
                    round - 2
                );
            }
        }
    }
}
