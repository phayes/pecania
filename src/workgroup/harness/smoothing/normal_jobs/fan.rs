//! Price detecting, indexing and sharing one high-incidence vertex per
//! mesh. The remaining jobs and publication use the split-normal layout.
use super::super::{Row, distance, xyz};
use super::{
    Case, DEFAULT_LANES, Kernels, PassTimer, Prepared, Schedule, Shape, Split, VertexReport,
    WorkgroupConfig, WorkgroupConstants, compute, link_test_shader, read_buffer, wait,
};
use wgpu::util::DeviceExt;

const OMIT: u32 = u32::MAX;
const LINKED: u32 = 0;
const WORDS: usize = 6;

struct Pipelines {
    normal: Kernels,
    refresh: wgpu::ComputePipeline,
    ordinary: wgpu::ComputePipeline,
    special: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device, build_words: u32, query_words: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fan cache"),
            source: wgpu::ShaderSource::Wgsl(link_test_shader("flat_fan_cache").into()),
        });
        let build = |name, words| {
            let constants = WorkgroupConstants::new(
                WorkgroupConfig::linear(DEFAULT_LANES).with_scratch_words(words),
            );
            compute::compute_pipeline_with(
                device,
                name,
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
            normal: Kernels::new(device, DEFAULT_LANES),
            refresh: build("refresh", build_words),
            ordinary: build("ordinary", DEFAULT_LANES),
            special: build("special", query_words),
        }
    }

    fn standard(device: &wgpu::Device) -> Self {
        Self::new(device, 2 * DEFAULT_LANES, 4 * DEFAULT_LANES)
    }
}

struct Trial {
    case: Case,
    data: Prepared,
    baseline: Vec<u32>,
    split: Split,
    cache: wgpu::Buffer,
    list: wgpu::Buffer,
    degree: wgpu::Buffer,
    config: wgpu::Buffer,
    failures: wgpu::Buffer,
    refresh: wgpu::BindGroup,
    ordinary: wgpu::BindGroup,
    special: wgpu::BindGroup,
    publish: wgpu::BindGroup,
    slots: Vec<u32>,
    // CPU reconstruction (mesh-local vertex id and face ids).
    expected: Vec<(u32, Vec<u32>)>,
}

impl Trial {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, k: &Pipelines, shapes: &[Shape]) -> Self {
        let case = Case::new(shapes, false);
        let data = Prepared::new(device, queue, &case);
        let baseline = read_buffer(device, queue, data.normals.values());
        let split = k.normal.bind(device, &data, DEFAULT_LANES, u32::MAX);
        let meshes = case.batch.layout().meshes();
        let plan = Schedule::new(meshes.iter().map(|d| d.vertex_capacity), DEFAULT_LANES);
        assert_eq!(plan.jobs.len(), split.jobs as usize);
        let upload = |label, words: &[u32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(words),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
        };
        let count = meshes.len();
        let zero = |name, n| upload(name, &vec![0; n]);
        let cache = zero("fan headers", count * WORDS);
        let list = zero(
            "incident triangles",
            case.batch.layout().sizes().rows.faces as usize,
        );
        let degree = zero("incident counts", case.initial.len());
        let failures = zero("failures and trace", plan.jobs.len() + 2 * count);
        let config = zero("per mesh config", 3 * count);
        let jobs = upload("jobs", plan.jobs.as_flattened());
        let ranges = plan
            .spans
            .into_iter()
            .enumerate()
            .map(|(m, [first, end])| [first + m as u32, end + m as u32 + 1])
            .collect::<Vec<_>>();
        let slots = ranges.iter().map(|r| r[1] - 1).collect();
        let spans = upload("spans", ranges.as_flattened());
        let mesh = data.gpu.mesh();
        let bind = |kernel: &wgpu::ComputePipeline, entries: &[(u32, &wgpu::Buffer)]| {
            compute::bind_buffers_at(
                device,
                "fan test",
                &kernel.get_bind_group_layout(0),
                entries,
            )
        };
        let refresh = bind(
            &k.refresh,
            &[(0, mesh), (5, &cache), (6, &list), (7, &degree)],
        );
        let common = [
            (0, mesh),
            (1, data.result.values()),
            (2, data.result.reports()),
            (3, data.normals.values()),
        ];
        let measure = |kernel, extra| {
            let mut entries = common.to_vec();
            entries.extend([(4, &failures), (5, &cache), (9, &config), extra]);
            bind(kernel, &entries)
        };
        let ordinary = measure(&k.ordinary, (8, &jobs));
        let special = measure(&k.special, (6, &list));
        let mut entries = common.to_vec();
        entries.extend([(4, data.normals.reports()), (5, &failures), (8, &spans)]);
        let publish = bind(&k.normal.publish, &entries);
        let expected = shapes
            .iter()
            .enumerate()
            .map(|(m, shape)| {
                let faces = shape.append(m, &mut Vec::new());
                let mut stars = vec![Vec::new(); meshes[m].vertex_count as usize];
                for (f, tri) in faces.into_iter().enumerate() {
                    for v in tri {
                        stars[v as usize].push(f as u32);
                    }
                }
                let (v, ids) = stars
                    .into_iter()
                    .enumerate()
                    .rev()
                    .max_by_key(|(_, fs)| fs.len())
                    .unwrap();
                (v as u32, ids)
            })
            .collect();
        Self {
            case,
            data,
            baseline,
            split,
            cache,
            list,
            degree,
            config,
            failures,
            refresh,
            ordinary,
            special,
            publish,
            slots,
            expected,
        }
    }

    fn set(&self, queue: &wgpu::Queue, lanes: u32, limit: u32) {
        let params = self
            .slots
            .iter()
            .map(|&slot| [slot, limit, lanes])
            .collect::<Vec<_>>();
        queue.write_buffer(&self.config, 0, bytemuck::cast_slice(&params));
    }

    fn encode(
        &self,
        k: &Pipelines,
        encoder: &mut wgpu::CommandEncoder,
        refresh: bool,
        query: bool,
    ) {
        let mut pass = compute::begin_pass(encoder, "cached fan");
        let mut run = |kernel: &wgpu::ComputePipeline, group: &wgpu::BindGroup, n| {
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(n, 1, 1);
        };
        if refresh {
            run(&k.refresh, &self.refresh, self.split.meshes);
        }
        if query {
            run(&k.ordinary, &self.ordinary, self.split.jobs);
            run(&k.special, &self.special, self.split.meshes);
            run(&k.normal.publish, &self.publish, self.split.meshes);
        }
    }

    fn poison(&self, queue: &wgpu::Queue, cold: bool) {
        let fill = |buffer: &wgpu::Buffer, word: u32| {
            queue.write_buffer(
                buffer,
                0,
                bytemuck::cast_slice(&vec![word; buffer.size() as usize / 4]),
            )
        };
        if cold {
            fill(&self.cache, 0);
            fill(&self.list, u32::MAX);
            fill(&self.degree, u32::MAX);
        }
        fill(self.data.normals.values(), f32::NAN.to_bits());
        fill(self.data.normals.reports(), 0);
        fill(&self.failures, u32::MAX);
        fill(&self.split.counts, u32::MAX);
    }

    fn check_index(&self, device: &wgpu::Device, queue: &wgpu::Queue, first_revision: u32) {
        let words = read_buffer(device, queue, &self.cache);
        let ids = read_buffer(device, queue, &self.list);
        for (m, d) in self.case.batch.layout().meshes().iter().enumerate() {
            let (v, faces) = &self.expected[m];
            let revision = if m == 0 { first_revision } else { 0 };
            assert_eq!(
                words.as_chunks::<WORDS>().0[m],
                [
                    1,
                    revision,
                    d.vertex_count,
                    d.face_count,
                    *v,
                    faces.len() as u32
                ]
            );
            let base = d.face_base as usize;
            assert_eq!(&ids[base..base + faces.len()], faces);
        }
    }

    fn trace(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u32> {
        read_buffer(device, queue, &self.failures)
            .into_iter()
            .rev()
            .take(self.slots.len())
            .collect()
    }

    fn reports(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<VertexReport> {
        read_buffer(device, queue, self.data.normals.reports())
            .as_chunks::<{ VertexReport::WORDS }>()
            .0
            .iter()
            .map(|w| VertexReport::from_words(w).unwrap())
            .collect()
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn fan_index_handles_ties_permuted_faces_and_reductions() {
    let (device, queue) = crate::test_support::device(wgpu::Limits::default());
    let k = Pipelines::standard(&device);
    let t = Trial::new(
        &device,
        &queue,
        &k,
        &[
            Shape::Torus(7),
            Shape::Disc(129),
            Shape::ShuffledDisc(301),
            Shape::TiltedDisc(143),
        ],
    );
    assert_eq!(t.expected[3].0, 143);
    let center = t.case.batch.layout().meshes()[3].vertex_base as usize + 143;
    assert!(t.case.normals[center].iter().all(|v| v.abs() > 0.1));
    for (i, lanes) in [LINKED, 1, 8, DEFAULT_LANES].into_iter().enumerate() {
        t.poison(&queue, i == 0);
        t.set(&queue, lanes, u32::MAX);
        let mut encoder = device.create_command_encoder(&Default::default());
        t.encode(&k, &mut encoder, i == 0, true);
        queue.submit([encoder.finish()]).unwrap();
        t.check_index(&device, &queue, 0);
        assert_eq!(t.trace(&device, &queue), vec![1 + lanes; 4]);
        t.data.check(&device, &queue, &t.case);
        if lanes == LINKED {
            assert_eq!(
                read_buffer(&device, &queue, t.data.normals.values()),
                t.baseline
            );
        }
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn only_stale_fans_rebuild_and_failed_indices_fall_back_to_walks() {
    use crate::workgroup::{Batch, HEADER_WORDS, MeshInput};
    let (device, queue) = crate::test_support::device(wgpu::Limits::default());
    let k = Pipelines::standard(&device);
    let mut t = Trial::new(&device, &queue, &k, &[Shape::Disc(128), Shape::Disc(64)]);
    let run = |t: &Trial, pipes: &Pipelines, refresh: bool| {
        let mut encoder = device.create_command_encoder(&Default::default());
        t.encode(pipes, &mut encoder, refresh, true);
        queue.submit([encoder.finish()]).unwrap();
        let reports = t.reports(&device, &queue);
        let positions = read_buffer(&device, &queue, t.data.result.reports());
        for (words, r) in positions
            .as_chunks::<{ VertexReport::WORDS }>()
            .0
            .iter()
            .zip(reports)
        {
            assert!(VertexReport::from_words(words).unwrap().normals_match(r));
        }
        t.trace(&device, &queue)
    };
    t.set(&queue, DEFAULT_LANES, u32::MAX);
    assert_eq!(run(&t, &k, true), [65, 65]);
    let a = Shape::ShuffledDisc(128).append(0, &mut Vec::new());
    let b = Shape::Disc(64).append(1, &mut Vec::new());
    t.expected[0].1 = a
        .iter()
        .enumerate()
        .filter_map(|(f, v)| v.contains(&0).then_some(f as u32))
        .collect();
    let mut words = Batch::build(&[MeshInput::new(257, &a), MeshInput::new(129, &b)])
        .unwrap()
        .into_words();
    words[HEADER_WORDS + 12] = 1;
    queue.write_buffer(t.data.gpu.mesh(), 0, bytemuck::cast_slice(&words));
    let mut encoder = device.create_command_encoder(&Default::default());
    t.data.result.mark_written(&mut encoder);
    queue.submit([encoder.finish()]).unwrap();
    // An old list would point at unrelated triangles. The first mesh
    // must fall back. Republishing positions leaves the other list valid.
    t.poison(&queue, false);
    assert_eq!(run(&t, &k, false), [0, 65]);
    let reference = read_buffer(&device, &queue, t.data.normals.values());
    let stamp = 0xbabefaceu32;
    queue.write_buffer(&t.degree, 257 * 4, &stamp.to_le_bytes());
    let short = Pipelines::new(&device, DEFAULT_LANES, 4 * DEFAULT_LANES);
    // Bind groups are pipeline-specific. Prepare failed and successful
    // rebuilds over the same cache, leaving the query kernels unchanged.
    let refresh = compute::bind_buffers_at(
        &device,
        "short cache",
        &short.refresh.get_bind_group_layout(0),
        &[
            (0, t.data.gpu.mesh()),
            (5, &t.cache),
            (6, &t.list),
            (7, &t.degree),
        ],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    compute::dispatch(
        &mut encoder,
        "short cache",
        &short.refresh,
        &refresh,
        t.split.meshes,
    );
    queue.submit([encoder.finish()]).unwrap();
    assert_eq!(read_buffer(&device, &queue, &t.cache)[0], 0);
    t.poison(&queue, false);
    assert_eq!(run(&t, &k, false), [0, 65]);
    assert_eq!(
        read_buffer(&device, &queue, t.data.normals.values()),
        reference
    );
    t.poison(&queue, false);
    queue.write_buffer(&t.list, 0, bytemuck::cast_slice(&[u32::MAX; 128]));
    assert_eq!(run(&t, &k, true), [65, 65]);
    t.check_index(&device, &queue, 1);
    assert_eq!(read_buffer(&device, &queue, &t.degree)[257], stamp);
    let actual = read_buffer(&device, &queue, t.data.normals.values());
    let rows = |words: &[u32]| bytemuck::cast_slice::<u32, Row>(words).to_vec();
    for ((x, y), &cpu) in rows(&reference)
        .into_iter()
        .zip(rows(&actual))
        .zip(&t.case.normals)
    {
        assert!(distance(xyz(x), xyz(y)) < 5e-4);
        assert!(distance(xyz(x), cpu) < 5e-4 && distance(xyz(y), cpu) < 5e-4);
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn failed_special_rows_cannot_publish_success() {
    let (device, queue) = crate::test_support::device(wgpu::Limits::default());
    let k = Pipelines::standard(&device);
    let t = Trial::new(&device, &queue, &k, &[Shape::Disc(128), Shape::Torus(9)]);
    let run = |t: &Trial, k: &Pipelines, limit| {
        t.poison(&queue, false);
        t.set(&queue, DEFAULT_LANES, limit);
        let mut encoder = device.create_command_encoder(&Default::default());
        t.encode(k, &mut encoder, true, true);
        queue.submit([encoder.finish()]).unwrap();
        t.reports(&device, &queue)
    };
    let failed = run(&t, &k, 127);
    assert_eq!(failed[0], VertexReport::Incomplete { failed: 1 });
    assert!(matches!(failed[1], VertexReport::Normals(_)));
    assert!(matches!(run(&t, &k, 128)[0], VertexReport::Normals(_)));
    // Invalid indexed triangles on more than one lane still count as
    // one failed vertex. The other mesh retains its valid stamp.
    queue.write_buffer(&t.list, 0, bytemuck::cast_slice(&[u32::MAX; 2]));
    let failed = run(&t, &k, u32::MAX);
    assert_eq!(failed[0], VertexReport::Incomplete { failed: 1 });
    assert!(matches!(failed[1], VertexReport::Normals(_)));
    // A well-formed face not containing the selected vertex fails too.
    queue.write_buffer(&t.list, 0, bytemuck::cast_slice(&[1u32, 3]));
    assert_eq!(
        run(&t, &k, u32::MAX)[0],
        VertexReport::Incomplete { failed: 1 }
    );
    let short = Pipelines::new(&device, 2 * DEFAULT_LANES, 4 * DEFAULT_LANES - 1);
    let t = Trial::new(&device, &queue, &short, &[Shape::Disc(129)]);
    assert_eq!(
        run(&t, &short, u32::MAX),
        [VertexReport::InsufficientScratch]
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn open_fan_counts_the_extra_boundary_edge_on_both_paths() {
    let (device, queue) = crate::test_support::device(wgpu::Limits::default());
    let k = Pipelines::standard(&device);
    let t = Trial::new(
        &device,
        &queue,
        &k,
        &[Shape::Disc(128), Shape::OpenFan(128)],
    );
    for limit in 127..=129 {
        for lanes in [LINKED, DEFAULT_LANES] {
            t.poison(&queue, false);
            t.set(&queue, lanes, limit);
            let mut encoder = device.create_command_encoder(&Default::default());
            t.encode(&k, &mut encoder, true, true);
            queue.submit([encoder.finish()]).unwrap();
            assert_eq!(t.trace(&device, &queue), [1 + lanes; 2]);
            for (m, r) in t.reports(&device, &queue).into_iter().enumerate() {
                if limit < 128 + m as u32 {
                    assert_eq!(r, VertexReport::Incomplete { failed: 1 });
                } else {
                    assert!(matches!(r, VertexReport::Normals(_)));
                }
            }
            if limit == 129 {
                t.data.check(&device, &queue, &t.case);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Direct,
    Split,
    Omit,
    Walk,
    One,
    Eight,
    All,
    Build,
    Cold,
    Check,
    First,
}

impl Mode {
    fn lanes(self) -> u32 {
        match self {
            Self::Omit => OMIT,
            Self::Walk => LINKED,
            Self::One => 1,
            Self::Eight => 8,
            _ => DEFAULT_LANES,
        }
    }

    fn refresh(self) -> bool {
        matches!(self, Self::Build | Self::Cold | Self::Check | Self::First)
    }
}

impl Trial {
    fn sample(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        timer: &PassTimer,
        k: &Pipelines,
        mode: Mode,
    ) -> (f64, Option<f64>) {
        use Mode::*;
        self.poison(queue, matches!(mode, Build | Cold));
        if mode == First {
            // Only the first header is stale. A real topology revision
            // and face permutation are covered in the regression test.
            queue.write_buffer(&self.cache, 0, &0u32.to_le_bytes());
        }
        self.set(queue, mode.lanes(), u32::MAX);
        queue.submit([]).unwrap();
        wait(device);
        let t = timer.sample(device, queue, |encoder| match mode {
            Direct => self.data.normals.encode(encoder),
            Split => self.split.together(&k.normal, encoder),
            _ => self.encode(k, encoder, mode.refresh(), mode != Build),
        });
        assert_eq!(t.passes, 1);
        let time = t.span.as_secs_f64() * 1e6;
        assert!(time > 0.);
        if mode.refresh() {
            self.check_index(device, queue, 0);
        }
        if mode == Build {
            return (time, None);
        }
        if !matches!(mode, Direct | Split) {
            let used = 1 + mode.lanes().min(DEFAULT_LANES + 1);
            assert_eq!(self.trace(device, queue), vec![used; self.expected.len()]);
        }
        let words = read_buffer(device, queue, self.data.normals.values());
        if matches!(mode, Direct | Split | Walk) {
            assert_eq!(words, self.baseline);
        }
        if mode == Omit {
            let mut expected = self.baseline.clone();
            for (mesh, (v, _)) in self.case.batch.layout().meshes().iter().zip(&self.expected) {
                let first = 4 * (mesh.vertex_base + v) as usize;
                expected[first..first + 4].fill(f32::NAN.to_bits());
            }
            assert_eq!(expected, words);
            assert_eq!(
                self.reports(device, queue),
                vec![VertexReport::Incomplete { failed: 1 }; self.expected.len()]
            );
            return (time, None);
        }
        self.data.check(device, queue, &self.case);
        let rows = bytemuck::cast_slice::<u32, Row>(&words);
        let mut error = 0f64;
        for (mesh, (v, _)) in self.case.batch.layout().meshes().iter().zip(&self.expected) {
            let row = (mesh.vertex_base + v) as usize;
            error = error.max(distance(xyz(rows[row]), self.case.normals[row]));
        }
        (time, Some(error))
    }
}

#[test]
#[ignore = "benchmark; requires timestamp queries and MOPMESH_BENCH=1"]
fn indexed_fan_benchmark() {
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
    let k = Pipelines::standard(&device);
    let initial = std::env::var("MOPMESH_SEED").map_or(17041u32, |s| s.parse().unwrap());
    assert_ne!(initial, 0);
    let mut seed = initial;
    use Shape::{Disc, ShuffledDisc, Torus};
    let runs = [
        ("even", vec![Torus(16); 64]),
        ("pole64", vec![Disc(64); 64]),
        ("pole256", vec![Disc(256); 16]),
        ("pole1024", vec![Disc(1024); 4]),
        ("pole4096", vec![Disc(4096)]),
        ("shuffled4096", vec![ShuffledDisc(4096)]),
    ]
    .map(|(name, shapes)| {
        let t = Trial::new(&device, &queue, &k, &shapes);
        t.sample(&device, &queue, &timer, &k, Mode::Cold);
        (name, t)
    });
    use Mode::*;
    let modes = [
        Direct, Split, Omit, Walk, One, Eight, All, Build, Cold, Check, First,
    ];
    let mut order = (0..runs.len())
        .flat_map(|i| modes.map(|m| (i, m)))
        .collect::<Vec<_>>();
    println!(
        "{} {:?} indexed fan with {DEFAULT_LANES} lanes",
        info.name, info.backend
    );
    println!(
        "case,meshes,vertices,faces,degree,mode,cache_bytes,count_bytes,seed,round,span_us,max_center_error"
    );
    for round in 0..12 {
        for i in (1..order.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            order.swap(i, seed as usize % (i + 1));
        }
        for &(i, mode) in &order {
            let (name, t) = &runs[i];
            let (us, error) = t.sample(&device, &queue, &timer, &k, mode);
            if round < 3 {
                continue;
            }
            let rows = t.case.batch.layout().sizes().rows;
            println!(
                "{name},{},{},{},{},{mode:?},{},{},{initial},{},{us:.4},{}",
                t.split.meshes,
                rows.vertices,
                rows.faces,
                t.case.max_degree,
                t.cache.size() + t.list.size(),
                t.degree.size(),
                round - 2,
                error.map(|v| format!("{v:.8e}")).unwrap_or_default()
            );
        }
    }
}
