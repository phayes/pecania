//! Example host code. Both rounds share a validator and shader module.
//! Bindings and pipelines for each attempt are prepared here for clarity.
use super::*;

struct Input {
    original: GpuBatch,
    original_rows: wgpu::Buffer,
    specs: wgpu::Buffer,
    jobs: wgpu::Buffer,
}

struct Attempt {
    status: wgpu::Buffer,
    decisions: wgpu::Buffer,
    observed: wgpu::Buffer,
    mesh: wgpu::Buffer,
    rows: wgpu::Buffer,
}

struct Driver<'a> {
    device: &'a wgpu::Device,
    module: wgpu::ShaderModule,
    strict: Validator,
    config: WorkgroupConfig,
}

impl Driver<'_> {
    fn encode(&self, encoder: &mut wgpu::CommandEncoder, input: &Input) -> Attempt {
        let Input {
            original,
            original_rows,
            specs,
            jobs,
        } = input;
        let n = original.layout().meshes().len() / 2;
        let pairs = n as u32;
        let device = self.device;
        let module = &self.module;
        let config = Some(self.config);
        let temporary = |label, src: &wgpu::Buffer| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: src.size(),
                usage: src.usage(),
                mapped_at_creation: false,
            })
        };
        let mesh = temporary("trial topology", original.mesh());
        let rows = temporary("trial labels", original_rows);
        let status = storage(device, "pair checks", &vec![INVALID; n]);
        let bids = storage(device, "patch bids and shortages", &vec![INVALID; n * 3]);
        let decisions = storage(device, "bank selection", &vec![[INVALID; 5]; n]);
        let observed = storage(device, "GPU observations", &vec![[0u32; 4]; n * 4]);
        let check = self
            .strict
            .prepare(original.layout(), &mesh, original.claims())
            .unwrap();
        let pass = |name, cfg, buffers: &[(u32, &wgpu::Buffer)]| {
            Pass::new(device, module, name, cfg, buffers)
        };
        let inspect = pass(
            "inspect",
            config,
            &[
                (0, &mesh),
                (1, &rows),
                (2, check.reports()),
                (3, specs),
                (4, &status),
            ],
        );
        let bid = pass(
            "bid",
            None,
            &[
                (0, &mesh),
                (1, &rows),
                (3, specs),
                (4, &status),
                (5, jobs),
                (6, &bids),
            ],
        );
        let stage = pass(
            "stage",
            config,
            &[(0, &mesh), (1, &rows), (3, specs), (5, jobs), (6, &bids)],
        );
        let publish = pass(
            "publish",
            config,
            &[
                (0, &mesh),
                (1, &rows),
                (2, check.reports()),
                (3, specs),
                (4, &status),
                (5, jobs),
                (6, &bids),
                (7, &decisions),
            ],
        );
        let observe = pass(
            "observe",
            None,
            &[
                (0, &mesh),
                (1, &rows),
                (3, specs),
                (7, &decisions),
                (8, original.mesh()),
                (9, original_rows),
                (10, &observed),
            ],
        );

        encoder.clear_buffer(&decisions, 0, None);
        encoder.copy_buffer_to_buffer(original.mesh(), 0, &mesh, 0, mesh.size());
        encoder.copy_buffer_to_buffer(original_rows, 0, &rows, 0, rows.size());
        encoder.clear_buffer(&bids, 0, None);
        check.encode(encoder);
        inspect.encode(encoder, pairs);
        bid.encode(encoder, 2 * pairs);
        stage.encode(encoder, 2 * pairs);
        check.encode(encoder);
        publish.encode(encoder, pairs);
        observe.encode(encoder, 2 * pairs);

        Attempt {
            status,
            decisions,
            observed,
            mesh,
            rows,
        }
    }

    // Materialize the selected pair into a fresh dense layout. The original
    // allocation and the first trial remain available throughout.
    fn advance(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        input: &Input,
        first: &Attempt,
        capacities: &[Counts],
        followups: &[Requests],
    ) -> Input {
        let device = self.device;
        let pairs = followups.len();
        let layout = input
            .original
            .layout()
            .grow_to(capacities)
            .expect("non-shrinking allocation");
        assert_eq!(2 * pairs, layout.meshes().len());
        let original = GpuBatch::allocate_empty(device, encoder, capacities).unwrap();
        let n = layout.sizes().rows;
        let original_rows = storage(
            device,
            "repacked labels",
            &vec![[INVALID; 4]; (n.vertices + n.edges + n.faces) as usize],
        );
        let specs = storage(device, "next surface ranges", &vec![[INVALID; 4]; pairs]);
        let jobs = storage(device, "next requests", &vec![[[INVALID; 4]; 2]; pairs]);
        let fresh = storage(device, "explicit follow-ups", followups);
        let schedule = Pass::new(
            device,
            &self.module,
            "schedule",
            None,
            &[
                (0, &first.mesh),
                (3, &input.specs),
                (5, &input.jobs),
                (7, &first.decisions),
                (8, input.original.mesh()),
                (13, &specs),
                (14, &jobs),
                (15, &fresh),
            ],
        );
        let repack = Pass::new(
            device,
            &self.module,
            "repack",
            Some(self.config),
            &[
                (0, &first.mesh),
                (1, &first.rows),
                (7, &first.decisions),
                (8, input.original.mesh()),
                (9, &input.original_rows),
                (11, original.mesh()),
                (12, &original_rows),
                (13, &specs),
            ],
        );
        schedule.encode(encoder, pairs as u32);
        repack.encode(encoder, 2 * pairs as u32);
        Input {
            original,
            original_rows,
            specs,
            jobs,
        }
    }
}

impl Attempt {
    fn buffers<'a>(&'a self, input: &'a Input) -> [&'a wgpu::Buffer; 7] {
        [
            &self.status,
            &self.decisions,
            &self.observed,
            &self.mesh,
            &self.rows,
            input.original.mesh(),
            &input.original_rows,
        ]
    }

    fn decode(&self, input: &Input, words: &mut &[u32]) -> Trial {
        let n = input.original.layout().meshes().len() / 2;
        let len = (self.mesh.size() / 4) as usize;
        let rows = (self.rows.size() / 16) as usize;
        let trial = Trial {
            before: take(words, n),
            decisions: take(words, n),
            observed: take(words, 2 * n),
            words: take(words, len),
            rows: take(words, rows),
            source: Batch::from_words(take(words, len)).unwrap(),
            source_rows: take(words, rows),
        };
        trial.check_observations();
        trial
    }
}

// Record input selection, validation, edits, retries and consumption
// in one submission. Only the final host checks use readback.
pub(super) fn rounds(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    batch: &PairBatch,
    requests: &[Requests],
    lanes: u32,
    more: Option<(&[Counts], &[Requests])>,
) -> (Trial, Option<Trial>) {
    assert_eq!(requests.len(), batch.expected.len());
    let input = Input {
        original: GpuBatch::upload(device, &batch.topology).unwrap(),
        original_rows: storage(device, "original labels", &batch.rows),
        specs: storage(device, "original ranges", &batch.expected),
        jobs: storage(device, "requests", requests),
    };
    let driver = Driver {
        device,
        module: device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("two local patches"),
            source: wgpu::ShaderSource::Wgsl(support::shader("patch_pair").into()),
        }),
        strict: Validator::with_rules(device, lanes, ValidationRules::simplicial()).unwrap(),
        config: WorkgroupConfig::linear(lanes).with_scratch_words(lanes),
    };
    let mut encoder = device.create_command_encoder(&Default::default());
    let first = driver.encode(&mut encoder, &input);
    let next = more.map(|(capacities, followups)| {
        let second = driver.advance(&mut encoder, &input, &first, capacities, followups);
        let trial = driver.encode(&mut encoder, &second);
        (second, trial)
    });
    let mut buffers = first.buffers(&input).to_vec();
    if let Some((second, trial)) = &next {
        buffers.extend(trial.buffers(second));
    }
    let values = support::finish(device, queue, encoder, &buffers);
    let mut words = values.as_slice();
    let result = first.decode(&input, &mut words);
    assert_eq!(result.source.words(), batch.topology.words());
    assert_eq!(result.source_rows, batch.rows);
    let second = next.map(|(input, trial)| trial.decode(&input, &mut words));
    assert!(words.is_empty());
    (result, second)
}
