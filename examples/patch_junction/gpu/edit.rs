//! Record one bounded edit round without a host decision between passes.
use super::*;

pub type Jobs = [Row; 3];
pub const WON: u32 = 6;
pub const PUBLISHED: u32 = 2;
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Plan {
    pub status: u32,
    pub participants: u32,
    pub ticket: u32,
    pub edge: u32,
    pub ids: Row,
    pub missing: Row,
}
pub type Plans = [Plan; 3];

pub fn jobs(s: &Surface) -> Jobs {
    // The two vertical features at the first junction conflict. The
    // third request, if present, belongs to a disjoint set of patches.
    let c = s.centers[0];
    let stride = 6 * s.centers.len() as u32 + 1;
    let mut jobs = [
        [s.ids[&[c - stride, c]], 0, 10, 0],
        [s.ids[&[c, c + stride]], 0, 20, 0],
        [INVALID; 4],
    ];
    if let Some(&d) = s.centers.get(1) {
        jobs[2] = [s.ids[&[d - stride, d]], 0, 10, 0];
    }
    jobs
}

pub struct Trial {
    pub snapshot: Snapshot,
    pub plans: Vec<Plans>,
    pub decisions: Vec<Row>,
    pub surfaces: Vec<[Row; 2]>,
    predicted: Vec<Record>,
}

impl Trial {
    // Compare the independent prediction itself, including padding and
    // inherited masks. Allow the same corner rotation on both cycles.
    pub fn check_table(&self, i: usize, expected: &Reference) {
        let [[_, patches, first, rev], counts] = self.surfaces[i];
        assert_eq!(rev, expected.revision);
        assert_eq!(patches as usize, expected.patches);
        let mut at = first as usize;
        for (kind, elements) in expected.elements.iter().enumerate() {
            assert_eq!(counts[kind] as usize, elements.len());
            for item in elements {
                let mut actual = self.predicted[at];
                if kind == FACE {
                    let shift = actual[1][..3]
                        .iter()
                        .position(|&v| v == item.vertices[0])
                        .unwrap();
                    actual[1][..3].rotate_left(shift);
                    actual[2][..3].rotate_left(shift);
                }
                assert_eq!(actual, record(item), "surface {i}, global row {at}");
                at += 1;
            }
        }
    }
    fn check(&self, original: &Snapshot, receipts: &[Row], references: &[Reference]) {
        let mut start = 0;
        for (i, &[bank, rev, _, _]) in self.decisions.iter().enumerate() {
            let [first, count, _, _] = self.surfaces[i][0];
            assert_eq!((first, count), (start, references[i].patches as u32));
            start += count;
            for m in first..first + count {
                let j = m as usize;
                let b = match bank {
                    0 => original,
                    1 => &self.snapshot,
                    INVALID => {
                        assert_eq!(receipts[j], [INVALID; 4]);
                        continue;
                    }
                    _ => panic!("unknown bank"),
                };
                let d = b.topology.layout().meshes()[j];
                assert_eq!(d.revision, rev);
                assert_eq!(
                    receipts[j],
                    [d.vertex_count, d.edge_count, d.face_count, rev]
                );
            }
        }
        assert_eq!(start as usize, receipts.len());
    }
}

fn buffer(device: &wgpu::Device, name: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(name),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn capture(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    src: &wgpu::Buffer,
) -> wgpu::Buffer {
    let dst = buffer(device, "checkpoint", src.size());
    encoder.copy_buffer_to_buffer(src, 0, &dst, 0, src.size());
    dst
}

impl Table {
    fn trial(&self, device: &wgpu::Device) -> Self {
        Self {
            surfaces: buffer(device, "next surface ranges", self.surfaces.size()),
            elements: buffer(device, "predicted global result", self.elements.size()),
            seen: buffer(device, "next coverage", self.seen.size()),
            reports: buffer(device, "postconditions", self.reports.size()),
        }
    }
}

#[cfg(test)]
mod bench;
#[cfg(test)]
mod recovery;

struct Input {
    gpu: GpuBatch,
    rows: wgpu::Buffer,
    before: Table,
    jobs: wgpu::Buffer,
}

impl Input {
    fn upload(
        device: &wgpu::Device,
        original: &Snapshot,
        references: &[Reference],
        requests: &[Jobs],
    ) -> Self {
        assert_eq!(references.len(), requests.len());
        Self {
            gpu: GpuBatch::upload(device, &original.topology).unwrap(),
            rows: storage(device, "original rows", &original.rows),
            before: Table::upload(
                device,
                references,
                original.topology.layout().meshes().len(),
            ),
            jobs: storage(device, "requests", requests),
        }
    }
}

struct Round {
    input: Input,
    after: Table,
    trial: wgpu::Buffer,
    trial_rows: wgpu::Buffer,
    claims: wgpu::Buffer,
    plans: wgpu::Buffer,
    decisions: wgpu::Buffer,
    pre: Checks,
    post: Checks,
    begin: support::Pass,
    bid: support::Pass,
    resolve: support::Pass,
    predict: support::Pass,
    stage: support::Pass,
    #[cfg(test)]
    rest: support::Pass,
    publish: support::Pass,
    read: support::Pass,
    n: u32,
    m: u32,
}

// Compile each entry point once and rebind it to either allocation.
struct Program {
    verifier: Verifier,
    module: wgpu::ShaderModule,
    config: WorkgroupConfig,
    begin: Kernel,
    bid: Kernel,
    resolve: Kernel,
    predict: Kernel,
    stage: Kernel,
    #[cfg(test)]
    rest: Kernel,
    publish: Kernel,
    read: Kernel,
}

impl Program {
    fn new(device: &wgpu::Device, lanes: u32) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("junction edit"),
            source: wgpu::ShaderSource::Wgsl(support::shader("patch_junction_edit").into()),
        });
        let config = WorkgroupConfig::linear(lanes);
        let kernel = |name, cfg| Kernel::new(device, &module, name, cfg);
        Self {
            verifier: Verifier::new(device, lanes, lanes),
            begin: kernel("begin_round", None),
            bid: kernel("bid", None),
            resolve: kernel("resolve", None),
            predict: kernel("predict", Some(config)),
            stage: kernel("stage", Some(config)),
            #[cfg(test)]
            rest: kernel("stage_rest", Some(config)),
            publish: kernel("publish", None),
            read: kernel("read_visible", None),
            module,
            config,
        }
    }
}

pub mod device;
mod growth;
pub use growth::retry;

impl Round {
    fn prepare(device: &wgpu::Device, input: Input, lanes: u32) -> Self {
        Self::bind(device, input, &Program::new(device, lanes))
    }
    fn bind(device: &wgpu::Device, input: Input, program: &Program) -> Self {
        Self::bind_with_bid(device, input, program, &program.bid)
    }

    fn bind_with_bid(
        device: &wgpu::Device,
        input: Input,
        program: &Program,
        bidding: &Kernel,
    ) -> Self {
        let Input {
            gpu,
            rows,
            before,
            jobs,
        } = &input;
        let m = gpu.layout().meshes().len();
        let n = (before.surfaces.size() / 32) as u32;
        let after = before.trial(device);
        let claims = storage(device, "claims", &vec![INVALID; m]);
        let plans = storage(device, "plans", &vec![[[[INVALID; 4]; 3]; 3]; n as usize]);
        let decisions = storage(
            device,
            "bank decisions and read receipts",
            &vec![[INVALID; 4]; n as usize + m],
        );

        let trial = buffer(device, "trial topology", gpu.mesh().size());
        let trial_rows = buffer(device, "trial tags", rows.size());

        let verifier = &program.verifier;
        let pre = verifier.prepare(gpu, gpu.mesh(), rows, before);
        let post = verifier.prepare(gpu, &trial, &trial_rows, &after);
        let begin = program.begin.bind(&[
            (2, &before.surfaces),
            (4, &before.reports),
            (11, &decisions),
        ]);
        let bid = bidding.bind(&[
            (0, gpu.mesh()),
            (1, rows),
            (2, &before.surfaces),
            (3, &before.elements),
            (4, &before.reports),
            (5, jobs),
            (6, &claims),
            (7, &plans),
        ]);
        let resolve = program.resolve.bind(&[
            (2, &before.surfaces),
            (6, &claims),
            (7, &plans),
            (8, &after.surfaces),
        ]);
        let predict = program.predict.bind(&[
            (2, &before.surfaces),
            (3, &before.elements),
            (7, &plans),
            (8, &after.surfaces),
            (9, &after.elements),
        ]);
        let staging = [
            (0, &trial),
            (1, &trial_rows),
            (2, &before.surfaces),
            (7, &plans),
            (8, &after.surfaces),
        ];
        let stage = program.stage.bind(&staging);
        #[cfg(test)]
        let rest = program.rest.bind(&staging);
        let publish = program.publish.bind(&[
            (2, &before.surfaces),
            (4, &before.reports),
            (8, &after.surfaces),
            (10, &after.reports),
            (11, &decisions),
        ]);
        let read = program.read.bind(&[
            (0, gpu.mesh()),
            (1, rows),
            (2, &before.surfaces),
            (4, &before.reports),
            (11, &decisions),
            (12, &trial),
            (13, &trial_rows),
            (10, &after.reports),
        ]);
        Self {
            input,
            after,
            trial,
            trial_rows,
            claims,
            plans,
            decisions,
            pre,
            post,
            begin,
            bid,
            resolve,
            predict,
            stage,
            #[cfg(test)]
            rest,
            publish,
            read,
            n,
            m: m as u32,
        }
    }

    fn reset_trial(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.claims, 0, None);
        // Clear any old proof before writing the trial. An all-zero
        // report cannot pass because the success key is INVALID.
        encoder.clear_buffer(&self.after.reports, 0, None);
        encoder.copy_buffer_to_buffer(self.input.gpu.mesh(), 0, &self.trial, 0, self.trial.size());
        encoder.copy_buffer_to_buffer(
            &self.input.rows,
            0,
            &self.trial_rows,
            0,
            self.trial_rows.size(),
        );
    }

    // Reset visibility before overwriting a possibly published trial.
    // The original is immutable for the duration of every attempt.
    fn begin_trial(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pre.encode(encoder);
        self.begin.encode(encoder, self.n);
        self.reset_trial(encoder);
    }

    fn arbitrate<'a>(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        bids: impl Into<support::Dispatch<'a>>,
        resolve_timestamps: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        self.bid.encode(encoder, bids);
        self.resolve
            .encode_timed(encoder, self.n, resolve_timestamps);
        self.predict.encode(encoder, self.n);
    }

    fn start(&self, encoder: &mut wgpu::CommandEncoder) {
        self.begin_trial(encoder);
        self.arbitrate(encoder, 3 * self.n, None);
    }

    fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.start(encoder);
        self.finish(encoder);
    }

    fn finish(&self, encoder: &mut wgpu::CommandEncoder) {
        self.stage.encode(encoder, self.m);
        self.post.encode(encoder);
        self.publish.encode(encoder, self.n);
        self.read.encode(encoder, self.m);
    }

    fn outputs(&self) -> [&wgpu::Buffer; 8] {
        [
            self.input.gpu.mesh(),
            &self.input.rows,
            &self.trial,
            &self.trial_rows,
            &self.plans,
            &self.decisions,
            &self.after.surfaces,
            &self.after.elements,
        ]
    }

    fn decode(&self, original: &Snapshot, references: &[Reference], data: &mut &[u32]) -> Trial {
        let n = self.n as usize;
        let m = self.m as usize;
        let length = original.topology.words().len();
        let num_rows = original.rows.len();
        assert_eq!(take::<u32>(data, length), original.topology.words());
        assert_eq!(take::<Row>(data, num_rows), original.rows);
        let snapshot = Snapshot {
            topology: Batch::from_words(take(data, length)).unwrap(),
            rows: take(data, num_rows),
        };
        let plans = take(data, n);
        let decisions = take(data, n);
        let receipts = take(data, m);
        let result = Trial {
            snapshot,
            plans,
            decisions,
            surfaces: take(data, n),
            predicted: take(
                data,
                self.after.elements.size() as usize / size_of::<Record>(),
            ),
        };
        result.check(original, &receipts, references);
        result
    }
}

pub fn round(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    original: &Snapshot,
    references: &[Reference],
    requests: &[Jobs],
    lanes: u32,
) -> Trial {
    let input = Input::upload(device, original, references, requests);
    let round = Round::prepare(device, input, lanes);
    let mut encoder = device.create_command_encoder(&Default::default());
    round.encode(&mut encoder);
    let out = support::finish(device, queue, encoder, &round.outputs());
    let mut data = out.as_slice();
    let result = round.decode(original, references, &mut data);
    assert!(data.is_empty());
    result
}
