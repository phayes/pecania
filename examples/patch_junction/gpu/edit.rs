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

pub fn round(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    original: &Snapshot,
    references: &[Reference],
    requests: &[Jobs],
    lanes: u32,
) -> Trial {
    assert_eq!(requests.len(), references.len());
    let n = requests.len() as u32;
    let gpu = GpuBatch::upload(device, &original.topology).unwrap();
    let m = gpu.layout().meshes().len();
    let before = Table::upload(device, references, m);
    let after = before.trial(device);
    let rows = storage(device, "original rows", &original.rows);
    let jobs = storage(device, "requests", requests);
    let claims = storage(device, "claims", &vec![INVALID; m]);
    let plans = storage(device, "plans", &vec![[[[INVALID; 4]; 3]; 3]; n as usize]);
    let decisions = storage(device, "published banks", &vec![[INVALID; 4]; n as usize]);
    let observations = storage(device, "visible rows", &vec![[0u32; 4]; m]);
    let trial = buffer(device, "trial topology", gpu.mesh().size());
    let trial_rows = buffer(device, "trial tags", rows.size());

    let verifier = Verifier::new(device, lanes, lanes);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("junction edit"),
        source: wgpu::ShaderSource::Wgsl(support::shader("patch_junction_edit").into()),
    });
    let pass = |name, config, bindings: &[(u32, &wgpu::Buffer)]| {
        Kernel::new(device, &module, name, config).bind(bindings)
    };
    let cfg = Some(WorkgroupConfig::linear(lanes));
    let bid = pass(
        "bid",
        None,
        &[
            (0, gpu.mesh()),
            (1, &rows),
            (2, &before.surfaces),
            (3, &before.elements),
            (4, &before.reports),
            (5, &jobs),
            (6, &claims),
            (7, &plans),
        ],
    );
    let resolve = pass(
        "resolve",
        None,
        &[
            (2, &before.surfaces),
            (6, &claims),
            (7, &plans),
            (8, &after.surfaces),
        ],
    );
    let predict = pass(
        "predict",
        cfg,
        &[
            (2, &before.surfaces),
            (3, &before.elements),
            (7, &plans),
            (8, &after.surfaces),
            (9, &after.elements),
        ],
    );
    let stage = pass(
        "stage",
        cfg,
        &[
            (0, &trial),
            (1, &trial_rows),
            (2, &before.surfaces),
            (7, &plans),
            (8, &after.surfaces),
        ],
    );
    let publish = pass(
        "publish",
        None,
        &[
            (2, &before.surfaces),
            (4, &before.reports),
            (8, &after.surfaces),
            (10, &after.reports),
            (11, &decisions),
        ],
    );
    let read = pass(
        "read_visible",
        None,
        &[
            (0, gpu.mesh()),
            (1, &rows),
            (2, &before.surfaces),
            (11, &decisions),
            (12, &trial),
            (13, &trial_rows),
            (14, &observations),
        ],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    // Initialize on the command stream, even when scratch is dirty.
    encoder.clear_buffer(&claims, 0, None);
    encoder.clear_buffer(&decisions, 0, None);
    encoder.copy_buffer_to_buffer(gpu.mesh(), 0, &trial, 0, trial.size());
    encoder.copy_buffer_to_buffer(&rows, 0, &trial_rows, 0, rows.size());
    verifier.encode(&mut encoder, &gpu, gpu.mesh(), &rows, &before, false);
    bid.encode(&mut encoder, 3 * n);
    resolve.encode(&mut encoder, n);
    predict.encode(&mut encoder, n);
    stage.encode(&mut encoder, m as u32);
    verifier.encode(&mut encoder, &gpu, &trial, &trial_rows, &after, false);
    publish.encode(&mut encoder, n);
    read.encode(&mut encoder, m as u32);

    let out = support::finish(
        device,
        queue,
        encoder,
        &[
            gpu.mesh(),
            &rows,
            &trial,
            &trial_rows,
            &plans,
            &decisions,
            &after.surfaces,
            &after.elements,
            &observations,
        ],
    );
    let mut data = out.as_slice();
    let length = original.topology.words().len();
    let num_rows = original.rows.len();
    assert_eq!(take::<u32>(&mut data, length), original.topology.words());
    assert_eq!(take::<Row>(&mut data, num_rows), original.rows);
    let snapshot = Snapshot {
        topology: Batch::from_words(take(&mut data, length)).unwrap(),
        rows: take(&mut data, num_rows),
    };
    let result = Trial {
        snapshot,
        plans: take(&mut data, n as usize),
        decisions: take(&mut data, n as usize),
        surfaces: take(&mut data, n as usize),
        predicted: take(
            &mut data,
            after.elements.size() as usize / size_of::<Record>(),
        ),
    };
    result.check(original, &take(&mut data, m), references);
    assert!(data.is_empty());
    result
}
