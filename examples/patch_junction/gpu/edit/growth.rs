//! Materialize the visible mixed batch and retry capacity refusals once.
use super::*;

pub(super) fn row_bytes(n: Counts) -> u64 {
    16 * (u64::from(n.vertices) + u64::from(n.edges) + u64::from(n.faces))
}

pub(super) struct Growth {
    select: support::Pass,
    table: support::Pass,
    patches: support::Pass,
    pub(super) next: Round,
}

impl Growth {
    pub(super) fn prepare(
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        program: &Program,
        first: &Round,
        capacities: &[Counts],
    ) -> Self {
        // Both banks have this allocation. Check that every possible
        // selection fits before any relocation is recorded.
        let old = &first.input;
        let layout = old.gpu.layout().grow_to(capacities).unwrap();
        let gpu = GpuBatch::allocate_empty(device, encoder, capacities).unwrap();
        // grow_to retains old counts and revisions. allocate_empty starts
        // them at zero. Every offset and capacity must otherwise agree.
        assert_eq!(gpu.layout().sizes(), layout.sizes());
        for (&empty, &planned) in gpu.layout().meshes().iter().zip(layout.meshes()) {
            assert_eq!(
                empty,
                MeshDesc {
                    vertex_count: 0,
                    edge_count: 0,
                    face_count: 0,
                    revision: 0,
                    ..planned
                }
            );
        }
        let n = gpu.layout().sizes().rows;
        let rows = buffer(device, "expanded patch rows", row_bytes(n));
        let jobs = buffer(device, "eligible retries", old.jobs.size());
        let before = old.before.trial(device);
        let next = Round::bind(
            device,
            Input {
                gpu,
                rows,
                before,
                jobs,
            },
            program,
        );
        Self::bind(device, program, first, next)
    }

    // Growth checks a nonshrinking layout above. The scheduling
    // experiment reuses the same transfer with identical layouts.
    pub(super) fn bind(
        device: &wgpu::Device,
        program: &Program,
        first: &Round,
        next: Round,
    ) -> Self {
        let old = &first.input;
        let Input {
            gpu,
            rows,
            before,
            jobs,
        } = &next.input;
        let pass = |name, config, bindings: &[(u32, &wgpu::Buffer)]| {
            Kernel::new(device, &program.module, name, config).bind(bindings)
        };
        let cfg = Some(program.config);
        let select = pass(
            "carry_selection",
            None,
            &[
                (2, &old.before.surfaces),
                (4, &old.before.reports),
                (8, &first.after.surfaces),
                (10, &first.after.reports),
                (11, &first.decisions),
                (14, &before.surfaces),
            ],
        );
        let table = pass(
            "carry_table",
            cfg,
            &[
                (3, &old.before.elements),
                (5, &old.jobs),
                (7, &first.plans),
                (9, &first.after.elements),
                (11, &first.decisions),
                (14, &before.surfaces),
                (15, &before.elements),
                (16, jobs),
            ],
        );
        let patches = pass(
            "carry_patch",
            cfg,
            &[
                (0, old.gpu.mesh()),
                (1, &old.rows),
                (2, &before.surfaces),
                (11, &first.decisions),
                (12, &first.trial),
                (13, &first.trial_rows),
                (17, gpu.mesh()),
                (18, rows),
            ],
        );
        Self {
            select,
            table,
            patches,
            next,
        }
    }

    pub(super) fn relocate(&self, encoder: &mut wgpu::CommandEncoder) {
        self.select.encode(encoder, self.next.n);
        self.table.encode(encoder, self.next.n);
        self.patches.encode(encoder, self.next.m);
    }
}

pub struct Retry {
    pub first: Trial,
    pub relocated: Snapshot,
    pub scheduled: Vec<Jobs>,
    pub second: Trial,
}

/// The only CPU decision is the size of the preallocated destination.
/// Both attempts, the transfer and the readers share a submission.
pub fn retry(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    original: &Snapshot,
    references: &[Reference],
    requests: &[Jobs],
    capacities: &[Counts],
    lanes: u32,
) -> Retry {
    let program = Program::new(device, lanes);
    let input = Input::upload(device, original, references, requests);
    let initial = Round::bind(device, input, &program);
    let mut encoder = device.create_command_encoder(&Default::default());
    let growth = Growth::prepare(device, &mut encoder, &program, &initial, capacities);
    initial.encode(&mut encoder);
    growth.relocate(&mut encoder);
    let next = &growth.next;
    // Capture the exact relocated state before the retry. The decode
    // check compares it with the input after the trial has run.
    let mesh = capture(device, &mut encoder, next.input.gpu.mesh());
    let rows = capture(device, &mut encoder, &next.input.rows);
    next.encode(&mut encoder);
    let mut outputs = initial.outputs().to_vec();
    outputs.extend([&next.input.jobs, &mesh, &rows]);
    outputs.extend(next.outputs());
    let out = support::finish(device, queue, encoder, &outputs);
    let mut data = out.as_slice();
    let first = initial.decode(original, references, &mut data);
    let scheduled = take(&mut data, requests.len());

    let relocated = Snapshot {
        topology: Batch::from_words(take(&mut data, next.input.gpu.mesh().size() as usize / 4))
            .unwrap(),
        rows: take(
            &mut data,
            next.input.rows.size() as usize / size_of::<Row>(),
        ),
    };
    let second = next.decode(&relocated, references, &mut data);
    assert!(data.is_empty());
    Retry {
        first,
        relocated,
        scheduled,
        second,
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_failed_trial_cannot_trigger_a_capacity_retry_on_the_same_surface() {
    let s = Surface::grid(3, 2, 0);
    let refs = [Reference::new(&s)];
    let requests = [jobs(&s)];
    let b = Snapshot::pack(&[s], |_, i, p| {
        if i == 2 {
            p.spare.faces = 1;
        }
    });
    let (device, queue) = support::device();
    let program = Program::new(&device, 3);
    let first = Round::bind(
        &device,
        Input::upload(&device, &b, &refs, &requests),
        &program,
    );
    let mut room = capacities(&b);
    room[2].faces += 2;
    let mut encoder = device.create_command_encoder(&Default::default());
    let growth = Growth::prepare(&device, &mut encoder, &program, &first, &room);
    first.start(&mut encoder);
    first.stage.encode(&mut encoder, first.m);
    let d = b.topology.layout().meshes()[5];
    let v = surface::bases(d)[VERTEX] + d.vertex_count as usize;
    encoder.clear_buffer(&first.trial_rows, 16 * v as u64 + 12, Some(4));
    first.post.encode(&mut encoder);
    first.publish.encode(&mut encoder, first.n);
    growth.relocate(&mut encoder);
    let next = &growth.next;
    next.encode(&mut encoder);
    let bytes = support::finish(
        &device,
        &queue,
        encoder,
        &[
            &first.decisions,
            &first.plans,
            &next.input.jobs,
            &next.decisions,
        ],
    );
    let mut data = bytes.as_slice();
    assert_eq!(take::<Row>(&mut data, 7)[0], [0, 0, 3, 1 << 6]);
    assert_eq!(
        take::<Plans>(&mut data, 1)[0].map(|p| p.status),
        [4, 4, WON]
    );
    assert_eq!(take::<Jobs>(&mut data, 1), [[[INVALID; 4]; 3]]);
    assert_eq!(take::<Row>(&mut data, 1), [[0, 0, 1, 0]]);
    for d in b.topology.layout().meshes() {
        assert_eq!(
            take::<Row>(&mut data, 1),
            [[d.vertex_count, d.edge_count, d.face_count, 0]]
        );
    }
    assert!(data.is_empty());
}

#[test]
#[ignore = "needs a GPU"]
fn relocation_rechecks_every_selected_descriptor_and_preserves_the_last_revision() {
    let surfaces = [Surface::grid(3, 1, 0), Surface::grid(3, 1, 0)];
    let mut refs = surfaces.each_ref().map(Reference::new);
    let mut input = Snapshot::pack(&surfaces, |_, _, _| {});
    crate::gpu_tests::set_revisions(&mut input, &mut refs, &[0, INVALID - 1]);
    let mut requests = surfaces.each_ref().map(jobs);
    for j in &mut requests[1][..2] {
        j[1] = INVALID - 1;
    }
    let (device, queue) = support::device();
    let program = Program::new(&device, 64);
    let first = Round::bind(
        &device,
        Input::upload(&device, &input, &refs, &requests),
        &program,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut room = capacities(&input);
    room[0].vertices -= 1;
    assert!(first.input.gpu.layout().grow_to(&room).is_err());
    room[0].vertices += 2;
    let growth = Growth::prepare(&device, &mut encoder, &program, &first, &room);
    first.encode(&mut encoder);
    // Break one selected descriptor between publication and transfer.
    // Skipping that patch must make the whole destination fail closed.
    let desc = input.topology.words()[4] as usize + 2 * mopmesh::workgroup::DESC_WORDS;
    encoder.clear_buffer(&first.trial, 4 * (desc as u64 + 12), Some(4));
    growth.relocate(&mut encoder);
    growth.next.encode(&mut encoder);
    let next = &growth.next;
    let data = support::finish(
        &device,
        &queue,
        encoder,
        &[&next.decisions, &next.input.jobs],
    );
    let mut tail = data.as_slice();
    assert_eq!(take::<Row>(&mut tail, 1)[0][0], INVALID);
    assert_eq!(take::<Row>(&mut tail, 1), [[0, INVALID - 1, 1, 0]]);
    assert_eq!(take::<Row>(&mut tail, 3), [[INVALID; 4]; 3]);
    for d in &input.topology.layout().meshes()[3..] {
        assert_eq!(
            take::<Row>(&mut tail, 1),
            [[d.vertex_count, d.edge_count, d.face_count, INVALID - 1]]
        );
    }
    assert_eq!(take::<Jobs>(&mut tail, 2), [[[INVALID; 4]; 3]; 2]);
    assert!(tail.is_empty());
}
