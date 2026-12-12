//! Interrupt real GPU passes. Read back only after the final observation.
use super::*;
use surface::bases;

fn original_reads(b: &Snapshot) -> Vec<Row> {
    b.topology
        .layout()
        .meshes()
        .iter()
        .map(|d| [d.vertex_count, d.edge_count, d.face_count, d.revision])
        .collect()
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

#[test]
#[ignore = "needs a GPU"]
fn readers_see_only_the_original_until_publish_even_when_reusing_a_published_trial() {
    let s = Surface::grid(3, 2, 0);
    let refs = [Reference::new(&s)];
    let requests = [jobs(&s)];
    let b = Snapshot::pack(&[s], |_, _, _| {});
    let (device, queue) = support::device();
    let input = Input::upload(&device, &b, &refs, &requests);
    let pass = Round::prepare(&device, input, 3);
    let mut encoder = device.create_command_encoder(&Default::default());
    // Prime every allocation with a completed operation.
    pass.encode(&mut encoder);
    let published = capture(&device, &mut encoder, &pass.decisions);
    // Reuse the same bank for a different winner. The previous bank
    // record would otherwise still point to trial storage at revision 1.
    let mut replacement = requests;
    replacement[0][0][2] = 30;
    let other = storage(&device, "different priority", &replacement);
    encoder.copy_buffer_to_buffer(&other, 0, &pass.input.jobs, 0, other.size());
    pass.start(&mut encoder);
    pass.stage.encode(&mut encoder, 1);
    pass.read.encode(&mut encoder, pass.m);
    let partial = capture(&device, &mut encoder, &pass.decisions);
    let partial_mesh = capture(&device, &mut encoder, &pass.trial);
    pass.rest.encode(&mut encoder, pass.m - 1);
    pass.post.encode(&mut encoder);
    // Intentionally suppress the publish dispatch.
    pass.read.encode(&mut encoder, pass.m);
    let checked = capture(&device, &mut encoder, &pass.after.reports);
    let suppressed = pass
        .outputs()
        .map(|src| capture(&device, &mut encoder, src));
    // Use the same storage again with no winners. No change from the
    // suppressed operation may escape, even in the new trial's spares.
    let idle = storage(&device, "no requests", &[[INVALID; 4]; 3]);
    encoder.copy_buffer_to_buffer(&idle, 0, &pass.input.jobs, 0, idle.size());
    pass.encode(&mut encoder);
    let mut outputs = vec![&published, &partial, &partial_mesh, &checked];
    outputs.extend(suppressed.iter());
    outputs.extend(pass.outputs());
    let out = support::finish(&device, &queue, encoder, &outputs);
    let mut words = out.as_slice();
    assert_eq!(take::<Row>(&mut words, 1), [[1, 1, PUBLISHED, 0]]);
    let prime = take::<Row>(&mut words, 6);
    assert!(prime.iter().all(|r| r[3] == 1));
    assert_eq!(take::<Row>(&mut words, 1), [[0, 0, 1, 0]]);
    assert_eq!(take::<Row>(&mut words, 6), original_reads(&b));
    let partial = Batch::from_words(take(&mut words, b.topology.words().len())).unwrap();
    let revisions: Vec<_> = partial
        .layout()
        .meshes()
        .iter()
        .map(|d| d.revision)
        .collect();
    assert_eq!(revisions, [1, 0, 0, 0, 0, 0]);
    assert_eq!(take::<[u32; 2]>(&mut words, 1), [[0, INVALID]]);
    let trial = pass.decode(&b, &refs, &mut words);
    let idle = pass.decode(&b, &refs, &mut words);
    assert!(words.is_empty());
    assert_eq!(idle.decisions, [[0, 0, 1, 0]]);
    assert_eq!(idle.plans[0].map(|p| p.status), [0; 3]);
    assert_eq!(idle.snapshot.topology, b.topology);
    assert_eq!(idle.snapshot.rows, b.rows);
    idle.check_table(0, &refs[0]);
    assert_eq!(trial.decisions, [[0, 0, 1, 0]]);
    assert_eq!(trial.plans[0][0].status, WON);
    assert_eq!(trial.plans[0][1].status, 5);
    assert!(
        trial
            .snapshot
            .topology
            .layout()
            .meshes()
            .iter()
            .all(|d| d.revision == 1)
    );
}

#[test]
#[ignore = "needs a GPU"]
fn damaged_new_rows_discard_both_winners_and_preserve_neighbor() {
    let surfaces = std::array::from_fn::<_, 4, _>(|_| Surface::grid(3, 2, 0));
    let refs = surfaces.each_ref().map(Reference::new);
    let requests = surfaces.each_ref().map(jobs);
    let b = Snapshot::pack(&surfaces, |_, _, _| {});
    let (device, queue) = support::device();
    let pass = Round::prepare(&device, Input::upload(&device, &b, &refs, &requests), 64);
    let mut encoder = device.create_command_encoder(&Default::default());
    // Reuse a successful batch in another command submission.
    pass.encode(&mut encoder);
    queue.submit([encoder.finish()]);
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.start(&mut encoder);
    pass.stage.encode(&mut encoder, pass.m);
    // Damage the first winner on one copy and then on ALL copies.
    // The disjoint winner must be discarded with it in both cases.
    for i in [2, 6, 7, 8] {
        let d = b.topology.layout().meshes()[i];
        let v = bases(d)[VERTEX] + d.vertex_count as usize;
        encoder.clear_buffer(&pass.trial_rows, 16 * v as u64 + 12, Some(4));
    }
    // An invalid endpoint in the first freshly allocated edge must
    // be seen by local validation despite the smaller original counts.
    let d = b.topology.layout().meshes()[14];
    let bad = storage(&device, "bad endpoint", &[INVALID]);
    encoder.copy_buffer_to_buffer(
        &bad,
        0,
        &pass.trial,
        4 * u64::from(d.ev + 2 * d.edge_count),
        4,
    );
    pass.post.encode(&mut encoder);
    pass.publish.encode(&mut encoder, pass.n);
    pass.read.encode(&mut encoder, pass.m);
    let good = capture(&device, &mut encoder, &pass.decisions);
    // A matching revision alone cannot authorize the rejected bank.
    let replay = storage(
        &device,
        "forged trial selectors",
        &[[1u32, 1, PUBLISHED, 0]; 3],
    );
    encoder.copy_buffer_to_buffer(&replay, 0, &pass.decisions, 0, replay.size());
    pass.read.encode(&mut encoder, pass.m);
    let out = support::finish(
        &device,
        &queue,
        encoder,
        &[
            pass.input.gpu.mesh(),
            &pass.input.rows,
            &pass.plans,
            &good,
            &pass.decisions,
        ],
    );
    let mut words = out.as_slice();
    assert_eq!(
        take::<u32>(&mut words, b.topology.words().len()),
        b.topology.words()
    );
    assert_eq!(take::<Row>(&mut words, b.rows.len()), b.rows);
    for plans in take::<Plans>(&mut words, 4) {
        assert_eq!(plans.map(|p| p.status), [5, WON, WON]);
    }
    let failed = [0, 0, 3, 1 << 6];
    assert_eq!(
        take::<Row>(&mut words, 4),
        [failed, failed, [0, 0, 3, 1 << 8], [1, 1, PUBLISHED, 0]]
    );
    let mut expected = original_reads(&b);
    for row in &mut expected[18..] {
        *row = [row[0] + 1, row[1] + 3, row[2] + 2, 1];
    }
    assert_eq!(take::<Row>(&mut words, 24), expected);
    take::<Row>(&mut words, 4);
    expected[..18].fill([INVALID; 4]);
    assert_eq!(take::<Row>(&mut words, 24), expected);
    assert!(words.is_empty());
}

#[test]
#[ignore = "needs a GPU"]
fn every_resource_on_every_replica_can_refuse_the_round() {
    let surfaces: Vec<_> = [3, 4]
        .into_iter()
        .flat_map(|arity| (0..arity * 3).map(move |_| Surface::grid(arity, 1, 0)))
        .collect();
    let refs: Vec<_> = surfaces.iter().map(Reference::new).collect();
    let requests: Vec<_> = surfaces.iter().map(jobs).collect();
    let b = Snapshot::pack(&surfaces, |s, side, p| {
        let id = if s < 9 { s } else { s - 9 };
        if side == id / 3 {
            match id % 3 {
                VERTEX => p.spare.vertices = 0,
                EDGE => p.spare.edges = 2,
                _ => p.spare.faces = 1,
            }
        }
    });
    let (device, queue) = support::device();
    let trial = round(&device, &queue, &b, &refs, &requests, 128);
    for (i, plans) in trial.plans.iter().enumerate() {
        let id = if i < 9 { i } else { i - 9 };
        let mut missing = [0; 4];
        missing[id % 3] = 1 << (id / 3);
        assert_eq!(plans.map(|p| p.status), [4, 4, 0]);
        for p in &plans[..2] {
            assert_eq!(p.missing, missing);
            assert_eq!(p.ticket, 0);
        }
        assert_eq!(trial.decisions[i], [0, 0, 1, 0]);
    }
    assert_eq!(trial.snapshot.topology, b.topology);
    assert_eq!(trial.snapshot.rows, b.rows);
}

#[test]
#[ignore = "needs a GPU"]
fn final_usable_revision_cannot_wrap_or_accept_a_replayed_selector() {
    let surfaces = std::array::from_fn::<_, 3, _>(|_| Surface::grid(3, 1, 0));
    let mut refs = surfaces.each_ref().map(Reference::new);
    let mut input = Snapshot::pack(&surfaces, |_, _, _| {});
    let revs = [INVALID - 2, INVALID - 1, 9];
    crate::gpu_tests::set_revisions(&mut input, &mut refs, &revs);
    let bad = surface::bases(input.topology.layout().meshes()[8])[VERTEX];
    input.rows[bad][2] = 0;
    let mut requests = surfaces.each_ref().map(jobs);
    for (jobs, rev) in requests.iter_mut().zip(revs) {
        for r in &mut jobs[..2] {
            r[1] = rev;
        }
    }
    let (device, queue) = support::device();
    let pass = Round::prepare(
        &device,
        Input::upload(&device, &input, &refs, &requests),
        64,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder);
    let good = capture(&device, &mut encoder, &pass.decisions);

    // The first selector is stale, the second would exhaust the revision range, and the third
    // attempts to authorize an input that did not pass validation.
    let stale = storage(
        &device,
        "replayed selectors",
        &[
            [1, INVALID - 2, PUBLISHED, 0],
            [1, INVALID - 1, PUBLISHED, 0],
            [0, 9, 1, 0],
        ],
    );
    encoder.copy_buffer_to_buffer(&stale, 0, &pass.decisions, 0, stale.size());
    pass.read.encode(&mut encoder, pass.m);
    let out = support::finish(
        &device,
        &queue,
        encoder,
        &[&good, &pass.decisions, &pass.plans],
    );
    let mut words = out.as_slice();
    assert_eq!(
        take::<Row>(&mut words, 3),
        [
            [1, INVALID - 1, PUBLISHED, 0],
            [0, INVALID - 1, 1, 0],
            [INVALID, INVALID, 4, 1 << 4]
        ]
    );
    let mut expected = original_reads(&input);
    for row in &mut expected[..3] {
        *row = [row[0] + 1, row[1] + 3, row[2] + 2, INVALID - 1];
    }
    expected[6..].fill([INVALID; 4]);
    assert_eq!(take::<Row>(&mut words, 9), expected);
    take::<Row>(&mut words, 3);
    assert_eq!(take::<Row>(&mut words, 9), [[INVALID; 4]; 9]);
    let plans = take::<Plans>(&mut words, 3);
    assert_eq!(plans[1].map(|p| p.status), [2, 2, 0]);
    assert!(words.is_empty());
}
