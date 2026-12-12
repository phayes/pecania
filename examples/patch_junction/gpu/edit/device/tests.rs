use super::*;
use Outcome::*;

fn request(surface: u32, edge: u32, tag: u32) -> SplitRequest {
    SplitRequest {
        surface,
        edge,
        revision: 0,
        tag,
    }
}

#[test]
fn request_order_is_independent_of_surface_and_slot_order() {
    let a = request(1, 5, 7);
    let b = request(0, 5, 7);
    let c = request(1, 5, 8);
    let (jobs, order) = plan(2, &[a, b, c]).unwrap();
    assert_eq!(order, [3, 0, 4]);
    assert_eq!(jobs[1][1], [5, 0, 0, 8]);
    assert!(plan(2, &[]).unwrap().1.is_empty());
    assert_eq!(plan(1, &[a]), Err(RequestError::BadRequest(0)));
    assert_eq!(plan(2, &[b, a, b]), Err(RequestError::Duplicate(2)));
    let overloaded = [a, c, request(1, 7, 8), request(1, 9, 8)];
    assert_eq!(plan(2, &overloaded), Err(RequestError::TooMany(3)));
    for q in [
        request(0, INVALID, 0),
        SplitRequest {
            revision: INVALID,
            ..b
        },
    ] {
        assert_eq!(plan(2, &[q]), Err(RequestError::BadRequest(0)));
    }
}

#[test]
fn require_a_complete_matching_request_and_published_ids() {
    assert_eq!(SplitReport::for_request(request(0, 0, 0), &[0; 8]), None);
    let mut q = request(2, 4, 8);
    q.revision = 3;
    let valid = [2, 4, 3, 8, 1, 4, 5, 7];
    let decode = |row: &[u32]| SplitReport::for_request(q, row);
    let good = decode(&valid).unwrap();
    assert_eq!(
        good.outcome,
        Applied {
            midpoint: 5,
            other_half: 7
        }
    );
    assert!(!good.can_retry());
    for n in 0..8 {
        assert_eq!(decode(&valid[..n]), None);
    }
    assert_eq!(decode(&[0; 9]), None);
    for (i, word) in [
        (0, 1),
        (1, 6),
        (2, 4),
        (3, 9),
        (4, 0),
        (4, 2),
        (5, 3),
        (5, 5),
        (6, 0),
        (6, INVALID),
        (7, 2),
        (7, 4),
        (7, INVALID),
    ] {
        let mut broken = valid;
        broken[i] = word;
        assert_eq!(decode(&broken), None);
    }
}

fn observe(
    device: &wgpu::Device,
    buf: &wgpu::Buffer,
    reqs: &[SplitRequest],
) -> (support::Pass, wgpu::Buffer) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("read split outcomes"),
        source: wgpu::ShaderSource::Wgsl(support::shader("patch_junction_consume").into()),
    });
    let output = storage(device, "observations", &vec![[INVALID; 4]; reqs.len()]);
    let expected = storage(device, "expected requests", reqs);
    let pass = Kernel::new(device, &module, "observe_splits", None).bind(&[
        (1, &output),
        (2, &expected),
        (4, buf),
    ]);
    (pass, output)
}

#[test]
#[ignore = "needs a GPU"]
fn application_and_host_agree_on_malformed_and_replayed_reports() {
    let mut requests = vec![request(0, 0, 0), request(1, 7, 3)];
    let mut rows = vec![[0; 8], [1, 7, 0, 2, 3, 0, INVALID, INVALID]];
    for revision in [0, 11, INVALID - 2, INVALID - 1, INVALID] {
        let q = SplitRequest {
            revision,
            ..request(1, 7, 2)
        };
        for status in 0..=9 {
            for visible in [revision, revision.wrapping_add(1), 17, INVALID] {
                for [v, e] in [
                    [0, 8],
                    [5, 8],
                    [5, 7],
                    [5, 6],
                    [5, INVALID],
                    [INVALID, 8],
                    [INVALID, INVALID],
                ] {
                    requests.push(q);
                    rows.push([1, 7, revision, 2, status, visible, v, e]);
                }
            }
        }
    }
    for field in 0..4 {
        let mut switched = [1, 7, 0, 2, 1, 1, 9, 10];
        switched[field] ^= 1;
        requests.push(request(1, 7, 2));
        rows.push(switched);
    }
    let (device, queue) = support::device();
    let buf = storage(&device, "tampered reports", &rows);
    let (pass, seen) = observe(&device, &buf, &requests);
    let mut encoder = device.create_command_encoder(&Default::default());
    pass.encode(&mut encoder, rows.len() as u32);
    let words = support::finish(&device, &queue, encoder, &[&seen]);
    for ((q, row), actual) in requests.into_iter().zip(rows).zip(words.chunks_exact(4)) {
        let expected = SplitReport::for_request(q, &row).map_or([0; 4], |r| {
            [
                row[4],
                r.revision.unwrap_or(INVALID),
                row[6],
                u32::from(r.can_retry()),
            ]
        });
        assert_eq!(actual, expected, "{q:?} {row:?}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn only_published_winners_expose_new_ids_and_unchanged_shortages_can_retry() {
    let surfaces = std::array::from_fn::<_, 5, _>(|_| Surface::grid(3, 2, 0));
    let mut refs = surfaces.each_ref().map(Reference::new);
    let mut snapshot = Snapshot::pack(&surfaces, |s, side, p| {
        if (s == 1 || s == 2) && side == 2 {
            p.spare.edges = 2;
        }
    });
    crate::gpu_tests::set_revisions(&mut snapshot, &mut refs, &[0, 0, 0, 0, INVALID - 1]);
    let bad = surface::bases(snapshot.topology.layout().meshes()[18])[VERTEX];
    snapshot.rows[bad][2] = 1;
    let [a, b, c] = jobs(&surfaces[0]).map(|job| job[0]);
    let requests = [
        request(0, a, 11),
        request(1, b, 12),
        request(0, b, 13),
        request(2, a, 14),
        request(2, c, 15),
        request(3, a, 16),
        SplitRequest {
            revision: 1,
            ..request(2, a, 17)
        },
        request(0, c, 18),
        request(1, INVALID - 1, 19),
        SplitRequest {
            revision: INVALID - 1,
            ..request(4, b, 20)
        },
        SplitRequest {
            revision: 5,
            ..request(1, b, 21)
        },
    ];
    let (device, queue) = support::device();
    let op = Splits::prepare(&device, &snapshot, &refs, &requests, 3)
        .unwrap()
        .with_midpoints();
    let (pass, seen) = observe(&device, op.reports(), &requests);
    let mut encoder = device.create_command_encoder(&Default::default());
    op.encode(&mut encoder);
    pass.encode(&mut encoder, requests.len() as u32);
    let words = support::finish(
        &device,
        &queue,
        encoder,
        &[op.reports(), op.vertices(), &seen],
    );
    let mut tail = words.as_slice();
    let reports = take::<[u32; SplitReport::WORDS]>(&mut tail, requests.len());
    let vertices = take::<[u32; Midpoint::WORDS]>(&mut tail, requests.len());
    let seen = take::<Row>(&mut tail, reports.len());
    assert!(tail.is_empty());
    let v = surfaces[0].xy.len() as u32;
    let e = surfaces[0].ids.len() as u32;
    let applied = |i| Applied {
        midpoint: v + i,
        other_half: e + 3 * i,
    };
    let expect = [
        (applied(0), 1),
        (NeedsCapacity, 0),
        (Contended, 1),
        (NeedsCapacity, 1),
        (applied(0), 1),
        (InvalidSurface, INVALID),
        (Stale, 1),
        (applied(1), 1),
        (Unsupported, 0),
        (RevisionExhausted, INVALID - 1),
        (Stale, 0),
    ];
    for (i, (outcome, rev)) in expect.into_iter().enumerate() {
        let report = SplitReport::for_request(requests[i], &reports[i]).unwrap();
        assert_eq!(report.outcome, outcome, "request {i}");
        assert_eq!(report.revision, (rev != INVALID).then_some(rev));
        assert_eq!(report.can_retry(), i == 1);
        if let Applied { midpoint, .. } = outcome {
            // The first new vertex on two surfaces has the same numeric
            // ID and revision. The owning patches and coordinates differ.
            let (xy, owner) = if i == 0 { ([6, 5], 0) } else { ([18, 5], 3) };
            assert_eq!(
                report.midpoint(&vertices[i]),
                Some(Midpoint {
                    id: midpoint,
                    surface: requests[i].surface,
                    revision: rev,
                    owner,
                    copies: 3,
                    xy,
                })
            );
        } else {
            assert_eq!(vertices[i], [0; Midpoint::WORDS]);
        }
        assert_eq!(
            seen[i],
            [reports[i][4], rev, reports[i][6], u32::from(i == 1)]
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_failed_surface_never_authorizes_growth_or_replays_an_idle_result() {
    let s = Surface::grid(3, 2, 0);
    let refs = [Reference::new(&s)];
    let [a, _, c] = jobs(&s).map(|job| job[0]);
    let reqs = [request(0, a, 3), request(0, c, 4)];
    let snapshot = Snapshot::pack(&[s], |_, p, patch| {
        if p == 2 {
            patch.spare.faces = 0;
        }
    });
    let (device, queue) = support::device();
    let op = Splits::prepare(&device, &snapshot, &refs, &reqs, 3).unwrap();
    let idle = Splits::prepare(&device, &snapshot, &refs, &[], 3).unwrap();
    queue.write_buffer(
        idle.reports(),
        0,
        bytemuck::cast_slice(&[INVALID; SplitReport::WORDS]),
    );
    let r = &op.round;
    let mut enc = device.create_command_encoder(&Default::default());
    op.start(&mut enc);
    r.stage.encode(&mut enc, r.m);
    let d = snapshot.topology.layout().meshes()[5];
    let at = surface::bases(d)[VERTEX] + d.vertex_count as usize;
    enc.clear_buffer(&r.trial_rows, 16 * at as u64 + 12, Some(4));
    r.post.encode(&mut enc);
    r.publish.encode(&mut enc, r.n);
    op.project.encode(&mut enc, op.count);
    idle.encode(&mut enc);
    let words = support::finish(
        &device,
        &queue,
        enc,
        &[&r.plans, op.reports(), idle.reports()],
    );
    let mut data = words.as_slice();
    assert_eq!(
        take::<Plans>(&mut data, 1)[0].map(|p| p.status),
        [4, WON, 0]
    );
    for q in reqs {
        let row = take::<[u32; SplitReport::WORDS]>(&mut data, 1)[0];
        let report = SplitReport::for_request(q, &row).unwrap();
        assert_eq!(report.outcome, SurfaceRolledBack);
        assert!(!report.can_retry());
    }
    assert_eq!(data, [0; SplitReport::WORDS]);
    assert!(idle.retry_plan(data).unwrap().is_none());
    assert!(idle.retry_plan(&[]).unwrap().is_none());
    assert!(idle.reserve_retry().unwrap().is_none());
    assert!(
        op.retry_plan(&words[size_of::<Plans>() / 4..][..2 * SplitReport::WORDS])
            .unwrap()
            .is_none()
    );
}

#[test]
#[ignore = "needs a GPU"]
fn pending_rejected_and_disabled_attempts_overwrite_previous_publication() {
    let s = Surface::grid(3, 2, 0);
    let refs = [Reference::new(&s)];
    let [a, b, c] = jobs(&s).map(|job| job[0]);
    let reqs = [
        request(0, a, 3),
        request(0, c, 4),
        SplitRequest {
            revision: 1,
            ..request(0, b, 5)
        },
    ];
    let snapshot = Snapshot::pack(&[s], |_, _, _| {});
    let (device, queue) = support::device();
    let op = Splits::prepare(&device, &snapshot, &refs, &reqs, 64).unwrap();
    let r = &op.round;
    let mut enc = device.create_command_encoder(&Default::default());
    op.encode(&mut enc);
    let published = capture(&device, &mut enc, op.reports());
    // Forge a plausible but old midpoint on the second winner. Neither
    // its tag nor its successfully validated revision is enough.
    let old = storage(&device, "wrong allocation", &[12u32]);
    let offset = size_of::<Plan>() + std::mem::offset_of!(Plan, ids);
    enc.copy_buffer_to_buffer(&old, 0, &r.plans, offset as u64, 4);
    op.project.encode(&mut enc, op.count);
    let tampered = capture(&device, &mut enc, op.reports());
    enc.clear_buffer(&r.decisions, 0, None);
    op.project.encode(&mut enc, op.count);
    let unknown = capture(&device, &mut enc, op.reports());
    op.encode(&mut enc);
    op.start(&mut enc);
    let started = capture(&device, &mut enc, op.reports());
    r.stage.encode(&mut enc, r.m);
    op.project.encode(&mut enc, op.count);
    let pending = capture(&device, &mut enc, op.reports());
    // Break just one replica, invalidating both speculative winners.
    let d = snapshot.topology.layout().meshes()[5];
    let at = surface::bases(d)[VERTEX] + d.vertex_count as usize;
    enc.clear_buffer(&r.trial_rows, 16 * at as u64 + 12, Some(4));
    r.post.encode(&mut enc);
    r.publish.encode(&mut enc, r.n);
    op.project.encode(&mut enc, op.count);
    let rejected = capture(&device, &mut enc, op.reports());
    let off = storage(&device, "inactive", &[[INVALID; 4]; 3]);
    enc.copy_buffer_to_buffer(&off, 0, &r.input.jobs, 0, off.size());
    op.encode(&mut enc);
    let words = support::finish(
        &device,
        &queue,
        enc,
        &[
            &published,
            &tampered,
            &unknown,
            &started,
            &pending,
            &rejected,
            op.reports(),
        ],
    );
    let mut tail = words.as_slice();
    for stage in [
        "published",
        "tampered",
        "unknown",
        "started",
        "pending",
        "rejected",
        "inactive",
    ] {
        let rows = take::<[u32; SplitReport::WORDS]>(&mut tail, reqs.len());
        for (q, row) in reqs.iter().zip(rows) {
            let report = SplitReport::for_request(*q, &row);
            if matches!(stage, "unknown" | "started" | "pending" | "inactive")
                || (stage == "tampered" && q.edge == c)
            {
                assert_eq!(row, [0; 8]);
                assert!(report.is_none());
            } else if stage != "rejected" && q.revision != 0 {
                assert_eq!(report.unwrap().outcome, Stale);
            } else if stage != "rejected" {
                assert!(matches!(report.unwrap().outcome, Applied { .. }));
            } else {
                assert_eq!(
                    report,
                    Some(SplitReport {
                        request: *q,
                        revision: Some(0),
                        outcome: SurfaceRolledBack
                    })
                );
            }
        }
    }
    assert!(tail.is_empty());
}
