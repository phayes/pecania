use super::*;

#[test]
#[ignore = "needs a GPU"]
fn both_readers_reject_individual_sample_identity_mismatches() {
    let q = SplitRequest {
        surface: 2,
        edge: 8,
        revision: 0,
        tag: 5,
    };
    let words = [2u32, 8, 0, 5, 1, 1, 91, 234];
    let report = SplitReport::for_request(q, &words).unwrap();
    let good = [2u32, 8, 0, 5, 91, 1, 0, 3, 6, 5];
    let mut rows = [good; 9];
    for (field, row) in rows[1..7].iter_mut().enumerate() {
        row[field] ^= 1;
    }
    rows[7][6] = INVALID;
    rows[8][7] = 0;
    let (device, queue) = support::device();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("check application samples"),
        source: wgpu::ShaderSource::Wgsl(support::shader("patch_junction_consume").into()),
    });
    let seen = storage(&device, "seen", &[[INVALID; 4]; 9]);
    let check = Kernel::new(&device, &module, "check_samples", None).bind(&[
        (1, &seen),
        (2, &storage(&device, "requests", &[q; 9])),
        (4, &storage(&device, "reports", &[words; 9])),
        (6, &storage(&device, "samples", &rows)),
    ]);
    let mut encoder = device.create_command_encoder(&Default::default());
    check.encode(&mut encoder, rows.len() as u32);
    let results = support::finish(&device, &queue, encoder, &[&seen]);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(report.midpoint(row).is_some(), i == 0);
        assert_eq!(results[4 * i..][..4], [u32::from(i == 0); 4]);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn lookup_checks_the_publication_and_the_live_replica_values() {
    let grid = Junctions::paired();
    let request = grid.request([6, 4], [6, 6], 1).unwrap();
    let (device, queue) = support::device();
    let op = grid.prepare(&device, &[request]).unwrap().with_midpoints();
    let r = &op.splits.round;
    let mut enc = device.create_command_encoder(&Default::default());
    op.encode(&mut enc);
    let valid = capture(&device, &mut enc, op.vertices());
    // Break one non-owner copy after validation. A lookup in the
    // reference table alone would miss all four changes.
    let d = grid.snapshot.topology.layout().meshes()[2];
    let local = surface::bases(d)[VERTEX] + d.vertex_count as usize;
    let mut broken = Vec::new();
    for (field, value) in [(0, INVALID), (1, 1), (2, 0), (3, 0)] {
        let wrong = storage(&device, "altered replica", &[value]);
        enc.copy_buffer_to_buffer(&wrong, 0, &r.trial_rows, 16 * local as u64 + 4 * field, 4);
        op.read.encode(&mut enc, 1);
        broken.push(capture(&device, &mut enc, op.vertices()));
        op.encode(&mut enc);
    }
    let repaired = capture(&device, &mut enc, op.vertices());
    // Keep a successful report but invalidate the completion proof.
    enc.clear_buffer(&r.after.reports, 0, None);
    op.read.encode(&mut enc, 1);
    let mut outputs = vec![op.reports(), &valid, &repaired, op.vertices()];
    outputs.extend(broken.iter());
    let words = support::finish(&device, &queue, enc, &outputs);
    let (report, rows) = words.split_at(SplitReport::WORDS);
    let report = SplitReport::for_request(request, report).unwrap();
    let [good, fresh, invalid @ ..] = rows.as_chunks::<{ Midpoint::WORDS }>().0 else {
        panic!()
    };
    let first = report.midpoint(good).unwrap();
    assert_eq!(first.xy, [6, 5]);
    assert_eq!(first.copies, 3);
    assert_eq!(first, report.midpoint(fresh).unwrap());
    assert_eq!(invalid.len(), 5);
    for sample in invalid {
        assert_eq!(sample, &[0; Midpoint::WORDS]);
        assert_eq!(report.midpoint(sample), None);
    }
    for field in 0..6 {
        let mut wrong = *good;
        wrong[field] ^= 1;
        assert_eq!(report.midpoint(&wrong), None);
    }
}
