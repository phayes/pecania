//! Default operations and explicit pipelines must have the same observable
//! behavior, including on reuse, across growth and on setup failure.
#[path = "../examples/support/buffers.rs"]
mod support;

use mopmesh::wgpu;
use mopmesh::workgroup::gpu::{
    DEFAULT_LANES, GridAttributes, GridConfig, GridLegalizer, Runtime, SetupError, Summarizer,
    Validator,
};
use mopmesh::workgroup::{
    Batch, Counts, LegalizationReport, MeshInput, SummaryReport, ValidationReport,
};
use support::{device, finish, storage, take};

const QUAD: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
const POINTS: [[i32; 2]; 4] = [[0, 0], [2, 0], [3, 2], [0, 1]];

#[test]
#[ignore = "requires a GPU adapter"]
fn default_and_explicit_passes_agree_on_distinct_reports_and_topology() {
    let (device, queue) = device().unwrap();
    let summary = Summarizer::new(&device, 64).unwrap();
    let edit = GridLegalizer::new(&device, GridConfig::default().lanes(64).pass_limit(16)).unwrap();
    let validate = Validator::new(&device, 64).unwrap();
    assert_eq!((DEFAULT_LANES, GridConfig::default().pass_limit), (64, 16));
    let q = MeshInput::new(4, &QUAD);
    for inputs in [vec![q, q], vec![q], vec![]] {
        let cpu = Batch::plan(&inputs).unwrap().build().unwrap();
        let n = inputs.len();
        let points = if n == 0 {
            vec![[0i32; 2]]
        } else {
            POINTS.repeat(n)
        };
        let xy = storage(&device, "positions", &points);
        let mut flags = vec![0u32; cpu.layout().sizes().rows.edges.max(1) as usize];
        if n == 2 {
            flags[cpu.layout().meshes()[1].edge_base as usize..].fill(1);
        }
        let locked = storage(&device, "constraints", &flags);
        let attrs = GridAttributes::new(&xy).protected_edges(&locked);
        let run = |use_defaults| {
            let gpu = cpu.upload(&device).unwrap();
            if n == 0 && use_defaults {
                assert!(gpu.legalize(&xy).unwrap().is_empty());
                assert!(matches!(
                    gpu.legalize(&locked),
                    Err(SetupError::TooShort {
                        resource: "points",
                        needed: 8,
                        ..
                    })
                ));
            }
            let summarize = || {
                if use_defaults {
                    gpu.summarize()
                } else {
                    summary.for_batch(&gpu)
                }
            };
            let before = summarize().unwrap();
            let after = summarize().unwrap();
            assert_ne!(before.reports(), after.reports());
            let legalize = match (use_defaults, n != 1) {
                (true, true) => gpu.legalize(attrs),
                (true, false) => gpu.legalize(&xy),
                (false, true) => edit.for_batch(&gpu, attrs),
                (false, false) => edit.for_batch(&gpu, &xy),
            }
            .unwrap();
            let check = if use_defaults {
                gpu.validate()
            } else {
                validate.for_batch(&gpu)
            }
            .unwrap();
            assert_eq!(before.len(), n as u32);
            assert_eq!(
                legalize.output_bytes(),
                (n * LegalizationReport::BYTES) as u64
            );
            assert_eq!(check.is_empty(), n == 0);
            let mut encoder = device.create_command_encoder(&Default::default());
            before.encode(&mut encoder);
            legalize.encode(&mut encoder);
            check.encode(&mut encoder);
            after.encode(&mut encoder);
            let words = finish(
                &device,
                &queue,
                encoder,
                &[
                    before.reports(),
                    legalize.reports(),
                    check.reports(),
                    after.reports(),
                    gpu.mesh(),
                ],
            )
            .unwrap();
            // Each empty dispatch has one dummy slot that remains untouched.
            let mut rest = words.as_slice();
            let old = take::<[u32; SummaryReport::WORDS]>(&mut rest, n.max(1));
            let progress = take::<[u32; LegalizationReport::WORDS]>(&mut rest, n.max(1));
            let valid = take::<[u32; ValidationReport::WORDS]>(&mut rest, n.max(1));
            let new = take::<[u32; SummaryReport::WORDS]>(&mut rest, n.max(1));
            let live = Batch::from_words(rest.to_vec()).unwrap();
            for m in 0..n {
                let changed = u32::from(m == 0);
                assert!(ValidationReport::from_words(&valid[m]).unwrap().valid());
                assert!(
                    matches!(SummaryReport::from_words(&old[m]), Some(SummaryReport::Ready(s))
                    if s.revision == 0)
                );
                assert!(matches!(LegalizationReport::from_words(&progress[m]),
                    Some(LegalizationReport::Converged(r)) if r.flips == changed && r.revision == changed));
                assert!(
                    matches!(SummaryReport::from_words(&new[m]), Some(SummaryReport::Ready(s))
                    if s.revision == changed)
                );
                assert_eq!(live.layout().meshes()[m].revision, changed);
            }
            words
        };
        assert_eq!(run(true), run(false));
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn empty_attribute_domains_ignore_their_bases_on_both_face_schedules_and_legalization() {
    use mopmesh::workgroup::{DESC_WORDS, FaceReport, HEADER_WORDS, gpu::FaceQuery};
    let (device, queue) = device().unwrap();
    let mut words = Batch::build(&[
        MeshInput::new(0, &[]),
        MeshInput::new(2, &[]),
        MeshInput::new(4, &QUAD).with_spare(Counts {
            faces: 8,
            ..Counts::default()
        }),
    ])
    .unwrap()
    .into_words();
    // All domains are empty on mesh 0. Mesh 1 has isolated vertices.
    words[HEADER_WORDS + 9..HEADER_WORDS + 12].fill(u32::MAX);
    let second = HEADER_WORDS + DESC_WORDS;
    words[second + 10..second + 12].fill(u32::MAX);
    let batch = Batch::from_words(words).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let mut xy = vec![[-3, -3], [-4, -4]];
    xy.extend(POINTS);
    let xyz: Vec<_> = xy
        .iter()
        .map(|&[x, y]| [x as f32, y as f32, 0., 1.])
        .collect();
    let points = storage(&device, "grid", &xy);
    let positions = storage(&device, "positions", &xyz);
    let geometry = storage(&device, "face geometry", &[[0u32; 8]; 10]);
    let edit = gpu.legalize(&points).unwrap();
    let query = |extra| {
        FaceQuery::new(&device, 1)
            .unwrap()
            .with_extra_groups(extra)
            .for_batch(&gpu, &positions, &geometry)
            .unwrap()
    };
    let direct = query(0);
    let scheduled = query(32);
    let mut encoder = device.create_command_encoder(&Default::default());
    edit.encode(&mut encoder);
    direct.encode(&mut encoder);
    scheduled.encode(&mut encoder);
    let words = finish(
        &device,
        &queue,
        encoder,
        &[edit.reports(), direct.reports(), scheduled.reports()],
    )
    .unwrap();
    let mut rest = words.as_slice();
    let results = take::<[u32; LegalizationReport::WORDS]>(&mut rest, 3);
    let faces = take::<[u32; FaceReport::WORDS]>(&mut rest, 3);
    assert_eq!(faces, take::<[u32; FaceReport::WORDS]>(&mut rest, 3));
    for m in 0..3 {
        let changed = u32::from(m == 2);
        assert!(matches!(LegalizationReport::from_words(&results[m]),
            Some(LegalizationReport::Converged(p)) if p.flips == changed && p.revision == changed));
        assert_eq!(
            FaceReport::from_words(&faces[m]),
            Some(FaceReport::Ready {
                revision: changed,
                faces: 2 * changed
            })
        );
    }
}

// Observe native backend resources while all pipelines, passes and the
// encoder are alive. Enable wgpu's counters feature in dev-dependencies.
fn resources(device: &wgpu::Device) -> [isize; 4] {
    let counters = device.get_internal_counters().hal;
    [
        counters.compute_pipelines.read(),
        counters.bind_groups.read(),
        counters.buffers.read(),
        counters.buffer_memory.read(),
    ]
}

#[test]
#[ignore = "requires a GPU adapter"]
fn pipeline_reuse_and_encoding_are_visible_in_device_counters() {
    let (device, queue) = device().unwrap();
    let cpu = Batch::build(&[MeshInput::new(4, &QUAD)]).unwrap();
    let initial = resources(&device);
    let runtime = Runtime::new(&device);
    let scratch = runtime.scratch(&[cpu.layout()]).unwrap();
    let a = scratch.upload(&cpu).unwrap();
    let b = scratch.clone().upload(&cpu).unwrap();
    let xy = storage(&device, "xy", &POINTS);
    let short = storage(&device, "short", &POINTS[..3]);
    assert_eq!(resources(&device)[0], initial[0]);
    let before = a.summarize().unwrap();
    assert_eq!(resources(&device)[0], initial[0] + 1);
    let prior = resources(&device);
    assert!(matches!(
        a.legalize(&short),
        Err(SetupError::TooShort {
            resource: "points",
            ..
        })
    ));
    assert_eq!(
        a.legalize(a.mesh()).unwrap_err(),
        SetupError::AliasedBuffers
    );
    // The pipeline can be created before the binding failure. No new
    // bind groups or buffers should survive the rejected preparation.
    assert_eq!(resources(&device)[1..], prior[1..]);
    // A binding failure never poisons a cached pipeline.
    let edit = a.legalize(&xy).unwrap();
    let check = a.validate().unwrap();
    let warm = resources(&device);
    assert_eq!(warm[0], initial[0] + 3);
    assert!(warm[1] > initial[1] && warm[2] > initial[2]);
    let after = a.summarize().unwrap();
    let other = b.legalize(&xy).unwrap();
    let other_check = b.validate().unwrap();
    assert_eq!(resources(&device)[0], warm[0]);
    assert_ne!(before.reports(), after.reports());
    assert_ne!(edit.reports(), other.reports());
    assert_eq!(a.edits(), b.edits());
    assert_eq!(a.claims(), b.claims());

    let capacity = [Counts {
        vertices: 5,
        edges: 8,
        faces: 4,
    }];
    let growth = a.prepare_growth(&capacity, &[]).unwrap();
    let larger_points = storage(&device, "larger xy", &POINTS.repeat(2));
    let mut encoder = device.create_command_encoder(&Default::default());
    let prepared = resources(&device);
    before.encode(&mut encoder);
    edit.encode(&mut encoder);
    check.encode(&mut encoder);
    after.encode(&mut encoder);
    other.encode(&mut encoder);
    other_check.encode(&mut encoder);
    let grown = growth.encode(&mut encoder);
    // The live encoder retains the prefix buffer for the recorded copy.
    assert_eq!(resources(&device), prepared);
    assert_ne!(a.claims(), grown.claims());
    assert_ne!(a.edits(), grown.edits());
    assert_ne!(a.mesh(), grown.mesh());
    let grown_edit = grown.legalize(&larger_points).unwrap();
    let grown_check = grown.validate().unwrap();
    let grown_summary = grown.summarize().unwrap();
    let rebound = resources(&device);
    assert_eq!(rebound[0], warm[0]);
    for _ in 0..3 {
        grown_edit.encode(&mut encoder);
        grown_check.encode(&mut encoder);
        grown_summary.encode(&mut encoder);
    }
    assert_eq!(resources(&device), rebound);
    let words = finish(
        &device,
        &queue,
        encoder,
        &[
            before.reports(),
            after.reports(),
            grown_summary.reports(),
            check.reports(),
            other_check.reports(),
            grown_check.reports(),
            other.reports(),
            grown_edit.reports(),
        ],
    )
    .unwrap();
    let mut rest = words.as_slice();
    let snapshots = take::<[u32; SummaryReport::WORDS]>(&mut rest, 3);
    assert_eq!(snapshots[1], snapshots[2]);
    assert_ne!(snapshots[0], snapshots[1]);
    for slot in take::<[u32; ValidationReport::WORDS]>(&mut rest, 3) {
        assert!(ValidationReport::from_words(&slot).unwrap().valid());
    }
    let (second, rest) = rest.split_at(LegalizationReport::WORDS);
    // Binding the first batch again would return zero flips here.
    assert!(
        matches!(LegalizationReport::from_words(second), Some(LegalizationReport::Converged(r))
        if r.flips == 1 && r.revision == 1)
    );
    assert!(
        matches!(LegalizationReport::from_words(rest), Some(LegalizationReport::Converged(r))
        if r.flips == 0 && r.revision == 1)
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn repeated_uploads_share_pipelines_without_sharing_storage() {
    let (device, queue) = device().unwrap();
    let cpu = Batch::build(&[MeshInput::new(4, &QUAD)]).unwrap();
    let runtime = Runtime::new(&device);
    let mut encoder = device.create_command_encoder(&Default::default());
    let a = runtime.upload(&cpu).unwrap();
    let b = runtime.clone().upload(&cpu).unwrap();
    let c = runtime
        .allocate_empty(&mut encoder, &[cpu.layout().sizes().rows])
        .unwrap();
    drop(runtime);
    for (left, right) in [(&a, &b), (&a, &c), (&b, &c)] {
        assert_ne!(left.mesh(), right.mesh());
        assert_ne!(left.claims(), right.claims());
        assert_ne!(left.edits(), right.edits());
    }
    let initial = resources(&device)[0];
    let first = a.summarize().unwrap();
    let second = b.summarize().unwrap();
    let empty = c.summarize().unwrap();
    assert_eq!(resources(&device)[0], initial + 1);
    // One-off uploads have their own cache. No process-global state.
    let one_off = cpu.upload(&device).unwrap().summarize().unwrap();
    assert_eq!(resources(&device)[0], initial + 2);
    for pass in [&first, &second, &empty, &one_off] {
        pass.encode(&mut encoder);
    }
    let words = finish(
        &device,
        &queue,
        encoder,
        &[
            first.reports(),
            second.reports(),
            empty.reports(),
            one_off.reports(),
        ],
    )
    .unwrap();
    let (slots, tail) = words.as_chunks::<{ SummaryReport::WORDS }>();
    assert!(tail.is_empty());
    for (slot, faces) in slots.iter().zip([2, 2, 0, 2]) {
        assert!(matches!(SummaryReport::from_words(slot),
            Some(SummaryReport::Ready(s)) if s.counts.faces == faces));
    }
}
