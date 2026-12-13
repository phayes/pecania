//! One check for oriented surface topology, independent of geometry.
#[cfg(feature = "workgroup-gpu")]
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
#[cfg(feature = "workgroup-gpu")]
#[path = "support/read_shader.rs"]
mod read_shader;

use mopmesh::workgroup::{
    Batch, BoundaryReport, ComponentReport, Counts, INVALID, InspectionReport as Report, MeshInput,
    SummaryReport, SurfaceTopology, ValidationReport,
};

#[cfg(feature = "workgroup-gpu")]
use {
    app::{Kernel, finish, storage, take},
    mopmesh::{
        ElementKind,
        workgroup::{FaultKind, HEADER_WORDS, InspectionStage, ValidationRules, ValidationStatus},
    },
    workgroup::config::WorkgroupConfig,
};

const SPHERE: [[u32; 3]; 4] = [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]];
const PILLOW: usize = 3;

fn torus() -> Vec<[u32; 3]> {
    let id = |x: u32, y: u32| (x % 4) + 4 * (y % 4);
    let mut faces = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            let (a, b, c, d) = (id(x, y), id(x + 1, y), id(x + 1, y + 1), id(x, y + 1));
            faces.extend([[a, b, c], [c, d, a]]);
        }
    }
    faces
}

fn fixtures() -> Batch {
    let torus = torus();
    // Remove one triangle from each torus and glue their borders
    // in opposite directions. This gives one surface with two handles.
    let mut double = torus[1..].to_vec();
    let mut ids = [INVALID; 16];
    let [a, b, c] = torus[0];
    ids[a as usize] = a;
    ids[b as usize] = c;
    ids[c as usize] = b;
    let mut n = 16;
    for id in &mut ids {
        if *id == INVALID {
            *id = n;
            n += 1;
        }
    }
    double.extend(torus[1..].iter().map(|f| f.map(|v| ids[v as usize])));
    let mut disconnected = torus.clone();
    disconnected.extend(torus.iter().map(|f| f.map(|v| v + 16)));
    disconnected.push([32, 33, 34]);
    let band = (0..5)
        .flat_map(|i| {
            let j = (i + 1) % 5;
            [[i, j, j + 5], [i, j + 5, i + 5]]
        })
        .collect::<Vec<_>>();
    let mut spheres = SPHERE.to_vec();
    spheres.extend(SPHERE.map(|t| t.map(|v| v + 4)));
    Batch::build(&[
        MeshInput::new(0, &[]),
        MeshInput::new(67, &[]),
        MeshInput::new(4, &SPHERE).with_spare(Counts {
            vertices: 5,
            ..Default::default()
        }),
        MeshInput::new(3, &[[0, 1, 2], [0, 2, 1]]),
        MeshInput::new(3, &[[2, 1, 0]]),
        MeshInput::new(10, &band),
        MeshInput::new(16, &torus),
        MeshInput::new(16, &torus[1..]),
        MeshInput::new(n, &double),
        MeshInput::new(36, &disconnected),
        MeshInput::new(5, &SPHERE),
        MeshInput::new(8, &spheres),
        MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]),
    ])
    .unwrap()
}

#[test]
fn surface_characteristics_ignore_isolated_vertices() {
    let batch = fixtures();
    // Connected surfaces, boundary loops, Euler characteristic, sum of genera, isolated vertices.
    let expected = [
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 67),
        (1, 0, 2, 0, 0),
        (1, 0, 2, 0, 0),
        (1, 1, 1, 0, 0),
        (1, 2, 0, 0, 0),
        (1, 0, 0, 1, 0),
        (1, 1, -1, 1, 0),
        (1, 0, -2, 2, 0),
        (3, 1, 1, 2, 1),
        (1, 0, 2, 0, 1),
        (2, 0, 4, 0, 0),
        (1, 1, 1, 0, 0),
    ];
    for (i, want) in expected.into_iter().enumerate() {
        let surface = batch.mesh(i).unwrap().surface_topology().unwrap();
        let summary = surface.summary();
        assert_eq!(
            (
                surface.components(),
                surface.boundary_loops(),
                summary.euler_characteristic(),
                surface.total_genus(),
                summary.isolated_vertices
            ),
            want,
            "mesh {i}"
        );
        assert!(surface.matches(&batch.layout().meshes()[i]));
    }
    assert_eq!(
        batch
            .mesh(PILLOW)
            .unwrap()
            .surface_topology()
            .unwrap()
            .summary()
            .counts
            .faces,
        2
    );
}

#[test]
fn reports_must_describe_the_same_snapshot() {
    let batch = fixtures();
    let torus = batch.mesh(6).unwrap().surface_topology().unwrap();
    let summary = SummaryReport::Ready(torus.summary());
    let parts = ComponentReport::Ready {
        revision: 0,
        vertices: 16,
        components: 1,
        rounds: 1,
    };
    let borders = |revision, vertices, boundary_vertices, loops| BoundaryReport::Ready {
        revision,
        vertices,
        boundary_vertices,
        loops,
    };
    let closed = borders(0, 16, 0, 0);
    assert_eq!(
        SurfaceTopology::from_reports(summary, closed, parts),
        Some(torus)
    );
    for bad in [
        borders(1, 16, 0, 0),
        borders(0, 15, 0, 0),
        borders(0, 16, 3, 1),
        BoundaryReport::Refused,
    ] {
        assert_eq!(SurfaceTopology::from_reports(summary, bad, parts), None);
    }
    assert_eq!(
        SurfaceTopology::from_reports(summary, closed, ComponentReport::Refused),
        None
    );
    assert_eq!(
        SurfaceTopology::from_reports(SummaryReport::Refused, closed, parts),
        None
    );

    let mut slot = [0u32; Report::WORDS];
    assert_eq!(Report::from_words(&slot), None);
    slot[0] = 3;
    slot[1] = 9;
    let start = ValidationReport::WORDS;
    slot[12..start].fill(INVALID);
    slot[start..].copy_from_slice(&[1, 0, 0, 16, 0, 48, 32, 0, 1, 0]);
    assert!(
        matches!(Report::from_words(&slot),Some(Report::Ready{topology,..}) if topology==torus)
    );
    for (offset, bad) in [
        (0, 0),
        (0, 2),
        (0, 3),
        (1, 1),
        (3, 15),
        (4, u32::MAX),
        (5, 47),
        (6, 33),
        (7, 1),
        (8, 0),
        (9, 1),
    ] {
        let mut invalid = slot;
        invalid[start + offset] = bad;
        assert_eq!(Report::from_words(&invalid), None, "word {offset}");
    }
    for bad in [
        // An Euler-consistent torus with more edges than unordered pairs.
        [1, 0, 0, 3, 0, 9, 6, 0, 1, 0],
        // The live vertex table alone would fill the entire address space.
        [1, 0, 0, 0, u32::MAX, 0, 0, 0, 0, 0],
    ] {
        slot[start..].copy_from_slice(&bad);
        assert_eq!(Report::from_words(&slot), None);
    }
    assert_eq!(Report::from_bytes(&[0; Report::BYTES - 1]), None);
    slot[start..].fill(0);
    for (status, missing, allowed) in [
        (3, 1, true),
        (4, 0, true),
        (5, 0, true),
        (3, 0, false),
        (4, 1, false),
        (5, 1, false),
    ] {
        slot[start] = status;
        slot[start + 1] = missing;
        let decoded = Report::from_words(&slot);
        assert_eq!(decoded.is_some(), allowed);
        if let Some(r) = decoded {
            assert!(r.validation().valid());
            assert!(r.topology().is_none());
        }
    }
    slot[start..].fill(0);
    slot[..2].fill(0);
    slot[start] = 2;
    let rejected = Report::from_words(&slot).unwrap();
    assert!(matches!(rejected, Report::Rejected(_)));
    assert!(!rejected.validation().valid());
    assert!(rejected.topology().is_none());
}

#[cfg(feature = "workgroup-gpu")]
#[test]
#[ignore = "requires a GPU adapter"]
fn one_dispatch_matches_separate_measurements_and_sphere_filter() {
    let (device, queue) = app::device();
    let batch = fixtures();
    let gpu = batch.upload(&device).unwrap();
    let d = batch.layout().meshes();
    let n = d.len();
    let normal = gpu.inspect_topology().unwrap();
    let strict = gpu
        .inspect_topology_with_rules(ValidationRules::simplicial())
        .unwrap();
    let mut read = normal.prepare_readback().unwrap();
    let mut strict_read = strict.prepare_readback().unwrap();
    let summary = gpu.summarize().unwrap();
    let boundaries = gpu.boundary_loops().unwrap();
    let components = gpu.connected_components().unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    summary.encode(&mut encoder);
    boundaries.encode(&mut encoder);
    components.encode(&mut encoder);
    normal.encode(&mut encoder);
    strict.encode(&mut encoder);
    read.encode(&mut encoder).unwrap();
    strict_read.encode(&mut encoder).unwrap();
    let data = finish(
        &device,
        &queue,
        encoder,
        &[
            summary.reports(),
            boundaries.reports(),
            components.reports(),
        ],
    );
    let actual = pollster::block_on(read.readback()).unwrap();
    let checked = pollster::block_on(strict_read.readback()).unwrap();
    let mut words = data.as_slice();
    let sums = take::<[u32; SummaryReport::WORDS]>(&mut words, n);
    let loops = take::<[u32; BoundaryReport::WORDS]>(&mut words, n);
    let parts = take::<[u32; ComponentReport::WORDS]>(&mut words, n);
    for i in 0..n {
        let cpu = batch.mesh(i).unwrap().surface_topology().unwrap();
        assert_eq!(actual[i].topology(), Some(cpu));
        let combined = SurfaceTopology::from_reports(
            SummaryReport::from_words(&sums[i]).unwrap(),
            BoundaryReport::from_words(&loops[i]).unwrap(),
            ComponentReport::from_words(&parts[i]).unwrap(),
        );
        assert_eq!(combined, Some(cpu));
        let Report::Ready {
            topology,
            validation,
        } = actual[i]
        else {
            panic!("mesh {i} {:?}", actual[i])
        };
        assert_eq!(topology, cpu);
        assert!(validation.valid());
        assert_eq!(validation.fault_count(FaultKind::Pillow), None);
        if i == PILLOW {
            let Report::Rejected(fault) = checked[i] else {
                panic!("strict check")
            };
            assert_eq!(fault.first_fault(), Some((FaultKind::Pillow, 0)));
        } else {
            let Report::Ready {
                topology,
                validation,
            } = checked[i]
            else {
                panic!("mesh {i}")
            };
            assert_eq!(topology, cpu);
            assert_eq!(validation.fault_count(FaultKind::Pillow), Some(0));
        }
    }

    let module = read_shader::read_shader(&device, "workgroup_inspection");
    let rows = batch.layout().sizes().rows.vertices as usize;
    let links = storage(&device, "links", &vec![[INVALID; 2]; rows]);
    let temp = storage(&device, "temp", &vec![[INVALID; 2]; rows]);
    let labels = storage(&device, "labels", &vec![INVALID; rows]);
    let work = storage(&device, "work", &vec![INVALID; rows]);
    let out = storage(&device, "selected", &vec![INVALID; n]);
    let genera = storage(&device, "handles", &vec![INVALID; n]);
    let measure = Kernel::new(
        &device,
        &module,
        "read_genus",
        Some(WorkgroupConfig::linear(3).with_scratch_words(6)),
    )
    .bind(&[(0, gpu.mesh()), (6, normal.reports()), (7, &genera)]);
    for (name, lanes) in [("inspect", 1), ("inspect", 3), ("select_spheres", 64)] {
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(normal.reports(), 0, None);
        let mut bindings = vec![
            (0, gpu.mesh()),
            (1, gpu.claims()),
            (2, &links),
            (3, &temp),
            (4, &labels),
            (5, &work),
            (6, normal.reports()),
        ];
        let filter = name == "select_spheres";
        if filter {
            bindings.push((7, &out));
        }
        Kernel::new(
            &device,
            &module,
            name,
            Some(WorkgroupConfig::linear(lanes).with_scratch_words(2 * lanes)),
        )
        .bind(&bindings)
        .encode(&mut encoder, n as u32);
        read.encode(&mut encoder).unwrap();
        measure.encode(&mut encoder, n as u32);
        let data = finish(&device, &queue, encoder, &[&out, &genera]);
        let (mask, handles) = data.split_at(n);
        let mut expected = [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 0, 0, 0];
        if filter {
            expected[PILLOW] = INVALID;
        }
        assert_eq!(handles, expected);
        let reports = pollster::block_on(read.readback()).unwrap();
        assert_eq!(&reports, if filter { &checked } else { &actual });
        if filter {
            assert_eq!(mask, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        }
    }

    // One topological sphere with an isolated vertex is still excluded.
    // Invalidate the one accepted sphere without changing its counts.
    let check = Kernel::new(
        &device,
        &module,
        "check_current",
        Some(WorkgroupConfig::linear(3).with_scratch_words(6)),
    )
    .bind(&[(0, gpu.mesh()), (6, normal.reports()), (7, &out)]);
    for revision in [0u32, 1] {
        queue.write_buffer(
            gpu.mesh(),
            4 * (HEADER_WORDS + 2 * mopmesh::workgroup::DESC_WORDS + 12) as u64,
            &revision.to_le_bytes(),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        check.encode(&mut encoder, n as u32);
        let mask = finish(&device, &queue, encoder, &[&out]);
        assert!(
            mask.iter()
                .enumerate()
                .all(|(i, &bit)| bit == u32::from(i == 2 && revision == 0))
        );
    }
}

#[cfg(feature = "workgroup-gpu")]
#[test]
#[ignore = "requires a GPU adapter"]
fn diagnostics_gate_untrusted_connectivity_and_recover_per_mesh() {
    let (device, queue) = app::device();
    let batch = Batch::build(&[
        MeshInput::new(6, &[[0, 1, 2], [3, 4, 5]]),
        MeshInput::new(3, &[[2, 1, 0]]),
    ])
    .unwrap();
    let gpu = batch.upload(&device).unwrap();
    let pass = gpu.inspect_topology().unwrap();
    let record = || device.create_command_encoder(&Default::default());
    let decode = |encoder| {
        let data = finish(&device, &queue, encoder, &[pass.reports()]);
        data.as_chunks::<{ Report::WORDS }>()
            .0
            .iter()
            .map(|r| Report::from_words(r).unwrap())
            .collect::<Vec<_>>()
    };
    let run = |words: &[u32]| {
        queue.write_buffer(gpu.mesh(), 0, bytemuck::cast_slice(words));
        let mut encoder = record();
        pass.encode(&mut encoder);
        decode(encoder)
    };
    let valid = run(batch.words());
    assert!(valid.iter().all(|r| matches!(r, Report::Ready { .. })));
    let d = batch.layout().meshes()[0];
    let mut bow = batch.words().to_vec();
    // Join the components at vertex 0 alone. This preserves incidence
    // locally but leaves two disjoint fans at one vertex.
    for word in &mut bow[d.ev as usize..][..2 * d.edge_count as usize] {
        if *word == 3 {
            *word = 0;
        }
    }
    bow[d.ve as usize + 3] = INVALID;
    for (kind, domain, words) in [
        (FaultKind::VertexFan, ElementKind::Vertex, bow.clone()),
        (FaultKind::EdgeVertex, ElementKind::Edge, {
            let mut words = batch.words().to_vec();
            words[d.ev as usize] = 6;
            words
        }),
        (FaultKind::FaceEdge, ElementKind::Face, {
            let mut words = batch.words().to_vec();
            words[d.fe as usize] = INVALID;
            words
        }),
    ] {
        let reports = run(&words);
        let Report::Rejected(check) = reports[0] else {
            panic!("{reports:?}")
        };
        assert_eq!(check.status(), ValidationStatus::InvalidTopology);
        assert_eq!(check.first_fault(), Some((kind, 0)));
        assert_eq!(kind.element_kind(), domain);
        assert_eq!(reports[1], valid[1]);
        assert!(
            matches!(Batch::from_words(words),Err(mopmesh::workgroup::ValidationError::Topology{mesh:0,kind:k,element:0}) if k==kind)
        );
        assert_eq!(run(batch.words()), valid);
    }
    let mut bad = batch.words().to_vec();
    bad[HEADER_WORDS + 3] = 7;
    assert!(
        matches!(run(&bad)[0],Report::Rejected(check) if check.status()==ValidationStatus::Refused)
    );
    assert_eq!(run(batch.words()), valid);

    let module = read_shader::read_shader(&device, "workgroup_inspection");
    let links = storage(&device, "links", &[[INVALID; 2]; 9]);
    let work = storage(&device, "temp links", &[[INVALID; 2]; 9]);
    let labels = storage(&device, "labels", &[INVALID; 9]);
    let temp = storage(&device, "temp labels", &[INVALID; 9]);
    let short_links = storage(&device, "short links", &[[INVALID; 2]; 8]);
    let short_words = storage(&device, "short words", &[INVALID; 8]);
    let custom = |scratch,
                  claims: &mopmesh::wgpu::Buffer,
                  links: &mopmesh::wgpu::Buffer,
                  labels: &mopmesh::wgpu::Buffer| {
        let mut encoder = record();
        Kernel::new(
            &device,
            &module,
            "inspect",
            Some(WorkgroupConfig::linear(3).with_scratch_words(scratch)),
        )
        .bind(&[
            (0, gpu.mesh()),
            (1, claims),
            (2, links),
            (3, &work),
            (4, labels),
            (5, &temp),
            (6, pass.reports()),
        ])
        .encode(&mut encoder, 2u32);
        decode(encoder)
    };
    for (stage, l, v) in [
        (InspectionStage::Boundaries, &short_links, &labels),
        (InspectionStage::Components, &links, &short_words),
    ] {
        assert_eq!(
            custom(6, gpu.claims(), l, v),
            [
                valid[0],
                Report::Incomplete {
                    validation: *valid[1].validation(),
                    stage,
                    missing_words: 0
                }
            ]
        );
    }
    let no_claims = custom(6, &short_words, &links, &labels);
    assert_eq!(no_claims[0], valid[0]);
    assert!(
        matches!(no_claims[1], Report::Rejected(check) if check.status()==ValidationStatus::InsufficientScratch)
    );
    let short = Report::Incomplete {
        validation: *valid[0].validation(),
        stage: InspectionStage::Summary,
        missing_words: 1,
    };
    assert_eq!(custom(5, gpu.claims(), &links, &labels), [short; 2]);
    // Validation takes precedence. A failed vertex fan never reaches summary.
    queue.write_buffer(gpu.mesh(), 0, bytemuck::cast_slice(&bow));
    let mixed = custom(5, gpu.claims(), &links, &labels);
    assert!(
        matches!(mixed[0],Report::Rejected(check) if check.first_fault()==Some((FaultKind::VertexFan,0)))
    );
    assert_eq!(mixed[1], short);
    assert_eq!(run(batch.words()), valid);
}
