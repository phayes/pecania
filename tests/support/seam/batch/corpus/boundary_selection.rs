//! Compare the production Fast with the previous cell implementation. Timing
//! includes planning, submission, construction and a blocking report read.
use super::*;
use crate::booleans::one::{DIRECT_BOUNDARY, options, reports, upload};

#[test]
#[ignore = "strict Metal, f32 public prepared difference on the research pair"]
fn boundary_cost() {
    measure(false);
}

#[test]
#[ignore = "strict Metal, compare fresh and reused storage on the research pair"]
fn workspace_cost() {
    measure(true);
}

fn measure(reuse: bool) {
    let Some(root) = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))
    else {
        return;
    };
    let shapes = real(Path::new(&root), "teapot", [0.47, 0.043, -0.029]);
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let layout = SplitLayout::Wide;
    let opts = options(layout);
    let op = Op::Difference;
    let stride = layout.face_bytes() as usize / 4;
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        let input = upload(&lab, &jobs);
        let src = prepare(&lab, &shapes, &jobs);
        let plan = || src.solid.intersections(&input, 1, src.candidates).unwrap();
        let mut workspace = reuse.then(|| plan().into_workspace());
        let modes = if reuse { 4 } else { 3 };
        let mut reference = None;
        for turn in 0..26 {
            for offset in 0..modes {
                let k = (turn + offset) % modes;
                let mode = usize::from(reuse) + if turn % 2 == 0 { k } else { modes - 1 - k };
                let live_buffers = || lab.d.get_internal_counters().hal.buffers.read();
                let before = (reuse && turn == 1).then(live_buffers);
                let start = Instant::now();
                let mut e = lab.d.create_command_encoder(&Default::default());
                let mut donors = None;
                let output = match mode {
                    0 => plan()
                        .benchmark_cells(&mut e, src.slots, opts, op, 4096)
                        .unwrap()
                        .into_mesh(),
                    1 | 3 => {
                        let result = if mode == 1 {
                            plan().encode_one(&mut e, src.slots, opts, op, 4096)
                        } else {
                            workspace
                                .as_mut()
                                .unwrap()
                                .encode_one(&mut e, src.slots, opts, op, 4096)
                        }
                        .unwrap();
                        assert!(result.is_single_dispatch());
                        if turn == 0 {
                            donors = Some(result.faces().clone());
                        }
                        result.into_mesh()
                    }
                    2 => plan()
                        .encode_geometry(&mut e, src.slots, opts, op, 4096)
                        .unwrap(),
                    _ => workspace
                        .as_mut()
                        .unwrap()
                        .encode_geometry(&mut e, src.slots, opts, op, 4096)
                        .unwrap(),
                };
                if let Some(before) = before {
                    println!(
                        "WORKSPACE_BUFFERS,{groups},{mode},{}",
                        live_buffers() - before
                    );
                }
                let raw = app::finish(&lab.d, &lab.q, e, &[output.reports()]);
                let ms = start.elapsed().as_secs_f64() * 1000.;
                let r = reports(&raw, layout)[0];
                assert_eq!(r.status, Status::Indexed);
                if turn == 0 {
                    println!("BOUNDARY_FIRST_MS,{groups},{mode},{ms:.6}");
                    let (record, shape, flags) = audit(&lab, &output, op);
                    assert!(flags.passed().contains(Checks::ALL), "{mode} {flags:?}");
                    let check = sat::audit::audit(&shapes[0], &shapes[1], &shape, op).unwrap();
                    assert!(check.agrees_at_far_samples(), "{check:?}");
                    println!(
                        "BOUNDARY_AUDIT,{groups},{mode},{},{},{},{},{},{}",
                        r.vertices,
                        r.faces,
                        check.missed,
                        check.probes,
                        check.near_missed,
                        check.near_probes
                    );
                    if let Some(buffer) = donors {
                        let data = read(&lab, &[&buffer]);
                        assert_eq!(
                            data[stride - 1],
                            DIRECT_BOUNDARY,
                            "unexpected complete retry"
                        );
                        let origins = read(&lab, &[output.origins()]);
                        let _ = super::recovery::history::weights(
                            layout,
                            &data,
                            &origins[..r.faces as usize],
                            &shape,
                        );
                    }
                    if mode == 1 {
                        reference = Some(record);
                    } else if mode >= 2 {
                        assert!(
                            Some(record) == reference,
                            "geometry and donor paths diverged"
                        );
                    }
                }
                if turn >= 2 {
                    let name = if reuse { "WORKSPACE_MS" } else { "BOUNDARY_MS" };
                    println!("{name},{groups},{mode},{turn},{ms:.6}");
                }
            }
        }
    }
}

// Four disjoint boxes leave four holes in the same parent triangle.
// The middle job needs 35 corners on that row. Neither a short page
// pool nor a successful spill may disturb its two neighbors.
#[test]
#[ignore = "strict Metal, sparse donor rows and pool exhaustion"]
fn boundary_pages() {
    const CAP: u32 = 256;
    let cutters = (0..4).fold(Shape::default(), |s, i| {
        let y = 0.0625 + i as f32 * 0.125;
        s.block([1.75, y, 0.75], [2.25, y + 0.0625, 1.], false)
    });
    let shapes = [
        Shape::default().block([0.; 3], [2.; 3], false),
        cutters,
        Shape::default().block([1., 0.5, 0.25], [3., 2.5, 2.25], false),
    ];
    let jobs = [2, 1, 2].map(|id| PairJob::new(0, id, 1, 1));
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        let input = upload(&lab, &jobs);
        let src = prepare(&lab, &shapes, &jobs);
        for layout in [SplitLayout::Wide, SplitLayout::Compact] {
            let stride = layout.face_bytes() as usize / 4;
            let pages = layout.boundary_overflow_rows(35).unwrap();
            // Use the actual application shader, with a different material
            // on every source face and a known affine map for each UV.
            let uv = |p: [f32; 4]| [p[0] + 2. * p[2], p[1] - 3. * p[2]];
            let mut styles = Vec::new();
            for shape in &shapes {
                for tri in &shape.faces {
                    let mut style = [0u32; 8];
                    for j in 0..3 {
                        let v = shape.xyz[tri[j] as usize];
                        style[2 * j..][..2].copy_from_slice(&uv(v).map(f32::to_bits));
                    }
                    style[6] = styles.len() as u32;
                    styles.push(style);
                }
            }
            let original = app::storage(&lab.d, "source material and UVs", &styles);
            let output = app::storage(
                &lab.d,
                "transferred material and UVs",
                &vec![[u32::MAX; 8]; 3 * CAP as usize],
            );
            let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("transfer with sparse donor pages"),
                source: wgpu::ShaderSource::Wgsl(
                    app::shader_features(
                        concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shaders"),
                        "workgroup_boolean",
                        if layout == SplitLayout::Wide {
                            &["wide_split"]
                        } else {
                            &[]
                        },
                    )
                    .into(),
                ),
            });
            let transfer = app::Kernel::new(&lab.d, &module, "transfer", None);
            for op in OPS {
                for slots in [60, 60 + pages - 1, 60 + pages] {
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let b = src
                        .solid
                        .intersections(&input, 3, 1024)
                        .unwrap()
                        .encode_one(&mut e, slots, options(layout), op, CAP)
                        .unwrap();
                    let checks = b.validate(Checks::ALL).unwrap();
                    checks.encode(&mut e);
                    let raw = app::finish(&lab.d, &lab.q, e, &[b.reports(), checks.reports()]);
                    let rows = reports(&raw[..48], layout);
                    for i in [0, 2] {
                        assert_eq!(rows[i].status, Status::Indexed);
                        assert_eq!(rows[i].source_base, slots * i as u32);
                    }
                    let r = rows[1];
                    if slots < 60 + pages {
                        assert_eq!(
                            (r.status, r.faces, r.vertices),
                            (Status::NoPair, 0, 0),
                            "{layout:?} {op:?} {slots}"
                        );
                        continue;
                    }
                    assert_eq!(r.status, Status::Indexed, "{layout:?} {op:?} {r:?}");
                    let check =
                        MeshCheckReport::from_bytes(bytemuck::cast_slice(&raw[74..100])).unwrap();
                    assert!(check.passed().contains(Checks::ALL), "{op:?} {check:?}");
                    let faces = read(&lab, &[b.faces()]);
                    let start = slots as usize * stride;
                    assert_eq!(faces[start + stride - 1], DIRECT_BOUNDARY);
                    let xyz = read(&lab, &[b.positions()]);
                    let indices = read(&lab, &[b.triangles()]);
                    let ids = read(&lab, &[b.origins()]);
                    let base = CAP as usize;
                    let shape = Shape {
                        xyz: xyz[12 * base..][..4 * r.vertices as usize]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|p| p.map(f32::from_bits))
                            .collect(),
                        faces: indices[3 * base..][..3 * r.faces as usize]
                            .as_chunks::<3>()
                            .0
                            .to_vec(),
                    };
                    let origins = &ids[base..][..r.faces as usize];
                    let spilled = origins
                        .iter()
                        .filter(|id| **id & 0x7f80_0000 != 0)
                        .collect::<Vec<_>>();
                    assert!(!spilled.is_empty());
                    assert!(spilled.iter().all(|id| (**id >> 6) & 0x1ffff == 6));
                    let weights = super::recovery::history::weights(
                        layout,
                        &faces[start..2 * start],
                        origins,
                        &shape,
                    );
                    let mut encoder = lab.d.create_command_encoder(&Default::default());
                    let checked = b
                        .prepare_geometry()
                        .unwrap()
                        .validate_solid()
                        .unwrap()
                        .encode(&mut encoder);
                    transfer
                        .bind(&[
                            (0, src.solid.surface().descriptors()),
                            (1, checked.reports()),
                            (2, checked.origins()),
                            (3, b.faces()),
                            (4, &original),
                            (5, &output),
                        ])
                        .encode(&mut encoder, 3);
                    let data = app::finish(&lab.d, &lab.q, encoder, &[checked.reports(), &output]);
                    assert_eq!(reports(&data[..48], layout)[1].status, Status::Valid);
                    for (i, triangle) in weights.iter().enumerate() {
                        let face = ((origins[i] >> 6) & 0x1ffff) as usize;
                        let style = &data[48 + 8 * (base + i)..][..8];
                        assert_eq!(style[6] as usize, face);
                        let (src, idx) = if face < 12 {
                            (&shapes[0], face)
                        } else {
                            (&shapes[1], face - 12)
                        };
                        let parent = src.faces[idx].map(|j| src.xyz[j as usize]);
                        for (k, w) in triangle.iter().enumerate() {
                            let point = shape.xyz[shape.faces[i][k] as usize];
                            for (j, expected) in uv(point).into_iter().enumerate() {
                                assert!((f32::from_bits(style[2 * k + j]) - expected).abs() < 2e-6);
                            }
                            for (axis, &actual) in point[..3].iter().enumerate() {
                                let expected = (0..3)
                                    .map(|j| f64::from(parent[j][axis]) * w[j])
                                    .sum::<f64>();
                                assert!((expected - f64::from(actual)).abs() < 1e-6);
                            }
                        }
                    }
                    let vol = 4. * 0.25 * 0.0625 * 0.25;
                    let expected = match op {
                        Op::Difference => 8. - vol,
                        Op::Union => 8. + vol,
                        Op::Intersection | Op::ReverseDifference => vol,
                        Op::Xor => unreachable!(),
                    };
                    assert!((crate::trials::volume(&shape) - expected).abs() < 1e-7);
                    assert!(
                        sat::audit::audit_every_face(&shapes[0], &shapes[1], &shape, op)
                            .unwrap()
                            .agrees_at_far_samples()
                    );
                }
            }
        }
    }
}

// Size each placement independently of the GPU from the exact input
// incidences. Test both sides of the page limit and audit every face,
// including the operand faces absent from the selected result.
#[test]
#[ignore = "strict Metal, all wide overflows at their exact storage limits"]
fn overflow_placements() {
    use super::super::super::super::differences::corpus_cases;
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let lab = subgroup_device();
    let jobs = [PairJob::new(0, 1, 1, 1)];
    let input = upload(&lab, &jobs);
    let layout = SplitLayout::Wide;
    let mut tested = 0;
    let mut ready = 0;
    let mut quality = 0;
    let mut donors = 0;
    for (tag, shapes, candidates) in corpus_cases() {
        let widths = sat::cut_rings::inspect(&shapes);
        let slots = layout
            .boundary_face_capacity(
                shapes.iter().map(|s| s.faces.len() as u32).sum(),
                widths.iter().map(|r| r.width as u32),
            )
            .unwrap();
        if widths.iter().all(|r| r.width <= layout.corners() as usize) {
            continue;
        }
        let src = prepare(&lab, &shapes, &jobs);
        let extra = slots - src.slots;
        let cap = src.slots + 4096;
        let cuts = || src.solid.intersections(&input, 1, candidates).unwrap();
        for op in OPS {
            tested += 1;
            let mut e = lab.d.create_command_encoder(&Default::default());
            let short = cuts()
                .encode_geometry(&mut e, slots - 1, options(layout), op, cap)
                .unwrap();
            let out = cuts()
                .encode_geometry(&mut e, slots, options(layout), op, cap)
                .unwrap();
            let with_weights = cuts()
                .encode_one(&mut e, slots, options(layout), op, cap)
                .unwrap();
            let raw = app::finish(
                &lab.d,
                &lab.q,
                e,
                &[short.reports(), out.reports(), with_weights.reports()],
            );
            let r = reports(&raw, layout);
            assert_eq!(
                (r[0].status, r[0].faces, r[0].vertices),
                (Status::NoPair, 0, 0),
                "{tag} {op:?}"
            );
            let weighted = r[2].status == Status::Indexed;
            donors += usize::from(weighted);
            if r[1].status != Status::Indexed {
                assert!(!weighted);
                println!("OVERFLOW_DECLINE,{tag},{op:?},{extra},{:?}", r[1].status);
                continue;
            }
            ready += 1;
            let (record, shape, check) = audit(&lab, &out, op);
            assert!(check.passed().contains(Checks::SOLID));
            let strong = check.passed().contains(Checks::QUALITY);
            quality += usize::from(strong);
            assert!(weighted, "{tag} {op:?}");
            if weighted {
                let (donor, _, valid) = audit(&lab, &with_weights, op);
                assert!(valid.passed().contains(Checks::SOLID));
                assert_eq!(valid.passed(), check.passed());
                assert!(record == donor, "donor geometry differs on {tag} {op:?}");
            }
            let a = sat::audit::audit_every_face(&shapes[0], &shapes[1], &shape, op).unwrap();
            println!(
                "OVERFLOW_AUDIT,{tag},{op:?},{extra},{weighted},{strong},{},{},{},{},{},{}",
                a.thin, a.probes, a.missed, a.near_probes, a.near_missed, a.ambiguous
            );
            assert_eq!(a.sampled_faces, a.total_faces);
            assert_eq!(a.ambiguous, 0);
            assert_eq!(a.probes, 2 * a.total_faces);
            assert_eq!(a.near_probes, a.probes);
            assert!(a.agrees_at_far_samples(), "{tag} {op:?} {a:?}");
        }
    }
    println!("OVERFLOW_TOTAL,{tested},{ready},{quality},{donors}");
    assert_eq!((tested, ready, quality, donors), (76, 76, 29, 76));
}

// Include the cost of retries. Measure every real placement in corpus
// order, with the same candidate capacity and terminal read as the audit.
#[test]
#[ignore = "strict Metal, wide Fast batches including retries and refusals"]
fn boundary_mixed_cost() {
    sweep(SplitLayout::Wide, false);
}

#[test]
#[ignore = "strict Metal, only the placements originally indexed by all three methods"]
fn boundary_common_cost() {
    sweep(SplitLayout::Wide, true);
}

#[test]
#[ignore = "strict Metal, compact placements accepted by the original implementation"]
fn boundary_compact_cost() {
    sweep(SplitLayout::Compact, true);
}

fn sweep(layout: SplitLayout, common: bool) {
    use super::super::super::super::differences::{corpus_cases, for_batches};
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let mut cases = corpus_cases();
    assert_eq!(cases.len(), 134);
    let matched = if layout == SplitLayout::Compact {
        91
    } else {
        113
    };
    if common {
        // Identify the cohort before timing by independent incidence counts
        // and the two complete-pair precision refusals. Check the actual
        // status of all three methods at the end of each measured sweep.
        cases.retain(|(tag, shapes, _)| {
            !matches!(tag.as_str(), "teapot,blub,3,x" | "teapot,blub,3,y")
                && sat::cut_rings::inspect(shapes)
                    .iter()
                    .all(|r| r.width <= layout.corners() as usize)
        });
        assert_eq!(cases.len(), matched);
    }
    let opts = options(layout);
    for groups in [false, true] {
        let lab = if groups { subgroup_device() } else { device() };
        let mut elapsed = [[0.; 6]; 3];
        let mut successes = [0; 3];
        for_batches(&cases, |batch, chunk, boxes, shapes, jobs| {
            if boxes {
                return;
            }
            let src = prepare(&lab, &shapes, &jobs);
            let input = upload(&lab, &jobs);
            let n = jobs.len() as u32;
            let candidates = chunk.iter().map(|c| c.2).max().unwrap();
            let cap = src.slots + 4096;
            // The matched workloads fit in the production allocation.
            let slots = src.slots
                + if common {
                    0
                } else {
                    super::production::extra_rows(layout)
                };
            for op in OPS {
                let mut reference: [Vec<u32>; 3] = Default::default();
                for turn in 0..8 {
                    for offset in 0..3 {
                        let k = (turn + offset) % 3;
                        let mode = if turn % 2 == 0 { k } else { 2 - k };
                        let start = Instant::now();
                        let mut e = lab.d.create_command_encoder(&Default::default());
                        let plan = src.solid.intersections(&input, n, candidates).unwrap();
                        let output = match mode {
                            0 => plan
                                .benchmark_cells(&mut e, slots, opts, op, cap)
                                .unwrap()
                                .into_mesh(),
                            1 => plan
                                .encode_one(&mut e, slots, opts, op, cap)
                                .unwrap()
                                .into_mesh(),
                            _ => plan.encode_geometry(&mut e, slots, opts, op, cap).unwrap(),
                        };
                        let raw = app::finish(&lab.d, &lab.q, e, &[output.reports()]);
                        let ms = start.elapsed().as_secs_f64() * 1000.;
                        if turn == 0 {
                            successes[mode] += reports(&raw, layout)
                                .iter()
                                .filter(|r| r.status == Status::Indexed)
                                .count();
                            reference[mode] = raw;
                        } else {
                            assert_eq!(raw, reference[mode], "{mode} {batch} {op:?} {turn}");
                            if turn >= 2 {
                                elapsed[mode][turn - 2] += ms;
                                println!(
                                    "BOUNDARY_BATCH_MS,{groups},{batch},{op:?},{mode},{turn},{ms:.6}"
                                );
                            }
                        }
                    }
                }
            }
        });
        println!("BOUNDARY_SWEEP_COUNT,{groups},{successes:?}");
        if common {
            assert_eq!(successes, [matched * OPS.len(); 3]);
        } else {
            assert_eq!(successes, [452, 536, 536]);
        }
        for (mode, row) in elapsed.iter().enumerate() {
            println!("BOUNDARY_SWEEP_MS,{groups},{mode},{row:?}");
        }
    }
}
