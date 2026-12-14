//! Check the public dispatch with ordinary runtime features.
use crate::{app, pairs::Shape, trials::Lab};
use mopmesh::{
    wgpu,
    workgroup::{
        BooleanOp as Op, BooleanReport, BooleanStatus as Status, PairJob, SplitLayout,
        gpu::{BooleanOptions, BooleanTriangulation, Intersections, Runtime},
    },
};

// Internal trace in the first row's private word, set only on a
// successfully indexed direct job. A retry must never publish this tag.
pub(crate) const DIRECT_BOUNDARY: u32 = 0x424e4431;

pub(crate) fn options(layout: SplitLayout) -> BooleanOptions {
    BooleanOptions {
        layout: Some(layout),
        ..BooleanOptions::fast()
    }
}

pub(crate) fn upload(lab: &Lab, jobs: &[PairJob]) -> wgpu::Buffer {
    let words = jobs.iter().map(|j| j.words()).collect::<Vec<_>>();
    app::storage(&lab.d, "production jobs", &words)
}

pub(crate) fn reports(data: &[u32], layout: SplitLayout) -> Vec<BooleanReport> {
    data.as_chunks::<16>()
        .0
        .iter()
        .map(|row| {
            BooleanReport::from_bytes_with_layout(bytemuck::cast_slice(row), layout).unwrap()
        })
        .collect()
}

// This transverse cut retains a sliver. Its frame fails the first
// attempt even though its orientation permits complete Fast to index it.
pub(crate) fn thin_overlap() -> Shape {
    Shape::default().block([2. - 1. / 65536., 0.5, 0.25], [3., 2.5, 2.25], false)
}

#[test]
#[ignore = "requires 20 storage bindings, checks public Fast and staged fallbacks"]
fn production_guards() {
    guards(true);
}

#[cfg(feature = "workgroup-bench")]
#[test]
#[ignore = "requires 20 bindings, cell reference and complete recovery"]
fn cell_guards() {
    guards(false);
}

fn guards(boundary: bool) {
    let encode = Intersections::encode_one;
    #[cfg(feature = "workgroup-bench")]
    let encode = if boundary {
        encode
    } else {
        Intersections::benchmark_cells
    };
    let adapter =
        pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default())).unwrap();
    for features in [wgpu::Features::empty(), wgpu::Features::SUBGROUP] {
        if !adapter.features().contains(features) {
            continue;
        }
        let (d, q) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: wgpu::Limits {
                max_storage_buffers_per_shader_stage: 20,
                ..Default::default()
            },
            ..Default::default()
        }))
        .unwrap();
        let lab = Lab {
            runtime: Runtime::new(&d),
            d,
            q,
        };
        let shapes = [
            Shape::default().block([0.; 3], [2.; 3], false),
            Shape::default().block([1., 0.5, 0.25], [3., 2.5, 2.25], false),
            Shape::default().block([1., 0., 0.], [3., 2., 2.], false),
            Shape::default().block([0.25; 3], [1.; 3], false),
            Shape::default().block([3.; 3], [4.; 3], false),
            thin_overlap(),
            // The loop on the large box is strictly interior to one face.
            Shape::default().block([1.75, 0.125, 0.75], [2.25, 0.5, 1.], false),
        ];
        let jobs = [
            PairJob::new(0, 1, 1, 1),
            PairJob::new(0, 2, 1, 1),
            PairJob::new(0, 5, 1, 1),
            PairJob::new(0, 3, 1, 1),
            PairJob::new(0, 4, 1, 1),
            PairJob::new(0, 6, 1, 1),
            PairJob::new(0, 1, 2, 1),
        ];
        let ids = jobs.iter().map(|j| (j.a, j.b)).collect::<Vec<_>>();
        let src = lab.operands(&shapes, &ids, 256);
        let mut e = lab.d.create_command_encoder(&Default::default());
        src.positions.mark_written(&mut e);
        src.solid.encode_capture(&mut e);
        src.solid.encode_validation(&mut e);
        lab.q.submit([e.finish()]);
        let input = upload(&lab, &jobs);
        let n = jobs.len() as u32;
        let cuts = |count| src.solid.intersections(&input, count, 256).unwrap();
        for layout in [SplitLayout::Compact, SplitLayout::Wide] {
            let fast = options(layout);
            let mut e = lab.d.create_command_encoder(&Default::default());
            for (f, options, m) in [
                (24, fast, 65537),
                (u32::MAX, fast, 96),
                (
                    24,
                    BooleanOptions {
                        effort: f32::NAN,
                        ..fast
                    },
                    96,
                ),
            ] {
                assert!(encode(cuts(n), &mut e, f, options, Op::Difference, m).is_err());
            }
            let pair = cuts(n).encode_pair(&mut e, 24, fast).unwrap();
            lab.q.submit([e.finish()]);
            for op in [
                Op::Union,
                Op::Intersection,
                Op::Difference,
                Op::ReverseDifference,
            ] {
                for cap in [1, 96] {
                    let mut e = lab.d.create_command_encoder(&Default::default());
                    let actual = encode(cuts(n), &mut e, 24, fast, op, cap).unwrap();
                    assert!(actual.is_single_dispatch());
                    assert_eq!(actual.policy(), fast.policy().unwrap());
                    let want = pair.construct(op, cap).unwrap().encode(&mut e);
                    let geo = boundary
                        .then(|| cuts(n).encode_geometry(&mut e, 24, fast, op, cap).unwrap());
                    let raw = app::finish(&lab.d, &lab.q, e, &[actual.reports(), want.reports()]);
                    let (left, right) = raw.split_at(16 * jobs.len());
                    assert_eq!(left, right);
                    let rows = reports(left, layout);
                    assert_eq!(rows[6].status, Status::NoPair);
                    if let Some(geo) = geo {
                        let read = |buffer| {
                            app::finish(
                                &lab.d,
                                &lab.q,
                                lab.d.create_command_encoder(&Default::default()),
                                &[buffer],
                            )
                        };
                        assert_eq!(read(geo.reports()), left);
                        // The thin transverse pair must keep identical geometry
                        // with and without the parent interpolation weights.
                        if cap == 96 {
                            use mopmesh::workgroup::{Checks, MeshCheckReport};
                            let checks = geo.validate(Checks::ALL).unwrap();
                            let mut encoder = lab.d.create_command_encoder(&Default::default());
                            checks.encode(&mut encoder);
                            let reports = app::finish(&lab.d, &lab.q, encoder, &[checks.reports()]);
                            let xyz = read(geo.positions());
                            let ids = read(geo.triangles());
                            for (i, overlap) in [(2, 1.5 * 1.75 / 65536.), (5, 0.25 * 0.375 * 0.25)]
                            {
                                let checked = MeshCheckReport::from_bytes(bytemuck::cast_slice(
                                    &reports[26 * i..26 * i + 26],
                                ))
                                .unwrap();
                                assert!(
                                    checked.passed().contains(Checks::SOLID),
                                    "{op:?} {i} {checked:?}"
                                );
                                let start = i * cap as usize;
                                let shape = Shape {
                                    xyz: xyz[12 * start..][..4 * rows[i].vertices as usize]
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .map(|v| v.map(f32::from_bits))
                                        .collect(),
                                    faces: ids[3 * start..][..3 * rows[i].faces as usize]
                                        .as_chunks::<3>()
                                        .0
                                        .to_vec(),
                                };
                                crate::sat::check(&shape);
                                let b = crate::trials::volume(&shapes[jobs[i].b as usize]);
                                let expected = match op {
                                    Op::Union => 8. + b - overlap,
                                    Op::Intersection => overlap,
                                    Op::Difference => 8. - overlap,
                                    Op::ReverseDifference => b - overlap,
                                    Op::Xor => unreachable!(),
                                };
                                let actual = crate::trials::volume(&shape);
                                assert!(
                                    (actual - expected).abs() < 1e-7,
                                    "{op:?} {i} {actual} {expected}"
                                );
                            }
                        }
                        let data = read(actual.faces());
                        let stride = layout.face_bytes() as usize / 4;
                        for (i, r) in rows.iter().enumerate() {
                            if r.status != Status::Indexed {
                                continue;
                            }
                            let tag = data[(r.source_base as usize + 1) * stride - 1];
                            assert_eq!(
                                tag == DIRECT_BOUNDARY,
                                matches!(i, 0 | 2 | 3 | 4 | 5),
                                "{op:?} {i}"
                            );
                        }
                        for (x, y, scale) in [
                            (actual.positions(), geo.positions(), 12),
                            (actual.triangles(), geo.triangles(), 3),
                            (actual.origins(), geo.origins(), 1),
                        ] {
                            let (a, b) = (read(x), read(y));
                            for (i, r) in rows.iter().enumerate() {
                                if r.status != Status::Indexed {
                                    continue;
                                }
                                let start = i * (scale * cap) as usize;
                                let len = if scale == 12 {
                                    4 * r.vertices
                                } else {
                                    scale * r.faces
                                } as usize;
                                assert_eq!(a[start..start + len], b[start..start + len]);
                            }
                        }
                    }
                    if cap == 96 {
                        assert!(rows[..6].iter().all(|r| r.status == Status::Indexed));
                        // A fused dispatch that always replays would also match
                        // the reports. Check the actual per-row piece counts.
                        let pieces = |faces| {
                            let stride = layout.face_bytes() as usize / 4;
                            app::finish(
                                &lab.d,
                                &lab.q,
                                lab.d.create_command_encoder(&Default::default()),
                                &[faces],
                            )
                            .chunks_exact(stride)
                            .take(72)
                            .map(|r| r[stride - 3])
                            .collect::<Vec<_>>()
                        };
                        let complete = pieces(pair.faces());
                        let selected = pieces(actual.faces());
                        // Job zero discards cells. The coplanar job starts
                        // complete. Only the cell path retries the thin pair.
                        assert!(selected[..24].iter().sum::<u32>() < complete[..24].iter().sum());
                        assert_eq!(selected[24..48], complete[24..48]);
                        if !boundary {
                            assert_eq!(selected[48..], complete[48..]);
                        }

                        // Live geometry and provenance of the successful retry
                        // must come from the second attempt, even on dirty rows.
                        let job = if boundary { 1 } else { 2 };
                        let r = rows[job];
                        assert!(r.faces > 0 && r.vertices > 0);
                        for (a, b, stride, len) in [
                            (
                                actual.positions(),
                                want.positions(),
                                12 * cap,
                                4 * r.vertices,
                            ),
                            (actual.triangles(), want.triangles(), 3 * cap, 3 * r.faces),
                            (actual.origins(), want.origins(), cap, r.faces),
                        ] {
                            let both = app::finish(
                                &lab.d,
                                &lab.q,
                                lab.d.create_command_encoder(&Default::default()),
                                &[a, b],
                            );
                            let (a, b) = both.split_at(both.len() / 2);
                            let live =
                                (job * stride as usize)..(job * stride as usize + len as usize);
                            assert_eq!(a[live.clone()], b[live]);
                        }
                    } else {
                        assert_eq!(rows[0].status, Status::Capacity);
                    }
                }
            }
            for (count, op, opts) in [
                (1, Op::Union, fast),
                (n, Op::Xor, fast),
                (
                    n,
                    Op::Difference,
                    BooleanOptions {
                        tolerance: 0.001,
                        ..fast
                    },
                ),
                (
                    n,
                    Op::Union,
                    BooleanOptions {
                        verify_contacts: Some(true),
                        ..fast
                    },
                ),
                (
                    n,
                    Op::Difference,
                    BooleanOptions {
                        triangulation: BooleanTriangulation::Lexicographic,
                        ..fast
                    },
                ),
            ] {
                let mut e = lab.d.create_command_encoder(&Default::default());
                let actual = encode(cuts(count), &mut e, 24, opts, op, 96).unwrap();
                assert!(!actual.is_single_dispatch());
                let control = cuts(count).encode_pair(&mut e, 24, opts).unwrap();
                let want = control.construct(op, 96).unwrap().encode(&mut e);
                assert_eq!(actual.policy(), want.policy());
                let raw = app::finish(&lab.d, &lab.q, e, &[actual.reports(), want.reports()]);
                let (l, r) = raw.split_at(raw.len() / 2);
                assert_eq!(l, r);
            }
            let mut e = lab.d.create_command_encoder(&Default::default());
            let short = encode(
                src.solid
                    .intersections_with_budget(&input, n, 256, 0)
                    .unwrap(),
                &mut e,
                24,
                fast,
                Op::Difference,
                96,
            )
            .unwrap();
            let fresh = encode(cuts(n), &mut e, 24, fast, Op::Difference, 96)
                .unwrap()
                .into_mesh();
            let solid = fresh
                .prepare_geometry()
                .unwrap()
                .validate_solid()
                .unwrap()
                .encode(&mut e);
            let data = app::finish(&lab.d, &lab.q, e, &[short.reports(), solid.reports()]);
            let r = reports(&data, layout);
            assert!(r[..jobs.len()].iter().all(|v| v.status != Status::Indexed));
            assert_eq!(r[jobs.len()].status, Status::Valid);
            assert_ne!(r.last().unwrap().status, Status::Valid);
        }
    }
}
