//! In-pipeline edits on the exact Boolean boundary. Only the explicit
//! postprocessing benchmark edits a result on the CPU.
#[path = "cleanup/profile.rs"]
mod profile;
use super::{
    BooleanAttributes, BooleanCleanup as Policy, BooleanReport, CleanupReport, Experiment, Mode,
    Op, S, app, audit, make,
};

fn short(n: i32) -> Policy {
    Policy {
        short_edge: 0.5 / n as f32,
        ..Default::default()
    }
}
fn planar(n: i32) -> Policy {
    Policy {
        simplify_distance: 1. / n as f32,
        ..Default::default()
    }
}

#[test]
#[ignore = "strict Metal"]
fn controls() {
    let x = Experiment::new();
    let n = 8;
    let s = make(n, 5, false);
    let reference = x.run(&s, Op::Difference, 3200, Mode::Exact, true);
    let trace = x.run(
        &s,
        Op::Difference,
        3200,
        Mode::Clean(Policy::default(), None),
        true,
    );
    reference.same(&trace);
    let rows = &trace.donors[..24 * trace.reports[0].faces as usize];
    let flags = rows.as_chunks::<8>().0.iter().map(|d| d[4]);
    let count = |bit| flags.clone().filter(|&m| m & bit != 0).count() as u32;
    assert_eq!(count(1), trace.edits[0].cut_edges);
    assert_eq!(count(2), trace.edits[0].new_edges);
    assert_eq!(count(!3u32), 0);
    for (label, options) in [
        ("short", short(n)),
        ("planar", planar(n)),
        (
            "snap",
            Policy {
                snap_distance: 0.025,
                ..Default::default()
            },
        ),
        (
            "vertex",
            Policy {
                snap_distance: 0.08,
                ..Default::default()
            },
        ),
    ] {
        let r = x.run(&s, Op::Difference, 3200, Mode::Clean(options, None), true);
        assert!(r.valid());
        provenance(&r);
        let e = r.edits[0];
        assert_eq!((e.unmatched, e.cut_edges), (0, 192));
        assert!(e.new_edges > e.cut_edges);
        let removed = e.input_faces - r.reports[0].faces;
        match label {
            "short" => assert!(e.short_collapses > 0 && removed == 2 * e.short_collapses),
            "planar" => assert!(e.simplifications > 0 && removed == 2 * e.simplifications),
            "snap" => assert!(e.geometry_rejections > 0 && removed == 0),
            _ => assert!(e.edge_snaps > 0 && removed > 0),
        }
        audit::boundary(&r.output[0], 1.);
    }
}

pub(super) fn shifted(mut s: [super::Shape; 2]) -> [super::Shape; 2] {
    // Keep every stored f32 on the independent integer oracle's grid.
    for mesh in &mut s {
        for p in &mut mesh.xyz {
            for v in &mut p[..3] {
                *v += 8.;
            }
        }
    }
    s
}

fn near(n: i32, w: i32) -> [super::Shape; 2] {
    let mut s = make(n, w, false);
    for p in &mut s[0].xyz {
        if p[2] == 0. && p[0].abs().max(p[1].abs()) == 0.9375 {
            for v in &mut p[..2] {
                *v = *v / 0.9375 * (255. / 256.);
            }
        }
    }
    shifted(s)
}

fn bent(n: i32, w: i32) -> [super::Shape; 2] {
    let mut s = make(n, w, false);
    // Piecewise affine shear along grid lines shared by the two inputs.
    for mesh in &mut s {
        for p in &mut mesh.xyz {
            let [x, y, _, _] = *p;
            p[0] += y.abs() / 32.;
            p[1] += x.abs() / 32.;
        }
    }
    shifted(s)
}

fn snap() -> Policy {
    Policy {
        snap_distance: 1. / 128.,
        ..Default::default()
    }
}

// Every surviving triangle retains its own face origin. The actual
// corner can come from another triangle on that same operand.
fn provenance(o: &super::ResultMesh) {
    let r = o.reports[0];
    let mut changed = 0;
    let orig = &o.auxiliary[o.auxiliary.len() - r.capacity as usize..];
    for (j, f) in o.output[0].faces.iter().enumerate() {
        let from_b = |x: u32| ((x & 0x7fff_ffff) >> 6) >= r.source_faces[0];
        for (k, &v) in f.iter().enumerate() {
            let d = &o.donors[8 * (3 * j + k)..][..8];
            let src = d[3];
            assert_eq!(from_b(src), from_b(orig[j]));
            assert_eq!(src >> 31, orig[j] >> 31);
            let row = ((src & 0x7fff_ffff) >> 6) as usize;
            let face = &o.auxiliary[368 * row..][..368];
            assert!((src & 63) < face[365]);
            let w = [0, 1, 2].map(|i| f64::from(f32::from_bits(d[i])));
            assert!(w.iter().all(|&w| (-1e-5..=1.00001).contains(&w)));
            assert!((w.iter().sum::<f64>() - 1.).abs() < 1e-5);
            let p = o.output[0].xyz[v as usize];
            let dist = (0..3)
                .map(|i| {
                    let a = (0..3)
                        .map(|q| w[q] * f64::from(f32::from_bits(face[8 * q + i])))
                        .sum::<f64>();
                    (a - f64::from(p[i])).powi(2)
                })
                .sum::<f64>()
                .sqrt();
            assert!(
                dist <= f64::from(o.edits[0].max_move) + 1e-5,
                "{dist} {d:?}"
            );
            assert!(d[7] / 3 < o.edits[0].input_faces);
            assert!(d[5] < o.edits[0].input_vertices && d[6] < o.edits[0].input_vertices);
            assert_eq!(d[4] & 8, 0);
            if d[4] >> 4 != 0 {
                assert!(d[4] >> 4 <= 4 && (d[4] & 6) == 6);
            }
            changed += usize::from(d[4] & 4 != 0);
        }
    }
    if o.edits[0].max_move > 0. {
        assert!(changed > 0);
    }
}

#[test]
#[ignore = "strict Metal"]
fn feature_snap_and_angle() {
    let x = Experiment::new();
    let s = near(8, 5);
    let o = x.run(&s, Op::Difference, 3200, Mode::Clean(snap(), None), true);
    assert!(o.valid(), "{:?}", o.reports);
    let e = o.edits[0];

    assert!(e.vertex_snaps > 0 && e.edge_snaps > 0 && e.max_move <= snap().snap_distance);
    provenance(&o);
    let shape = bent(8, 3);
    let [flat, angled] = [0., 5.].map(|angle| {
        let opts = Policy {
            simplify_angle_degrees: angle,
            ..planar(8)
        };
        let r = x.run(&shape, Op::Difference, 3200, Mode::Clean(opts, None), true);
        assert!(r.valid());
        provenance(&r);
        r.edits[0]
    });
    assert!(flat.simplifications > 0 && angled.simplifications > 0);
    assert!(angled.geometry_rejections < flat.geometry_rejections);
}

#[test]
#[ignore = "strict Metal"]
fn protect() {
    let x = Experiment::new();
    let s = make(4, 3, false);
    let count = s[0].faces.len() * 2;
    for k in 0..7 {
        let a = (0..count)
            .map(|i| {
                let mut row = BooleanAttributes::default();
                match k {
                    1 => row.group = i as u32,
                    2 | 4 => row.uv = [[i as f32, 0.]; 3],
                    3 | 5 => row.normals = [[1., (i % 11) as f32, 0.]; 3],
                    6 => row.uv = [[1e-25 * i as f32 / count as f32, 0.]; 3],
                    _ => (),
                }
                row
            })
            .collect::<Vec<_>>();
        let o = x.run(
            &s,
            Op::Difference,
            1400,
            Mode::Clean(
                Policy {
                    uv_tolerance: if k == 4 { count as f32 } else { 0. },
                    normal_tolerance_degrees: if k == 5 { 88. } else { 0. },
                    ..short(4)
                },
                Some(&a),
            ),
            true,
        );
        assert!(o.valid());
        provenance(&o);
        if matches!(k, 0 | 4 | 5) {
            assert!(o.edits[0].short_collapses > 0);
        } else {
            assert!(o.edits[0].attribute_rejections > 0);
            assert_eq!(o.edits[0].short_collapses, 0);
        }
    }
}

#[test]
#[ignore = "strict Metal"]
fn skips_large_fans() {
    use super::super::{SQUARE, prism, ring};
    let x = Experiment::new();
    let s = [prism(&SQUARE, [12., 20.]), prism(&ring(64), [8., 24.])];
    let a = x.run(&s, Op::Union, 1400, Mode::Exact, true);
    let b = x.run(&s, Op::Union, 1400, Mode::Clean(short(4), None), true);
    a.same(&b);
    let e = b.edits[0];
    assert!(e.cut_edges > 0 && e.input_vertices == e.locked && e.attempted == 0);
}

#[test]
#[ignore = "strict Metal"]
fn operations() {
    let x = Experiment::new();
    let s = make(4, 3, false);
    for op in [
        Op::Union,
        Op::Intersection,
        Op::ReverseDifference,
        Op::Difference,
        Op::Xor,
    ] {
        let a = x.run(&s, op, 1400, Mode::Exact, true);
        let b = x.run(&s, op, 1400, Mode::Clean(short(4), None), true);
        assert!(b.valid(), "{op:?} {:?}", b.reports);
        assert_eq!(a.split, b.split);
        assert_eq!(a.labels, b.labels);
        assert_eq!(a.volumes, b.volumes);
        if op == Op::Xor {
            a.same(&b);
            assert!(
                b.edits
                    .iter()
                    .all(|e| e.input_vertices == e.locked && e.attempted == 0)
            );
        } else {
            provenance(&b);
            assert!(b.edits[0].short_collapses > 0);
        }
    }
    let small = x.run(&s, Op::Difference, 1, Mode::Clean(short(4), None), false);
    assert_eq!(small.reports[0].status, S::Capacity);
    assert_eq!(small.edits[0].input_faces, 0);
}

#[test]
#[ignore = "strict Metal"]
fn reused_pair_and_batched_rows() {
    let x = Experiment::new();
    let lab = &x.lab;
    let s = make(4, 3, false);
    let src = lab.operands(&s, &[(0, 1), (1, 0)], 4096);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let set = lab.classify(&src, true, &mut e);
    let p = &set.pair;
    let select = |options, attrs| p.select_with_cleanup(Op::Difference, 1400, options, attrs);
    let mut attrs = vec![BooleanAttributes::default(); 2 * src.slots as usize];
    for (i, a) in attrs[src.slots as usize..].iter_mut().enumerate() {
        a.group = i as u32;
    }
    assert!(select(short(4), Some(&attrs[1..])).is_err());
    assert!(
        select(
            Policy {
                short_edge: f32::INFINITY,
                ..short(4)
            },
            None
        )
        .is_err()
    );
    assert!(
        select(
            Policy {
                max_normal_change_degrees: 90.,
                ..short(4)
            },
            None
        )
        .is_err()
    );
    let mut bad = attrs.clone();
    bad[0].uv[2][1] = f32::NAN;
    assert!(select(short(4), Some(&bad)).is_err());
    let run = || select(short(4), Some(&attrs)).unwrap();
    let a = run().encode(&mut e);
    let exact = p.select(Op::Difference, 1400).unwrap().encode(&mut e);
    assert!(exact.edits().is_none());
    let b = run().encode(&mut e);
    let mut bufs = vec![exact.reports()];
    for o in [&a, &b] {
        let edits = o.edits().unwrap();
        bufs.extend([
            o.reports(),
            edits.reports(),
            o.positions().values(),
            o.triangles(),
            o.origins(),
            edits.corners(),
        ]);
    }
    let words = app::finish(&lab.d, &lab.q, e, &bufs);
    let (reference, both) = words.split_at(32);
    let (first, second) = both.split_at(both.len() / 2);
    assert!(first == second, "Repeated cleanup changed data");
    for i in 0..2 {
        let slot = 16 * i;
        let report = |w: &[u32]| {
            BooleanReport::from_bytes(bytemuck::cast_slice(&w[slot..slot + 16])).unwrap()
        };
        let r = report(first);
        let edit =
            CleanupReport::from_bytes(bytemuck::cast_slice(&first[32 + slot..48 + slot])).unwrap();
        assert_eq!(r.status, S::Valid);
        assert_eq!(edit.input_faces, report(reference).faces);
        if i == 0 {
            assert!(r.faces < edit.input_faces && edit.short_collapses > 0);
        } else {
            assert_eq!(r, report(reference));
            assert!(edit.attribute_rejections > 0 && edit.short_collapses == 0);
        }
    }
}

fn cavity() -> [super::Shape; 2] {
    let mut s = near(8, 5);
    let count = s[0].faces.len();
    let gap = 1. / 512.;
    s[0] = s[0].clone().block(
        [7. + gap, 7. + gap, 8. - 4. * gap],
        [9. - gap, 9. - gap, 8. - gap],
        false,
    );
    for f in &mut s[0].faces[count..] {
        f.swap(0, 1);
    }
    s
}

// A sealed void lies just inside the cutter. The snapped wall intersects
// it without any local inversion. Only the final solid test sees this.
#[test]
#[ignore = "strict Metal"]
fn refuses_nonlocal_contact_and_preserves_pair() {
    let x = Experiment::new();
    let lab = &x.lab;
    let s = cavity();
    let src = lab.operands(&s, &[(0, 1)], 4096);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let set = lab.classify(&src, true, &mut e);
    let out = set
        .pair
        .select_with_cleanup(Op::Intersection, 3200, snap(), None)
        .unwrap()
        .encode(&mut e);
    let edits = out.edits().unwrap();
    let data = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[out.reports(), edits.reports(), out.batch().mesh()],
    );
    let r = BooleanReport::from_bytes(bytemuck::cast_slice(&data[..16])).unwrap();
    let changes = CleanupReport::from_bytes(bytemuck::cast_slice(&data[16..32])).unwrap();
    let exact = lab.select(
        &set,
        Op::Intersection,
        3200,
        lab.d.create_command_encoder(&Default::default()),
    );
    assert_eq!(
        exact[0].boolean.status,
        S::Valid,
        "{:?} {:?}",
        exact[0].split,
        exact[0].boolean
    );
    assert_eq!(exact[0].components, 2);
    super::sat::check(&exact[0].shape);
    assert_eq!(r.status, S::NotSolid, "{r:?} {changes:?}");
    assert!(changes.max_move > 0.);
    let batch = super::Batch::from_words(data[32..].to_vec()).unwrap();
    let b = batch.layout().meshes()[0];
    assert_eq!((b.vertex_count, b.face_count, r.epoch), (0, 0, 0));
}

// Interpolate both channels from the returned donor, even when the
// original face on that operand no longer contains a surviving endpoint.
#[test]
#[ignore = "strict Metal"]
fn transfer_across_faces() {
    let x = Experiment::new();
    let s = make(4, 3, false);
    let uv = |[x, y, z, _]: [f32; 4], side: u32| [x + 2. * z + 8. * side as f32, y - z];
    let normal = |[x, y, z, _]: [f32; 4]| [x - y, y + z, 8. + z];
    let mut rows = vec![];
    for (i, mesh) in s.iter().enumerate() {
        for f in &mesh.faces {
            let p = f.map(|j| mesh.xyz[j as usize]);
            rows.push(BooleanAttributes {
                group: i as u32,
                uv: p.map(|v| uv(v, i as u32)),
                normals: p.map(normal),
            });
        }
    }
    let policy = Policy {
        uv_tolerance: 0.25,
        normal_tolerance_degrees: 5.,
        ..short(4)
    };
    let r = x.run(
        &s,
        Op::Difference,
        1400,
        Mode::Clean(policy, Some(&rows)),
        true,
    );
    assert!(r.valid() && r.edits[0].short_collapses > 0);
    provenance(&r);
    let origins = &r.auxiliary[r.auxiliary.len() - 1400..];
    let mut borrowed = false;
    for (c, &v) in r.output[0].faces.as_flattened().iter().enumerate() {
        let d = &r.donors[c * 8..][..8];
        let p = r.output[0].xyz[v as usize];
        let src = d[3];
        let row = &rows[((src & 0x7fff_ffff) >> 6) as usize];
        borrowed |= (src >> 6) != (origins[c / 3] >> 6);
        let blend =
            |channel: [f32; 3]| -> f32 { (0..3).map(|j| channel[j] * f32::from_bits(d[j])).sum() };
        let side = origins[c / 3] >> 31;
        assert_eq!(side, row.group);
        for (j, a) in uv(p, side).into_iter().enumerate() {
            assert!((blend(row.uv.map(|v| v[j])) - a).abs() < 1e-5);
        }
        for (j, a) in normal(p).into_iter().enumerate() {
            let sign = |o: u32| if o >> 31 == 0 { 1. } else { -1. };
            let b = blend(row.normals.map(|v| v[j])) * sign(src);
            assert!((b - a * sign(origins[c / 3])).abs() < 1e-5);
        }
    }
    assert!(borrowed);
}
