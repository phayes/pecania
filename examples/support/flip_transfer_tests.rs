//! Derive the expected dirty rows from the two CPU snapshots. This oracle
//! never reads the shader's offers, selected candidates or corner map.
use super::*;
use mopmesh::workgroup::{DESC_WORDS, HEADER_WORDS};

pub(super) fn compare(
    before: &Batch,
    after: &Batch,
    uv: &[[f32; 2]],
    initial: &[Attributes],
    out: &Output,
) {
    let layout = before.layout();
    assert_eq!(out.reports.len(), layout.meshes().len());
    assert!(out.reports.iter().all(ValidationReport::valid));
    let mut expected = initial.to_vec();
    let mut values = uv.to_vec();
    for (m, d) in layout.meshes().iter().enumerate() {
        let old = before.mesh(m).unwrap();
        let new = after.mesh(m).unwrap();
        assert_eq!(old.edges().len(), new.edges().len());
        for v in 0..d.vertex_count {
            expected[layout.vertex_row(m, v).unwrap()].vertex_owner = 0;
        }
        for e in 0..d.edge_count {
            let row = &mut expected[layout.edge_row(m, e).unwrap()];
            row.edge_owner = 0;
            row.old_ends = [0; 2];
        }
        for f in 0..d.face_count {
            let row = &mut expected[layout.face_row(m, f).unwrap()];
            row.face_owner = 0;
            row.sources = [0; 3];
        }
        let mut changed = 0;
        for (e, (&ends, &replacement)) in old.edges().iter().zip(new.edges()).enumerate() {
            if ends == replacement {
                continue;
            }
            changed += 1;
            let owner = e as u32 + 1;
            expected[layout.edge_row(m, e as u32).unwrap()].old_ends = ends;
            let faces: Vec<_> = (0..d.face_count)
                .filter(|&f| {
                    let t = old.face_vertices(f).unwrap();
                    ends.iter().all(|v| t.contains(v))
                })
                .collect();
            assert_eq!(faces.len(), 2);
            for (side, &f) in faces.iter().enumerate() {
                let other = faces[1 - side];
                let original = old.face_vertices(f).unwrap();
                let updated = new.face_vertices(f).unwrap();
                assert!(replacement.iter().all(|v| updated.contains(v)));
                assert!(!replacement.iter().any(|v| ends.contains(v)));
                for k in 0..3 {
                    let vertex = original[k];
                    let edge = old.edge_between(vertex, original[(k + 1) % 3]).unwrap();
                    expected[layout.vertex_row(m, vertex).unwrap()].vertex_owner = owner;
                    expected[layout.edge_row(m, edge).unwrap()].edge_owner = owner;
                }
                let row = &mut expected[layout.face_row(m, f).unwrap()];
                row.face_owner = owner;
                for (k, vertex) in updated.into_iter().enumerate() {
                    // Prefer the same face for a surviving endpoint. The
                    // other triangle supplies its own opposite vertex.
                    let parent = if original.contains(&vertex) { f } else { other };
                    let index = old
                        .face_vertices(parent)
                        .unwrap()
                        .iter()
                        .position(|&v| v == vertex)
                        .unwrap();
                    let source = layout.corner_row(m, parent, index as u32).unwrap();
                    row.sources[k] = source as u32;
                    values[layout.corner_row(m, f, k as u32).unwrap()] = uv[source];
                }
            }
        }
        let r = out.results[m].committed();
        assert_eq!(r.flips, changed);
        assert_eq!(r.revision, d.revision.wrapping_add(u32::from(changed != 0)));
        assert_eq!(after.layout().meshes()[m].revision, r.revision);
        assert_eq!(out.results[m].short_attributes, 0);
        for f in 0..d.face_count {
            if expected[layout.face_row(m, f).unwrap()].face_owner == 0 {
                assert_eq!(old.face_vertices(f), new.face_vertices(f));
            }
        }
    }
    assert_eq!(out.attributes.len(), expected.len());
    for (i, (actual, wanted)) in out.attributes.iter().zip(&expected).enumerate() {
        assert_eq!(actual, wanted, "attribute row {i}");
    }
    assert_eq!(out.corners, values);
}

fn dirty() -> Attributes {
    Attributes {
        locks: [0; 3],
        chart: 0,
        vertex_owner: 71,
        edge_owner: 72,
        face_owner: 73,
        old_ends: [74; 2],
        sources: [75; 3],
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn concurrent_changes_rebuild_every_dirty_domain_and_clear_on_reuse() {
    let (device, queue) = support::device();
    const N: u32 = 84;
    let many: Vec<_> = (0..N)
        .flat_map(|q| FACES.map(|t| t.map(|v| 4 * q + v)))
        .collect();
    let mut attached = FACES.to_vec();
    attached.push([2, 1, 4]); // a protected outer edge has a second incident triangle
    let spare = Counts {
        vertices: 7,
        edges: 3,
        faces: 4,
    };
    let plan = Batch::plan(&[
        MeshInput::new(0, &[]).with_spare(spare),
        MeshInput::new(4 * N + 1, &many).with_spare(spare),
        MeshInput::new(5, &attached).with_spare(spare),
    ])
    .unwrap();
    let mut points = plan.layout().vertex_values([-1, -1]).unwrap();
    let mut corners = plan.layout().corner_values([-1., -1.]).unwrap();
    let batch = plan.build().unwrap();
    for (m, mesh) in batch.layout().meshes().iter().enumerate().skip(1) {
        for i in 0..mesh.vertex_count {
            let [x, y] = XY[i as usize % 4];
            points.set(m, i, [x + 6 * (i / 4) as i32, y]).unwrap();
        }
        for f in 0..mesh.face_count {
            let ids = batch.mesh(m).unwrap().face_vertices(f).unwrap();
            corners
                .set_face(m, f, ids.map(|v| [v as f32, m as f32]))
                .unwrap();
        }
    }
    for i in (0..N).step_by(7) {
        corners.set(1, 2 * i + 1, 0, [-5., 1.]).unwrap();
    }
    let demo = Demo::prepare(
        &device,
        WorkgroupConfig::linear(LANES),
        batch,
        points,
        corners,
    );
    let mut rows = vec![dirty(); demo.attributes.size() as usize / size_of::<Attributes>()];
    // Equal UVs with different chart IDs are still a seam on quad 1.
    // Both faces of quad 2 share a nonzero chart, so they can flip.
    let chart_seam = demo.topology.layout().face_row(1, 3).unwrap();
    for row in &mut rows[chart_seam..=chart_seam + 2] {
        row.chart = 19;
    }
    let edge = demo.topology.mesh(2).unwrap().edge_between(1, 2).unwrap();
    rows[demo.topology.layout().edge_row(2, edge).unwrap()].locks[1] = 1;
    queue.write_buffer(&demo.attributes, 0, bytemuck::cast_slice(&rows));
    let first = demo.run(&device, &queue);
    let after = Batch::from_words(first.topology.clone()).unwrap();
    compare(&demo.topology, &after, &demo.corners, &rows, &first);
    assert_eq!(first.results[1].committed().flips, N - N.div_ceil(7) - 1);
    assert_eq!(first.attributes[chart_seam].face_owner, 0);
    assert_ne!(first.attributes[chart_seam + 1].face_owner, 0);
    let edited = after.mesh(1).unwrap();
    for q in 0..N {
        let v = 4 * q;
        let seam = q % 7 == 0 || q == 1;
        assert_eq!(edited.edge_between(v, v + 2).is_ok(), seam);
        assert_eq!(edited.edge_between(v + 1, v + 3).is_ok(), !seam);
    }
    assert_eq!(first.results[2].committed().flips, 1);
    let again = demo.run(&device, &queue);
    assert_eq!(again.topology, first.topology);
    compare(&after, &after, &first.corners, &first.attributes, &again);
}

#[test]
#[ignore = "requires a GPU adapter"]
fn neighboring_diagonals_record_only_the_winner_each_round() {
    let (device, queue) = support::device();
    // Both squares prefer the opposite diagonal on a cocircular tie.
    let faces = [[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]];
    let batch = Batch::build(&[MeshInput::new(6, &faces)]).unwrap();
    let mut points = batch.layout().vertex_values([0; 2]).unwrap();
    points
        .mesh_mut(0)
        .unwrap()
        .copy_from_slice(&[[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]]);
    let mut corners = batch.layout().corner_values([0.; 2]).unwrap();
    for (f, face) in faces.iter().enumerate() {
        corners
            .set_face(0, f as u32, face.map(|v| [v as f32, 0.]))
            .unwrap();
    }
    let demo = Demo::prepare(
        &device,
        WorkgroupConfig::linear(LANES),
        batch,
        points,
        corners,
    );
    let mut rows = vec![dirty(); demo.attributes.size() as usize / size_of::<Attributes>()];
    let shared = demo.topology.mesh(0).unwrap().edge_between(1, 4).unwrap();
    rows[shared as usize].locks[1] = 1;
    queue.write_buffer(&demo.attributes, 0, bytemuck::cast_slice(&rows));
    let mut before = demo.topology.clone();
    let mut uv = demo.corners.clone();
    for remaining in [2, 1, 0] {
        let out = demo.run(&device, &queue);
        let after = Batch::from_words(out.topology.clone()).unwrap();
        compare(&before, &after, &uv, &rows, &out);
        let r = out.results[0].committed();
        assert_eq!(r.requested, remaining);
        assert_eq!(r.flips, remaining.min(1));
        assert_eq!(r.conflicts + r.undecided, remaining.saturating_sub(1));
        assert_eq!(
            out.attributes[shared as usize].edge_owner != 0,
            remaining != 0
        );
        before = after;
        uv = out.corners;
        rows = out.attributes;
    }
}

#[test]
#[ignore = "requires a GPU adapter"]
fn short_attribute_domains_refuse_without_consuming_the_previous_log() {
    let (device, queue) = support::device();
    let demo = Demo::new(&device, WorkgroupConfig::linear(LANES));
    let rows = vec![dirty(); demo.attributes.size() as usize / size_of::<Attributes>()];
    let mut uv = demo.corners.clone();
    uv[9] = uv[6]; // let mesh 1 flip when its bindings are usable
    let restore = |words: &[u32]| {
        queue.write_buffer(demo.gpu.mesh(), 0, bytemuck::cast_slice(words));
        queue.write_buffer(&demo.uv, 0, bytemuck::cast_slice(&uv));
        queue.write_buffer(&demo.attributes, 0, bytemuck::cast_slice(&rows));
    };
    restore(demo.topology.words());
    let valid = demo.run(&device, &queue);
    assert_eq!(valid.results[1].committed().flips, 1);
    // Each second descriptor is valid in isolation. Its new base exceeds
    // a bound position, change record or corner range.
    for (field, base) in [(9, 5), (10, 6), (11, 3), (11, u32::MAX / 3)] {
        let mut words = demo.topology.words().to_vec();
        words[HEADER_WORDS + DESC_WORDS + field] = base;
        let before = Batch::from_words(words.clone()).unwrap();
        restore(&words);
        let out = demo.run(&device, &queue);
        assert!(out.reports.iter().all(ValidationReport::valid));
        assert_eq!(out.results[0].committed().flips, 1);
        assert_eq!(out.results[1].short_attributes, 1);
        assert_eq!(out.results[1].edit, [0; FlipReport::WORDS]);
        let d = before.layout().meshes()[1];
        let header = HEADER_WORDS + DESC_WORDS;
        assert_eq!(
            &out.topology[header..header + DESC_WORDS],
            &words[header..header + DESC_WORDS]
        );
        assert_eq!(&out.topology[d.ev as usize..], &words[d.ev as usize..]);
        assert_eq!(&out.corners[6..], &uv[6..]);
        let mut clean = valid.attributes.clone();
        for (i, row) in clean.iter_mut().enumerate() {
            if i >= 4 {
                row.vertex_owner = dirty().vertex_owner;
            }
            if i >= 5 {
                row.edge_owner = dirty().edge_owner;
                row.old_ends = dirty().old_ends;
            }
            if i >= 2 {
                row.face_owner = dirty().face_owner;
                row.sources = dirty().sources;
            }
        }
        assert_eq!(out.attributes, clean);
    }
    restore(demo.topology.words());
    let retry = demo.run(&device, &queue);
    assert_eq!(retry.attributes, valid.attributes);
    assert_eq!(retry.results, valid.results);
}
