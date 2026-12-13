//! Apply a full topology round to private buffers and inspect the
//! compacted result by stable ID, including both sides of chart seams.
use super::{
    super::{Edits, Stop},
    Batch, Case, Counts, INVALID, Kernel, Mesh, MeshInput, Reference, WorkgroupConfig, app, cases,
    edge, fixtures, square, storage, take, wgpu,
};
use mopmesh::workgroup::{DESC_WORDS, HEADER_WORDS, ValidationRules};
use std::collections::BTreeSet;

const COMPLETE: u32 = 4;
const CAPACITY: u32 = 5;
const SHORTAGE: u32 = 6;
const STALE: u32 = 7;
const EXHAUSTED: u32 = 8;
const INVALID_INPUT: u32 = 9;
pub(super) const SPARE: Counts = Counts {
    vertices: 1,
    edges: 3,
    faces: 2,
};
const PAD: u32 = 0xdead_beef;

fn canonical(mut v: [u32; 3], chart: u32) -> ([u32; 3], u32) {
    while v[0] > v[1] || v[0] > v[2] {
        v.rotate_left(1);
    }
    (v, chart)
}

pub(super) fn folded() -> Case {
    let points: Vec<_> = (0..20)
        .map(|i| {
            let x = f64::from(i % 5) - 2.;
            [x, f64::from(i / 5), x.abs() * 0.5]
        })
        .collect();
    let mut fold = Mesh::new(&points, &cases::grid(5, 4, false, false));
    for f in &mut fold.faces {
        f.chart = if f.v.iter().any(|v| v % 5 > 2) {
            57
        } else {
            13
        };
    }
    Case::new(fold, 1.)
}

// The first component splits. The center of the second component
// collapses, moving the just-created tail vertex into the vacated row.
pub(super) fn split_then_move() -> Case {
    let mut c = Case::new(
        Mesh::new(
            &[
                [0., 0., 0.],
                [1.25, 0., 0.],
                [0., 1.25, 0.],
                [1.25, 1.25, 0.],
                [3., 0., 0.],
                [4., 0., 0.],
                [4., 1., 0.],
                [3., 1., 0.],
                [3.25, 0.1875, 0.],
                [0., 0., 7.],
            ],
            &[
                [0, 1, 3],
                [0, 3, 2],
                [4, 5, 8],
                [5, 6, 8],
                [6, 7, 8],
                [7, 4, 8],
            ],
        ),
        1.125,
    );
    c.pins.push(0);
    c.segments.push(edge(4, 5));
    for f in &mut c.mesh.faces[2..] {
        f.chart = 42;
    }
    c
}

#[test]
#[ignore = "requires a GPU adapter"]
fn trials_move_labels_features_and_fresh_vertices_with_topology() {
    let mut cases = vec![split_then_move(), folded()];
    // Skip single-choice diagnostics with a rounded midpoint or a
    // near-perpendicular turn. Their f32 and f64 decisions can differ.
    let fixtures = fixtures();
    cases.extend(fixtures[0..8].iter().cloned());
    cases.extend(fixtures[21..].iter().cloned());
    let constrained = cases.len();
    let square = Case::new(square(), 1.);
    cases.extend((0..8).map(|_| square.clone()));
    // Two independent late stops after the first successful edit.
    let late = cases.len();
    let mut sparse = split_then_move();
    sparse.mesh.next_id = 173;
    cases.extend([sparse.clone(), sparse, fixtures[4].clone()]);
    let n = cases.len();
    let faces: Vec<_> = cases.iter().map(|c| c.mesh.triangles()).collect();
    let inputs: Vec<_> = cases
        .iter()
        .zip(&faces)
        .enumerate()
        .map(|(i, (c, ts))| {
            let mut spare = SPARE;
            match i.checked_sub(constrained) {
                Some(0) => spare.vertices -= 1,
                Some(1) => spare.edges -= 1,
                Some(2) => spare.faces -= 1,
                _ => {}
            }
            MeshInput::new(c.mesh.points.len() as u32, ts).with_spare(spare)
        })
        .collect();
    let mut source = Batch::build(&inputs).unwrap().into_words();
    source[HEADER_WORDS + DESC_WORDS * late + 12] = u32::MAX - 1;
    source[HEADER_WORDS + DESC_WORDS * (late + 1) + 12] = 48;
    let batch = Batch::from_words(source).unwrap();
    let sizes = batch.layout().sizes();
    let mut points = vec![[f32::NAN; 4]; sizes.rows.vertices as usize];
    let mut ids = vec![INVALID; points.len()];
    let mut pins = vec![PAD; points.len()];
    let mut segments = vec![PAD; sizes.rows.edges as usize];
    let mut charts = vec![PAD; sizes.rows.faces as usize];
    let mut requests = vec![];
    for (m, (d, c)) in batch.layout().meshes().iter().zip(&cases).enumerate() {
        for (&v, &p) in &c.mesh.points {
            let row = (d.vertex_base + v) as usize;
            let [x, y, z] = p.map(|x| x as f32);
            points[row] = [x, y, z, -1. - v as f32];
            ids[row] = v;
            pins[row] = u32::from(c.pins.contains(&v));
        }
        for (e, &[a, b]) in batch.mesh(m).unwrap().edges().iter().enumerate() {
            segments[d.edge_base as usize + e] =
                u32::from(c.segments.iter().any(|&[x, y]| edge(a, b) == edge(x, y)));
        }
        for (f, row) in c.mesh.faces.iter().enumerate() {
            charts[d.face_base as usize + f] = row.chart;
        }
        let mut r = [c.h.to_bits(), d.revision, c.mesh.next_id, 0];
        match m.checked_sub(constrained) {
            Some(3) => r[1] += 1,      // stale request
            Some(4) => r[2] = INVALID, // ID exhaustion
            Some(5) => r[2] -= 1,      // ID reuse
            Some(7) => r[3] = 19,      // invalidate the selected split before application
            _ => {}
        }
        requests.push(r);
    }
    let (device, queue) = app::device();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("topology trials"),
        source: wgpu::ShaderSource::Wgsl(
            app::shader_from(
                concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
                "flat_remesh_trial",
            )
            .into(),
        ),
    });
    let accepted = storage(&device, "accepted topology", batch.words());
    for (lanes, scratch, short_claims) in
        [(3, 3, false), (64, 64, false), (3, 2, false), (3, 3, true)]
    {
        let mesh = storage(&device, "private topology", &vec![PAD; batch.words().len()]);
        let trials = storage(&device, "trial slots", &vec![[PAD; 14]; n]);
        let claim_len = if short_claims {
            batch.layout().meshes()[late + 1].claim_base
        } else {
            sizes.claim_words
        };
        let claims = storage(&device, "claims", &vec![PAD; claim_len as usize]);
        let pos = storage(&device, "positions", &points);
        let origin = storage(&device, "stable IDs", &ids);
        let locks = storage(&device, "pins", &pins);
        let marks = storage(&device, "segments", &segments);
        let materials = storage(&device, "charts", &charts);
        let input = storage(&device, "requests", &requests);
        let kernel = |name: &str| {
            Kernel::new(
                &device,
                &module,
                name,
                Some(WorkgroupConfig::linear(lanes).with_scratch_words(scratch)),
            )
        };
        let [prepare, choose, edit] = bind(
            kernel,
            [
                &mesh, &trials, &claims, &pos, &origin, &locks, &marks, &materials, &input,
            ],
        );
        let invalidate = kernel("invalidate").bind(&[(0, &mesh), (13, &input)]);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&accepted, 0, &mesh, 0, accepted.size());
        prepare.encode(&mut encoder, n as u32 + 1);
        for k in 0..3 {
            choose.encode(&mut encoder, n as u32);
            if k == 0 && scratch >= lanes {
                invalidate.encode(&mut encoder, n as u32);
            }
            edit.encode(&mut encoder, n as u32);
        }
        // Completed, stopped and refused slots must be inert on replay.
        choose.encode(&mut encoder, n as u32);
        edit.encode(&mut encoder, n as u32);
        let raw = app::finish(
            &device,
            &queue,
            encoder,
            &[
                &mesh, &trials, &pos, &origin, &locks, &marks, &materials, &accepted,
            ],
        );
        let mut words = raw.as_slice();
        let topology = take::<u32>(&mut words, batch.words().len());
        ValidationRules::simplicial()
            .validate_packed(&topology, sizes.claim_words, sizes.edit_words, &[])
            .unwrap();
        let out = Batch::from_words(topology).unwrap();
        let reports = take::<[u32; 14]>(&mut words, n);
        let xyz = take::<[f32; 4]>(&mut words, points.len());
        let keys = take::<u32>(&mut words, ids.len());
        let fixed = take::<u32>(&mut words, pins.len());
        let marked = take::<u32>(&mut words, segments.len());
        let labels = take::<u32>(&mut words, charts.len());
        assert_eq!(
            words,
            batch.words(),
            "private edits leaked into the accepted snapshot"
        );
        let mut combinations = [0usize; 8];
        for (m, (d, c)) in out.layout().meshes().iter().zip(&cases).enumerate() {
            let reference = Reference::new(c.mesh.clone(), &c.pins, &c.segments).unwrap();
            let original = c.mesh.counts();
            let job = reports[m];
            let capacity = Counts {
                vertices: d.vertex_capacity,
                edges: d.edge_capacity,
                faces: d.face_capacity,
            };
            let refusal = if scratch < lanes || (short_claims && m + 1 == n) {
                Some(SHORTAGE)
            } else {
                match m.checked_sub(constrained) {
                    Some(3 | 7) => Some(STALE),
                    Some(4) => Some(EXHAUSTED),
                    Some(5) => Some(INVALID_INPUT),
                    _ => None,
                }
            };
            let (want, edits, status, counts) = if let Some(stop) = refusal {
                (c.mesh.clone(), Edits::default(), stop, original)
            } else if m == late || (short_claims && m == late + 1) {
                let prefix = reference.split_only(c.h.into(), capacity);
                let counts = prefix.counts();
                let why = if m == late { EXHAUSTED } else { SHORTAGE };
                (
                    prefix,
                    Edits {
                        splits: 1,
                        ..Edits::default()
                    },
                    why,
                    counts,
                )
            } else {
                match reference.trial(f64::from(c.h), capacity) {
                    Ok((m, e)) => {
                        let counts = m.counts();
                        (m, e, COMPLETE, counts)
                    }
                    Err(Stop::NeedCapacity(need)) => {
                        (c.mesh.clone(), Edits::default(), CAPACITY, need)
                    }
                    Err(reason) => panic!("unexpected {reason:?}"),
                }
            };
            let bits = edits.splits + 2 * edits.collapses + 4 * edits.flips;
            assert_eq!(
                (job[0], job[2]),
                (status, bits),
                "mesh {m}, {lanes} lanes {job:?}"
            );
            assert_eq!(
                d.revision,
                if scratch >= lanes && requests[m][3] != 0 {
                    requests[m][3]
                } else {
                    batch.layout().meshes()[m].revision + bits.count_ones()
                },
                "mesh {m}"
            );
            if status == COMPLETE || status == CAPACITY || bits != 0 {
                assert_eq!(job[5], d.revision);
                assert_eq!(job[6], c.mesh.next_id + edits.splits);
                assert_eq!(job[7..10], [counts.vertices, counts.edges, counts.faces]);
            }
            let live = want.counts();
            assert_eq!(
                (d.vertex_count, d.edge_count, d.face_count),
                (live.vertices, live.edges, live.faces)
            );
            // Non-growing jobs must leave every spare attribute untouched.
            // Retired rows inside the original allocation may still hold data.
            if edits.splits == 0 {
                for v in original.vertices..d.vertex_capacity {
                    let i = (d.vertex_base + v) as usize;
                    assert_eq!(xyz[i].map(f32::to_bits), points[i].map(f32::to_bits));
                    assert_eq!((keys[i], fixed[i]), (INVALID, PAD));
                }
                for e in original.edges..d.edge_capacity {
                    assert_eq!(marked[(d.edge_base + e) as usize], PAD);
                }
                for f in original.faces..d.face_capacity {
                    assert_eq!(labels[(d.face_base + f) as usize], PAD);
                }
            }
            let vertex = |v: u32| keys[(d.vertex_base + v) as usize];
            let mut seen = BTreeSet::new();
            for v in 0..d.vertex_count {
                let id = vertex(v);
                assert!(seen.insert(id));
                let row = (d.vertex_base + v) as usize;
                let [x, y, z] = want.points[&id].map(|x| x as f32);
                let w = if id < original.vertices {
                    -1. - id as f32
                } else {
                    0.
                };
                assert_eq!(xyz[row], [x, y, z, w], "mesh {m}, vertex {id}");
                if status == COMPLETE || bits != 0 {
                    assert_eq!(
                        fixed[row] != 0,
                        reference.pinned(id),
                        "mesh {m} vertex {id}"
                    );
                }
            }
            if edits.splits > 0 {
                assert!(job[3] < d.vertex_count);
                assert_eq!(vertex(job[3]), c.mesh.next_id);
            } else {
                assert_eq!(job[3], INVALID);
            }
            let view = out.mesh(m).unwrap();
            let actual: BTreeSet<_> = (0..d.face_count)
                .map(|f| {
                    canonical(
                        view.face_vertices(f).unwrap().map(vertex),
                        labels[(d.face_base + f) as usize],
                    )
                })
                .collect();
            let expected: BTreeSet<_> =
                want.faces.iter().map(|f| canonical(f.v, f.chart)).collect();
            assert_eq!(actual, expected, "mesh {m}, final faces");
            if status == COMPLETE || bits != 0 {
                combinations[bits as usize] += usize::from(status == COMPLETE);
                for (e, ends) in view.edges().iter().enumerate() {
                    let [a, b] = ends.map(vertex);
                    assert_eq!(
                        marked[d.edge_base as usize + e] != 0,
                        reference.marked(edge(a, b)),
                        "mesh {m} edge {a}-{b}"
                    );
                }
            }
        }
        if scratch >= lanes {
            assert_eq!(reports[0][3], 8);
            assert_eq!(reports[0][2] & 3, 3);
            assert_eq!(reports[constrained + 6][0], COMPLETE);
            assert!(combinations[7] > 0);
            eprintln!(
                "Topology trials {n} meshes, {lanes} lanes, successes by edit mask {combinations:?}"
            );
        }
    }
}

// Binding order follows the application's edit kernel. Bind the same
// attributes for reading during selection and writing during application.
pub(super) fn bind(
    kernel: impl Fn(&str) -> Kernel,
    [
        mesh,
        trials,
        claims,
        pos,
        origin,
        locks,
        marks,
        materials,
        input,
    ]: [&wgpu::Buffer; 9],
) -> [app::Pass; 3] {
    let prepare = kernel("initialize").bind(&[
        (0, mesh),
        (1, trials),
        (5, locks),
        (6, marks),
        (9, origin),
        (12, materials),
        (13, input),
    ]);
    let choose = kernel("choose").bind(&[
        (0, mesh),
        (1, trials),
        (8, pos),
        (9, origin),
        (10, locks),
        (11, marks),
    ]);
    let edit = kernel("edit").bind(&[
        (0, mesh),
        (1, trials),
        (2, claims),
        (3, pos),
        (4, origin),
        (5, locks),
        (6, marks),
        (7, materials),
    ]);

    [prepare, choose, edit]
}
