//! Compare WESL choices on packed, padded, renumbered snapshots with an
//! exhaustive f64 search. Each probe starts from the same input topology.
use super::{Mesh, Reference, cases, closed, edge, remesh::Edge, square};
use mopmesh::{
    wgpu,
    workgroup::{Batch, Counts, INVALID, MeshInput},
};
use workgroup::config::WorkgroupConfig;
#[path = "../../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
use app::{Kernel, storage, take};

const SELECTED: u32 = 1;
const NO_EDIT: u32 = 2;
const BAD: u32 = 3;
const RESOURCE: u32 = 4;

#[derive(Clone)]
struct Case {
    mesh: Mesh,
    h: f32,
    pins: Vec<u32>,
    segments: Vec<Edge>,
    inserted: Option<u32>,
}

impl Case {
    fn new(mut mesh: Mesh, h: f32) -> Self {
        for p in mesh.points.values_mut() {
            *p = p.map(|x| f64::from(x as f32));
        }
        Self {
            mesh,
            h,
            pins: vec![],
            segments: vec![],
            inserted: None,
        }
    }

    // Vertex slots decrease as stable IDs increase. On the GPU use
    // IDs above 65535 so truncating either tie break can change the winner.
    fn row(&self, id: u32) -> u32 {
        self.mesh.points.len() as u32 - 1 - id
    }

    fn expected(&self, batch: &Batch, m: usize) -> [[u32; 4]; 3] {
        Reference::new(self.mesh.clone(), &self.pins, &self.segments)
            .unwrap()
            .choices(self.h.into(), self.inserted)
            .map(|choice| {
                let Some(([a, b], keep, score)) = choice else {
                    return [NO_EDIT, INVALID, INVALID, 0];
                };
                let e = batch
                    .mesh(m)
                    .unwrap()
                    .edge_between(self.row(a), self.row(b))
                    .unwrap();
                [
                    SELECTED,
                    e,
                    keep.map_or(INVALID, |v| self.row(v)),
                    (score as f32).to_bits(),
                ]
            })
    }
}

fn fixtures() -> Vec<Case> {
    let base = Case::new(square(), 1.);
    let mut cases = vec![
        base.clone(),
        Case {
            pins: vec![0, 3],
            ..base.clone()
        },
        Case {
            segments: vec![[3, 0]],
            ..base
        },
        Case::new(closed(), 1.),
    ];
    let fan = Case::new(
        Mesh::new(
            &[
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
                [0.3125, 0.25, 0.],
            ],
            &[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        ),
        1.25,
    );
    cases.extend([
        fan.clone(),
        Case {
            pins: vec![4],
            ..fan.clone()
        },
        // Even without marking the endpoints as pins, a different edge
        // incident on this road segment cannot remove either of its ends.
        Case {
            segments: vec![[1, 4]],
            ..fan.clone()
        },
        Case {
            inserted: Some(4),
            ..fan
        },
    ]);
    // At the high threshold the diagonal is exactly two units long.
    let diamond = Mesh::new(
        &[[0., 0., 0.], [1., -1., 0.], [1., 1., 0.], [2., 0., 0.]],
        &square().triangles(),
    );
    for h in [1.5f32.next_down(), 1.5, 1.5f32.next_up()] {
        cases.push(Case::new(diamond.clone(), h));
    }
    // A midpoint rounded to (5, 2) reverses the first face.
    let p = |x: f64, y: f64| [8388612. + x, 8388612. + y, 0.];
    cases.push(Case::new(
        Mesh::new(
            &[p(0., 0.), p(10., 3.), p(3., 1.), p(5., -3.)],
            &[[0, 1, 2], [1, 0, 3]],
        ),
        7.5,
    ));
    // At the low threshold four interior spokes are exactly one unit
    // long. An infinitesimal target increase admits a contraction.
    let unit = Mesh::new(
        &[
            [-1., 0., 0.],
            [0., -1., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 0.],
        ],
        &[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
    );
    for h in [1.5f32.next_down(), 1.5, 1.5f32.next_up()] {
        cases.push(Case::new(unit.clone(), h));
    }
    // A long protected rim would create a spoke twice as long as
    // the only overlong interior edge. Do not propagate the violation.
    cases.push(Case::new(
        Mesh::new(
            &[[0., 0., 0.], [2., 0., 0.], [1., 4., 0.], [1., -1., 0.]],
            &[[0, 1, 2], [1, 0, 3]],
        ),
        1.,
    ));
    // New long diagonals block contraction. Existing long edges do not.
    let disk = |width| {
        Mesh::new(
            &[
                [0., 0., 0.],
                [width, 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
                [0.25, 0.1875, 0.],
            ],
            &[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        )
    };
    cases.push(Case::new(disk(1.), 1.));
    cases.push(Case::new(disk(2.), 1.125));
    // Quality improves, but one new normal is just past perpendicular
    // to the old one, or exactly perpendicular. A raw f32 dot can turn positive.
    for x in [50f32.next_down(), 50., 51.] {
        cases.push(Case::new(
            Mesh::new(
                &[
                    [-431., 230., 1092.],
                    [0.; 3],
                    [x.into(), 90., 525.],
                    [-42., -525., 94.],
                ],
                &[[0, 1, 2], [1, 0, 3]],
            ),
            600.,
        ));
    }
    // Include ties on a flat grid and nonuniform patches with dihedral
    // angles, off-center points, mixed winding orders and varied scales.
    let mut seed = 686_107u32;
    let mut noise = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from((seed >> 24) as i32 - 128) / 384.
    };
    for i in 0..64u32 {
        let scale = 2f64.powi((i % 9) as i32 * 6 - 24);
        let mut faces = cases::grid(6, 5, false, false);
        if i % 2 == 0 {
            faces.reverse();
            for f in &mut faces {
                f.swap(1, 2);
            }
        }
        let points: Vec<_> = (0..30)
            .map(|v| {
                let jitter = if i == 0 { 0. } else { 1. };
                [
                    f64::from(v % 6) + jitter * noise(),
                    f64::from(v / 6) + jitter * noise(),
                    jitter * noise(),
                ]
                .map(|x| x * scale)
            })
            .collect();
        let h = [1.0, 1.25, 1.5, 1.75][(i % 4) as usize];
        let mut c = Case::new(Mesh::new(&points, &faces), scale as f32 * h);
        if i % 3 == 1 {
            c.segments
                .extend([edge(2, 8), edge(8, 14), edge(14, 20), edge(20, 26)]);
        }
        if i % 5 == 2 {
            c.pins.push(15);
        }
        cases.push(c);
    }
    cases
}

#[test]
#[ignore = "requires a GPU adapter"]
fn parallel_choices_match_serial_search_with_stable_ties_and_features() {
    let mut cases = fixtures();
    for h in [2f32.powi(-30), 2f32.powi(30)] {
        cases.push(Case::new(square(), h));
    }
    // One ulp of skew on a neutral square must not trigger a flip.
    let mut neutral = square();
    neutral.points.get_mut(&3).unwrap()[1] = f64::from(1f32.next_up());
    let quiet = cases.len();
    cases.push(Case::new(neutral, 1.25));
    let bad = cases.len();
    // Nonfinite point, unsupported shape, retired slot inside the live
    // prefix, out-of-range face scale, empty surface and invalid lengths.
    cases.extend((0..4).map(|_| Case::new(square(), 1.)));
    cases.push(Case::new(Mesh::new(&[], &[]), 1.));
    for h in [
        -1.,
        0.,
        f32::NAN,
        f32::INFINITY,
        2f32.powi(-31),
        2f32.powi(31),
    ] {
        cases.push(Case::new(square(), h));
    }
    let out_of_range = cases.len();
    cases.push(Case::new(square(), 1.));
    // Shorten the last mesh's bindings independently.
    cases.push(Case::new(square(), 1.));
    let faces: Vec<_> = cases
        .iter()
        .map(|c| {
            c.mesh
                .triangles()
                .into_iter()
                .map(|t| t.map(|id| c.row(id)))
                .collect::<Vec<_>>()
        })
        .collect();
    let inputs: Vec<_> = cases
        .iter()
        .zip(&faces)
        .map(|(c, ts)| {
            MeshInput::new(c.mesh.points.len() as u32, ts).with_spare(Counts {
                vertices: 1,
                edges: 3,
                faces: 2,
            })
        })
        .collect();
    let batch = Batch::build(&inputs).unwrap();
    let rows = batch.layout().sizes().rows;
    let mut points = vec![[f32::NAN; 4]; rows.vertices as usize];
    let mut ids = vec![INVALID; points.len()];
    let mut pins = vec![INVALID; points.len()];
    let mut marks = vec![INVALID; rows.edges as usize];
    let mut requests = vec![];
    let mut expected = vec![];
    for (m, (d, c)) in batch.layout().meshes().iter().zip(&cases).enumerate() {
        let v = d.vertex_base as usize;
        for (&id, &p) in &c.mesh.points {
            let row = v + c.row(id) as usize;
            let [x, y, z] = p.map(|x| x as f32);
            points[row] = [x, y, z, -2.];
            ids[row] = (id + 1) * 65536 + 65535 - id;
            pins[row] = u32::from(c.pins.contains(&id));
        }
        for e in 0..d.edge_count {
            let at = (d.ev + 2 * e) as usize;
            let [a, b] = [batch.words()[at], batch.words()[at + 1]].map(|row| c.row(row));
            marks[(d.edge_base + e) as usize] =
                u32::from(c.segments.iter().any(|&[x, y]| edge(x, y) == edge(a, b)));
        }
        match m.checked_sub(bad) {
            Some(0) => points[v][0] = f32::NAN,
            Some(1) => points[v + 1] = points[v],
            Some(2) => ids[v] = INVALID,
            Some(3) => {
                points[v][0] = 2f32.powi(30);
                points[v + 1][0] = -2f32.powi(30);
            }
            _ => {}
        }
        let refused = [BAD, INVALID, INVALID, 0];
        let mut inserted = c.inserted.map_or(INVALID, |id| c.row(id));
        let mut answer = if (bad..out_of_range).contains(&m) {
            [refused; 3]
        } else {
            c.expected(&batch, m)
        };
        if m == out_of_range {
            inserted = d.vertex_count;
            answer[1] = refused;
        }
        requests.push([c.h.to_bits(), inserted]);
        expected.push(answer);
    }
    assert_eq!(expected[quiet][2][0], NO_EDIT);
    assert_eq!(expected[0], expected[1]);
    assert_eq!(expected[2][0][0], NO_EDIT);
    assert_eq!(expected[4][1][0], SELECTED);
    for c in &expected[5..8] {
        assert_eq!(c[1][0], NO_EDIT);
    }
    assert_eq!(expected[8][0][0], SELECTED);
    for c in &expected[9..11] {
        assert_eq!(c[0][0], NO_EDIT);
    }
    // In this case f64 can represent (5, 1.5) exactly. In f32 the
    // midpoint rounds to (5, 2), reversing *both* children.
    assert_eq!(expected[11][0][0], SELECTED);
    expected[11][0] = [NO_EDIT, INVALID, INVALID, 0];
    for c in &expected[12..14] {
        assert_eq!(c[1][0], NO_EDIT);
    }
    assert_eq!(expected[14][1][0], SELECTED);
    assert_eq!(expected[15][0][0], NO_EDIT);
    assert_eq!(expected[16][1][0], NO_EDIT);
    assert_eq!(expected[17][1][0], SELECTED);
    for c in &expected[18..20] {
        assert_eq!(c[2][0], NO_EDIT);
    }
    assert_eq!(expected[20][2][0], SELECTED);
    let selected =
        [0usize, 1, 2].map(|phase| expected.iter().filter(|c| c[phase][0] == SELECTED).count());
    assert!(selected.iter().all(|&n| n > 3), "{selected:?}");
    eprintln!(
        "{} meshes, selected split/collapse/flip {selected:?}",
        cases.len()
    );

    let (device, queue) = app::device();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Uniform edit probes"),
        source: wgpu::ShaderSource::Wgsl(
            app::shader_from(
                concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
                "flat_remesh",
            )
            .into(),
        ),
    });
    let topology = storage(&device, "mesh", batch.words());
    let geometry = storage(&device, "positions", &points);
    let keys = storage(&device, "stable IDs", &ids);
    let locks = storage(&device, "pins", &pins);
    let jobs = storage(&device, "steps", &requests);
    for (lanes, scratch, removed) in [
        (3, 3, 0),
        (64, 64, 0),
        (1, 1, 0),
        (3, 2, 0),
        (3, 3, 1), // only spare capacity missing
        (3, 3, 4), // last live row also missing
    ] {
        let size = marks.len() - removed;
        let count = cases.len() * lanes as usize;
        let segments = storage(&device, "segments", &marks[..size]);
        let output = storage(&device, "choices", &vec![[INVALID; 4]; 3 * count]);
        let kernel = Kernel::new(
            &device,
            &module,
            "classify",
            Some(WorkgroupConfig::linear(lanes).with_scratch_words(scratch)),
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        kernel
            .bind(&[
                (0, &topology),
                (1, &geometry),
                (2, &keys),
                (3, &locks),
                (4, &segments),
                (5, &jobs),
                (6, &output),
            ])
            .encode(&mut encoder, cases.len() as u32);
        let raw = app::finish(&device, &queue, encoder, &[&output, &topology]);
        let mut words = raw.as_slice();
        let got = take::<[[u32; 4]; 3]>(&mut words, count);
        assert_eq!(words, batch.words());
        for (m, (answers, want)) in got.chunks_exact(lanes as usize).zip(&expected).enumerate() {
            let actual = answers[0];
            assert!(
                answers.iter().all(|&answer| answer == actual),
                "mesh {m} disagreement between lanes"
            );
            for (k, (a, mut b)) in actual.into_iter().zip(*want).enumerate() {
                if scratch < lanes || (removed > 0 && m + 1 == cases.len()) {
                    b = [RESOURCE, INVALID, INVALID, 0];
                }
                assert_eq!(
                    a[..3],
                    b[..3],
                    "mesh {m} phase {k} {lanes} lanes {scratch} words"
                );
                let score = f32::from_bits(a[3]);
                let reference = f32::from_bits(b[3]);
                if a[0] != SELECTED {
                    assert_eq!(a[3], 0);
                } else if k == 2 {
                    assert!(
                        (score - reference).abs() < 2e-6,
                        "{m} {score} vs {reference}"
                    );
                } else {
                    assert!(
                        (score / reference - 1.).abs() < 1e-5,
                        "{m} {score} vs {reference}"
                    );
                }
            }
        }
    }
}

#[path = "remesh_trial.rs"]
mod trial;

#[path = "remesh_motion.rs"]
mod motion;

#[path = "remeshing.rs"]
mod publication;
