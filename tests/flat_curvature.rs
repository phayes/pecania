//! Independent f64 triangle scatter and geometric identities.
#[cfg(feature = "workgroup-gpu")]
#[path = "../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
#[cfg(feature = "workgroup-gpu")]
#[path = "support/read_shader.rs"]
mod read_shader;

use mopmesh::workgroup::{
    Batch, CotangentWeight as Weight, Counts, CurvatureReport as Report, MeshInput,
    VertexCurvature as Row,
};
use std::{collections::BTreeMap, f64::consts::PI};
#[cfg(feature = "workgroup-gpu")]
use {
    app::{Kernel, finish, storage, take},
    mopmesh::workgroup::{HEADER_WORDS, VertexReport, gpu::Smoothing},
    workgroup::config::WorkgroupConfig,
};

type Point = [f32; 4];
type Tri = [u32; 3];

struct Mesh {
    points: Vec<Point>,
    triangles: Vec<Tri>,
}
impl Mesh {
    fn input(&self) -> MeshInput<'_> {
        MeshInput::new(self.points.len() as u32, &self.triangles).with_spare(Counts {
            vertices: 2,
            edges: 1,
            faces: 1,
        })
    }
    fn reference(&self) -> Reference {
        let mut vertices = vec![Value::default(); self.points.len()];
        let mut edges = BTreeMap::new();
        for &tri in &self.triangles {
            let vectors = tri.map(|v| self.points[v as usize].map(f64::from));
            let side = |i: usize, j: usize| {
                std::array::from_fn::<_, 3, _>(|k| vectors[j][k] - vectors[i][k])
            };
            let sides = [side(0, 1), side(1, 2), side(2, 0)];
            let span = sides.iter().flatten().map(|v| v.abs()).fold(0., f64::max);
            let longest = sides.map(|v| dot(v, v)).into_iter().fold(0., f64::max);
            let [u, v, _] = sides;
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let area2 = dot(cross, cross).sqrt();
            let thin = area2 < longest / 256.;
            let usable =
                (2f64.powi(-30)..=2f64.powi(30)).contains(&span) && area2 > longest / 4096.;
            for i in 0..3 {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                let a = tri[j].min(tri[k]);
                let b = tri[j].max(tri[k]);
                let edge = edges.entry([a, b]).or_insert_with(Edge::default);
                let value = &mut vertices[tri[i] as usize];
                edge.faces += 1;
                edge.thin |= thin;
                value.thin |= thin;
                if !usable {
                    value.undefined = true;
                    edge.undefined = true;
                    continue;
                }
                let u = side(i, j);
                let v = side(i, k);
                let cos = (dot(u, v) / (dot(u, u) * dot(v, v)).sqrt()).clamp(-1., 1.);
                value.angles += cos.acos();
                value.right_angles += u32::from(cos == 0.);
                value.area += area2 / 6.;
                edge.weight += 0.5 * dot(u, v) / area2;
            }
        }
        for (&[a, b], edge) in &edges {
            for (v, w) in [(a, b), (b, a)] {
                let value = &mut vertices[v as usize];
                value.valence += 1;
                value.boundary |= edge.faces == 1;
                for (k, s) in value.force.iter_mut().enumerate() {
                    *s += edge.weight
                        * (f64::from(self.points[v as usize][k])
                            - f64::from(self.points[w as usize][k]));
                }
            }
        }
        Reference { vertices, edges }
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
#[derive(Default)]
struct Edge {
    faces: u32,
    weight: f64,
    thin: bool,
    undefined: bool,
}
#[derive(Default, Clone)]
struct Value {
    area: f64,
    angles: f64,
    right_angles: u32,
    force: [f64; 3],
    valence: u32,
    boundary: bool,
    thin: bool,
    undefined: bool,
}
struct Reference {
    vertices: Vec<Value>,
    edges: BTreeMap<[u32; 2], Edge>,
}

fn p(x: f32, y: f32, z: f32) -> Point {
    [x, y, z, 17.]
}

fn octahedron(scale: f32, reverse: bool) -> Mesh {
    let points = [
        (1., 0., 0.),
        (0., 1., 0.),
        (-1., 0., 0.),
        (0., -1., 0.),
        (0., 0., 1.),
        (0., 0., -1.),
    ]
    .map(|(x, y, z)| p(x * scale, y * scale, z * scale))
    .to_vec();
    let mut triangles = (0..4)
        .flat_map(|i| {
            let j = (i + 1) % 4;
            [[4, i, j], [5, j, i]]
        })
        .collect::<Vec<_>>();
    if reverse {
        for t in &mut triangles {
            t.reverse();
        }
    }
    Mesh { points, triangles }
}

fn fan(n: u32, amplitude: f32) -> Mesh {
    let mut points = vec![p(0., 0., 0.)];
    let mut triangles = vec![];
    for i in 0..n {
        let t = 2. * PI * f64::from(i) / f64::from(n);
        points.push(p(
            t.cos() as f32,
            t.sin() as f32,
            if i % 2 == 0 { amplitude } else { -amplitude },
        ));
        triangles.push([0, i + 1, (i + 1) % n + 1]);
    }
    Mesh { points, triangles }
}

fn cases() -> Vec<Mesh> {
    let mut meshes = vec![
        Mesh {
            points: vec![
                p(0.25, 0., 0.),
                p(1., 1., 0.),
                p(-1., 1., 0.),
                p(-1., -1., 0.),
                p(1., -1., 0.),
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
        },
        octahedron(1., false),
        octahedron(1., true),
        octahedron(8., true),
        octahedron(2f32.powi(-30), false),
        octahedron(2f32.powi(30), true),
        fan(131, 0.),
        fan(132, 0.25),
        Mesh {
            points: vec![],
            triangles: vec![],
        },
        Mesh {
            points: vec![p(0., 0., 0.); 67],
            triangles: vec![],
        },
        // Right angle, one collinear neighbor, a separate obtuse triangle and an isolated vertex.
        Mesh {
            points: vec![
                p(0., 0., 0.),
                p(1., 0., 0.),
                p(0., 1., 0.),
                p(0.5, 0., 0.),
                p(0., 0., 0.),
                p(4., 0., 0.),
                p(1., 1., 0.),
                p(0., 0., 0.),
            ],
            triangles: vec![[0, 1, 2], [1, 0, 3], [4, 5, 6]],
        },
        Mesh {
            points: vec![p(0., 0., 0.), p(1., 0., 0.), p(0., 1., 0.)],
            triangles: vec![[0, 1, 2], [1, 0, 2]],
        },
    ];
    for h in [0., 1. / 8192., 1. / 4096., 1. / 2048.] {
        meshes.push(Mesh {
            points: vec![p(0., 0., 0.), p(1., 0., 0.), p(0.5, h, 0.)],
            triangles: vec![[0, 1, 2]],
        });
    }
    meshes.push(octahedron(2f32.powi(-31), true));
    meshes.push(octahedron(2f32.powi(31), false));
    // Both opposite angles are obtuse. The interior edge weight is negative.
    let obtuse = Mesh {
        points: vec![
            p(-1., 0., 0.),
            p(1., 0., 0.),
            p(0., 0.5, 0.),
            p(0., -0.25, 0.125),
        ],
        triangles: vec![[0, 1, 2], [1, 0, 3]],
    };
    assert!(obtuse.reference().edges[&[0, 1]].weight < 0.);
    meshes.push(obtuse);
    let mut irregular = octahedron(1., false);
    irregular.points[0] = p(1.35, -0.25, 0.125);
    irregular.points[2] = p(-1.1, 0.125, -0.5);
    irregular.points[4] = p(0.375, 0.15, 1.75);
    for q in &mut irregular.points {
        q[0] += 32.;
        q[1] -= 16.;
        q[2] += 8.;
    }
    meshes.push(irregular);
    // Thin triangle in a tilted plane. Its cross product subtracts
    // nearly equal products, even after choosing the two shorter edges.
    let h = 1. / 2048.;
    meshes.push(Mesh {
        points: vec![
            p(0., 0., 0.),
            p(0.6, 0.64, 0.48),
            p(0.3 - 0.8 * h, 0.32 + 0.48 * h, 0.24 + 0.36 * h),
        ],
        triangles: vec![[0, 1, 2]],
    });
    let mut offset = fan(7, 0.);
    offset.points[0] = p(-0.125, 0.25, 0.);
    meshes.push(offset);
    // Exact quarter turns must cancel before division by a tiny area.
    let r = 2f32.powi(-30);
    let cross = vec![
        p(0., 0., 0.),
        p(r, 0., 0.),
        p(0., r, 0.),
        p(-r, 0., 0.),
        p(0., -r, 0.),
    ];
    meshes.push(Mesh {
        points: cross[..4].to_vec(),
        triangles: vec![[0, 1, 2], [0, 2, 3]],
    });
    meshes.push(Mesh {
        points: cross,
        triangles: vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
    });
    meshes
}

#[test]
fn discrete_integrals_and_sphere_scale() {
    let meshes = cases();
    let batch = Batch::build(&meshes.iter().map(Mesh::input).collect::<Vec<_>>()).unwrap();
    for (m, mesh) in meshes.iter().enumerate() {
        let reference = mesh.reference();
        if reference.vertices.iter().any(|v| v.undefined) {
            continue;
        }
        let topology = batch.mesh(m).unwrap().surface_topology().unwrap();
        let integrated: f64 = reference
            .vertices
            .iter()
            .filter(|v| v.valence != 0)
            .map(|v| (if v.boundary { PI } else { 2. * PI }) - v.angles)
            .sum();
        let chi = topology.summary().euler_characteristic() as f64;
        assert!((integrated - 2. * PI * chi).abs() < 1e-8, "mesh {m}");
        assert_eq!(
            reference.edges.len(),
            topology.summary().counts.edges as usize
        );
    }
    for (m, radius) in [(1, 1.), (2, 1.), (3, 8.)] {
        let r = meshes[m].reference();
        for v in r.vertices {
            let h = dot(v.force, v.force).sqrt() / (2. * v.area);
            assert!((h * radius - 1.).abs() < 1e-12);
        }
    }
}

#[test]
fn row_and_report_decoders_accept_complete_slots() {
    let bytes = |words: &[u32]| {
        words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let one = 1f32.to_bits();
    for (raw, expected) in [
        ([one, 1], Weight::Boundary(1.)),
        ([0, 2], Weight::Interior(0.)),
        ([0, 3], Weight::Undefined),
    ] {
        assert_eq!(Weight::from_bytes(&bytes(&raw)), Some(expected));
    }
    for (raw, expected) in [
        (
            [one, 0, 0, one, one, one, 1, 4],
            Row::Interior {
                mean_normal: [1., 0., 0.],
                area: 1.,
                angle_defect: 1.,
                gaussian: 1.,
                valence: 4,
            },
        ),
        (
            [0, 0, 0, one, one, 0, 2, 2],
            Row::Boundary {
                area: 1.,
                turn: 1.,
                valence: 2,
            },
        ),
        ([0, 0, 0, 0, 0, 0, 3, 0], Row::Isolated),
        ([0, 0, 0, 0, 0, 0, 4, 3], Row::Undefined { valence: 3 }),
    ] {
        assert_eq!(Row::from_bytes(&bytes(&raw)), Some(expected));
    }
    for (raw, expected) in [
        (
            [1, 0, 3, 1, 2, 0, 3, 1, 3, 3],
            Report::Ready {
                source: mopmesh::workgroup::PositionStamp {
                    revision: 0,
                    vertices: 3,
                    id: 1,
                    generation: 2,
                },
                edges: 3,
                faces: 1,
                undefined_edges: 3,
                undefined_vertices: 3,
            },
        ),
        ([3, 0, 0, 0, 0, 0, 0, 0, 0, 0], Report::Refused),
        ([4, 0, 0, 0, 0, 0, 0, 0, 0, 0], Report::Stale),
        (
            [5, 0, 0, 0, 0, 4, 0, 0, 0, 0],
            Report::Incomplete { failed: 4 },
        ),
        ([6, 0, 0, 0, 0, 0, 0, 0, 0, 0], Report::InsufficientScratch),
    ] {
        assert_eq!(Report::from_bytes(&bytes(&raw)), Some(expected));
    }
}

#[test]
fn row_and_report_decoders_reject_missing_and_invalid_fields() {
    assert_eq!(Weight::from_bytes(&[0; 8]), None);
    assert_eq!(Weight::from_bytes(&[0; 7]), None);
    assert_eq!(Row::from_bytes(&[0; 32]), None);
    assert_eq!(Row::from_bytes(&[0; 31]), None);
    assert_eq!(Report::from_bytes(&[0; Report::BYTES]), None);
    for bad in [
        [1u32, 2, 3, 1, 1, 0, 3, 1, 4, 3],
        [1, 0, 3, 1, 1, 0, 3, 1, 1, 0],
        [1, 0, 3, 1, 1, 0, 3, 1, 1, 1],
        [1, 0, 3, 1, 1, 0, 3, 1, 3, 2],
        [1, 0, 4, 1, 1, 0, 5, 2, 4, 3],
        [1, 0, 4, 1, 1, 0, 5, 2, 3, 4],
        [1, 0, 3, 1, 1, 0, 4, 2, 0, 0],
        [1, 0, 3, 1, 1, 0, 3, 0, 0, 0],
        [1, 0, u32::MAX, 1, 1, 0, 3, 1, 0, 0],
        [5, 0, 0, 0, 0, 1, 0, 0, 1, 0],
        [6, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    ] {
        assert_eq!(Report::from_words(&bad), None);
    }
}

#[cfg(feature = "workgroup-gpu")]
fn check_vertex(got: Row, v: &Value) -> (f64, u32) {
    if v.valence == 0 {
        assert_eq!(got, Row::Isolated);
        return (0., 1);
    }
    if v.undefined {
        assert_eq!(got, Row::Undefined { valence: v.valence });
        return (0., 1);
    }
    let (area, angle, degree) = if v.boundary {
        let Row::Boundary {
            area,
            turn,
            valence,
        } = got
        else {
            panic!("expected boundary, got {got:?}")
        };
        if v.valence == 3 && v.right_angles == 2 {
            assert_eq!(turn, 0.);
        }
        (area, turn, valence)
    } else {
        let Row::Interior {
            area,
            angle_defect,
            valence,
            mean_normal,
            gaussian,
        } = got
        else {
            panic!("expected interior, got {got:?}")
        };
        for (value, force) in mean_normal.into_iter().zip(v.force) {
            let error = (f64::from(value) - force / (2. * v.area)) * v.area.sqrt();
            assert!(
                error.abs() < 2e-4,
                "mean normal {value} vs {} scaled error {error}",
                force / (2. * v.area)
            );
        }
        if v.valence == 4 && v.right_angles == 4 {
            assert_eq!(gaussian, 0.);
            assert_eq!(angle_defect, 0.);
        }
        let k = f64::from(gaussian) * v.area;
        assert!(
            (k - (2. * PI - v.angles)).abs() < 5e-5 * (1. + k.abs()),
            "K*A = {k} vs {}",
            2. * PI - v.angles
        );
        (area, angle_defect, valence)
    };
    assert_eq!(degree, v.valence);
    assert!(
        (f64::from(area) / v.area - 1.).abs() < if v.thin { 2e-4 } else { 2e-5 },
        "area {area} vs {}",
        v.area
    );
    let expected = (if v.boundary { PI } else { 2. * PI }) - v.angles;
    assert!(
        (f64::from(angle) - expected).abs() < 5e-5 * (1. + expected.abs()),
        "angle {angle} vs {expected}"
    );
    (
        f64::from(angle),
        u32::from(v.boundary || expected.abs() >= 0.25),
    )
}

#[cfg(feature = "workgroup-gpu")]
#[test]
#[ignore = "requires a GPU adapter"]
fn signed_weights_angles_and_custom_locks_match_independent_triangles() {
    let (device, queue) = app::device();
    let module = read_shader::read_shader(&device, "workgroup_curvature");
    let meshes = cases();
    let n = meshes.len();
    let batch = Batch::build(&meshes.iter().map(Mesh::input).collect::<Vec<_>>()).unwrap();
    let rows = batch.layout().sizes().rows;
    let mut points = batch.layout().vertex_values([0f32; 4]).unwrap();
    for (m, mesh) in meshes.iter().enumerate() {
        for (i, &p) in mesh.points.iter().enumerate() {
            points.set(m, i as u32, p).unwrap();
        }
    }
    let gpu = batch.upload(&device).unwrap();
    let field = gpu
        .positions(&storage(&device, "source", points.as_slice()))
        .unwrap();
    let target = gpu
        .positions(&storage(&device, "destination", points.as_slice()))
        .unwrap();
    let mask = storage(
        &device,
        "curvature locks",
        &vec![0u32; rows.vertices as usize],
    );
    let movement = gpu
        .smooth(&field, &target, Smoothing::laplacian(1.).lock(&mask))
        .unwrap();
    let pass = gpu.curvature(&field).unwrap();
    let limit = storage(&device, "walk", &[u32::MAX]);
    let pad = 0xdeadbeefu32;
    let faces = storage(&device, "corner data", &vec![[pad; 4]; rows.faces as usize]);
    let mut read = pass.prepare_readback().unwrap();
    let record = || device.create_command_encoder(&Default::default());
    for (name, lanes) in [
        ("rust", 64),
        ("curvature", 1),
        ("curvature", 3),
        ("lock_bends", 64),
    ] {
        let mut encoder = record();
        let lock = name == "lock_bends";
        for buf in [pass.weights(), pass.vertices(), &mask, &faces] {
            queue.write_buffer(
                buf,
                0,
                bytemuck::cast_slice(&vec![pad; (buf.size() / 4) as usize]),
            );
        }
        field.mark_written(&mut encoder);
        encoder.clear_buffer(pass.reports(), 0, None);
        if name == "rust" {
            pass.encode(&mut encoder);
        } else {
            let kernel = Kernel::new(
                &device,
                &module,
                name,
                Some(WorkgroupConfig::linear(lanes).with_scratch_words(2 * lanes)),
            );
            let switch = if lock { (8, &mask) } else { (3, &limit) };
            kernel
                .bind(&[
                    (0, gpu.mesh()),
                    (1, field.values()),
                    (2, field.reports()),
                    switch,
                    (4, &faces),
                    (5, pass.weights()),
                    (6, pass.vertices()),
                    (7, pass.reports()),
                ])
                .encode(&mut encoder, n as u32);
        }
        if lock {
            movement.encode(&mut encoder);
        }
        read.encode(&mut encoder).unwrap();
        let data = finish(
            &device,
            &queue,
            encoder,
            &[
                field.reports(),
                pass.weights(),
                pass.vertices(),
                &faces,
                &mask,
                target.values(),
                target.reports(),
            ],
        );
        let reports = pollster::block_on(read.readback()).unwrap();
        let mut words = data.as_slice();
        let stamps = take::<[u32; 6]>(&mut words, n);
        let weights = take::<[u32; 2]>(&mut words, rows.edges as usize);
        let vertices = take::<[u32; 8]>(&mut words, rows.vertices as usize);
        let triangles = take::<[u32; 4]>(&mut words, rows.faces as usize);
        let locks = take::<u32>(&mut words, rows.vertices as usize);
        let moved = take::<Point>(&mut words, rows.vertices as usize);
        let published = take::<[u32; 6]>(&mut words, n);
        let mut moved_meshes = 0;
        for (m, mesh) in meshes.iter().enumerate() {
            let d = batch.layout().meshes()[m];
            let eb = d.edge_base as usize;
            let vb = d.vertex_base as usize;
            let fb = d.face_base as usize;
            let expected = mesh.reference();
            let report = reports[m];
            assert!(
                report.matches(VertexReport::from_words(&stamps[m]).unwrap()),
                "{name} mesh {m} {report:?}"
            );
            let Report::Ready {
                edges,
                faces,
                undefined_vertices,
                undefined_edges,
                ..
            } = report
            else {
                unreachable!()
            };
            assert_eq!((edges, faces), (d.edge_count, d.face_count));
            assert_eq!(
                undefined_edges as usize,
                expected.edges.values().filter(|e| e.undefined).count()
            );
            assert_eq!(
                undefined_vertices as usize,
                expected.vertices.iter().filter(|v| v.undefined).count()
            );
            for (i, &[a, b]) in batch.mesh(m).unwrap().edges().iter().enumerate() {
                let e = &expected.edges[&[a.min(b), a.max(b)]];
                let got = Weight::from_bytes(bytemuck::bytes_of(&weights[eb + i])).unwrap();
                if e.undefined {
                    assert_eq!(got, Weight::Undefined);
                    continue;
                }
                let w = match got {
                    Weight::Boundary(w) if e.faces == 1 => w,
                    Weight::Interior(w) if e.faces == 2 => w,
                    _ => panic!("edge {i} {got:?}"),
                };
                let tolerance = if e.thin { 2e-4 } else { 1e-5 };
                assert!(
                    (f64::from(w) - e.weight).abs() < tolerance * (1. + e.weight.abs()),
                    "mesh {m} edge {i} got {w} vs {}",
                    e.weight
                );
            }
            if lock {
                assert!(matches!(VertexReport::from_words(&published[m]),
                    Some(VertexReport::Positions(s)) if s.vertices == d.vertex_count));
                moved_meshes += usize::from(moved[vb..vb + mesh.points.len()] != mesh.points);
            }
            let mut integrated = 0.;
            for (v, expected) in expected.vertices.iter().enumerate() {
                let i = vb + v;
                let row = Row::from_bytes(bytemuck::bytes_of(&vertices[i]))
                    .unwrap_or_else(|| panic!("mesh {m} vertex {v} {:?}", vertices[i]));
                let (defect, frozen) = check_vertex(row, expected);
                integrated += defect;
                if lock {
                    assert_eq!(locks[i], frozen);
                    if frozen != 0 {
                        assert_eq!(moved[i], mesh.points[v]);
                    }
                }
            }
            if undefined_vertices == 0 {
                let chi = batch
                    .mesh(m)
                    .unwrap()
                    .surface_topology()
                    .unwrap()
                    .summary()
                    .euler_characteristic();
                assert!(
                    (integrated - 2. * PI * chi as f64).abs() < 5e-4,
                    "{name} mesh {m}, total {integrated}"
                );
            }
            assert_eq!(vertices[vb + d.vertex_count as usize], [pad; 8]);
            assert_eq!(weights[eb + d.edge_count as usize], [pad; 2]);
            assert_eq!(triangles[fb + d.face_count as usize], [pad; 4]);
            assert_eq!(locks[vb + d.vertex_count as usize], pad);
        }
        if lock {
            assert_eq!(moved[0], p(0., 0., 0.));
            assert!(moved_meshes >= 2);
        }
    }
}

#[cfg(feature = "workgroup-gpu")]
#[test]
#[ignore = "requires a GPU adapter"]
fn batch_without_faces_still_publishes_isolated_rows() {
    let (device, queue) = app::device();
    let batch = Batch::build(&[MeshInput::new(0, &[]), MeshInput::new(1, &[])]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let field = gpu
        .positions(&storage(&device, "source", &[p(0., 0., 0.)]))
        .unwrap();
    let pass = gpu.curvature(&field).unwrap();
    let mut encoder = device.create_command_encoder(&Default::default());
    field.mark_written(&mut encoder);
    pass.encode(&mut encoder);
    let data = finish(&device, &queue, encoder, &[pass.vertices(), pass.reports()]);
    assert_eq!(
        Row::from_bytes(bytemuck::cast_slice(&data[..8])),
        Some(Row::Isolated)
    );
    assert_eq!(data.len(), 8 + 2 * Report::WORDS);
    for (m, words) in data[8..]
        .as_chunks::<{ Report::WORDS }>()
        .0
        .iter()
        .enumerate()
    {
        assert!(matches!(Report::from_words(words), Some(Report::Ready {
            source, edges:0, faces:0, undefined_edges:0, undefined_vertices:0,
        }) if source.vertices == m as u32));
    }
}

#[cfg(feature = "workgroup-gpu")]
#[test]
#[ignore = "requires a GPU adapter"]
fn stale_sources_short_bindings_and_walk_limits_are_mesh_local() {
    let (device, queue) = app::device();
    let module = read_shader::read_shader(&device, "workgroup_curvature");
    let meshes = cases();
    let batch = Batch::build(&[meshes[1].input(), MeshInput::new(3, &[[0, 1, 2]])]).unwrap();
    let gpu = batch.upload(&device).unwrap();
    let mut points = meshes[1].points.clone();
    points.extend([p(0., 0., 0.); 2]);
    points.extend([p(0., 0., 0.), p(1., 0., 0.), p(0., 1., 0.)]);
    let source = gpu.positions(&storage(&device, "source", &points)).unwrap();
    let pass = gpu.curvature(&source).unwrap();
    let limited = gpu.curvature_with_limit(&source, 3).unwrap();
    let rows = batch.layout().sizes().rows;
    let record = || device.create_command_encoder(&Default::default());
    let valid = storage(&device, "visible", &[0u32; 2]);
    let config = |s| Some(WorkgroupConfig::linear(3).with_scratch_words(s));
    let inspect = |mut encoder: mopmesh::wgpu::CommandEncoder,
                   reports: &mopmesh::wgpu::Buffer,
                   wanted: [u32; 2]| {
        Kernel::new(&device, &module, "check_current", config(6))
            .bind(&[
                (0, gpu.mesh()),
                (2, source.reports()),
                (7, reports),
                (8, &valid),
            ])
            .encode(&mut encoder, 2u32);
        let data = finish(&device, &queue, encoder, &[&valid, reports]);
        assert_eq!(data[..2], wanted);
        data[2..]
            .as_chunks::<{ Report::WORDS }>()
            .0
            .iter()
            .map(|r| Report::from_words(r).unwrap())
            .collect::<Vec<_>>()
    };
    let mut encoder = record();
    pass.encode(&mut encoder);
    assert_eq!(inspect(encoder, pass.reports(), [0, 0]), [Report::Stale; 2]);
    let mut encoder = record();
    source.mark_written(&mut encoder);
    pass.encode(&mut encoder);
    let ready = inspect(encoder, pass.reports(), [1, 1]);
    let mut encoder = record();
    limited.encode(&mut encoder);
    assert_eq!(
        inspect(encoder, limited.reports(), [0, 1]),
        [Report::Incomplete { failed: 6 }, ready[1]]
    );
    let limit = storage(&device, "limit", &[u32::MAX]);
    let corners = storage(&device, "corners", &vec![[0u32; 4]; rows.faces as usize]);
    let short_faces = storage(
        &device,
        "short faces",
        &vec![[0u32; 4]; rows.faces as usize - 1],
    );
    let short_edges = storage(
        &device,
        "short weights",
        &vec![[0u32; 2]; rows.edges as usize - 1],
    );
    let short_rows = storage(
        &device,
        "short rows",
        &vec![[0u32; 8]; rows.vertices as usize - 1],
    );
    let full = pass.weights();
    let values = pass.vertices();
    for (scratch, faces, weights, vertices) in [
        (6, &short_faces, full, values),
        (6, &corners, &short_edges, values),
        (6, &corners, full, &short_rows),
        (5, &corners, full, values),
        (6, &corners, full, values),
    ] {
        let mut encoder = record();
        Kernel::new(&device, &module, "curvature", config(scratch))
            .bind(&[
                (0, gpu.mesh()),
                (1, source.values()),
                (2, source.reports()),
                (3, &limit),
                (4, faces),
                (5, weights),
                (6, vertices),
                (7, pass.reports()),
            ])
            .encode(&mut encoder, 2u32);
        let (current, expected) = if scratch < 6 {
            ([0, 0], [Report::InsufficientScratch; 2])
        } else if faces != &corners || weights != full || vertices != values {
            ([1, 0], [ready[0], Report::Refused])
        } else {
            ([1, 1], [ready[0], ready[1]])
        };
        assert_eq!(inspect(encoder, pass.reports(), current), expected);
    }
    let mut encoder = record();
    source.mark_written(&mut encoder);
    assert_eq!(inspect(encoder, pass.reports(), [0, 0]), ready);
    let mut encoder = record();
    pass.encode(&mut encoder);
    let second = inspect(encoder, pass.reports(), [1, 1]);
    assert_ne!(second, ready);
    queue.write_buffer(
        gpu.mesh(),
        4 * (HEADER_WORDS + 12) as u64,
        &1u32.to_le_bytes(),
    );
    assert_eq!(inspect(record(), pass.reports(), [0, 1]), second);
    let mut encoder = record();
    pass.encode(&mut encoder);
    assert_eq!(
        inspect(encoder, pass.reports(), [0, 1]),
        [Report::Stale, second[1]]
    );
    let mut encoder = record();
    source.mark_written(&mut encoder);
    pass.encode(&mut encoder);
    let third = inspect(encoder, pass.reports(), [1, 1]);
    assert!(matches!(third[0],Report::Ready{source,..} if source.revision==1));
}
