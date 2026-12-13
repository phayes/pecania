//! Exercise one greedy winner per workgroup and round. A single submission
//! includes strict validation at both ends, diagnostics and all edits.
use super::{
    asymmetric,
    decimate::{Face, Stop, Surface},
    folded, seamed, sphere,
};
use mopmesh::{
    wgpu,
    workgroup::{
        Batch, Counts, INVALID, MeshInput, ValidationReport, ValidationRules,
        gpu::{GpuBatch, Validator},
    },
};
use std::collections::{BTreeMap, BTreeSet};
use workgroup::config::WorkgroupConfig;
#[path = "../../examples/support/workgroup.rs"]
#[allow(dead_code)]
mod app;
use app::{Kernel, storage, take};

const PAD: u32 = 0xdeadbeef;
const BAD_INPUT: u32 = 5;
const RESOURCE: u32 = 6;
const STALE: u32 = 7;

struct Case {
    s: Surface,
    goal: u32,
    limit: u32,
    weight: f32,
    refusal: Option<u32>,
}

impl Case {
    fn new(s: Surface, goal: u32, limit: u32, weight: f32) -> Self {
        Self {
            s,
            goal,
            limit,
            weight,
            refusal: None,
        }
    }

    fn refuse(mut self, code: u32) -> Self {
        self.refusal = Some(code);
        self
    }
}

fn fixtures() -> Vec<Case> {
    let mut pinned = sphere();
    for v in &mut pinned.vertices {
        v.pinned = true;
    }
    let mut planar = folded();
    for v in &mut planar.vertices {
        v.position[2] = 0.;
    }
    let seam = |material| {
        let mut s = seamed(material);
        for (i, v) in s.vertices.iter_mut().enumerate() {
            v.scalar = (i * i + i) as f32;
        }
        s.vertices[16].pinned = true;
        s
    };
    let mut flat = sphere();
    flat.vertices[1].position = flat.vertices[2].position;
    let mut uv = sphere();
    uv.faces.get_mut(&2).unwrap().uv[1][0] = f32::INFINITY;
    let mut turn = Surface::new(
        &[
            [0., 0., 0.],
            [1., 1., 1.],
            [0., 1., 0.],
            [-1., 1., 0.],
            [-1., -1., 0.],
            [1., -1., 0.],
        ],
        &[[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 1]],
    );
    for v in &mut turn.vertices[2..] {
        v.scalar = 1.;
    }
    turn.vertices[2].scalar = 0.5;
    vec![
        Case::new(asymmetric(), 5, 5, 0.),
        Case::new(asymmetric(), 0, 5, 0.),
        Case::new(asymmetric(), 6, 1, 1.),
        Case::new(asymmetric(), 5, 1, 0.),
        Case::new(pinned, 0, 1, 0.),
        Case::new(sphere(), 8, 0, 0.),
        Case::new(sphere(), 5, 0, 0.),
        Case::new(planar, 0, 20, 0.),
        Case::new(seam(false), 0, 20, 0.0078125),
        Case::new(seam(true), 35, 10, 0.0078125),
        Case::new(turn, 3, 1, 100.),
        Case::new(Surface::new(&[[0.; 3]], &[]), 0, 0, 0.),
        Case::new(flat, 8, 0, 0.).refuse(BAD_INPUT),
        Case::new(uv, 0, 2, 0.).refuse(BAD_INPUT),
        Case::new(sphere(), 0, 3, -1.).refuse(BAD_INPUT),
        Case::new(sphere(), 0, 3, 0.).refuse(STALE),
        // The final mesh's history allocation is one row short.
        Case::new(sphere(), 0, 3, 0.).refuse(RESOURCE),
    ]
}

fn compare_cost(bits: u32, expected: f64) {
    let got = f64::from(f32::from_bits(bits));
    assert!(
        (got - expected).abs() <= 1e-5 * (1. + expected),
        "{got} vs {expected}"
    );
}

#[test]
#[ignore = "requires a GPU adapter"]
fn greedy_winners_match_reference_across_compaction_and_mixed_stops() {
    let cases = fixtures();
    let triangles: Vec<Vec<_>> = cases
        .iter()
        .map(|c| c.s.faces.values().map(|f| f.tri).collect())
        .collect();
    let inputs: Vec<_> = cases
        .iter()
        .zip(&triangles)
        .map(|(c, t)| {
            MeshInput::new(c.s.vertices.len() as u32, t).with_spare(Counts {
                vertices: 1,
                edges: 2,
                faces: 1,
            })
        })
        .collect();
    let batch = Batch::build(&inputs).unwrap();
    let sizes = batch.layout().sizes();
    let n = sizes.rows.vertices as usize;
    let mut points = vec![[PAD; 8]; n];
    let mut faces = vec![[PAD; 8]; sizes.rows.faces as usize];
    let mut controls = vec![];
    for (c, d) in cases.iter().zip(batch.layout().meshes()) {
        for (v, p) in c.s.vertices.iter().enumerate() {
            let row = &mut points[d.vertex_base as usize + v];
            row[..3].copy_from_slice(&p.position.map(f32::to_bits));
            row[3] = p.scalar.to_bits();
            row[4] = u32::from(p.pinned);
        }
        for (&id, f) in &c.s.faces {
            let row = &mut faces[(d.face_base + id) as usize];
            for (dst, &src) in row.iter_mut().zip(f.uv.iter().flatten()) {
                *dst = src.to_bits();
            }
            row[6] = f.material;
            row[7] = id;
        }
        controls.push([
            c.goal,
            c.limit,
            c.weight.to_bits(),
            u32::from(c.refusal == Some(STALE)),
            PAD,
            PAD,
            PAD,
            PAD,
        ]);
    }
    let (device, queue) = app::device();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("greedy control"),
        source: wgpu::ShaderSource::Wgsl(
            app::shader_from(
                concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
                "flat_greedy",
            )
            .into(),
        ),
    });
    let input = storage(&device, "points", &points);
    let groups = cases.len() as u32;
    let limit = cases.iter().map(|c| c.limit).max().unwrap();
    let ne = sizes.rows.edges as usize;
    for (lanes, scratch, late_short) in [
        (1, 1, false),
        (3, 3, false),
        (64, 64, false),
        (3, 2, false),
        (3, 3, true),
    ] {
        let gpu = GpuBatch::upload(&device, &batch).unwrap();
        let strict = Validator::with_rules(&device, lanes, ValidationRules::simplicial()).unwrap();
        let check = strict.for_batch(&gpu).unwrap();
        let attrs = storage(&device, "material and corners", &faces);
        let state = storage(&device, "clusters", &vec![[PAD; 24]; n]);
        let jobs = storage(&device, "jobs", &controls);
        let history = storage(&device, "history", &vec![[PAD; 4]; n - 1]);
        let proposals = storage(&device, "offers", &vec![[PAD; 4]; ne]);
        let kernel = |name| {
            Kernel::new(
                &device,
                &module,
                name,
                Some(WorkgroupConfig::linear(lanes).with_scratch_words(scratch)),
            )
        };
        let init = kernel("initialize").bind(&[
            (0, gpu.mesh()),
            (1, gpu.claims()),
            (2, &input),
            (3, &attrs),
            (4, &state),
            (5, &jobs),
            (6, check.reports()),
            (7, &history),
        ]);
        let inspect =
            kernel("inspect").bind(&[(0, gpu.mesh()), (4, &state), (5, &jobs), (7, &proposals)]);
        let edit_buffers = [
            (0, gpu.mesh()),
            (1, gpu.claims()),
            (3, &attrs),
            (4, &state),
            (5, &jobs),
            (7, &history),
        ];
        let step = kernel("step").bind(&edit_buffers);
        let short_step = late_short.then(|| {
            Kernel::new(
                &device,
                &module,
                "step",
                Some(WorkgroupConfig::linear(lanes).with_scratch_words(lanes - 1)),
            )
            .bind(&edit_buffers)
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        check.encode(&mut encoder);
        init.encode(&mut encoder, groups);
        inspect.encode(&mut encoder, groups);
        for round in 0..limit {
            // Fail only the second round. Later healthy dispatches must
            // leave completed and refused jobs alone.
            let pass = if round == 1 {
                short_step.as_ref().unwrap_or(&step)
            } else {
                &step
            };
            pass.encode(&mut encoder, groups);
        }
        check.encode(&mut encoder);
        let data = app::finish(
            &device,
            &queue,
            encoder,
            &[
                gpu.mesh(),
                &attrs,
                &state,
                &jobs,
                &history,
                &proposals,
                check.reports(),
            ],
        );
        let mut words = data.as_slice();
        let out = Batch::from_words(take(&mut words, batch.words().len())).unwrap();
        let rows = take::<[u32; 8]>(&mut words, faces.len());
        let states = take::<[u32; 24]>(&mut words, n);
        let reports = take::<[u32; 8]>(&mut words, cases.len());
        let log = take::<[u32; 4]>(&mut words, n - 1);
        let bids = take::<[u32; 4]>(&mut words, ne);
        for slot in take::<[u32; ValidationReport::WORDS]>(&mut words, cases.len()) {
            assert!(ValidationReport::from_words(&slot).unwrap().valid());
        }
        assert!(words.is_empty());
        ValidationRules::simplicial()
            .validate_packed(out.words(), sizes.claim_words, sizes.edit_words, &[])
            .unwrap();
        let mut offers = 0;
        let mut edits = 0;
        for (m, c) in cases.iter().enumerate() {
            let initial = &batch.layout().meshes()[m];
            let d = &out.layout().meshes()[m];
            let vb = d.vertex_base as usize;
            let fb = d.face_base as usize;
            let eb = d.edge_base as usize;
            let job = reports[m];
            assert_eq!(&job[..3], &controls[m][..3]);
            assert_eq!(job[6], d.face_count);
            assert_eq!(job[7], PAD);
            assert_eq!(rows[fb + initial.face_count as usize], [PAD; 8]);
            assert_eq!(states[vb + initial.vertex_count as usize], [PAD; 24]);
            assert_eq!(bids[eb + initial.edge_count as usize], [PAD; 4]);
            let unused = vb + job[5] as usize..vb + initial.vertex_count as usize;
            assert!(log[unused].iter().all(|&r| r == [PAD; 4]));
            let refusal = if scratch < lanes {
                Some(RESOURCE)
            } else {
                c.refusal
            };
            if let Some(code) = refusal {
                assert_eq!(job[4], code, "mesh {m}, {lanes} lanes");
                assert_eq!(job[5], 0);
                assert_eq!(d, initial);
                assert!(
                    bids[eb..eb + d.edge_count as usize]
                        .iter()
                        .all(|&b| b == [PAD; 4])
                );
                let fr = fb..fb + d.face_count as usize;
                assert_eq!(rows[fr.clone()], faces[fr]);
                assert_eq!(out.mesh(m).unwrap().edges(), batch.mesh(m).unwrap().edges());
                for f in 0..d.face_count {
                    assert_eq!(
                        out.mesh(m).unwrap().face_vertices(f).unwrap(),
                        triangles[m][f as usize]
                    );
                }
                continue;
            }
            let allowed = c.s.first_offers(c.weight);
            for (e, &[a, b]) in batch.mesh(m).unwrap().edges().iter().enumerate() {
                let [x, y, left, right] = bids[eb + e];
                assert_eq!([a, b], [x, y]);
                for (remove, keep, price) in [(b, a, left), (a, b, right)] {
                    if let Some(offer) = allowed
                        .iter()
                        .find(|o| (o.remove, o.keep) == (remove, keep))
                    {
                        compare_cost(price, offer.cost);
                    } else {
                        assert_eq!(price, INVALID, "{m}: {remove}→{keep}");
                    }
                    offers += 1;
                }
            }
            let allowed_steps = if late_short { c.limit.min(1) } else { c.limit };
            let expected =
                c.s.simplify(c.goal as usize, allowed_steps as usize, c.weight)
                    .unwrap();
            let status = match expected.stop {
                Stop::Budget if late_short && c.limit > 1 => RESOURCE,
                Stop::Reached => 2,
                Stop::Constrained => 3,
                Stop::Budget => 4,
            };
            assert_eq!(job[4], status, "mesh {m}, {lanes} lanes");
            assert_eq!(job[5] as usize, expected.edits.len(), "mesh {m}");
            assert_eq!(job[3], job[5]);
            assert_eq!(job[3], d.revision);
            assert_eq!(d.face_count as usize, expected.faces.len());
            for (i, edit) in expected.edits.iter().enumerate() {
                let [remove, keep, cost, rev] = log[vb + i];
                assert_eq!(
                    (remove, keep),
                    (edit.remove, edit.keep),
                    "mesh {m}, step {i}"
                );
                compare_cost(cost, edit.cost);
                assert_eq!(rev, i as u32 + 1);
                edits += 1;
            }
            let live = &states[vb..vb + d.vertex_count as usize];
            // Count original vertex and plane samples independently.
            // A last edit into the tail can look correct even if the
            // merged cluster was lost when that row moved.
            let mut members = vec![[0u32; 2]; c.s.vertices.len()];
            for &id in &expected.owner {
                members[id as usize][0] += 1;
            }
            for &v in triangles[m].iter().flatten() {
                members[expected.owner[v as usize] as usize][1] += 1;
            }
            let mut ids = BTreeSet::new();
            for row in live {
                let id = row[20];
                assert!(ids.insert(id));
                assert_eq!(&row[..4], &points[vb + id as usize][..4]);
                assert_eq!(
                    row[16..18],
                    members[id as usize],
                    "mesh {m}, original ID {id}"
                );
                assert_eq!(row[21] & 1, points[vb + id as usize][4]);
            }
            assert_eq!(ids, expected.owner.iter().copied().collect());
            let mut actual = BTreeMap::new();
            for f in 0..d.face_count {
                let row = rows[fb + f as usize];
                let tri = out
                    .mesh(m)
                    .unwrap()
                    .face_vertices(f)
                    .unwrap()
                    .map(|v| live[v as usize][20]);
                let uv = std::array::from_fn(|i| {
                    [f32::from_bits(row[2 * i]), f32::from_bits(row[2 * i + 1])]
                });
                assert!(
                    actual
                        .insert(
                            row[7],
                            Face {
                                tri,
                                uv,
                                material: row[6]
                            }
                        )
                        .is_none()
                );
            }
            assert_eq!(actual, expected.faces, "mesh {m}");
        }
        eprintln!(
            "{lanes} lanes, {scratch} scratch words, late refusal {late_short}, {offers} directed offers, {edits} edits"
        );
    }
}
