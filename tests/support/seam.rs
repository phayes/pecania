//! Compare exact subdivision with a known, complete crossing loop.
//! Compare producer and traversal separately on identical inputs.
use super::{Lab, Op, S, Shape, app, benchmark, device, sat, wgpu};
use crate::trials::volume;
use mopmesh::workgroup::{
    Batch, BooleanReport, ClassificationReport, PairJob, RefinementReport, RefinementStatus as R,
    gpu::{BooleanAttributes, BooleanCleanup, CleanupReport, Runtime, SeamReport, SeamStatus},
};
use workgroup::config::WorkgroupConfig;

#[path = "seam/adaptive.rs"]
mod adaptive;
#[path = "seam/audit.rs"]
mod audit;
#[path = "seam/batch.rs"]
mod batch;
#[path = "seam/cleanup.rs"]
mod cleanup;
#[path = "seam/early.rs"]
mod early;
#[path = "seam/edit.rs"]
mod edit;
#[path = "seam/fixture.rs"]
mod fixture;
#[path = "seam/fragment.rs"]
mod fragment;
#[path = "seam/rounds.rs"]
mod rounds;
#[path = "seam/trials.rs"]
mod trials;
#[path = "seam/whole.rs"]
mod whole;
pub(super) use fixture::make;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders");
const INVALID: u32 = u32::MAX;

struct Experiment {
    lab: Lab,
    splice: app::Kernel,
    verify: app::Kernel,
}

#[derive(Clone, Copy)]
enum Mode<'a> {
    Exact,
    Loops(&'a rounds::Loops, BooleanCleanup),
    Indexed,
    Matched(&'a [u32]),
    Early(f32, BooleanCleanup, Option<&'a [BooleanAttributes]>),
    Whole(f32, BooleanCleanup, Option<&'a [BooleanAttributes]>),
    Clean(BooleanCleanup, Option<&'a [BooleanAttributes]>),
}

struct ResultMesh {
    rounds: u32,
    seam: Option<SeamReport>,
    residual: Option<(mopmesh::workgroup::PairReport, RefinementReport)>,
    split: RefinementReport,
    labels: ClassificationReport,
    reports: Vec<BooleanReport>,
    output: Vec<Shape>,
    volumes: Vec<f64>,
    auxiliary: Vec<u32>,
    edits: Vec<CleanupReport>,
    donors: Vec<u32>,
}

impl ResultMesh {
    fn valid(&self) -> bool {
        self.reports.iter().all(|r| r.status == S::Valid)
    }

    fn same(&self, other: &Self) {
        assert!(
            self.valid() && other.valid(),
            "{:?} {:?}",
            self.split,
            other.split
        );
        assert_eq!(self.split, other.split);
        assert_eq!(self.labels, other.labels);
        assert_eq!(self.reports, other.reports);
        assert_eq!(self.volumes, other.volumes);
        assert!(
            self.auxiliary == other.auxiliary,
            "split, links, labels, sides or provenance"
        );
        for (a, b) in self.output.iter().zip(&other.output) {
            assert_eq!(a.faces, b.faces);
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(&a.xyz),
                bytemuck::cast_slice::<_, u32>(&b.xyz)
            );
        }
    }
}

impl Experiment {
    fn new() -> Self {
        let (d, q) = device();
        // Require the production verifier's 256-lane path (Stage::kernel).
        // The comparison kernels use the same widths and scratch lengths.
        let limits = d.limits();
        assert_eq!(mopmesh::workgroup::gpu::DEFAULT_LANES, 64);
        assert!(limits.max_compute_workgroup_size_x >= 256);
        assert!(limits.max_compute_invocations_per_workgroup >= 256);
        assert!(limits.max_compute_workgroup_storage_size >= 32 + 4 * 256);
        let kernel = |code: String, name: &str, lanes| {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            });
            let config = WorkgroupConfig::linear(lanes).with_scratch_words(lanes);
            app::Kernel::new(&d, &module, name, Some(config))
        };
        let verify = kernel(
            super::variants(
                concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
                "kernels::prepared_verify",
                &[
                    "indexed_verify",
                    "bench_legacy_index_budget",
                    "bench_directed_contact",
                ],
            ),
            "prepared_verify",
            256,
        );
        let splice = kernel(
            app::shader_from(ROOT, "seam_split"),
            "prepared_corefine",
            64,
        );
        Self {
            lab: Lab {
                runtime: Runtime::new(&d),
                d,
                q,
            },
            splice,
            verify,
        }
    }

    fn run(
        &self,
        inputs: &[Shape; 2],
        op: Op,
        capacity: u32,
        mode: Mode,
        audit: bool,
    ) -> ResultMesh {
        let lab = &self.lab;
        let src = lab.operands(inputs, &[(0, 1)], 4096);
        let mut e = lab.d.create_command_encoder(&Default::default());
        src.positions.mark_written(&mut e);
        src.solid.encode_capture(&mut e);
        src.solid.encode_validation(&mut e);
        let jobs = app::storage(&lab.d, "pair", &PairJob::new(0, 1, 1, 1).words());
        // Reserve the same downstream storage. A weld needs no candidate
        // array, so leave the unused intersection handle at minimum capacity.
        let candidates = if matches!(mode, Mode::Matched(_)) {
            1
        } else {
            4096
        };
        let cuts = src.solid.intersections(&jobs, 1, candidates).unwrap();
        let early;
        let split;
        let classified;
        let mut mixed = None;
        let mut proposal = None;
        let (pair, refinement, diagnostics) = if let Mode::Loops(loops, policy) = mode {
            early = cuts
                .match_seams(src.slots, rounds::SNAP, policy, None)
                .unwrap();
            let other = src.solid.intersections(&jobs, 1, candidates).unwrap();
            split = other.corefine(src.slots).unwrap();
            let pair = early.benchmark_loops(&mut e, |e, buffers| {
                loops.encode(e, buffers, &other, &split);
            });
            mixed = Some((other.reports().clone(), split.reports().clone()));
            (pair, early.fallback_reports(), Some(early.reports()))
        } else if let Mode::Early(distance, options, data) | Mode::Whole(distance, options, data) =
            mode
        {
            early = cuts
                .match_seams(src.slots, distance, options, data)
                .unwrap();
            if matches!(mode, Mode::Whole(..)) {
                proposal = Some(early.benchmark_proposal());
            }
            (
                early.encode(&mut e),
                early.fallback_reports(),
                Some(early.reports()),
            )
        } else {
            split = cuts.corefine(src.slots).unwrap();
            let surface = src.solid.surface();
            if !matches!(mode, Mode::Matched(_)) {
                cuts.encode(&mut e);
            }
            if matches!(mode, Mode::Exact | Mode::Clean(..)) {
                split.encode(&mut e);
            } else {
                let scratch;
                let prior = if let Mode::Matched(mapping) = mode {
                    scratch = app::storage(&lab.d, "weld prior", &[0u32; 16]);
                    let seam = app::storage(&lab.d, "known seam", mapping);
                    let pass = self.splice.bind(&[
                        (0, surface.descriptors()),
                        (1, surface.triangles()),
                        (2, surface.features().unwrap()),
                        (3, src.solid.reports()),
                        (4, &seam),
                        (5, split.faces()),
                        (6, &scratch),
                    ]);
                    pass.dispatch(&mut benchmark::pass(&mut e, "prepared_corefine"), 1);
                    &scratch
                } else {
                    split.benchmark_split(&mut e)
                };
                let pass = self.verify.bind(&[
                    (0, surface.descriptors()),
                    (1, prior),
                    (2, split.faces()),
                    (3, split.links()),
                    (4, surface.nodes()),
                    (5, surface.triangles()),
                    (6, split.reports()),
                ]);
                pass.dispatch(&mut benchmark::pass(&mut e, "prepared_verify"), 1);
            }
            classified = split.classify().unwrap();
            classified.encode(&mut e);
            (&classified, split.reports(), None)
        };
        let out = match mode {
            Mode::Clean(options, data) => pair.construct_with_cleanup(op, capacity, options, data),
            _ => pair.construct(op, capacity),
        }
        .unwrap()
        .encode(&mut e)
        .prepare_geometry()
        .unwrap()
        .validate_solid()
        .unwrap()
        .encode(&mut e);
        let mut buffers = vec![
            refinement,
            pair.reports(),
            out.reports(),
            out.positions().values(),
            out.batch().mesh(),
        ];
        if let Some(edits) = out.edits() {
            buffers.push(edits.reports());
        }
        if let Some(d) = diagnostics {
            buffers.push(d);
        }
        if let Some((a, b)) = &mixed {
            buffers.extend([a, b]);
        }
        buffers.extend(proposal);
        let raw = app::finish(&lab.d, &lab.q, e, &buffers);
        let (raw, proposal) = raw.split_at(raw.len() - 16 * usize::from(proposal.is_some()));
        let (reports, raw) = raw.split_at(16 * (2 + op.slots() as usize));
        let (points, words) = raw.split_at(out.positions().values().size() as usize / 4);
        let (words, changes) = words.split_at(out.batch().mesh().size() as usize / 4);
        let batch = Batch::from_words(words.to_vec()).unwrap();
        let at = |i: usize| bytemuck::cast_slice::<u32, u8>(&reports[16 * i..][..16]);
        let (residual, changes) = if mixed.is_some() {
            let (changes, extra) = changes.split_at(16);
            (
                Some((
                    mopmesh::workgroup::PairReport::from_bytes(bytemuck::cast_slice(&extra[..16]))
                        .unwrap(),
                    RefinementReport::from_bytes(bytemuck::cast_slice(&extra[16..])).unwrap(),
                )),
                changes,
            )
        } else {
            (None, changes)
        };
        let (seam, changes) = if diagnostics.is_some() {
            (
                Some(
                    SeamReport::from_bytes(bytemuck::cast_slice(changes))
                        .unwrap_or_else(|| panic!("bad seam {changes:?}")),
                ),
                &changes[..0],
            )
        } else {
            (None, changes)
        };
        let mut result = ResultMesh {
            rounds: proposal.last().copied().unwrap_or_default(),
            residual,
            seam,
            split: RefinementReport::from_bytes(at(0)).unwrap(),
            labels: ClassificationReport::from_bytes(at(1)).unwrap(),
            reports: Vec::new(),
            output: Vec::new(),
            volumes: Vec::new(),
            auxiliary: Vec::new(),
            edits: changes
                .as_chunks::<16>()
                .0
                .iter()
                .map(|w| CleanupReport::from_bytes(bytemuck::cast_slice(w)).unwrap())
                .collect(),
            donors: Vec::new(),
        };
        for i in 0..op.slots() as usize {
            let report = BooleanReport::from_bytes(at(2 + i)).unwrap();
            let layout = batch.layout().meshes()[i];
            let mesh = batch.mesh(i).unwrap();
            let topology = mesh.surface_topology().unwrap();
            assert_eq!(topology.boundary_loops(), 0);
            if report.status == S::Valid {
                if result.seam.is_some_and(|s| s.status == SeamStatus::Matched) {
                    assert_eq!(result.split.status, R::NoPair);
                    assert_eq!((result.split.checks, result.split.pieces), (0, [0, 0]));
                } else {
                    assert_eq!(result.split.status, R::Verified);
                }
                assert_eq!(
                    (report.faces, report.vertices),
                    (layout.face_count, layout.vertex_count)
                );
                assert_eq!((topology.components(), topology.total_genus()), (1, 0));
            } else {
                assert_eq!((layout.face_count, layout.vertex_count), (0, 0));
            }
            let shape = Shape {
                faces: (0..layout.face_count)
                    .map(|f| mesh.face_vertices(f).unwrap())
                    .collect(),
                xyz: (0..layout.vertex_count)
                    .map(|v| {
                        std::array::from_fn(|k| {
                            f32::from_bits(points[4 * (layout.vertex_base + v) as usize + k])
                        })
                    })
                    .collect(),
            };
            result.reports.push(report);
            result.volumes.push(volume(&shape));
            result.output.push(shape);
        }
        if audit && result.valid() {
            if let Some(edits) = out.edits() {
                result.donors = app::finish(
                    &lab.d,
                    &lab.q,
                    lab.d.create_command_encoder(&Default::default()),
                    &[edits.corners()],
                );
            }
            for shape in &result.output {
                sat::check(shape);
            }
            result.auxiliary = app::finish(
                &lab.d,
                &lab.q,
                lab.d.create_command_encoder(&Default::default()),
                &[
                    pair.faces(),
                    pair.links(),
                    pair.labels(),
                    pair.sides(),
                    out.origins(),
                ],
            );
        }
        result
    }
}

#[test]
#[ignore = "strict Metal"]
fn equivalent() {
    let x = Experiment::new();
    for aligned in [false, true] {
        let shapes = make(4, 3, aligned);
        for op in [
            Op::Difference,
            Op::ReverseDifference,
            Op::Intersection,
            Op::Union,
            Op::Xor,
        ] {
            let exact = x.run(&shapes, op, 1280, Mode::Exact, true);
            let indexed = x.run(&shapes, op, 1280, Mode::Indexed, true);
            exact.same(&indexed);
            if aligned {
                let map = fixture::known(&shapes, 4);
                let direct = x.run(&shapes, op, 1280, Mode::Matched(&map), true);
                exact.same(&direct);
            }
        }
    }
}

#[test]
#[ignore = "strict Metal"]
fn reject() {
    let x = Experiment::new();
    let mut shapes = make(4, 3, true);
    let map = fixture::known(&shapes, 4);
    let refuse = |shapes: &[Shape; 2], data: &[u32], reason: R| {
        let bad = x.run(shapes, Op::Difference, 1280, Mode::Matched(data), false);
        assert_eq!(bad.split.status, reason);
        assert_eq!(bad.split.pieces, [0, 0]);
        assert!(!bad.valid());
    };
    for (i, v, why) in [
        (2, 2, R::Stale),
        (map.len() - 1, 1, R::Resource),
        (map.len() - 5, INVALID, R::Resource),
    ] {
        let mut broken = map.clone();
        broken[i] = v;
        refuse(&shapes, &broken, why);
    }
    refuse(&shapes, &map[..7], R::Resource);
    // A second, unmarked, disjoint-from-the-loop crossing on the slab.
    shapes[1] = shapes[1]
        .clone()
        .block([1.125, -0.25, -0.25], [1.5, 0.25, 0.25], false);
    let extra = fixture::known(&shapes, 4);
    refuse(&shapes, &extra, R::Failed);
}

#[test]
#[ignore = "strict Metal, set MOPMESH_SEAM to the number of timed rounds"]
fn profile_seams() {
    let Ok(rounds) = std::env::var("MOPMESH_SEAM") else {
        return;
    };
    let rounds = rounds.parse::<usize>().unwrap();
    let reverse = std::env::var_os("MOPMESH_REVERSE").is_some();
    let x = Experiment::new();
    let timer = super::Timer::new(&x.lab.d);
    for (n, w) in [(8, 5), (16, 3), (16, 5), (16, 11)] {
        let aligned = make(n, w, true);
        let ordinary = make(n, w, false);
        let f = aligned[0].faces.len();
        let cap = 2 * f as u32 + 48 * n as u32;
        let map = fixture::known(&aligned, n);
        let modes = [
            ("exact", &ordinary, Mode::Exact),
            ("indexed", &ordinary, Mode::Indexed),
            ("aligned", &aligned, Mode::Exact),
            ("aligned_indexed", &aligned, Mode::Indexed),
            ("weld", &aligned, Mode::Matched(&map)),
        ];
        let timed = if f > 2816 { 0 } else { rounds };
        for k in 0..=timed {
            let mut reference = None;
            for j in 0..modes.len() {
                let idx = if k == 0 {
                    j
                } else {
                    let idx = (j + k - 1) % modes.len();
                    if reverse { modes.len() - 1 - idx } else { idx }
                };
                let (name, shapes, mode) = modes[idx];
                let start = timer.start();
                let o = x.run(shapes, Op::Difference, cap, mode, k == 0);
                let s = timer.stop(&x.lab, start, false);
                eprintln!(
                    "SEAM,{f},{k},{name},{:?},{:?},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
                    o.split.status,
                    o.reports[0].status,
                    o.split.pieces.iter().sum::<u32>(),
                    o.split.checks,
                    o.output[0].faces.len(),
                    s.wall,
                    s.prepare,
                    s.search,
                    s.cuts,
                    s.split,
                    s.verify,
                    s.classify,
                    s.select,
                    s.index,
                    s.build,
                    s.check
                );
                let limited = (f == 3840 && idx == 0) || (f > 2816 && (idx == 2 || idx == 3));
                assert_eq!(
                    o.valid(),
                    !limited,
                    "{f} {name} {:?} {:?}",
                    o.split,
                    o.labels
                );
                if limited {
                    assert_eq!(timed, 0);
                    assert_eq!(o.split.checks, 0);
                    reference = None;
                    assert_eq!(o.split.status, R::WorkLimit, "{:?} {:?}", o.split, o.labels);
                    continue;
                }
                assert_eq!(o.volumes, [11.537109375]);
                if k == 0 {
                    audit::boundary(&o.output[0], 1.);
                }
                assert_eq!(
                    o.split.pieces.iter().sum::<u32>(),
                    if idx < 2 { cap } else { 2 * f as u32 }
                );
                if k == 0 {
                    if idx == 0 || idx == 2 {
                        reference = Some(o);
                    } else if let Some(r) = &reference {
                        o.same(r);
                    }
                }
            }
        }
    }
}
