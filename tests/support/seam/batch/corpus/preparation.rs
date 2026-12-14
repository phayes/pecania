//! Pay for each requested stage from three explicitly different starts.
use super::*;
use mopmesh::workgroup::gpu::{PreparedGeometry, PreparedSolid};

#[path = "exports.rs"]
mod exports;

struct Arrays {
    points: wgpu::Buffer,
    ids: wgpu::Buffer,
    counts: wgpu::Buffer,
    slots: u32,
    vertices: u32,
    faces: u32,
}

enum Capture {
    Assumed(PreparedGeometry),
    Checked(Box<PreparedSolid>),
}
impl Capture {
    fn input(&self) -> &PreparedGeometry {
        match self {
            Self::Assumed(g) => g,
            Self::Checked(c) => c,
        }
    }
}

impl Arrays {
    fn resident(lab: &Lab, shapes: &[Shape]) -> Self {
        let vertices = shapes.iter().map(|s| s.xyz.len()).max().unwrap();
        let faces = shapes.iter().map(|s| s.faces.len()).max().unwrap();
        let mut xyz = vec![[0.; 4]; shapes.len() * vertices];
        let mut triangles = vec![[0u32; 3]; shapes.len() * faces];
        let mut sizes = Vec::new();
        for (i, s) in shapes.iter().enumerate() {
            xyz[i * vertices..][..s.xyz.len()].copy_from_slice(&s.xyz);
            triangles[i * faces..][..s.faces.len()].copy_from_slice(&s.faces);
            sizes.push([s.xyz.len() as u32, s.faces.len() as u32]);
        }
        Self {
            points: app::storage(&lab.d, "resident points", &xyz),
            ids: app::storage(&lab.d, "resident indices", &triangles),
            counts: app::storage(&lab.d, "counts", &sizes),
            slots: shapes.len() as u32,
            vertices: vertices as u32,
            faces: faces as u32,
        }
    }
    fn capture(&self, lab: &Lab, check: bool, e: &mut wgpu::CommandEncoder) -> Capture {
        let m = lab
            .runtime
            .indexed_mesh(
                &self.points,
                &self.ids,
                &self.counts,
                self.slots,
                self.vertices,
                self.faces,
            )
            .unwrap();
        let plan = m.prepare_geometry().unwrap();
        assert!(plan.checks().is_none());
        let g = plan.encode(e);
        if check {
            let v = g.validate_solid().unwrap();
            v.encode_validation(e);
            Capture::Checked(Box::new(v))
        } else {
            Capture::Assumed(g)
        }
    }
    fn ready(&self, lab: &Lab, check: bool) -> Capture {
        let mut e = lab.d.create_command_encoder(&Default::default());
        let c = self.capture(lab, check, &mut e);
        let g = c.input();
        let s = g.surface();
        let size = [
            s.descriptors(),
            s.triangles(),
            s.features().unwrap(),
            s.nodes(),
            g.pair_evidence(),
        ]
        .iter()
        .map(|b| b.size())
        .sum::<u64>();
        let desc = app::finish(&lab.d, &lab.q, e, &[s.descriptors()]);
        for row in desc.as_chunks::<16>().0 {
            assert_eq!(row[15], 1);
        }
        println!(
            "OPERAND,{},{},{},{check},{size}",
            self.slots, self.vertices, self.faces
        );
        c
    }
}

#[derive(Clone, Copy)]
enum Start<'a> {
    Resident(&'a Arrays, bool),
    Prepared(&'a PreparedGeometry),
    Pair(&'a PreparedPair),
    Cutters(&'a Arrays, &'a Arrays, Option<&'a PreparedGeometry>, bool),
}

struct Bench<'a> {
    lab: &'a Lab,
    timer: &'a Timer,
    slots: u32,
    mode: Mode,
}

impl Bench<'_> {
    fn classify(&self, cuts: Intersections, e: &mut wgpu::CommandEncoder) -> PreparedPair {
        let split = cuts
            .corefine_with_options(
                self.slots,
                BooleanOptions {
                    effort: if self.mode == Mode::Fast { 0. } else { 0.5 },
                    // Preserve the order used for the published starting-point controls.
                    triangulation: BooleanTriangulation::Lexicographic,
                    layout: Some(SplitLayout::Wide),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(split.reports().size(), RefinementReport::BYTES as u64);
        let pair = split.classify().unwrap();
        cuts.encode(e);
        split.encode(e);
        pair.encode(e);
        pair
    }
    fn plan(&self, start: Start<'_>, e: &mut wgpu::CommandEncoder) -> PreparedPair {
        let lab = self.lab;
        let job = app::storage(&lab.d, "ordered pair", &PairJob::new(0, 1, 1, 1).words());
        let cuts = match start {
            Start::Resident(a, check) => a
                .capture(lab, check, e)
                .input()
                .intersections(&job, 1, 1024),
            Start::Prepared(g) => g.intersections(&job, 1, 1024),
            Start::Cutters(a, b, left, check) => {
                let first = left.is_none().then(|| a.capture(lab, check, e));
                let first = left.unwrap_or_else(|| first.as_ref().unwrap().input());
                let second = b.capture(lab, check, e);
                first
                    .pack_with(second.input(), e)
                    .unwrap()
                    .intersections(&job, 1, 1024)
            }
            Start::Pair(_) => unreachable!(),
        }
        .unwrap();
        self.classify(cuts, e)
    }
    fn trial(&self, start: Start<'_>, ops: &[Op], verify: bool) -> (Sample, Vec<u32>) {
        let lab = self.lab;
        let before = self.timer.start();
        let mut e = lab.d.create_command_encoder(&Default::default());
        let new;
        let pair = match start {
            Start::Pair(p) => p,
            _ => {
                new = self.plan(start, &mut e);
                &new
            }
        };
        let results = ops
            .iter()
            .map(|&op| pair.construct(op, 4096).unwrap().encode(&mut e))
            .collect::<Vec<_>>();
        let rows = app::finish(
            &lab.d,
            &lab.q,
            e,
            &results.iter().map(IndexedMesh::reports).collect::<Vec<_>>(),
        );
        let sample = self
            .timer
            .stop(lab, before, matches!(start, Start::Pair(_)));
        let validations = match start {
            Start::Resident(_, true) => 1,
            Start::Cutters(_, _, left, true) => 1 + usize::from(left.is_none()),
            _ => 0,
        };
        assert_eq!(sample.input_passes[2..], [validations; 3]);
        let mut active = Vec::new();
        for ((&op, result), row) in ops.iter().zip(results).zip(rows.as_chunks::<16>().0) {
            let r =
                BooleanReport::from_bytes_with_layout(bytemuck::cast_slice(row), SplitLayout::Wide)
                    .unwrap();
            assert!(BooleanReport::mesh_ready(&[r]), "{op:?} {r:?}");
            assert_eq!(r.operation, op);
            if verify {
                let (record, _, checks) = audit(lab, &result, op);
                assert_eq!(checks.passed(), Checks::ALL, "{op:?}: {checks:?}");
                active.extend(record);
            }
        }
        (sample, active)
    }
    fn emit(&self, kind: &str, ops: &[Op], round: usize, s: &Sample) {
        let [capture, index, inspection, contacts, orientation] = s.input_stages;
        println!(
            "PREP,{:?},{kind},{},{:?},{round},{:.6},{:.6},{capture:.6},{index:.6},{inspection:.6},{contacts:.6},{orientation:.6},{:.6},{:.6},{:.6}",
            self.mode,
            ops.len(),
            ops[0],
            s.wall,
            s.build,
            s.rebase,
            s.select,
            s.index
        );
    }
}

fn inputs() -> Option<(Lab, [Shape; 2])> {
    let root = std::env::var_os("MOPMESH_CORPUS")
        .filter(|_| std::env::var("MOPMESH_STANFORD_RESEARCH").as_deref() == Ok("1"))?;
    let (d, q) = super::super::super::super::super::super::device();
    let lab = Lab {
        runtime: Runtime::new(&d),
        d,
        q,
    };
    Some((lab, real(Path::new(&root), "teapot", [0.47, 0.043, -0.029])))
}

#[test]
#[ignore = "strict Metal, fresh indexed outputs from three starting points"]
fn starting_points() {
    let Some((lab, shapes)) = inputs() else {
        return;
    };
    let timer = Timer::new(&lab.d);
    let src = Arrays::resident(&lab, &shapes);
    // Each independent live capture has its own immutable position buffer.
    let input = Arrays::resident(&lab, &shapes).ready(&lab, false);
    let validated = Arrays::resident(&lab, &shapes).ready(&lab, true);
    let slots = shapes.iter().map(|s| s.faces.len() as u32).sum();
    let mut reference = None;
    for mode in [Mode::Fast, Mode::Verified] {
        let b = Bench {
            lab: &lab,
            timer: &timer,
            slots,
            mode,
        };
        let mut e = lab.d.create_command_encoder(&Default::default());
        let p = b.plan(Start::Prepared(input.input()), &mut e);
        app::finish(&lab.d, &lab.q, e, &[p.reports()]);
        let bytes = p.faces().size()
            + p.links().size()
            + 2 * p.labels().size()
            + p.sides().size()
            + p.reports().size()
            + RefinementReport::BYTES as u64;
        println!("RETAINED,{slots},{mode:?},{bytes}");
        let kinds = [
            ("resident", Start::Resident(&src, false)),
            ("solid", Start::Resident(&src, true)),
            ("prepared", Start::Prepared(input.input())),
            ("certified", Start::Prepared(validated.input())),
            ("retained", Start::Pair(&p)),
        ];
        for (kind, start) in kinds {
            let (_, active) = b.trial(start, &OPS, true);
            if let Some(ref r) = reference {
                assert!(*r == active, "{mode:?} {kind}");
            } else {
                reference = Some(active);
            }
        }
        // Reverse the rotating order between blocks. Keep the first two
        // iterations of each block for warmup only.
        for round in 0..20 {
            for j in 0..13 {
                let i = (j + round) % 13;
                let i = if round < 10 { i } else { 12 - i };
                let (kind, start) = kinds[if i < 10 { i % 5 } else { 4 }];
                let ops = match i {
                    0..5 => &OPS[..1],
                    5..10 => &OPS[..],
                    _ => &OPS[i - 9..i - 8],
                };
                let (s, _) = b.trial(start, ops, false);
                if round % 10 >= 2 {
                    b.emit(kind, ops, round, &s);
                }
            }
        }
        let (_, final_selection) = b.trial(Start::Pair(&p), &OPS, true);
        assert!(reference.as_ref() == Some(&final_selection));
    }
}

#[test]
#[ignore = "strict Metal, fixed bunny and changing cutters"]
fn changing_cutters() {
    let Some((lab, shapes)) = inputs() else {
        return;
    };
    let timer = Timer::new(&lab.d);
    let a = Arrays::resident(&lab, &shapes[..1]);
    let left = [false, true].map(|check| Arrays::resident(&lab, &shapes[..1]).ready(&lab, check));
    let mut varied = shapes[1].clone();
    for v in &mut varied.xyz {
        v[0] += 4.;
    }
    let cutters = [
        Arrays::resident(&lab, &shapes[1..]),
        Arrays::resident(&lab, &[varied]),
    ];
    let b = Bench {
        lab: &lab,
        timer: &timer,
        mode: Mode::Fast,
        slots: shapes.iter().map(|s| s.faces.len() as u32).sum(),
    };
    let configurations = [
        ("both", false, false),
        ("left", true, false),
        ("both_checked", false, true),
        ("left_checked", true, true),
    ];
    for (id, cutter) in cutters.iter().enumerate() {
        let mut reference = None;
        for (kind, reuse, validate) in configurations {
            let start = Start::Cutters(
                &a,
                cutter,
                reuse.then(|| left[usize::from(validate)].input()),
                validate,
            );
            let (_, active) = b.trial(start, &OPS[..1], true);
            if let Some(ref r) = reference {
                assert!(*r == active, "{id} {kind}");
            } else {
                reference = Some(active);
            }
        }
    }
    for round in 0..20 {
        for j in 0..8 {
            let i = (j + round) % 8;
            let i = if round < 10 { i } else { 7 - i };
            let (kind, reuse, validate) = configurations[i / 2];
            let start = Start::Cutters(
                &a,
                &cutters[i % 2],
                reuse.then(|| left[usize::from(validate)].input()),
                validate,
            );
            let (s, _) = b.trial(start, &OPS[..1], false);
            if round % 10 >= 2 {
                b.emit(&format!("{kind}{}", i % 2), &OPS[..1], round, &s);
            }
        }
    }
}
