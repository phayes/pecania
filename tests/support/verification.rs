//! Wall latency includes the readback of live outputs. Resolve timestamps,
//! the extra comparison tables and the independent contact oracle afterwards.
use super::super::super::{chain, sat, trials::Classified};
use super::{
    Instant, Lab, Op, Output, REPEATS, S, SQUARE, Shape, app, input_bytes, operation, prism,
    recapture, ring, source, subdivide, wgpu,
};
use mopmesh::workgroup::{
    BooleanReport, ClassificationReport, PairReport, RefinementReport, gpu::benchmark,
};

const PASSES: u32 = 64;
struct Timer {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
}
impl Timer {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Boolean stages"),
                ty: wgpu::QueryType::Timestamp,
                count: 2 * PASSES,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Boolean stage times"),
                size: 16 * u64::from(PASSES),
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        }
    }

    fn start(&self) -> Instant {
        assert!(benchmark::PASS_TIMESTAMPS.take().is_none());
        benchmark::PASS_TIMESTAMPS.set(Some(benchmark::PassTimestamps {
            set: self.set.clone(),
            capacity: PASSES,
            passes: 0,
            labels: Vec::new(),
        }));
        Instant::now()
    }

    fn stop(&self, lab: &Lab, start: Instant, selection_only: bool) -> Sample {
        let wall = start.elapsed().as_secs_f64() * 1000.;
        let t = benchmark::PASS_TIMESTAMPS.take().unwrap();
        assert!((1..=PASSES).contains(&t.passes));
        for label in ["prepared_verify", "prepared_classify"] {
            assert_eq!(
                t.labels.iter().filter(|s| *s == label).count(),
                usize::from(!selection_only)
            );
        }
        let mut e = lab.d.create_command_encoder(&Default::default());
        e.resolve_query_set(&self.set, 0..2 * t.passes, &self.resolve, 0);
        let raw = app::finish(&lab.d, &lab.q, e, &[&self.resolve]);
        let tick = |i: usize| u64::from(raw[2 * i]) | (u64::from(raw[2 * i + 1]) << 32);
        let millis = |a, b| {
            tick(b).checked_sub(tick(a)).unwrap() as f64 * f64::from(lab.q.get_timestamp_period())
                / 1e6
        };
        let mut sample = Sample {
            wall,
            ..Default::default()
        };
        let mut output = false;
        for (i, label) in t.labels.iter().enumerate() {
            let ms = millis(2 * i, 2 * i + 1);
            match label.as_str() {
                "prepared_rebase" => sample.rebase += ms,
                "prepared_candidates" => sample.search += ms,
                "prepared_cuts" => sample.cuts += ms,
                "prepared_corefine" => sample.split += ms,
                "prepared_verify" => sample.verify += ms,
                "prepared_classify" => sample.classify += ms,
                "prepared_select" => {
                    output = true;
                    sample.select += ms;
                }
                "prepared_index" => sample.index += ms,
                "build" => sample.build += ms,
                "inspect" | "publish" | "capture" | "prepared_begin" | "prepared_gather"
                | "prepared_plan" | "prepared_fit" | "prepared_contacts" | "prepared_solid"
                | "prepared_certify" => {
                    if output {
                        sample.check += ms;
                    } else {
                        sample.prepare += ms;
                    }
                }
                _ => panic!("unaccounted Boolean stage {label}"),
            }
        }
        sample
    }
}

#[derive(Default)]
struct Sample {
    wall: f64,
    prepare: f64,
    rebase: f64,
    search: f64,
    cuts: f64,
    split: f64,
    verify: f64,
    classify: f64,
    select: f64,
    index: f64,
    build: f64,
    check: f64,
}

impl Sample {
    fn report(&self, id: &str, out: &[Output]) {
        let pieces: u32 = out.iter().flat_map(|o| o.split.pieces).sum();
        let checks: u64 = out.iter().map(|o| u64::from(o.split.checks)).sum();
        let faces: u32 = out.iter().map(|o| o.boolean.faces).sum();
        let times = [
            self.wall,
            self.prepare,
            self.rebase,
            self.search,
            self.cuts,
            self.split,
            self.verify,
            self.classify,
            self.select,
            self.index,
            self.build,
            self.check,
        ]
        .map(|v| format!("{v:.5}"))
        .join(",");
        eprintln!(
            "TIMING,{id},{},{pieces},{checks},{faces},{times}",
            out.len()
        );
    }
}

fn device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let info = adapter.get_info();
    eprintln!("Adapter {} {:?}", info.name, info.backend);
    assert_eq!(info.backend, wgpu::Backend::Metal);
    assert!(mopmesh::geometry_pipeline_options(&[]).metal_strict_math);
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .unwrap()
}

// Compare all live split data, links, region labels and membership, plus
// every published position bit, index and report across schedules.
#[derive(PartialEq)]
struct Snapshot {
    words: Vec<u32>,
    reports: Vec<(
        PairReport,
        RefinementReport,
        ClassificationReport,
        BooleanReport,
    )>,
}
fn snapshot(lab: &Lab, set: &Classified, out: &[Output]) -> Snapshot {
    let e = lab.d.create_command_encoder(&Default::default());
    let mut words = app::finish(
        &lab.d,
        &lab.q,
        e,
        &[
            set.split.faces(),
            set.split.links(),
            set.pair.labels(),
            set.pair.sides(),
        ],
    );
    let reports = out
        .iter()
        .map(|o| {
            sat::check(&o.shape);
            words.extend_from_slice(o.shape.faces.as_flattened());
            words.extend(o.shape.xyz.as_flattened().iter().map(|v| v.to_bits()));
            (o.pairs, o.split, o.labels, o.boolean)
        })
        .collect();
    Snapshot { words, reports }
}

#[derive(Clone, Copy, Debug)]
enum Case {
    Bore(usize, bool),
    Local,
    Disjoint,
    Batch,
    Mixed,
    Reuse,
    Select,
}
struct Fixture {
    shapes: Vec<Shape>,
    jobs: Vec<(u32, u32)>,
    candidates: u32,
    capacity: u32,
}
impl Case {
    fn fixture(self) -> Fixture {
        let slab = prism(&SQUARE, [12., 20.]);
        let tool = |sides| prism(&ring(sides), [8., 24.]);
        let mut f = Fixture {
            shapes: vec![],
            jobs: vec![(0, 1)],
            candidates: 576,
            capacity: 544,
        };
        f.shapes = match self {
            Self::Bore(n, true) => {
                f.candidates = 704;
                f.capacity = 624;
                vec![subdivide(slab), tool(n)]
            }
            Self::Bore(n, false) => vec![slab, tool(n)],
            Self::Reuse | Self::Select => vec![slab, tool(16)],
            Self::Local | Self::Disjoint => {
                let x = if matches!(self, Self::Local) {
                    10.
                } else {
                    26.
                };
                let cutter = Shape::default().block([x, 10., 10.], [x + 1., 11., 22.], false);
                f.capacity = 768;
                vec![subdivide(subdivide(slab)), cutter]
            }
            Self::Batch | Self::Mixed => {
                f.jobs = vec![(0, 1); 8];
                if matches!(self, Self::Mixed) {
                    f.jobs[0] = (0, 2);
                    vec![slab, tool(8), tool(32)]
                } else {
                    vec![slab, tool(8)]
                }
            }
        };
        f
    }
    fn name(self) -> String {
        match self {
            Self::Bore(n, dense) => format!("bore{n}_{}", if dense { 128 } else { 32 }),
            _ => format!("{self:?}"),
        }
    }

    fn run(self, lab: &Lab, timer: &Timer, id: &str, warm: bool) -> Option<Snapshot> {
        let f = self.fixture();
        let source = || lab.operands(&f.shapes, &f.jobs, f.candidates);
        let select_only = matches!(self, Self::Select);
        let reused = matches!(self, Self::Reuse | Self::Select);
        let staged = reused.then(|| {
            let src = source();
            let mut e = lab.d.create_command_encoder(&Default::default());
            src.positions.mark_written(&mut e);
            src.solid.encode(&mut e);
            let ready = select_only.then(|| lab.classify(&src, false, &mut e));
            lab.q.submit([e.finish()]).unwrap();
            lab.d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            (src, ready)
        });
        let start = timer.start();
        let mut e = lab.d.create_command_encoder(&Default::default());
        let (src, prepared) = staged.unwrap_or_else(|| (source(), None));
        let set = prepared.unwrap_or_else(|| lab.classify(&src, !reused, &mut e));
        let out = lab.select(&set, Op::Difference, f.capacity, e);
        let sample = timer.stop(lab, start, select_only);
        sample.report(id, &out);
        for (i, o) in out.iter().enumerate() {
            assert_eq!(
                o.boolean.status,
                S::Valid,
                "{id} {:?} {:?}",
                o.split,
                o.boolean
            );
            match self {
                Self::Disjoint | Self::Local => {
                    let hole = matches!(self, Self::Local);
                    assert_eq!((o.components, o.genus), (1, u32::from(hole)));
                    assert!((o.volume - if hole { 2040. } else { 2048. }).abs() < 1e-6);
                }
                _ => {
                    let sides = match self {
                        Self::Bore(n, _) => n,
                        Self::Mixed if i == 0 => 32,
                        Self::Reuse | Self::Select => 16,
                        _ => 8,
                    };
                    super::super::check_bore(o, &ring(sides));
                }
            }
        }
        warm.then(|| {
            let peak = input_bytes(&f.shapes)
                + operation(out.len() as u32, f.candidates, src.slots, f.capacity, false);
            eprintln!("ALLOCATION,{id},{peak}");
            snapshot(lab, &set, &out)
        })
    }
}

fn nine(lab: &Lab, timer: &Timer, id: &str, carved: bool, warm: bool) -> Vec<Snapshot> {
    let (slab, tools, centers) = if carved {
        chain::cuts([4.875, 1.875, 5.5])
    } else {
        let (s, t) = chain::holes();
        (s, t, vec![])
    };
    let mut previous = None;
    let mut cutters = None;
    let mut snapshots = vec![];
    let mut n = slab.faces.len() as u32;
    for (step, tool) in tools.iter().enumerate() {
        let start = timer.start();
        let mut e = lab.d.create_command_encoder(&Default::default());
        let cutters = cutters.get_or_insert_with(|| source(lab, &tools, &mut e));
        let current = match &previous {
            None => source(lab, std::slice::from_ref(&slab), &mut e).solid,
            Some(previous) => recapture(previous, n, &mut e),
        };
        let (set, _) = chain::pair(
            lab,
            &current,
            &cutters.solid,
            step as u32,
            n + tool.faces.len() as u32,
            &mut e,
        );
        let (out, published) = lab.publish(
            &set,
            Op::Difference,
            if carved { 2048 } else { 1024 },
            e,
            true,
        );
        timer
            .stop(lab, start, false)
            .report(&format!("{id}_{}", step + 1), &out);
        let o = &out[0];
        assert_eq!(
            o.boolean.status,
            S::Valid,
            "{id}, step {} {:?}",
            step + 1,
            o.split
        );
        if carved {
            chain::check_carved(o, step + 1, &centers);
        } else {
            assert_eq!((o.components, o.genus), (1, step as u32 + 1));
            assert!((o.volume - (2304. - 16. * (step + 1) as f64)).abs() < 1e-4);
        }
        if warm {
            snapshots.push(snapshot(lab, &set, &out));
        }
        n = o.boolean.faces;
        previous = Some(published);
    }
    snapshots
}

#[test]
#[ignore = "Boolean stage benchmark, needs timestamp queries and MOPMESH_BENCH=1"]
fn profile() {
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    use Case::*;
    let (d, q) = device();
    let timer = Timer::new(&d);
    let repeats = std::env::var("MOPMESH_REPEATS").map_or(REPEATS, |v| v.parse().unwrap());
    let selected = std::env::var("MOPMESH_CASES").ok();
    let enabled = |case: &str| {
        selected
            .as_ref()
            .is_none_or(|s| s.split(',').any(|name| name == case))
    };
    let mut variants = [64, 256].map(|lanes| {
        (
            format!("face{lanes}"),
            Lab {
                runtime: benchmark::runtime(&d, lanes).unwrap(),
                d: d.clone(),
                q: q.clone(),
            },
        )
    });
    let mut cases = [
        Some(Bore(8, false)),
        Some(Bore(16, false)),
        Some(Bore(32, false)),
        Some(Bore(64, false)),
        Some(Bore(64, true)),
        Some(Local),
        Some(Disjoint),
        Some(Batch),
        Some(Mixed),
        Some(Reuse),
        Some(Select),
        None,
    ];
    if let Some(list) = &selected {
        for name in list.split(',') {
            assert!(
                cases
                    .iter()
                    .any(|case| case.map_or_else(|| "Chains".to_owned(), Case::name) == name),
                "unknown MOPMESH_CASES entry {name}"
            );
        }
    }
    eprintln!(
        "FIELDS,round,mode,case,jobs,pieces,checks,faces,wall,prepare,rebase,search,cuts,split,verify,classify,select,index,build,check"
    );
    for round in 0..=repeats {
        for case in cases {
            let name = case.map_or_else(|| "Chains".to_owned(), Case::name);
            if !enabled(&name) {
                continue;
            }
            let mut oracle = None;
            for (mode, lab) in &variants {
                let id = format!("{round},{mode},{name}");
                let warm = round == 0;
                let got = match case {
                    Some(case) => case.run(lab, &timer, &id, warm).into_iter().collect(),
                    None => [false, true]
                        .into_iter()
                        .flat_map(|c| {
                            nine(
                                lab,
                                &timer,
                                &format!("{id}_{}", if c { "carved" } else { "holes" }),
                                c,
                                warm,
                            )
                        })
                        .collect::<Vec<_>>(),
                };
                if let Some(reference) = &oracle {
                    assert!(&got == reference, "{id} changed geometry or reports");
                } else {
                    oracle = Some(got);
                }
            }
        }
        // Decouple fixture order from a two-way A/B comparison. Keep
        // the warmup oracle fixed even when mirroring timed rounds.
        if round > 0 && round % 2 == 0 {
            cases.reverse();
        }
        if round == 0 && std::env::var_os("MOPMESH_REVERSE").is_some() {
            variants.reverse();
        } else if round != 0 {
            variants.rotate_left(1);
        }
    }
}
