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

// Reserve room for a second capture and an exact retry on a stale seam.
const PASSES: u32 = 160;
#[path = "seam.rs"]
mod seam;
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
        self.stop_attempts(lab, start, usize::from(!selection_only))
    }

    fn stop_attempts(&self, lab: &Lab, start: Instant, attempts: usize) -> Sample {
        self.stop_stages(lab, start, attempts, 0)
    }
    fn stop_stages(
        &self,
        lab: &Lab,
        start: Instant,
        attempts: usize,
        diagnostics: usize,
    ) -> Sample {
        let wall = start.elapsed().as_secs_f64() * 1000.;
        let t = benchmark::PASS_TIMESTAMPS.take().unwrap();
        assert!((1..=PASSES).contains(&t.passes));
        for label in ["prepared_verify", "prepared_classify"] {
            let mixed = label == "prepared_verify" && t.labels.iter().any(|s| s == "seam_commit");
            assert_eq!(
                t.labels.iter().filter(|s| *s == label).count(),
                attempts
                    + usize::from(mixed)
                    + if label == "prepared_verify" {
                        diagnostics
                    } else {
                        0
                    }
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
        let mut remaining = attempts;
        let mut residual = false;
        for (i, label) in t.labels.iter().enumerate() {
            let ms = millis(2 * i, 2 * i + 1);
            // Residual and full refinements use the same pipelines.
            // Also record the subset inside the filter/commit interval.
            if label == "seam_filter" {
                residual = true;
            }
            if residual {
                let slot = match label.as_str() {
                    "seam_filter" => 0,
                    "prepared_cuts" => 1,
                    "prepared_corefine" => 2,
                    "seam_merge" => 3,
                    "prepared_verify" => 4,
                    "seam_commit" => 5,
                    _ => panic!("unexpected residual stage {label}"),
                };
                sample.residual[slot] += ms;
                residual = label != "seam_commit";
            }
            match label.as_str() {
                "prepared_match" => sample.seam += ms,
                "prepared_zip" => sample.zip += ms,
                "prepared_resolve" | "seam_filter" | "seam_merge" | "seam_commit"
                | "seam_restore" => sample.resolve += ms,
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
                "prepared_cleanup" => sample.cleanup += ms,
                "prepared_repack" => sample.repack += ms,
                "prepared_mesh_checks" => sample.check += ms,
                "build" => sample.build += ms,
                "inspect"
                | "publish"
                | "prepared_publish_indexed"
                | "prepared_xor_captures"
                | "prepared_xor_checks"
                | "capture"
                | "prepared_begin"
                | "prepared_gather"
                | "prepared_plan"
                | "prepared_fit"
                | "prepared_contacts"
                | "prepared_solid"
                | "prepared_certify" => {
                    if output {
                        sample.check += ms;
                        let i = match label.as_str() {
                            "inspect" => 0,
                            "prepared_contacts" => 1,
                            "prepared_solid" => 2,
                            _ => 3,
                        };
                        sample.output_stages[i] += ms;
                    } else {
                        sample.prepare += ms;
                        let i = match label.as_str() {
                            "prepared_plan" | "prepared_fit" => 1,
                            "inspect" => 2,
                            "prepared_contacts" => 3,
                            "prepared_solid" => 4,
                            _ => 0,
                        };
                        sample.input_stages[i] += ms;
                        sample.input_passes[i] += 1;
                    }
                    if label == "prepared_certify" && remaining > 1 {
                        remaining -= 1;
                        output = false;
                    }
                }
                _ => panic!("unaccounted Boolean stage {label}"),
            }
        }
        assert!(!residual);
        sample
    }
}

#[derive(Default)]
struct Sample {
    seam: f64,
    zip: f64,
    resolve: f64,
    residual: [f64; 6],
    cleanup: f64,
    repack: f64,
    wall: f64,
    prepare: f64,
    // Capture and publication, BVH, topology, contacts, orientation.
    input_stages: [f64; 5],
    input_passes: [usize; 5],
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
    // Inspection, self-contacts, solid orientation, capture and publication.
    output_stages: [f64; 4],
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
// Reconstruct directed work from live stored coordinates outside timing.
// Each box belongs to one original row and to one fragment ordinal.
fn audit(id: &str, job: usize, words: &mut [u32], r: RefinementReport, count: Option<u32>) {
    let mut pieces = Vec::new();
    let mut untouched = 0;
    let rows = r.faces[0] + r.faces[1];
    for i in 0..rows {
        let row = &mut words[(r.base + i) as usize * 368..][..368];
        let side = usize::from(i >= r.faces[0]);
        let identity = row[364] == 3
            && row[365] == 1
            && row[192..196] == [0, 1, 2, 0]
            && (0..3).all(|k| row[8 * k + 7 - 4 * side] == u32::MAX);
        // Only the experimental producer sets the reserved epoch stamp.
        let epoch = [r.job.epoch_a, r.job.epoch_b][side];
        assert_eq!(
            row[367],
            if count.is_some() && identity {
                epoch
            } else {
                0
            }
        );
        row[367] = 0;
        untouched += u32::from(identity);
        for k in 0..row[365] as usize {
            let mut low = [f32::INFINITY; 3];
            let mut high = [f32::NEG_INFINITY; 3];
            let mut keys = [[0; 2]; 3];
            for (j, key) in keys.iter_mut().enumerate() {
                let c = 8 * row[192 + 4 * k + j] as usize;
                *key = [row[c + 3], row[c + 7]];
                for axis in 0..3 {
                    let v = f32::from_bits(row[c + axis]);
                    low[axis] = low[axis].min(v);
                    high[axis] = high[axis].max(v);
                }
            }
            keys.sort_unstable();
            pieces.push((i as usize, side, identity, low, high, keys));
        }
    }
    let mut visits = [0; 64];
    let mut old = [0; 64];
    let mut new = [0; 256];
    let mut eligible = 0;
    // Directed opportunities excluding twins. A successful one-sided
    // verifier calls triangle_contact on exactly half of these.
    let mut contacts = 0;
    for (i, (row, side, original, lo, hi, keys)) in pieces.iter().enumerate() {
        visits[row % 64] += pieces.len() - 1;
        for (j, (_, other, intact, min, max, ids)) in pieces.iter().enumerate() {
            if i == j || (0..3).any(|k| hi[k] < min[k] || max[k] < lo[k]) {
                continue;
            }
            old[row % 64] += 1;
            new[i % 256] += 1;
            contacts += u32::from(keys != ids);
            eligible += u32::from(side == other && *original && *intact);
        }
    }
    assert_eq!(new.iter().sum::<u32>(), r.checks);
    if let Some(count) = count {
        assert_eq!(count, eligible, "{id} job {job}");
    }
    let n = pieces.len();
    eprintln!(
        "WORK,{id},{job},{rows},{untouched},{n},{},{},{contacts},{eligible},{},{},{},{}",
        n * n - n,
        r.checks,
        visits.iter().max().unwrap(),
        n.div_ceil(256) * n.saturating_sub(1),
        old.iter().max().unwrap(),
        new.iter().max().unwrap()
    );
}

fn contact_shader(root: &str, name: &str) -> String {
    variants(
        root,
        name,
        &["bench_contact_reuse", "bench_directed_contact"],
    )
}
fn variant_shader(root: &str, name: &str, feature: &str) -> String {
    variants(root, name, &[feature])
}
use app::shader_features as variants;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Traversal {
    Scan,
    Tree,
    Adaptive,
}

fn verifier_shader(path: Traversal, once: bool, trace: bool) -> String {
    let mut features = Vec::new();
    if path == Traversal::Adaptive {
        assert!(once);
        features.push("adaptive_verify");
    }
    if trace {
        features.push("bench_fragment_trace");
    }
    if !once {
        features.push("bench_directed_contact");
    }
    if path != Traversal::Scan {
        features.push("indexed_verify");
    }
    variants(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
        "kernels::prepared_verify",
        &features,
    )
}

fn schedule(
    runtime: mopmesh::workgroup::gpu::Runtime,
    mode: &str,
) -> mopmesh::workgroup::gpu::Runtime {
    use Traversal::*;
    let (path, once) = match mode {
        "default" => return runtime,
        "guarded" => return benchmark::guarded(runtime),
        "counts" => {
            let code = variants(
                concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
                "kernels::prepared_verify",
                &["indexed_verify", "adaptive_verify", "bench_counts_only"],
            );
            return benchmark::adaptive_fragment_verifier(runtime, &code, 1024).unwrap();
        }
        "directed" => (Scan, false),
        "bvh" => (Tree, false),
        "bvh_once" | "capacity" => (Tree, true),
        "adaptive" | "hybrid" => (Adaptive, true),
        _ => panic!("unknown schedule {mode}"),
    };
    let code = verifier_shader(path, once, false);
    if matches!(mode, "capacity" | "hybrid") {
        benchmark::adaptive_fragment_verifier(runtime, &code, 1024).unwrap()
    } else {
        benchmark::fragment_verifier(runtime, &code, path != Scan).unwrap()
    }
}

fn experiment(d: &wgpu::Device, skip: bool) -> mopmesh::workgroup::gpu::Runtime {
    let split = contact_shader(
        concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
        "kernels::prepared_corefine",
    );
    let verify = contact_shader(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "verify_reuse",
    );
    benchmark::contact_experiment(d, &split, &verify, skip).unwrap()
}

fn snapshot(lab: &Lab, set: &Classified, out: &[Output], id: &str) -> Snapshot {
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
    let counts = set.split.eligible_contacts.as_ref().map(|buffer| {
        let e = lab.d.create_command_encoder(&Default::default());
        app::finish(&lab.d, &lab.q, e, &[buffer])
    });
    for (job, o) in out.iter().enumerate() {
        audit(
            id,
            job,
            &mut words,
            o.split,
            counts.as_ref().map(|v| v[job]),
        );
    }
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
    Blocks(u32),
    Tiled(i32, i32),
    Sparse(bool),
    Padded,
    ManyBores,
    Pocket,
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
            Self::Blocks(count) => {
                // Independent input slots as well as independent output slots.
                f.candidates = 144;
                f.capacity = 128;
                f.jobs = (0..count).map(|i| (2 * i, 2 * i + 1)).collect();
                (0..count)
                    .flat_map(|_| {
                        [
                            Shape::default().block([8.; 3], [12.; 3], false),
                            Shape::default().block([10., 9., 9.], [14., 11., 11.], false),
                        ]
                    })
                    .collect()
            }
            Self::ManyBores => {
                // A single pair of solids with 16 disconnected components.
                // The row count equals tile4_3 but subdivision is much denser.
                let repeat = |shape: Shape| {
                    let mut result = Shape::default();
                    for i in 0..16 {
                        let base = result.xyz.len() as u32;
                        result.xyz.extend(shape.xyz.iter().map(|&[x, y, z, w]| {
                            [
                                x - 52. + 24. * (i % 4) as f32,
                                y - 52. + 24. * (i / 4) as f32,
                                z,
                                w,
                            ]
                        }));
                        result
                            .faces
                            .extend(shape.faces.iter().map(|f| f.map(|v| v + base)));
                    }
                    result
                };
                f.candidates = 8192;
                f.capacity = 2048;
                vec![repeat(slab), repeat(tool(8))]
            }
            Self::Padded => {
                let mut fixture = Self::Blocks(1).fixture();
                // A packed but unreferenced third mesh and spare rows
                // leave both allocation bounds above the real pair.
                fixture.shapes.push(seam::make(8, 5, false)[0].clone());
                return fixture;
            }
            Self::Tiled(n, w) => {
                f.candidates = 4096;
                let pair = seam::make(n, w, false);
                f.capacity = pair.iter().map(|m| m.faces.len() as u32).sum::<u32>() + 768;
                pair.into()
            }
            Self::Pocket => {
                f.candidates = 4096;
                f.capacity = 7032;
                seam::make(16, 3, false).into()
            }
            Self::Bore(n, true) => {
                f.candidates = 704;
                f.capacity = 624;
                vec![subdivide(slab), tool(n)]
            }
            Self::Bore(n, false) => vec![slab, tool(n)],
            Self::Reuse | Self::Select => vec![slab, tool(16)],
            Self::Local | Self::Disjoint | Self::Sparse(_) => {
                let x = if matches!(self, Self::Local | Self::Sparse(true)) {
                    10.
                } else {
                    26.
                };
                let cutter = Shape::default().block([x, 10., 10.], [x + 1., 11., 22.], false);
                let base = subdivide(subdivide(slab));
                if matches!(self, Self::Sparse(_)) {
                    f.capacity = 3000;
                    f.candidates = 4096;
                    vec![subdivide(base), cutter]
                } else {
                    f.capacity = 768;
                    vec![base, cutter]
                }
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
            Self::Blocks(n) => format!("blocks{n}"),
            Self::Tiled(n, w) => format!("tile{n}_{w}"),
            Self::Sparse(cut) => {
                if cut {
                    "LargeLocal".into()
                } else {
                    "LargeDisjoint".into()
                }
            }
            Self::Bore(n, dense) => format!("bore{n}_{}", if dense { 128 } else { 32 }),
            _ => format!("{self:?}"),
        }
    }

    fn run(self, lab: &Lab, timer: &Timer, id: &str, warm: bool) -> Option<Snapshot> {
        let f = self.fixture();
        let source = || {
            let mut data = lab.operands(&f.shapes, &f.jobs, f.candidates);
            if matches!(self, Self::Padded) {
                data.slots = 2048;
            }
            data
        };
        let select_only = matches!(self, Self::Select);
        let reused = matches!(self, Self::Reuse | Self::Select);
        let staged = reused.then(|| {
            let src = source();
            let mut e = lab.d.create_command_encoder(&Default::default());
            src.positions.mark_written(&mut e);
            src.solid.encode_capture(&mut e);
            src.solid.encode_validation(&mut e);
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
                Self::Blocks(_) | Self::Padded | Self::Pocket | Self::Tiled(..) => {
                    assert_eq!((o.components, o.genus), (1, 0));
                    let expected = if matches!(self, Self::Pocket | Self::Tiled(..)) {
                        11.537109375
                    } else {
                        56.
                    };
                    assert!((o.volume - expected).abs() < 1e-6, "{id}: {}", o.volume);
                }
                Self::ManyBores => {
                    use super::super::{UNIT, area2};
                    assert_eq!((o.components, o.genus), (16, 16));
                    let expected =
                        64. * f64::from(UNIT).powi(2) * (area2(&SQUARE) - area2(&ring(8))) as f64;
                    assert!(
                        (o.volume - expected).abs() < 1e-6,
                        "{} {expected}",
                        o.volume
                    );
                }
                Self::Disjoint | Self::Local | Self::Sparse(_) => {
                    let hole = matches!(self, Self::Local | Self::Sparse(true));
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
            snapshot(lab, &set, &out, id)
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
    let mut peak = 0;
    let capacity = if carved { 2048 } else { 1024 };
    let mut n = slab.faces.len() as u32;
    for (step, tool) in tools.iter().enumerate() {
        let start = timer.start();
        let mut e = lab.d.create_command_encoder(&Default::default());
        let cutters = cutters.get_or_insert_with(|| source(lab, &tools, &mut e));
        let current = match &previous {
            None => source(lab, std::slice::from_ref(&slab), &mut e).solid,
            Some(previous) => recapture(previous, n, &mut e),
        };
        let (set, packed) = chain::pair(
            lab,
            &current,
            &cutters.solid,
            step as u32,
            n + tool.faces.len() as u32,
            &mut e,
        );
        let (out, published) = lab.publish(&set, Op::Difference, capacity, e, true);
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
            let slots = n + tool.faces.len() as u32;
            let prior = if previous.is_some() {
                let old = super::destination(1, capacity);
                super::published(&old) + super::prepare_bytes(&old, n)
            } else {
                0
            };
            peak = peak.max(prior + packed + operation(1, 8 * slots, slots, capacity, true));
            snapshots.push(snapshot(lab, &set, &out, &format!("{id}_{}", step + 1)));
        }
        n = o.boolean.faces;
        previous = Some(published);
    }
    if warm {
        // Use the same conservative input and published-buffer charges as 3.6h.
        peak += input_bytes(std::slice::from_ref(&slab)) + input_bytes(&tools) + 32;
        eprintln!("ALLOCATION,{id},{peak}");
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
    let modes = std::env::var("MOPMESH_MODES").unwrap_or_else(|_| "face64,early256".to_owned());
    let mut variants = modes
        .split(',')
        .map(|mode| {
            if mode == "prefix256" {
                let verify = variant_shader(
                    concat!(env!("CARGO_MANIFEST_DIR"), "/shaders"),
                    "kernels::prepared_verify",
                    "bench_piece_prefix",
                );
                return (
                    mode.to_owned(),
                    Lab {
                        runtime: benchmark::prefix256(&d, &verify).unwrap(),
                        d: d.clone(),
                        q: q.clone(),
                    },
                );
            }
            if mode == "original" {
                let root =
                    std::env::var("MOPMESH_BASELINE").expect("set the baseline shader directory");
                let verify = app::shader_from(&root, "kernels::prepared_verify");
                let classify = app::shader_from(&root, "kernels::prepared_classify");
                return (
                    mode.to_owned(),
                    Lab {
                        runtime: benchmark::reference(&d, &verify, &classify).unwrap(),
                        d: d.clone(),
                        q: q.clone(),
                    },
                );
            }
            if matches!(
                mode,
                "directed"
                    | "bvh"
                    | "bvh_once"
                    | "adaptive"
                    | "capacity"
                    | "hybrid"
                    | "guarded"
                    | "counts"
            ) {
                return (
                    mode.to_owned(),
                    Lab {
                        runtime: schedule(mopmesh::workgroup::gpu::Runtime::new(&d), mode),
                        d: d.clone(),
                        q: q.clone(),
                    },
                );
            }
            if let Some(width) = mode.strip_prefix("validation") {
                let width = width.parse().expect("missing validation width");
                return (
                    mode.to_owned(),
                    Lab {
                        runtime: benchmark::validation(&d, [width; 2]).unwrap(),
                        d: d.clone(),
                        q: q.clone(),
                    },
                );
            }
            if matches!(mode, "default" | "count" | "skip" | "reuse") {
                return (
                    mode.to_owned(),
                    Lab {
                        runtime: if mode == "default" {
                            mopmesh::workgroup::gpu::Runtime::new(&d)
                        } else if mode == "reuse" {
                            mopmesh::workgroup::gpu::Runtime::with_contact_reuse(&d)
                        } else {
                            experiment(&d, mode == "skip")
                        },
                        d: d.clone(),
                        q: q.clone(),
                    },
                );
            }
            let split = mode
                .find(|c: char| c.is_ascii_digit())
                .expect("missing verification width");
            let lanes = mode[split..].parse().unwrap();
            let (striped, early) = match &mode[..split] {
                "face" => (false, false),
                "boxes" => (false, true),
                "piece" => (true, false),
                "early" => (true, true),
                _ => panic!("unknown mode {mode}"),
            };
            (
                mode.to_owned(),
                Lab {
                    runtime: benchmark::runtime(&d, lanes, striped, early, 64).unwrap(),
                    d: d.clone(),
                    q: q.clone(),
                },
            )
        })
        .collect::<Vec<_>>();
    let mut cases = [
        Some(Blocks(1)),
        Some(Blocks(64)),
        Some(Padded),
        Some(ManyBores),
        Some(Tiled(2, 1)),
        Some(Tiled(2, 11)),
        Some(Tiled(4, 1)),
        Some(Tiled(4, 3)),
        Some(Tiled(4, 7)),
        Some(Tiled(4, 11)),
        Some(Tiled(8, 1)),
        Some(Tiled(8, 11)),
        Some(Sparse(true)),
        Some(Sparse(false)),
        Some(Pocket),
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
            // Keep the original verification sweep stable. These validation
            // fixtures are opt-in through MOPMESH_CASES.
            if selected.is_none()
                && matches!(
                    case,
                    Some(Blocks(_) | Padded | ManyBores | Pocket | Tiled(..) | Sparse(_))
                )
            {
                continue;
            }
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

// Run the same live split through independently specialized verify and
// classify pipelines. Exercise non-powers of two and a narrower consumer.
#[test]
#[ignore = "requires Metal"]
fn lane_ownership_and_refusals() {
    use mopmesh::workgroup::{ClassificationStatus as C, RefinementStatus as R};
    let (d, q) = app::device();
    let make = |lanes, classifier| Lab {
        d: d.clone(),
        q: q.clone(),
        runtime: benchmark::runtime(&d, lanes, true, true, classifier).unwrap(),
    };
    let f = Case::Bore(8, false).fixture();
    let mut reference = None;
    let mut witness = None;
    for (width, striped) in [
        (64, false),
        (7, true),
        (32, true),
        (64, true),
        (128, true),
        (256, true),
    ] {
        let lab = Lab {
            d: d.clone(),
            q: q.clone(),
            runtime: benchmark::runtime(&d, width, striped, striped, 7).unwrap(),
        };
        let src = lab.operands(&f.shapes, &f.jobs, f.candidates);
        let mut e = d.create_command_encoder(&Default::default());
        let set = lab.classify(&src, true, &mut e);
        let out = lab.select(&set, Op::Difference, f.capacity, e);
        super::super::check_bore(&out[0], &ring(8));
        let got = snapshot(&lab, &set, &out, "width");
        if let Some(old) = &reference {
            assert!(old == &got);
        } else {
            reference = Some(got);
        }

        // A genuine crossing-order loss must keep the same two witnesses.
        let rings = super::super::super::corefine::rings;
        let src = lab.operands(
            &[rings(8_388_640., true), rings(8_388_640., false)],
            &[(0, 1)],
            576,
        );
        let o = lab.run(&src, Op::Difference, 128, true).remove(0);
        assert_eq!(o.split.status, R::Failed);
        assert_eq!(
            o.split.failure.unwrap().1,
            mopmesh::workgroup::RefinementFault::CrossingOrder
        );
        let key = (o.split.failure, o.split.second);
        assert_eq!(*witness.get_or_insert(key), key);
        assert_eq!(o.labels.status, C::NoSplit);
        assert_eq!(o.boolean.status, S::NoPair);
    }
    let f = Case::Disjoint.fixture();
    for (lanes, status) in [(1, R::WorkLimit), (64, R::Verified)] {
        let lab = make(lanes, 1);
        let src = lab.operands(&f.shapes, &f.jobs, f.candidates);
        let o = lab.run(&src, Op::Difference, f.capacity, true).remove(0);
        assert_eq!(o.split.status, status);
        if status == R::WorkLimit {
            assert_eq!((o.split.pieces, o.split.checks), ([0, 0], 0));
            assert_eq!(o.labels.status, C::NoSplit);
            assert_eq!(o.boolean.status, S::NoPair);
        } else {
            // One root per side fits in a single classification lane even
            // though a one-lane exhaustive fragment comparison cannot.
            assert_eq!(o.labels.status, C::Classified);
            assert_eq!(o.labels.queries, 2);
            assert_eq!(o.boolean.status, S::Valid);
        }
    }
    // Each operand has 182 disjoint tetrahedra. 364 probes * 728
    // opposite fragments exceeds a single lane's 262144 visit budget.
    let tetrahedra = |z: f32| {
        let mut s = Shape::default();
        for i in 0..182 {
            let (x, y) = ((i % 14) as f32 * 2., (i / 14) as f32 * 2.);
            let v = s.xyz.len() as u32;
            s.xyz.extend([
                [x, y, z, 1.],
                [x + 1., y, z, 1.],
                [x, y + 1., z, 1.],
                [x, y, z + 1., 1.],
            ]);
            for face in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
                s.faces.push(face.map(|i| v + i));
            }
        }
        s
    };
    for width in [1, 7] {
        let lab = make(256, width);
        let src = lab.operands(&[tetrahedra(2.), tetrahedra(5.)], &[(0, 1)], 1);
        let o = lab.run(&src, Op::Difference, 728, true).remove(0);
        assert_eq!(o.split.status, R::Verified, "{:?} {:?}", o.pairs, o.split);
        if width == 1 {
            assert_eq!(o.labels.status, C::Resource);
            assert_eq!(o.boolean.status, S::NoPair);
        } else {
            assert_eq!(o.labels.queries, 364);
            assert_eq!(o.boolean.status, S::Valid);
            assert_eq!(o.components, 182);
        }
    }
}

// Replay on a detached copy with no certificate, stale stamps and a stale
// pair. Exercise both the count-only and actual skip pipelines.
#[test]
#[ignore = "requires Metal"]
fn contact_reuse_needs_the_current_certificate_and_identity() {
    use mopmesh::workgroup::RefinementStatus as R;
    use workgroup::config::WorkgroupConfig;
    let (d, q) = device();
    let lab = Lab {
        runtime: experiment(&d, false),
        d,
        q,
    };
    let f = Case::Disjoint.fixture();
    let src = lab.operands(&f.shapes, &f.jobs, f.candidates);
    let mut e = lab.d.create_command_encoder(&Default::default());
    let set = lab.classify(&src, true, &mut e);
    let input = app::finish(&lab.d, &lab.q, e, &[set.split.reports(), set.split.faces()]);
    let (report, rows) = input.split_at(16);
    let valid = RefinementReport::from_bytes(bytemuck::cast_slice(report)).unwrap();
    assert_eq!(valid.status, R::Verified);
    let mut prior = report.to_vec();
    prior[4] = 1; // successful SPLIT
    prior[14] = 0;
    let code = contact_shader(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"),
        "verify_reuse",
    );
    let module = lab.d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("contact reuse audit"),
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    for skip in [false, true] {
        let mut prior = prior.clone();
        let kernel = app::Kernel::specialized(
            &lab.d,
            &module,
            "prepared_verify",
            Some(WorkgroupConfig::linear(256).with_scratch_words(256)),
            &[("1004", u32::from(skip) as f64)],
        );
        let counts = set.split.eligible_contacts.as_ref().unwrap();
        let run = |prior: &[u32], rows: &[u32], cert: &wgpu::Buffer| {
            let pass = kernel.bind(&[
                (0, src.solid.surface().descriptors()),
                (1, &app::storage(&lab.d, "prior", prior)),
                (2, &app::storage(&lab.d, "rows", rows)),
                (3, set.split.links()),
                (4, cert),
                (5, counts),
                (6, set.split.reports()),
            ]);
            let mut e = lab.d.create_command_encoder(&Default::default());
            pass.encode(&mut e, 1u32);
            let words = app::finish(&lab.d, &lab.q, e, &[set.split.reports(), counts]);
            (
                RefinementReport::from_bytes(bytemuck::cast_slice(&words[..16])).unwrap(),
                words[16],
            )
        };
        let cert = src.solid.reports();
        assert!(valid.checks > 0);
        assert_eq!(run(&prior, rows, cert), (valid, valid.checks));
        let absent = app::storage(&lab.d, "uncertified", &[0u32; 16]);
        assert_eq!(run(&prior, rows, &absent), (valid, 0));
        let mut stale = rows.to_vec();
        for row in stale.as_chunks_mut::<368>().0 {
            row[367] = row[367].wrapping_add(1);
        }
        assert_eq!(run(&prior, &stale, cert), (valid, 0));
        prior[2] += 1;
        let (invalid, n) = run(&prior, rows, cert);
        assert_eq!((invalid.status, invalid.pieces, n), (R::Stale, [0, 0], 0));
    }
}
