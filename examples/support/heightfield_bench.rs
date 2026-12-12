//! Time the same refinement passes used by the public example.
//! MOPMESH_BENCH=1 cargo test --release --no-default-features --features flat-gpu \
//!     --example heightfield growing_tiles_benchmark -- --ignored --nocapture
use super::*;
use std::{cell::Cell, time::Instant};

pub(super) struct Timer {
    pub(super) queries: wgpu::QuerySet,
    pub(super) resolved: Buffer,
    micros: Cell<f64>,
    start: Cell<Option<Instant>>,
    encode: Cell<f64>,
}

impl Timer {
    pub(super) fn recorded(&self) {
        if let Some(start) = self.start.take() {
            self.encode.set(start.elapsed().as_secs_f64() * 1e6);
        }
    }

    pub(super) fn read(&self, tail: &mut &[u32], period_ns: f32) {
        let stamps: Vec<[u32; 2]> = support::take(tail, 2);
        let ticks = |i: usize| u64::from(stamps[i][0]) | (u64::from(stamps[i][1]) << 32);
        assert!(ticks(1) > ticks(0), "invalid GPU timestamps {stamps:?}");
        self.micros
            .set((ticks(1) - ticks(0)) as f64 * f64::from(period_ns) / 1000.);
    }
}

fn app() -> App {
    let adapter =
        pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default())).unwrap();
    let info = adapter.get_info();
    println!("{} {:?} {:?}", info.name, info.backend, info.device_type);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .unwrap();
    let timer = Timer {
        queries: device.create_query_set(&wgpu::QuerySetDescriptor {
            count: 2,
            label: Some("refinement span"),
            ty: wgpu::QueryType::Timestamp,
        }),
        resolved: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("refinement timestamps"),
            size: 16,
            usage: Usage::QUERY_RESOLVE | Usage::COPY_SRC,
            mapped_at_creation: false,
        }),
        micros: Cell::new(0.),
        start: Cell::new(None),
        encode: Cell::new(0.),
    };
    let mut app = App::with_device(device, queue);
    app.timer = Some(timer);
    app
}

#[derive(Default)]
struct Measurements {
    gpu: Vec<f64>,
    encode: Vec<f64>,
    total: Vec<f64>,
}

// Median of each half and median of the complete sample.
fn quartiles(values: &[f64]) -> [f64; 3] {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    assert!(sorted.len().is_multiple_of(4));
    [1, 2, 3].map(|i| {
        let j = i * sorted.len() / 4;
        (sorted[j - 1] + sorted[j]) * 0.5
    })
}

fn compare(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    let delta: Vec<_> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    let [l, m, h] = quartiles(&delta);
    let positive = delta.iter().filter(|&&d| d > 0.).count();
    println!(
        "{label} paired={m:.1} [{l:.1},{h:.1}] positive={positive}/{}",
        delta.len()
    );
}

const WARMUPS: usize = 6;
const RUNS: usize = 24;
const ORDER: [usize; 6] = [0, 1, 5, 2, 4, 3];

#[test]
#[ignore = "benchmark, requires timestamp queries and MOPMESH_BENCH=1"]
fn growing_tiles_benchmark() {
    if std::env::var_os("MOPMESH_BENCH").is_none() {
        return;
    }
    let app = app();
    let timer = app.timer.as_ref().unwrap();
    println!("ns per GPU tick {}", app.queue.get_timestamp_period());
    let base = [terrain(5, 2), terrain(4, 4), terrain(3, 32), terrain(5, 2)];
    let lanes = 64;
    let start = Instant::now();
    let mut prepared = app.prepare(lanes);
    println!("rounds per list {}", prepared.rounds_per_list);
    println!(
        "one-time pipeline preparation {:.2} ms",
        start.elapsed().as_secs_f64() * 1000.
    );
    println!("{lanes} lanes, {WARMUPS} warmups then {RUNS} samples, microseconds");
    for n in [1, 8, 64, 256] {
        let tiles: Vec<_> = base.iter().cycle().take(n).cloned().collect();
        let mut idle = tiles.clone();
        for t in &mut idle {
            t.tolerance = 1000;
        }
        let full = Scene::new(&tiles, 64, 64, true);
        let dirty = Scene::new(&tiles, 64, 64, false);
        let grow = Scene::new(&tiles, 1, 64, false);
        let empty = Scene::new(&idle, 64, 64, false);
        let initial = Instant::now();
        let reference = prepared.run(&full, 4, 60);
        println!(
            "n={n} reference wall {:.2} ms",
            initial.elapsed().as_secs_f64() * 1000.
        );
        tests::verify(&tiles, &reference);
        let last = reference.states.iter().map(|s| s.passes).max().unwrap();
        assert!((5..=64).contains(&last));
        let control = prepared.run(&empty, 1, 1);
        tests::verify(&idle, &control);
        assert!(
            control
                .states
                .iter()
                .all(|s| s.passes == 1 && s.inserted + s.splits == 0)
        );
        // Tight uses an offline oracle for these particular inputs.
        // All variants reuse the same prepared pipelines.
        let scenes = [
            ("rescan", &full, 64, &reference),
            ("dirty", &dirty, 64, &reference),
            ("grow", &grow, 64, &reference),
            ("tight", &dirty, last, &reference),
            ("idle64", &empty, 64, &control),
            ("idle2", &empty, 2, &control),
        ];
        let mut samples: [Measurements; 6] = Default::default();
        for round in 0..RUNS + WARMUPS {
            // Each block of six trials balances positions and all 30
            // directed within-trial neighbor pairs exactly once.
            for k in ORDER {
                let idx = (round + k) % 6;
                let (name, scene, budget, expected) = scenes[idx];
                let first = 4.min(budget - 1);
                timer.micros.set(0.);
                let start = Instant::now();
                timer.start.set(Some(start));
                let result = prepared.run(scene, first, budget - first);
                let wall = start.elapsed().as_secs_f64() * 1e6;
                let gpu = timer.micros.get();
                let encode = timer.encode.get();
                assert!(gpu > 0. && gpu.is_finite() && encode > 0. && encode <= wall);
                tests::same_live(&result, expected);
                let sum = |f: fn(&State) -> u32| result.states.iter().map(f).sum::<u32>();
                let evaluated = sum(|s| s.evaluated);
                let total = sum(|s| s.full_work);
                let paused = sum(|s| s.pauses);
                assert_eq!(paused > 0, idx == 2);
                assert_eq!(evaluated == total, idx == 0 || idx >= 4);
                if round >= WARMUPS {
                    samples[idx].gpu.push(gpu);
                    samples[idx].encode.push(encode);
                    samples[idx].total.push(wall);
                    println!(
                        "raw,{n},{},{name},{gpu:.2},{encode:.2},{wall:.2}",
                        round - WARMUPS
                    );
                }
                if round == 0 {
                    let faces = result
                        .batch
                        .layout()
                        .meshes()
                        .iter()
                        .map(|m| m.face_count)
                        .sum::<u32>();
                    let active = sum(|s| s.passes);
                    println!(
                        "n={n} {name} budget={budget} active_tile_rounds={active} faces={faces} evaluations={evaluated}/{total} pauses={paused}"
                    );
                }
            }
        }
        for ((name, _, _, _), s) in scenes.iter().zip(&samples) {
            let [l, m, h] = quartiles(&s.gpu);
            let [_, wm, _] = quartiles(&s.total);
            let [_, em, _] = quartiles(&s.encode);
            println!("n={n} {name} gpu={m:.1} [{l:.1},{h:.1}] encode={em:.1} wall={wm:.1}");
        }
        for (label, a, b) in [
            ("rescan-dirty", 0, 1),
            ("grow-dirty", 2, 1),
            ("dirty-tight", 1, 3),
            ("idle64-idle2", 4, 5),
        ] {
            compare(
                &format!("n={n} {label} gpu"),
                &samples[a].gpu,
                &samples[b].gpu,
            );
        }
        if n == 1 || n == 256 {
            refresh_sweep(&mut prepared, n, "dirty", &dirty);
        }
        if n == 256 {
            refresh_sweep(&mut prepared, n, "grow", &grow);
            refresh_sweep(&mut prepared, n, "idle", &empty);
            let mut skew = idle.clone();
            skew[0] = tiles[0].clone();
            let uneven = Scene::new(&skew, 64, 64, false);
            let out = prepared.run(&uneven, 4, 60);
            tests::verify(&skew, &out);
            assert!(out.states[0].passes > 16);
            assert!(out.states[1..].iter().all(|s| s.passes == 1));
            refresh_sweep(&mut prepared, n, "skew", &uneven);
            // Both paths use the same warm modules and the same seven kernels.
            // Driver caches may survive pipeline recreation.
            let mut reuse = Measurements::default();
            let mut recreate = Measurements::default();
            for round in 0..WARMUPS + RUNS {
                for k in 0..2 {
                    let fresh = (round + k) % 2 == 0;
                    let (name, sample) = if fresh {
                        ("recreate", &mut recreate)
                    } else {
                        ("reuse", &mut reuse)
                    };
                    let start = Instant::now();
                    timer.start.set(Some(start));
                    let kernels = fresh.then(|| app.prepare(lanes));
                    let out = kernels.as_ref().unwrap_or(&prepared).run(&dirty, 4, 60);
                    drop(kernels);
                    let wall = start.elapsed().as_secs_f64() * 1e6;
                    let encode = timer.encode.get();
                    tests::same_live(&out, &reference);
                    if round >= WARMUPS {
                        sample.encode.push(encode);
                        sample.total.push(wall);
                        sample.gpu.push(timer.micros.get());
                        println!(
                            "raw,{n},{},{name},{:.2},{encode:.2},{wall:.2}",
                            round - WARMUPS,
                            timer.micros.get()
                        );
                    }
                }
            }
            for (name, sample) in [("reuse", &reuse), ("recreate", &recreate)] {
                println!(
                    "n={n} {name} gpu={:.1} encode={:.1} wall={:.1}",
                    quartiles(&sample.gpu)[1],
                    quartiles(&sample.encode)[1],
                    quartiles(&sample.total)[1]
                );
            }
            compare("recreate-reuse setup", &recreate.encode, &reuse.encode);
            compare("recreate-reuse wall", &recreate.total, &reuse.total);
            compare("recreate-reuse gpu", &recreate.gpu, &reuse.gpu);
        }
    }
}

// Change just the number of editing rounds per list. The total budget,
// phase boundary, inputs, kernels and two dispatches per round stay fixed.
fn refresh_sweep(prepared: &mut Refinement<'_>, n: usize, name: &str, scene: &Scene) {
    let baseline = prepared.rounds_per_list;
    let timer = prepared.app.timer.as_ref().unwrap();
    let spans = [1, 2, 4, 8, 16, 64];
    let mut samples: [Measurements; 6] = Default::default();
    prepared.rounds_per_list = NonZeroU32::MIN;
    let expected = prepared.run(scene, 4, 60);
    for round in 0..RUNS + WARMUPS {
        for k in ORDER {
            let index = (round + k) % spans.len();
            let span = spans[index];
            prepared.rounds_per_list = NonZeroU32::new(span).unwrap();
            let start = Instant::now();
            timer.start.set(Some(start));
            let result = prepared.run(scene, 4, 60);
            let wall = start.elapsed().as_secs_f64() * 1e6;
            assert_eq!(result, expected);
            if round >= WARMUPS {
                let gpu = timer.micros.get();
                let encode = timer.encode.get();
                samples[index].gpu.push(gpu);
                samples[index].encode.push(encode);
                samples[index].total.push(wall);
                println!(
                    "raw,{n},{},{name}-{span},{gpu:.2},{encode:.2},{wall:.2}",
                    round - WARMUPS
                );
            }
        }
    }
    for (i, sample) in samples.iter().enumerate() {
        let span = spans[i];
        let [l, m, h] = quartiles(&sample.gpu);
        println!(
            "list n={n} {name} span={span} gpu={m:.1} [{l:.1},{h:.1}] encode={:.1} wall={:.1}",
            quartiles(&sample.encode)[1],
            quartiles(&sample.total)[1]
        );
        if i > 0 {
            compare(
                &format!("n={n} {name} span=1-{span} gpu"),
                &samples[0].gpu,
                &sample.gpu,
            );
        }
    }
    prepared.rounds_per_list = baseline;
}
