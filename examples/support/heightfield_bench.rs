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

fn compare(label: &str, a: &Measurements, b: &Measurements) {
    let delta: Vec<_> = a.gpu.iter().zip(&b.gpu).map(|(a, b)| a - b).collect();
    let [l, m, h] = quartiles(&delta);
    let positive = delta.iter().filter(|&&d| d > 0.).count();
    println!(
        "{label} paired gpu={m:.1} [{l:.1},{h:.1}] positive={positive}/{}",
        delta.len()
    );
}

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
    const WARMUPS: usize = 6;
    const RUNS: usize = 24;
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
        let reference = app.run(&full, lanes, 4, 60);
        tests::verify(&tiles, &reference);
        let last = reference.states.iter().map(|s| s.passes).max().unwrap();
        assert!((5..=64).contains(&last));
        let control = app.run(&empty, lanes, 1, 1);
        tests::verify(&idle, &control);
        assert!(
            control
                .states
                .iter()
                .all(|s| s.passes == 1 && s.inserted + s.splits == 0)
        );
        // Tight uses an offline oracle for these particular inputs.
        // All variants create pipelines for both phases.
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
            for k in [0, 1, 5, 2, 4, 3] {
                let idx = (round + k) % 6;
                let (name, scene, budget, expected) = scenes[idx];
                let first = 4.min(budget - 1);
                timer.micros.set(0.);
                let start = Instant::now();
                timer.start.set(Some(start));
                let result = app.run(scene, lanes, first, budget - first);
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
            compare(&format!("n={n} {label}"), &samples[a], &samples[b]);
        }
    }
}
