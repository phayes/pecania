//! Single dispatch per ordered pair, one workgroup per independent job.
//! Reuse scratch in queue order. Output slots stay live through readback.
use super::*;
use std::sync::mpsc;

#[derive(Clone, Copy, Debug)]
enum Policy {
    Full,
    Direct,
    One,
    Eighth,
    Half,
    All,
    Count,
}
use Policy::*;

impl Policy {
    fn kernel(self) -> usize {
        match self {
            Full => 0,
            Direct => 1,
            Count => 2,
            _ => 3,
        }
    }
    fn force(self, n: usize, at: usize, turn: usize) -> bool {
        let phase = (at + turn.wrapping_mul(37)) % n;
        match self {
            One => phase == 0,
            Eighth => phase.is_multiple_of(8),
            Half => phase.is_multiple_of(2),
            All => true,
            _ => false,
        }
    }
}

struct Tile {
    output: Output,
    mask: wgpu::Buffer,
    passes: Vec<app::Pass>,
    bytes: u64,
}
impl Tile {
    fn new(lab: &Lab, pair: &Pair, plans: &[Kernels], cap: u32) -> Self {
        let n = u64::from(pair.count);
        let m = n * u64::from(cap);
        let args = app::storage(
            &lab.d,
            "options",
            &[pair.candidates, 262144, Op::Difference as u32, cap],
        );
        let output = Output {
            origins: buffer(lab, 4 * m),
            positions: buffer(lab, 48 * m),
            indices: buffer(lab, 12 * m),
            counts: buffer(lab, 8 * n),
            reports: buffer(lab, 4 * RESULT as u64 * n),
        };
        let temp = buffer(lab, 16 * m);
        let mask = buffer(lab, 4 * n);
        let mut bindings = pair
            .bindings
            .iter()
            .enumerate()
            .map(|(i, b)| (i as u32, b))
            .collect::<Vec<_>>();
        bindings.extend([
            (13, &output.origins),
            (14, &temp),
            (15, &output.positions),
            (16, &output.indices),
            (17, &output.counts),
            (18, &args),
            (19, &output.reports),
        ]);
        let mut passes = plans[..3]
            .iter()
            .map(|k| k.first.bind(&bindings))
            .collect::<Vec<_>>();
        bindings.push((21, &mask));
        passes.push(plans[3].first.bind(&bindings));
        let bytes = bindings[13..].iter().map(|(_, b)| b.size()).sum();
        Self {
            output,
            mask,
            passes,
            bytes,
        }
    }
}

struct Flight {
    tiles: Vec<Tile>,
    timer: Timer,
    readback: wgpu::Buffer,
}

struct Pending {
    index: wgpu::SubmissionIndex,
    done: mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
}

impl Flight {
    fn new(lab: &Lab, pair: &Pair, plans: &[Kernels], cap: u32, n: usize) -> Self {
        let ticks = n / (pair.count as usize);
        assert!(n.is_multiple_of(pair.count as usize) && ticks <= 160);
        let tiles = (0..ticks)
            .map(|_| Tile::new(lab, pair, plans, cap))
            .collect();
        let readback = lab.d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Boolean stream results"),
            size: (4 * n * (RESULT + 2) + 16 * ticks) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            tiles,
            timer: Timer::new(&lab.d),
            readback,
        }
    }
    fn bytes(&self) -> u64 {
        self.tiles.iter().map(|t| t.bytes).sum::<u64>()
            + self.timer.resolve.size()
            + self.readback.size()
    }
    // A different policy already wrote the same mesh to these slots.
    // On each untimed audit, force every live output to be written anew.
    fn poison(&self, lab: &Lab) {
        let invalid = vec![0xff; self.tiles[0].output.positions.size() as usize];
        for tile in &self.tiles {
            let out = &tile.output;
            for b in [
                &out.positions,
                &out.indices,
                &out.origins,
                &out.counts,
                &out.reports,
            ] {
                lab.q.write_buffer(b, 0, &invalid[..b.size() as usize]);
            }
        }
    }

    fn submit(
        &self,
        lab: &Lab,
        width: usize,
        policy: Policy,
        turn: usize,
        copy_only: bool,
    ) -> Pending {
        let mut e = lab.d.create_command_encoder(&Default::default());
        let n = self.tiles.len() * width;
        let mut offset = 0;
        for (j, t) in self.tiles.iter().enumerate() {
            if !copy_only {
                if policy.kernel() == 3 {
                    let flags = (0..width)
                        .map(|i| u32::from(policy.force(n, j * width + i, turn)))
                        .collect::<Vec<_>>();
                    lab.q.write_buffer(&t.mask, 0, bytemuck::cast_slice(&flags));
                }
                t.passes[policy.kernel()].encode_timed(
                    &mut e,
                    width as u32,
                    Some(wgpu::ComputePassTimestampWrites {
                        query_set: &self.timer.set,
                        beginning_of_pass_write_index: Some(2 * j as u32),
                        end_of_pass_write_index: Some(2 * j as u32 + 1),
                    }),
                );
            }
            for b in [&t.output.reports, &t.output.counts] {
                e.copy_buffer_to_buffer(b, 0, &self.readback, offset, b.size());
                offset += b.size();
            }
        }
        if !copy_only {
            e.resolve_query_set(
                &self.timer.set,
                0..2 * self.tiles.len() as u32,
                &self.timer.resolve,
                0,
            );
            e.copy_buffer_to_buffer(
                &self.timer.resolve,
                0,
                &self.readback,
                offset,
                16 * self.tiles.len() as u64,
            );
        }
        let index = lab.q.submit([e.finish()]).unwrap();
        let (tx, done) = mpsc::channel();
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        Pending { index, done }
    }
    fn collect(&self, lab: &Lab, p: Pending) -> Vec<u32> {
        lab.d
            .poll(wgpu::PollType::Wait {
                submission_index: Some(p.index),
                timeout: Some(std::time::Duration::from_secs(60)),
            })
            .unwrap();
        p.done.try_recv().unwrap().unwrap();
        let words =
            bytemuck::cast_slice(&self.readback.slice(..).get_mapped_range().unwrap()).to_vec();
        self.readback.unmap();
        words
    }
}

struct References {
    isolated: Vec<Vec<Run>>,
    cap: u32,
    slots: u32,
    candidates: u32,
    width: usize,
    n: usize,
}

impl References {
    fn check(
        &self,
        lab: &Lab,
        p: Policy,
        turn: usize,
        raw: &[u32],
        inspect: Option<&Flight>,
    ) -> (f64, [usize; 5]) {
        let (data, clock) = raw.split_at(self.n * (RESULT + 2));
        let mut routes = [0; 5];
        for (j, block) in data.chunks_exact(self.width * (RESULT + 2)).enumerate() {
            let live = inspect.map(|flight| {
                let out = &flight.tiles[j].output;
                read(lab, &[&out.positions, &out.indices, &out.origins])
            });
            for i in 0..self.width {
                let index = j * self.width + i;
                let choice = match p.kernel() {
                    3 if !p.force(self.n, index, turn) => 1,
                    k => k,
                };
                let expected = &self.isolated[index % self.isolated.len()][choice];
                let actual = &block[i * RESULT..][..RESULT];
                let mut r: [u32; RESULT] = expected.report(0).try_into().unwrap();
                r[6] += i as u32 * self.candidates;
                for k in [21, 37] {
                    r[k] += i as u32 * self.slots;
                }
                if r[53] == 2 {
                    r[57] += i as u32 * self.slots;
                }
                assert_eq!(actual, r, "{p:?} job {index} turn {turn}");
                assert_eq!(
                    block[self.width * RESULT + 2 * i..][..2],
                    expected.raw[RESULT..]
                );
                // Complete, direct, early complete, late complete, refused.
                let bin = if r[53] != 2 {
                    4
                } else if choice == 0 {
                    0
                } else if r[20] == DIRECT {
                    1
                } else if r[46] >> 28 >= 6 {
                    2
                } else {
                    3
                };
                routes[bin] += 1;
                if let Some(words) = live.as_ref().filter(|_| r[53] == 2) {
                    let k = self.cap as usize;
                    let m = k * self.width;
                    let f = r[55] as usize;
                    let v = r[56] as usize;
                    assert!(words[12 * i * k..][..4 * v] == expected.xyz[..4 * v]);
                    assert!(words[12 * m + 3 * i * k..][..3 * f] == expected.ids[..3 * f]);
                    assert!(words[15 * m + i * k..][..f] == expected.origins[..f]);
                }
            }
        }
        let ticks = clock
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| {
                let start = u64::from(x[0]) | (u64::from(x[1]) << 32);
                let end = u64::from(x[2]) | (u64::from(x[3]) << 32);
                end.checked_sub(start).unwrap()
            })
            .sum::<u64>();
        (
            ticks as f64 * f64::from(lab.q.get_timestamp_period()) / 1e6,
            routes,
        )
    }
}

// A single FIFO queue orders shared scratch. Every tile has its
// own output. Both banks retain all results until the last report.
fn measure(
    lab: &Lab,
    plans: &[Kernels],
    src: &Operands,
    jobs: &[PairJob],
    n: usize,
    mixed: bool,
    smoke: bool,
) {
    let width = n.min(16);
    let cap = 4096;
    let layout = SplitLayout::Wide;
    let forced = plan(lab, layout, &["subgroups"], Some(&["bench_force_recovery"]));
    let isolated = jobs
        .iter()
        .map(|job| {
            let one = Pair::new(lab, src, &[*job], layout);
            let mut refs = plans[..3]
                .iter()
                .map(|k| run(lab, &one, k, Op::Difference, cap))
                .collect::<Vec<_>>();
            refs[2].same_retry(&refs[1], 0, cap);
            if refs[1].report(0)[20] != DIRECT {
                refs[1].same_retry(&refs[0], 0, cap);
            }
            if !mixed {
                assert_eq!(refs[1].report(0)[20], DIRECT);
                let r = run(lab, &one, &forced, Op::Difference, cap);
                r.same_retry(&refs[0], 0, cap);
                assert_eq!(r.report(0)[46] >> 28, 5);
                refs.push(r);
            }
            refs
        })
        .collect();
    let tile_jobs = jobs.iter().copied().cycle().take(width).collect::<Vec<_>>();
    let begin = Instant::now();
    let pair = Pair::new(lab, src, &tile_jobs, layout);
    let banks = [0, 1].map(|_| Flight::new(lab, &pair, plans, cap, n));
    let allocate = begin.elapsed().as_secs_f64() * 1000.;
    let refs = References {
        isolated,
        cap,
        slots: src.slots,
        candidates: pair.candidates,
        width,
        n,
    };
    let inputs = pair.bindings[1..6].iter().map(|x| x.size()).sum::<u64>();
    let scratch =
        pair.bindings[6..].iter().map(|x| x.size()).sum::<u64>() + pair.bindings[0].size();
    let reserved = banks.iter().map(Flight::bytes).sum::<u64>();
    println!("STREAM_MEM,{mixed},{n},{width},{inputs},{scratch},{reserved},{allocate:.6}");
    let policies = if mixed {
        &[Full, Direct, Count][..]
    } else {
        &[Full, Direct, One, Eighth, Half, All][..]
    };
    // Reuse both banks, varying forced slots and run order. Audit every
    // live mesh outside timing on the two warmups. Check reports, counts,
    // witnesses and refusals against isolated references on every run.
    for turn in 0..if smoke { 4 } else { 22 } {
        for i in 0..policies.len() {
            let j = (i + turn / 2) % policies.len();
            let policy = policies[if turn % 2 == 0 {
                j
            } else {
                policies.len() - 1 - j
            }];
            let flight = &banks[turn % 2];
            if turn < 2 {
                flight.poison(lab);
            }
            let start = Instant::now();
            let ticket = flight.submit(lab, width, policy, turn, false);
            let raw = flight.collect(lab, ticket);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let (gpu, counts) = refs.check(lab, policy, turn, &raw, (turn < 2).then_some(flight));
            if turn >= 2 {
                println!("STREAM_LAT,{mixed},{n},{policy:?},{turn},{ms:.6},{gpu:.6},{counts:?}");
            }
        }
    }
    for turn in 0..if smoke { 2 } else { 20 } {
        let flight = &banks[turn % 2];
        let start = Instant::now();
        let ticket = flight.submit(lab, width, Full, turn, true);
        let _ = flight.collect(lab, ticket);
        println!(
            "STREAM_COPY,{mixed},{n},{turn},{:.6}",
            start.elapsed().as_secs_f64() * 1000.
        );
    }
    let depth = 2;
    let repetitions = if smoke { 4 } else { 8 };
    for &p in policies.iter().chain(policies.iter().rev()) {
        let mut pending = std::collections::VecDeque::new();
        let mut checks = vec![];
        let clock = Instant::now();
        for turn in 0..repetitions + depth {
            let flight = &banks[turn % depth];
            if turn >= depth {
                let ticket = pending.pop_front().unwrap();
                let raw = flight.collect(lab, ticket);
                checks.push(raw);
            }
            if turn < repetitions {
                pending.push_back(flight.submit(lab, width, p, turn, false));
            }
        }
        let ms = clock.elapsed().as_secs_f64() * 1000.;
        let mut gpu = 0.;
        for (turn, raw) in checks.iter().enumerate() {
            let (g, _) = refs.check(lab, p, turn, raw, None);
            gpu += g;
        }
        println!(
            "STREAM_RATE,{mixed},{n},{p:?},{depth},{},{ms:.6},{gpu:.6}",
            repetitions
        );
    }
}

fn campaign(smoke: bool) {
    use super::super::super::super::super::differences::corpus_cases;
    if std::env::var_os("MOPMESH_CORPUS").is_none() {
        return;
    }
    let lab = subgroup_device();
    let cases = corpus_cases();
    assert_eq!(cases.len(), 134);
    let layout = SplitLayout::Wide;
    let plans = [
        None,
        Some(&[][..]),
        Some(COUNTED),
        Some(&["bench_stream_recovery"][..]),
    ]
    .map(|m| plan(&lab, layout, &["subgroups"], m));
    for mixed in [false, true] {
        let chosen = if mixed {
            &[0, 1, 3, 6, 9, 12, 13, 14][..]
        } else {
            &[0][..]
        };
        let shapes = chosen
            .iter()
            .flat_map(|&i| cases[i].1.clone())
            .collect::<Vec<_>>();
        let jobs = (0..chosen.len() as u32)
            .map(|j| PairJob::new(2 * j, 2 * j + 1, 1, 1))
            .collect::<Vec<_>>();
        let mut src = prepare(&lab, &shapes, &jobs);
        src.candidates = chosen.iter().map(|&i| cases[i].2).max().unwrap();
        let sizes = if smoke {
            &[8, 32][..]
        } else {
            &[8, 32, 128, 512][..]
        };
        for &n in sizes {
            measure(&lab, &plans, &src, &jobs, n, mixed, smoke);
        }
    }
}

#[test]
#[ignore = "strict Metal, check timing and repeated output banks against isolated jobs"]
fn stream_smoke() {
    campaign(true);
}

#[test]
#[ignore = "strict Metal, full latency and multiple batches in flight"]
fn stream_load() {
    campaign(false);
}
