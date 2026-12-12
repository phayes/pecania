//! Compare scanning all bid slots with dispatching only the deferred ones.
//! Hold validation, replica transfer and publication fixed across both.
use super::*;
use cases::{LOST, OFF};
use growth::Growth;
use wgpu::util::DeviceExt;

struct Scheduler {
    scan: Kernel,
    enqueue: Kernel,
    bid_queued: Kernel,
}

impl Scheduler {
    fn new(device: &wgpu::Device, program: &Program) -> Self {
        let kernel = |name| Kernel::new(device, &program.module, name, None);
        Self {
            scan: kernel("rescan"),
            enqueue: kernel("enqueue"),
            bid_queued: kernel("bid_queued"),
        }
    }

    fn prepare(
        &self,
        device: &wgpu::Device,
        program: &Program,
        scene: &Scene,
        queued: bool,
    ) -> Schedule {
        let upload = || Input::upload(device, &scene.original, &scene.refs, &scene.requests);
        let first = Round::bind(device, upload(), program);
        let step = |prev: &Round| {
            let old = &prev.input;
            let mut input = upload();
            let n = u64::from(prev.n);
            // With a queue, the job array's second half holds stable
            // slot indices. Keep the indirect dispatch buffer separate.
            let mut args = None;
            let bid = if queued {
                input.jobs = buffer(device, "jobs and slot queue", 2 * n * 3 * 16);
                args = Some(
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("deferred dispatch"),
                        contents: bytemuck::cast_slice(&[0u32, 1, 1]),
                        usage: Usage::STORAGE | Usage::INDIRECT | Usage::COPY_DST | Usage::COPY_SRC,
                    }),
                );
                &self.bid_queued
            } else {
                &program.bid
            };
            assert_eq!(input.jobs.size(), (if queued { 2 } else { 1 }) * 3 * n * 16);
            assert_eq!(old.gpu.layout(), input.gpu.layout());
            let mut bindings = vec![
                (2, &old.before.surfaces),
                (3, &old.before.elements),
                (5, &old.jobs),
                (7, &prev.plans),
                (14, &input.before.surfaces),
                (15, &input.before.elements),
                (16, &input.jobs),
            ];
            let reissue = if let Some(count) = &args {
                bindings.push((19, count));
                self.enqueue.bind(&bindings)
            } else {
                self.scan.bind(&bindings)
            };
            let next = Round::bind_with_bid(device, input, program, bid);
            let transfer = Growth::bind(device, program, prev, next);
            Step {
                transfer,
                reissue,
                args,
            }
        };
        let second = step(&first);
        let third = step(&second.transfer.next);
        Schedule {
            first,
            rest: [second, third],
        }
    }
}

struct Step {
    transfer: Growth,
    reissue: support::Pass,
    args: Option<wgpu::Buffer>,
}

impl Step {
    fn encode(&self, enc: &mut wgpu::CommandEncoder, timing: Option<(&wgpu::QuerySet, u32)>) {
        let r = &self.transfer.next;
        self.transfer.relocate(enc);
        r.begin_trial(enc);
        let bids: support::Dispatch<'_> = if let Some(args) = &self.args {
            enc.clear_buffer(args, 0, Some(4));
            // Unqueued slots must never retain a winning ticket from
            // an earlier run. Zero means disabled and unclaimed.
            enc.clear_buffer(&r.plans, 0, None);
            args.into()
        } else {
            (3 * r.n).into()
        };
        // The queue may be empty. Stamp the two nonempty passes
        // surrounding the bids, including the cost of compaction.
        let stamp = |begin: bool| {
            timing.map(|(query_set, i)| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: begin.then_some(i),
                end_of_pass_write_index: (!begin).then_some(i + 1),
            })
        };
        self.reissue.encode_timed(enc, 3 * r.n, stamp(true));
        r.arbitrate(enc, bids, stamp(false));
        r.finish(enc);
    }

    fn check_jobs(&self, device: &wgpu::Device, queue: &wgpu::Queue, expected: &[Jobs]) {
        let mut out = vec![&self.transfer.next.input.jobs];
        out.extend(self.args.iter());
        let raw = support::finish(
            device,
            queue,
            device.create_command_encoder(&Default::default()),
            &out,
        );
        let mut words = raw.as_slice();
        assert_eq!(take::<Jobs>(&mut words, expected.len()), expected);
        if self.args.is_some() {
            let slots = take::<Row>(&mut words, 3 * expected.len());
            let active: Vec<_> = expected
                .iter()
                .flatten()
                .enumerate()
                .filter_map(|(i, &r)| (r != OFF).then_some(i as u32))
                .collect();
            assert_eq!(take::<u32>(&mut words, 3), [active.len() as u32, 1, 1]);
            let mut got: Vec<_> = slots[..active.len()].iter().map(|r| r[0]).collect();
            got.sort_unstable();
            assert_eq!(got, active);
        }
        assert!(words.is_empty());
    }
}

struct Schedule {
    first: Round,
    rest: [Step; 2],
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Stats {
    wins: [usize; 3],
    retries: usize,
    max_wait: usize,
}

impl Stats {
    fn count(&mut self, round: usize, trial: &Trial) {
        for p in trial.plans.iter().flatten() {
            if round > 0 && matches!(p.status, WON | LOST) {
                self.retries += 1;
            }
            if p.status == WON {
                self.wins[round] += 1;
                self.max_wait = self.max_wait.max(round);
            }
        }
    }
}

impl Schedule {
    fn encode(&self, enc: &mut wgpu::CommandEncoder) {
        self.record(enc, None);
    }

    fn record(&self, enc: &mut wgpu::CommandEncoder, queries: Option<&wgpu::QuerySet>) {
        self.first.encode(enc);
        for (i, step) in self.rest.iter().enumerate() {
            step.encode(enc, queries.map(|q| (q, 1 + 2 * i as u32)));
        }
    }

    fn bytes(&self) -> u64 {
        // Keep all three snapshots live to validate the entire history.
        let [input, temp, ..] = memory(&self.first);
        self.rest.iter().fold(input + temp, |sum, step| {
            let [src, temp, ..] = memory(&step.transfer.next);
            sum + src + temp + step.args.as_ref().map_or(0, wgpu::Buffer::size)
        })
    }

    fn check(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        case: Case,
    ) -> (Stats, Vec<Trial>) {
        let trial = scene.read(device, queue, &self.first, None);
        scene.check_first(&trial);
        let mut stats = Stats::default();
        stats.count(0, &trial);
        let mut history = vec![trial];
        let mut pending = scene.requests.clone();
        let surface = case.surface();
        // The fixture's competing requests have distinct immutable
        // feature segments and never split the same triangle twice.
        // All winners in the independent case finish on the first turn.
        let order: &[usize] = match case {
            Case::Sparse | Case::Contested => &[1, 2, 0],
            Case::Fan => &[1, 0, 2],
            Case::Independent => &[0, 1],
            Case::Single => &[0],
            Case::Idle => &[],
        };
        let contested = order.len() == 3;
        for (i, step) in self.rest.iter().enumerate() {
            let trial = &history[i];
            let rev = if contested {
                (i + 2) as u32
            } else {
                u32::from(!order.is_empty())
            };
            let prefix = if contested { i + 2 } else { order.len() };
            let edges: Vec<_> = order[..prefix]
                .iter()
                .map(|&j| scene.requests[0][j][0])
                .collect();
            let expected = split::reference(&surface, &edges, rev);
            for requests in &mut pending {
                for (slot, job) in requests.iter_mut().enumerate() {
                    if contested && order[i + 1..].contains(&slot) && *job != OFF {
                        job[1] = rev - 1;
                    } else {
                        *job = OFF;
                    }
                }
            }
            step.check_jobs(device, queue, &pending);
            // Input capacities and offsets are identical. The relocated
            // bank must match every live row of the previous trial, including
            // unchanged surfaces where the trial copied the original.
            let next = scene.read(device, queue, &step.transfer.next, Some(&trial.snapshot));
            for (j, jobs) in pending.iter().enumerate() {
                let active = scene.requests[j] != [OFF; 3];
                let model = if active { &expected } else { &scene.refs[j] };
                let published = jobs != &[OFF; 3];
                let choice = if published {
                    [1, rev, PUBLISHED, 0]
                } else {
                    [0, model.revision, 1, 0]
                };
                assert_eq!(next.decisions[j], choice);
                for (slot, (&job, plan)) in jobs.iter().zip(next.plans[j]).enumerate() {
                    let status = if job == OFF {
                        0
                    } else if order.get(i + 1) == Some(&slot) {
                        WON
                    } else {
                        LOST
                    };
                    assert_eq!(plan.status, status);
                    if job != OFF {
                        assert_eq!(plan.edge, job[0]);
                    }
                }
                next.check_table(j, model);
                let bank = if published {
                    &next.snapshot
                } else {
                    &trial.snapshot
                };
                let p = bank.patches(j * model.patches, model.patches);
                assert_eq!(model.inspect(p), Report::clean());
                model.reconstruct(p);
            }
            stats.count(i + 1, &next);
            history.push(next);
        }
        assert!(history[2].plans.iter().flatten().all(|p| p.status != LOST));
        assert_eq!(
            stats.wins.iter().sum::<usize>(),
            scene.wins + scene.conflicts
        );
        (stats, history)
    }
}

#[test]
#[ignore = "needs a GPU"]
fn deferred_slots_recheck_identity_rollback_and_empty_reuse() {
    let (device, queue) = support::device();
    let program = Program::new(&device, 3);
    let scheduler = Scheduler::new(&device, &program);
    let busy = Scene::for_schedule(Case::Contested, 3);
    let idle = Scene::for_schedule(Case::Idle, 3);
    for queued in [false, true] {
        let s = scheduler.prepare(&device, &program, &busy, queued);
        let first = &s.first;
        wall(&device, &queue, |e| s.encode(e));
        let (stats, _) = s.check(&device, &queue, &busy, Case::Contested);
        assert_eq!(
            stats,
            Stats {
                wins: [3; 3],
                retries: 9,
                max_wait: 2
            }
        );

        // Reuse a destination containing a valid copy at exactly the
        // expected revision. A skipped source patch must invalidate it.
        let second = &s.rest[0].transfer.next;
        let mut enc = device.create_command_encoder(&Default::default());
        first.encode(&mut enc);
        let desc = busy.original.topology.words()[4] as usize;
        enc.clear_buffer(&first.trial, 4 * (desc as u64 + 12), Some(4));
        s.rest[0].encode(&mut enc, None);
        let raw = support::finish(&device, &queue, enc, &[&second.decisions]);
        let mut data = raw.as_slice();
        let decisions = take::<Row>(&mut data, 3);
        assert_eq!(decisions[0][0], INVALID);
        assert_eq!(decisions[1..], [[1, 2, PUBLISHED, 0]; 2]);

        // Duplicate the winning edge on surface zero. The old ID now
        // denotes a child with a different endpoint. Corrupt a trial
        // vertex on surface one so both losers there must stop too.
        let mut jobs = busy.requests.clone();
        jobs[0][0][0] = jobs[0][1][0];
        queue.write_buffer(&first.input.jobs, 0, bytemuck::cast_slice(&jobs));
        let mut enc = device.create_command_encoder(&Default::default());
        first.start(&mut enc);
        first.stage.encode(&mut enc, first.m);
        let d = busy.original.topology.layout().meshes()[4];
        let v = surface::bases(d)[VERTEX] + d.vertex_count as usize;
        enc.clear_buffer(&first.trial_rows, 16 * v as u64 + 12, Some(4));
        first.post.encode(&mut enc);
        first.publish.encode(&mut enc, first.n);
        first.read.encode(&mut enc, first.m);
        s.rest[0].encode(&mut enc, None);
        let raw = support::finish(
            &device,
            &queue,
            enc,
            &[
                &first.decisions,
                &first.plans,
                &second.decisions,
                &second.plans,
            ],
        );
        let mut data = raw.as_slice();
        let decisions = take::<Row>(&mut data, 15);
        assert_eq!(decisions[0], [1, 1, PUBLISHED, 0]);
        assert_eq!(decisions[1], [0, 0, 3, 1 << 6]);
        assert_eq!(decisions[2], [1, 1, PUBLISHED, 0]);
        for plans in take::<Plans>(&mut data, 3) {
            assert_eq!(plans.map(|p| p.status), [LOST, WON, LOST]);
        }
        let decisions = take::<Row>(&mut data, 15);
        assert_eq!(decisions[0], [1, 2, PUBLISHED, 0]);
        assert_eq!(decisions[1], [0, 0, 1, 0]);
        assert_eq!(decisions[2], [1, 2, PUBLISHED, 0]);
        let plans = take::<Plans>(&mut data, 3);
        assert_eq!(plans[0].map(|p| p.status), [0, 0, WON]);
        assert_eq!(plans[1].map(|p| p.status), [0; 3]);
        assert_eq!(plans[2].map(|p| p.status), [LOST, 0, WON]);
        assert!(data.is_empty());
        let mut expected = [[OFF; 3]; 3];
        for (i, j) in [(0, 2), (2, 0), (2, 2)] {
            expected[i][j] = jobs[i][j];
            expected[i][j][1] = 1;
        }
        s.rest[0].check_jobs(&device, &queue, &expected);

        // The last queue still has winners from the busy run.
        queue.write_buffer(&first.input.jobs, 0, bytemuck::cast_slice(&idle.requests));
        wall(&device, &queue, |e| s.encode(e));
        assert_eq!(
            s.check(&device, &queue, &idle, Case::Idle).0,
            Stats::default()
        );
        queue.write_buffer(&first.input.jobs, 0, bytemuck::cast_slice(&busy.requests));
        wall(&device, &queue, |e| s.encode(e));
        assert_eq!(s.check(&device, &queue, &busy, Case::Contested).0, stats);
    }
}

struct Span {
    start: support::Pass,
    end: support::Pass,
}

impl Span {
    fn new(device: &wgpu::Device, timer: &Timer, schedule: &Schedule) -> Self {
        let last = &schedule.rest[1].transfer.next;
        Self {
            start: timer.bind(device, &schedule.first),
            end: timer.boundary(device, last, &last.decisions),
        }
    }

    fn sample(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        timer: &Timer,
        s: &Schedule,
    ) -> [f64; 3] {
        let mut enc = device.create_command_encoder(&Default::default());
        let stamp = |begin, end| {
            Some(wgpu::ComputePassTimestampWrites {
                query_set: &timer.queries,
                beginning_of_pass_write_index: begin,
                end_of_pass_write_index: end,
            })
        };
        self.start.encode_timed(&mut enc, 1, stamp(None, Some(0)));
        s.record(&mut enc, Some(&timer.queries));
        self.end.encode_timed(&mut enc, 1, stamp(None, Some(5)));
        enc.resolve_query_set(&timer.queries, 0..6, &timer.resolved, 0);
        let out = support::finish(device, queue, enc, &[&timer.resolved]);
        let ticks = |i: usize| u64::from(out[i]) | u64::from(out[i + 1]) << 32;
        [(0, 5), (1, 2), (3, 4)].map(|(a, b)| {
            let start = ticks(2 * a);
            let end = ticks(2 * b);
            assert!(start > 0 && end > start);
            (end - start) as f64 * f64::from(queue.get_timestamp_period()) / 1000.
        })
    }
}

#[test]
#[ignore = "benchmark, requires GPU timestamps and MOPMESH_BENCH=1"]
fn deferred_benchmark() {
    if std::env::var("MOPMESH_BENCH").as_deref() != Ok("1") {
        eprintln!("Skipping deferred measurements. Set MOPMESH_BENCH=1 to run.");
        return;
    }
    let (device, queue) = device();
    let timer = Timer::new(&device);
    let program = Program::new(&device, LANES);
    let scheduler = Scheduler::new(&device, &program);
    println!(
        "lanes={LANES} application_dispatches=41 timestamp_markers=2 warmups={WARMUPS} runs={RUNS} median_us[q1,q3]"
    );
    for (case, n) in [
        (Case::Sparse, SURFACES),
        (Case::Contested, SURFACES),
        (Case::Independent, SURFACES),
        (Case::Fan, SURFACES),
        (Case::Idle, SURFACES),
        (Case::Sparse, 4 * SURFACES),
        (Case::Contested, 4 * SURFACES),
    ] {
        let scene = Scene::for_schedule(case, n);
        let schedules = [false, true].map(|queued| {
            let start = Instant::now();
            let s = scheduler.prepare(&device, &program, &scene, queued);
            let setup = start.elapsed().as_secs_f64() * 1000.;
            wall(&device, &queue, |e| s.encode(e));
            let (stats, _) = s.check(&device, &queue, &scene, case);
            println!(
                "{case:?} surfaces={n} queued={queued} host_setup_once_ms={setup:.2} buffers_B={} {stats:?}",
                s.bytes()
            );
            s
        });
        let check = || {
            let [(stats_a, a), (stats_b, b)] = schedules
                .each_ref()
                .map(|s| s.check(&device, &queue, &scene, case));
            assert_eq!(stats_a, stats_b);
            for (scan, queue) in a.iter().zip(&b) {
                assert_eq!(scan.decisions, queue.decisions);
                crate::edit_tests::same_live_rows(&scan.snapshot, &queue.snapshot);
                for (p, q) in scan
                    .plans
                    .iter()
                    .flatten()
                    .zip(queue.plans.iter().flatten())
                {
                    // Disabled slots have no assigned IDs. Clearing
                    // them produces zeros instead of the scan's INVALID.
                    if p.status == 0 {
                        assert_eq!((q.status, q.ticket, q.participants), (0, 0, 0));
                    } else {
                        assert_eq!(p, q);
                    }
                }
            }
        };
        let labels = ["scan", "queue"];
        let times = compare(labels, ["encode_submit", "wall"], |i| {
            wall(&device, &queue, |e| schedules[i].encode(e))
        });
        let [scan, queue_us] = times
            .each_ref()
            .map(|v| quartiles(v.iter().map(|s| s[1]).collect())[1]);
        let ratio = queue_us / scan;
        let [l, m, h] = quartiles(
            times[1]
                .iter()
                .zip(&times[0])
                .map(|(q, s)| q[1] / s[1])
                .collect(),
        );
        let limit = if matches!(case, Case::Sparse) {
            0.90
        } else {
            1.05
        };
        println!(
            "wall_ratio={ratio:.4} paired={m:.4}[{l:.4},{h:.4}] limit={limit} passed={}",
            ratio <= limit
        );
        check();
        let spans = schedules.each_ref().map(|s| Span::new(&device, &timer, s));
        compare(labels, ["gpu", "retry_bids_1", "retry_bids_2"], |i| {
            spans[i].sample(&device, &queue, &timer, &schedules[i])
        });
        check();
    }
}
