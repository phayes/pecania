//! Reusable bounded relaxation. The host records a fixed number of
//! dispatches. Each mesh independently decides when to stop doing work.
use super::{
    AnalysisPass, AnalysisReport, DEFAULT_LANES, GpuBatch, Input, Operation, Positions,
    RelaxationReport, ReportKernel, ReportPass, ReportReadback, SetupError, Smoothing,
    VertexReport, bytes, smooth::params, storage,
};
use std::sync::Arc;

/// A motion rule and a bounded stopping policy. See [Smoothing::steps]
/// and [Smoothing::until], or use [Relaxation::taubin] for complete pairs.
#[derive(Clone, Copy, Debug)]
pub struct Relaxation<'a> {
    rule: Smoothing<'a>,
    schedule: Schedule,
}

#[derive(Clone, Copy, Debug)]
enum Schedule {
    Fixed(u16),
    Until { tolerance: f32, max_steps: u16 },
    Taubin(u16),
}

impl<'a> Relaxation<'a> {
    /// Run complete Taubin pairs on the unweighted neighbor mean.
    /// Each pair takes a step of 0.5 followed by a step of −0.53 from
    /// the updated snapshot. Two steps per pair appear in the report.
    /// The second step extrapolates. Allow headroom for all intermediate
    /// values, choose a modest pair count and check the resulting shape.
    /// This reduces shrinkage on some surfaces. It cannot preserve volume
    /// exactly or guarantee freedom from inversions.
    pub fn taubin(pairs: u16) -> Self {
        Self {
            rule: Smoothing::laplacian(0.5),
            schedule: Schedule::Taubin(pairs),
        }
    }

    /// Apply [Smoothing::lock] to every step.
    pub fn lock(mut self, locks: &'a wgpu::Buffer) -> Self {
        self.rule = self.rule.lock(locks);
        self
    }

    /// Apply [Smoothing::freeze_features] to every step.
    pub fn freeze_features(mut self, analysis: &'a AnalysisPass) -> Self {
        self.rule = self.rule.freeze_features(analysis);
        self
    }

    /// Bound each walk as in [Smoothing::with_walk_limit].
    pub fn with_walk_limit(mut self, limit: u32) -> Self {
        self.rule = self.rule.with_walk_limit(limit);
        self
    }

    // Match the five scalar words of relax::Goal. Widen before doubling.
    fn goal(self) -> Result<[u32; 5], SetupError> {
        let [kind, factor] = self.rule.words();
        let (mode, steps, tolerance) = match self.schedule {
            Schedule::Fixed(n) => (0, u32::from(n), 0.0),
            Schedule::Until {
                tolerance,
                max_steps,
            } => {
                if !tolerance.is_finite() || tolerance < 0.0 {
                    return Err(SetupError::InvalidTolerance);
                }
                (1, u32::from(max_steps), tolerance)
            }
            Schedule::Taubin(n) => (2, 2 * u32::from(n), 0.0),
        };
        Ok([kind, factor, mode, steps, tolerance.to_bits()])
    }
}

impl<'a> Smoothing<'a> {
    /// Take exactly this many steps unless the mesh fails. Zero steps
    /// copies the live input. No convergence check.
    pub fn steps(self, steps: u16) -> Relaxation<'a> {
        Relaxation {
            rule: self,
            schedule: Schedule::Fixed(steps),
        }
    }

    /// Stop when the largest absolute coordinate difference to the
    /// undamped target over free vertices is at most `tolerance`.
    /// Tangential smoothing tests only the projected motion.
    /// Test the initial snapshot and every accepted step, including
    /// the last one. A zero budget checks the input once.
    pub fn until(self, tolerance: f32, max_steps: u16) -> Relaxation<'a> {
        Relaxation {
            rule: self,
            schedule: Schedule::Until {
                tolerance,
                max_steps,
            },
        }
    }
}

/// A reusable sequence of ordered dispatches. The caller submits the
/// encoder and can consume the destination immediately in the next pass.
#[derive(Debug)]
#[must_use = "call encode to run the relaxation"]
pub struct RelaxationPass {
    start: ReportPass<RelaxationReport>,
    advance: [ReportPass<RelaxationReport>; 2],
    finish: ReportPass<VertexReport>,
    rounds: u32,
    _source: Arc<wgpu::Buffer>,
    destination: Arc<wgpu::Buffer>,
}

impl RelaxationPass {
    /// Restart from the current source. No allocation of GPU buffers,
    /// intermediate readback or host decisions. Empty batches do no work.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        if self.start.is_empty() {
            return;
        }
        self.start.encode(encoder);
        for i in 0..self.rounds {
            self.advance[(i & 1) as usize].encode(encoder);
        }
        self.finish.encode(encoder);
    }

    /// Destination positions. All successful meshes end in this buffer.
    pub fn values(&self) -> &wgpu::Buffer {
        &self.destination
    }

    /// One [RelaxationReport] per mesh, overwritten on each execution.
    /// Use [Positions::reports] for the destination's current versions.
    pub fn reports(&self) -> &wgpu::Buffer {
        self.start.reports()
    }

    /// Prepare an optional copy of the latest progress slots.
    pub fn prepare_readback(&self) -> Result<ReportReadback<RelaxationReport>, SetupError> {
        self.start.prepare_readback()
    }
}

impl GpuBatch {
    /// Relax from an immutable source to a distinct destination. Record
    /// two dispatches plus one per allowed step and one final check for
    /// tolerance mode. Choose a modest budget. Stopped meshes skip later
    /// walks but do not remove dispatches.
    ///
    /// One additional vec4f per vertex slot holds alternating snapshots.
    /// Each mesh publishes once even on a stall or a budget stop. A failed
    /// mesh invalidates its output. Check [RelaxationPass::reports] if
    /// the application requires convergence before using a result.
    pub fn relax(
        &self,
        source: &Positions,
        destination: &Positions,
        plan: Relaxation<'_>,
    ) -> Result<RelaxationPass, SetupError> {
        let (locks, frozen) = plan.rule.check(self, source, destination)?;
        let [kind, factor, mode, max, tol] = plan.goal()?;
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let start = defaults
            .relax_start
            .get_or_init(|| ReportKernel::new(device, Operation::RelaxStart, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
        let advance = defaults
            .relax_step
            .get_or_init(|| ReportKernel::new(device, Operation::RelaxStep, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;
        let finish = defaults
            .relax_finish
            .get_or_init(|| ReportKernel::new(device, Operation::RelaxFinish, DEFAULT_LANES))
            .as_ref()
            .map_err(Clone::clone)?;

        let init = params(
            device,
            &[kind, factor, mode, max, tol, u32::from(frozen.is_some())],
        );
        let positions = destination.values();
        let out = destination.reports();
        let start = start.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound("source", source.values(), self.vertex_bytes()),
                Input::bound("source reports", source.reports(), source.reports().size()),
                Input::bound("destination", positions, self.vertex_bytes()),
                Input::bound("initial goal", &init, 24),
                Input {
                    name: "analysis reports",
                    buffer: frozen,
                    bytes: frozen.map_or(AnalysisReport::BYTES as u64, wgpu::Buffer::size),
                },
                Input::bound("destination reports", out, out.size()),
            ],
            None,
        )?;
        let scratch = storage(device, "odd relaxation steps", self.vertex_bytes());
        let lock_bytes = bytes(self.layout.sizes().rows.vertices);
        let flags = Input {
            name: "motion locks",
            buffer: locks,
            bytes: lock_bytes,
        }
        .materialize(device);
        let step = |from, to, parity| {
            let config = params(
                device,
                &[kind, factor, mode, max, tol, plan.rule.limit, parity],
            );
            advance.bind_reports(
                self.layout(),
                [
                    self.topology(),
                    Input::bound("current", from, self.vertex_bytes()),
                    Input::bound("trial", to, self.vertex_bytes()),
                    Input::bound("motion locks", &flags, lock_bytes),
                    Input::bound("relaxation parameters", &config, 28),
                ],
                Some(start.reports()),
            )
        };
        let advance = [step(positions, &scratch, 0)?, step(&scratch, positions, 1)?];
        let progress = start.reports();
        let finish = finish.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound("odd snapshot", &scratch, self.vertex_bytes()),
                Input::bound("even snapshot", positions, self.vertex_bytes()),
                Input::bound("progress", progress, progress.size()),
            ],
            Some(out),
        )?;
        Ok(RelaxationPass {
            start,
            advance,
            finish,
            rounds: max + u32::from(matches!(plan.schedule, Schedule::Until { .. })),
            _source: source.values.clone(),
            destination: destination.values.clone(),
        })
    }
}

#[test]
fn schedules_preserve_full_pair_budgets_and_share_the_shader_layout() {
    let half = 0.5f32.to_bits();
    assert_eq!(
        Relaxation::taubin(u16::MAX).goal().unwrap(),
        [1, half, 2, 131070, 0]
    );
    assert_eq!(
        Smoothing::laplacian(0.5).steps(4).goal().unwrap(),
        [1, half, 0, 4, 0]
    );
    assert_eq!(
        Smoothing::tangential(0.5).until(0.25, 12).goal().unwrap(),
        [2, half, 1, 12, 0.25f32.to_bits()]
    );
}
