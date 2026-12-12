//! Reusable bounded relaxation. The host records a fixed number of
//! dispatches. Each mesh independently decides when to stop doing work.
use super::{
    AnalysisReport, DEFAULT_LANES, GpuBatch, Input, Operation, Positions, RelaxationReport,
    ReportKernel, ReportPass, ReportReadback, SetupError, Smoothing, VertexReport, bytes,
    smooth::params, storage,
};
use std::sync::Arc;

/// A motion rule and a bounded stopping policy. See [Smoothing::steps]
/// and [Smoothing::until].
#[derive(Clone, Copy, Debug)]
pub struct Relaxation<'a> {
    rule: Smoothing<'a>,
    max_steps: u16,
    tolerance: Option<f32>,
}

impl<'a> Smoothing<'a> {
    /// Take exactly this many steps unless the mesh fails. Zero steps
    /// copies the live input. No convergence check.
    pub fn steps(self, steps: u16) -> Relaxation<'a> {
        Relaxation {
            rule: self,
            max_steps: steps,
            tolerance: None,
        }
    }

    /// Stop when the largest absolute coordinate difference to the
    /// undamped neighbor mean over free vertices is at most `tolerance`.
    /// Test the initial snapshot and every accepted step, including
    /// the last one. A zero budget checks the input once.
    pub fn until(self, tolerance: f32, max_steps: u16) -> Relaxation<'a> {
        Relaxation {
            rule: self,
            max_steps,
            tolerance: Some(tolerance),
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
        let tolerance = plan.tolerance.unwrap_or_default();
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(SetupError::InvalidTolerance);
        }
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

        let max = u32::from(plan.max_steps);
        let check = u32::from(plan.tolerance.is_some());
        let tol = tolerance.to_bits();
        let init = params(device, &[max, check, tol, u32::from(frozen.is_some())]);
        let positions = destination.values();
        let out = destination.reports();
        let start = start.bind_reports(
            self.layout(),
            [
                self.topology(),
                Input::bound("source", source.values(), self.vertex_bytes()),
                Input::bound("source reports", source.reports(), source.reports().size()),
                Input::bound("destination", positions, self.vertex_bytes()),
                Input::bound("initial goal", &init, 16),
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
                &[
                    max,
                    check,
                    tol,
                    plan.rule.factor.to_bits(),
                    plan.rule.limit,
                    parity,
                ],
            );
            advance.bind_reports(
                self.layout(),
                [
                    self.topology(),
                    Input::bound("current", from, self.vertex_bytes()),
                    Input::bound("trial", to, self.vertex_bytes()),
                    Input::bound("motion locks", &flags, lock_bytes),
                    Input::bound("relaxation parameters", &config, 24),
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
            rounds: max + check,
            _source: source.values.clone(),
            destination: destination.values.clone(),
        })
    }
}
