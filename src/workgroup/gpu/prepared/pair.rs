use super::{
    Input, ReportPass, ReportReadback, SetupError, Stage, input, params, require,
    solid::PreparedGeometry, storage, storage_limit,
};
use crate::workgroup::{PairJob, PairReport, SplitLayout, SplitPolicy};
mod one;
pub use one::{BooleanResult, BooleanWorkspace};
mod seam;
pub use seam::{SeamPair, SeamReport, SeamStatus};

/// Original face IDs and exact intersection geometry for a batch of
/// ordered solid pairs. Retain both source snapshots and this handle
/// while consuming the buffers. Do not modify the buffers externally.
#[derive(Debug)]
#[must_use = "encode before consuming face pairs or intersection records"]
pub struct Intersections {
    defaults: std::sync::Arc<super::Defaults>,
    descriptors: wgpu::Buffer,
    triangles: wgpu::Buffer,
    features: wgpu::Buffer,
    solid_reports: wgpu::Buffer,
    nodes: wgpu::Buffer,
    jobs: wgpu::Buffer,
    capacity: u32,
    visits: u32,
    count: u32,
    stages: std::sync::OnceLock<IntersectionStages>,
    pairs: wgpu::Buffer,
    cuts: wgpu::Buffer,
}

/// A read-only snapshot of two Boolean inputs. Each retains its own
/// validation requirement. An unchecked slot still relies on the caller. Each slot
/// keeps its original epoch and local face, edge and vertex identities.
/// A later recapture of either input does not update this snapshot.
#[derive(Debug)]
pub struct PackedSolids {
    defaults: std::sync::Arc<super::Defaults>,
    descriptors: wgpu::Buffer,
    triangles: wgpu::Buffer,
    features: wgpu::Buffer,
    nodes: wgpu::Buffer,
    reports: wgpu::Buffer,
}

impl PreparedGeometry {
    fn pair_buffers(&self) -> Result<PackedSolids, SetupError> {
        let s = self.surface();
        Ok(PackedSolids {
            defaults: s.defaults.clone(),
            descriptors: s.descriptors().clone(),
            triangles: s.triangles().clone(),
            features: s
                .features()
                .ok_or(SetupError::MissingPreparedCapabilities)?
                .clone(),
            nodes: s.nodes().clone(),
            reports: self.pair_evidence().clone(),
        })
    }

    /// Copy two nonempty batches into one immutable snapshot on the
    /// same device. The second batch starts after all slots in the first.
    /// Encode after both captures and before any use of the new snapshot.
    /// No geometry readback, BVH reconstruction or solid inspection.
    pub fn pack_with(
        &self,
        other: &Self,
        e: &mut wgpu::CommandEncoder,
    ) -> Result<PackedSolids, SetupError> {
        let a = self.pair_buffers()?;
        let b = other.pair_buffers()?;
        let device = &a.defaults.device;
        if device != &b.defaults.device {
            return Err(SetupError::WrongBatch);
        }
        let first = self.surface().begin.len();
        let second = other.surface().begin.len();
        if first == 0 || second == 0 {
            return Err(SetupError::InvalidMeshRange);
        }
        // Rebase copies whole bindings. Check the row correspondence
        // before converting byte lengths to row offsets.
        for (s, n) in [(&a, first), (&b, second)] {
            let n = u64::from(n);
            if !s.triangles.size().is_multiple_of(64)
                || !s.nodes.size().is_multiple_of(64)
                || s.features.size() * 2 != s.triangles.size()
                || s.descriptors.size() != n * crate::workgroup::PreparedReport::BYTES as u64
                || s.reports.size() != n * crate::workgroup::SolidReport::BYTES as u64
            {
                return Err(SetupError::MissingPreparedCapabilities);
            }
        }
        let limit = storage_limit(&device.limits());
        let plan = |label: &'static str, x: &wgpu::Buffer, y: &wgpu::Buffer| {
            let size = x.size() + y.size();
            require(label, size, limit)?;
            Ok::<_, SetupError>(storage(device, label, size))
        };
        let packed = PackedSolids {
            defaults: a.defaults.clone(),
            descriptors: plan("packed descriptors", &a.descriptors, &b.descriptors)?,
            triangles: plan("packed triangles", &a.triangles, &b.triangles)?,
            features: plan("packed features", &a.features, &b.features)?,
            nodes: plan("packed nodes", &a.nodes, &b.nodes)?,
            reports: plan("packed solid reports", &a.reports, &b.reports)?,
        };
        let offsets = params(
            device,
            &[
                first,
                (a.triangles.size() / 64) as u32,
                (a.nodes.size() / 64) as u32,
            ],
        );
        let count = first + second;
        let pass: ReportPass<crate::workgroup::PreparedReport> =
            Stage::Rebase.kernel(&a.defaults)?.bind_rows(
                count,
                u64::from(count.div_ceil(super::DEFAULT_LANES)),
                [input("prepared offsets", &offsets)],
                Some(&packed.descriptors),
                None,
            )?;
        for (x, y, z) in [
            (&a.descriptors, &b.descriptors, &packed.descriptors),
            (&a.triangles, &b.triangles, &packed.triangles),
            (&a.features, &b.features, &packed.features),
            (&a.nodes, &b.nodes, &packed.nodes),
            (&a.reports, &b.reports, &packed.reports),
        ] {
            e.copy_buffer_to_buffer(x, 0, z, 0, x.size());
            e.copy_buffer_to_buffer(y, 0, z, x.size(), y.size());
        }
        pass.encode(e);
        Ok(packed)
    }
    /// Compare pairs of slots in this batch in their common frame.
    /// Capacity counts box candidates per job. Use zero to size a retry.
    pub fn intersections(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        capacity: u32,
    ) -> Result<Intersections, SetupError> {
        self.intersections_with_budget(jobs, count, capacity, 262144)
    }

    /// Allow this many BVH visits per lane in each of count and replay.
    /// The effective limit is also bounded by u32::MAX / workgroup size.
    pub fn intersections_with_budget(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        capacity: u32,
        visits: u32,
    ) -> Result<Intersections, SetupError> {
        self.pair_buffers()?
            .intersections_with_budget(jobs, count, capacity, visits)
    }
}

impl PackedSolids {
    /// Bytes in the five retained GPU buffers, excluding the temporary offsets.
    pub fn storage_bytes(&self) -> u64 {
        self.descriptors.size()
            + self.triangles.size()
            + self.features.size()
            + self.nodes.size()
            + self.reports.size()
    }
    /// Compare pairs of slots in this batch in their common frame.
    /// Capacity counts box candidates per job. Use zero to size a retry.
    pub fn intersections(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        capacity: u32,
    ) -> Result<Intersections, SetupError> {
        self.intersections_with_budget(jobs, count, capacity, 262144)
    }

    /// Allow this many BVH visits per lane in each of count and replay.
    /// The effective limit is also bounded by u32::MAX / workgroup size.
    pub fn intersections_with_budget(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        capacity: u32,
        visits: u32,
    ) -> Result<Intersections, SetupError> {
        let defaults = &self.defaults;
        let device = &defaults.device;
        let limits = device.limits();
        let limit = storage_limit(&limits);
        let n = u64::from(count);
        let slots = n * u64::from(capacity);
        let bytes = u64::from(count.max(1)) * PairJob::BYTES as u64;
        super::super::binding("pair jobs", jobs, bytes, &limits)?;
        require(
            "dispatch groups",
            n,
            u64::from(limits.max_compute_workgroups_per_dimension),
        )?;
        require("pair reports", n.max(1) * PairReport::BYTES as u64, limit)?;
        require(
            "triangle cut slots",
            slots.max(1),
            (limit / Intersections::CUT_BYTES).min(u64::from(u32::MAX)),
        )?;
        // Preserve setup errors even if the caller later chooses a fused kernel.
        // Only the caller's jobs can alias another input to the candidate
        // pass. The exact pass has no caller-supplied bindings.
        for buffer in [
            &self.descriptors,
            &self.triangles,
            &self.nodes,
            &self.reports,
        ] {
            if buffer == jobs {
                return Err(SetupError::AliasedBuffers);
            }
        }
        for stage in [Stage::Candidates, Stage::Cuts] {
            let width = stage.lanes(&limits);
            super::ReportKernel::check_limits(
                &limits,
                width,
                stage.slots(),
                super::Operation::Prepared(stage).workgroup_bytes(width),
            )?;
        }
        let pairs = storage(device, "face pairs", slots.max(1) * 8);
        let cuts = storage(
            device,
            "triangle cuts",
            slots.max(1) * Intersections::CUT_BYTES,
        );
        Ok(Intersections {
            defaults: defaults.clone(),
            descriptors: self.descriptors.clone(),
            triangles: self.triangles.clone(),
            features: self.features.clone(),
            solid_reports: self.reports.clone(),
            nodes: self.nodes.clone(),
            jobs: jobs.clone(),
            capacity,
            visits,
            count,
            stages: std::sync::OnceLock::new(),
            pairs,
            cuts,
        })
    }
}

#[derive(Debug)]
struct IntersectionStages {
    candidates: ReportPass<PairReport>,
    exact: ReportPass<PairReport>,
}

impl Intersections {
    // A one-shot call consumes the inputs directly. Only a staged consumer
    // needs these pipelines, two bind groups, limits and intermediate reports.
    fn stages(&self) -> &IntersectionStages {
        self.stages.get_or_init(|| {
            self.bind_stages()
                .expect("intersection limits, sizes and aliases checked at construction")
        })
    }

    fn bind_stages(&self) -> Result<IntersectionStages, SetupError> {
        let count = self.count;
        let n = u64::from(count);
        let bytes = u64::from(count.max(1)) * PairJob::BYTES as u64;
        let budget = params(&self.defaults.device, &[self.capacity, self.visits]);
        let descs = input("descriptors", &self.descriptors);
        let triangles = input("triangles", &self.triangles);
        let candidates = Stage::Candidates.kernel(&self.defaults)?.bind_rows(
            count,
            n,
            [
                descs,
                triangles,
                input("BVH nodes", &self.nodes),
                input("solid reports", &self.solid_reports),
                Input::bound("pair jobs", &self.jobs, bytes),
                input("pair limits", &budget),
                input("face pairs", &self.pairs),
            ],
            None,
            None,
        )?;
        let exact = Stage::Cuts.kernel(&self.defaults)?.bind_rows(
            count,
            n,
            [
                descs,
                triangles,
                input("candidate reports", candidates.reports()),
                input("face pairs", &self.pairs),
                input("pair limits", &budget),
                input("source features", &self.features),
                input("triangle cuts", &self.cuts),
            ],
            None,
            None,
        )?;
        Ok(IntersectionStages { candidates, exact })
    }

    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_residual(
        &self,
        e: &mut wgpu::CommandEncoder,
        filter: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer, &wgpu::Buffer),
    ) {
        let stages = self.stages();
        assert_eq!(stages.candidates.len(), stages.exact.len());
        filter(e, stages.candidates.reports(), self.faces());
        stages.exact.encode(e);
    }
    /// Storage stride of a WESL TriangleCut.
    pub const CUT_BYTES: u64 = 496;
    pub fn encode(&self, e: &mut wgpu::CommandEncoder) {
        let stages = self.stages();
        stages.candidates.encode(e);
        stages.exact.encode(e);
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.stages().exact.reports()
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<PairReport>, SetupError> {
        self.stages().exact.prepare_readback()
    }
    /// Pairs of u32 local face IDs, A then B, indexed by report.base + i.
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.pairs
    }
    /// WESL TriangleCut rows in the same order. Check the report before use.
    pub fn cuts(&self) -> &wgpu::Buffer {
        &self.cuts
    }
}

use crate::workgroup::RefinementReport;

/// How to choose interior diagonals on split source triangles.
/// Both choices preserve cut constraints and use the same contact policy.
/// Diagonals can change face IDs, interpolation on interiors and which
/// inputs are representable. Neither option authorizes vertex motion.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BooleanTriangulation {
    /// Rank ears in transverse cells. Rebuild the face in lexicographic
    /// order if any child fails the strict stored-coordinate checks.
    #[default]
    Ranked,
    /// Prefer diagonals in lexicographic order from the start. Use this
    /// when comparing with the original selection subdivision.
    Lexicographic,
}

/// Cost policy for one batch of ordered pairs. Geometry checks on the
/// output are always a separate, explicit request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BooleanOptions {
    /// [0, 1]. Below 0.25, omit independent post-split contact tests.
    /// This can select the wrong region even on a closed, embedded output.
    /// At 0.75 and above, spend memory on 32 instead of 24 corners.
    pub effort: f32,
    /// Maximum short seam edge to collapse in one round, in mesh units.
    /// Zero disables all motion. This is not a global surface-error bound.
    pub tolerance: f32,
    /// Override the layout chosen by effort (e.g. to cap memory).
    pub layout: Option<SplitLayout>,
    /// Explicit override for the independent fragment predicates.
    pub verify_contacts: Option<bool>,
    /// Independent of effort, verification and the cleanup distance.
    pub triangulation: BooleanTriangulation,
}

impl Default for BooleanOptions {
    fn default() -> Self {
        Self {
            effort: 0.5,
            tolerance: 0.,
            layout: None,
            verify_contacts: None,
            triangulation: BooleanTriangulation::default(),
        }
    }
}

/// Effective per-dispatch decisions, available without a GPU readback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BooleanPolicy {
    pub triangulation: BooleanTriangulation,
    pub layout: SplitLayout,
    /// Fallback policy when early matching is enabled. Check the seam
    /// report to see which jobs actually required normal cuts.
    pub verify_contacts: bool,
    /// The runtime enabled adaptive traversal (possibly falling back to scan).
    pub adaptive_verification: bool,
    /// Reuse contacts whose unchanged inputs can be proved.
    pub reuse_contacts: bool,
    /// On a pair, the configured limit. On a result, the largest selected
    /// cleanup distance. Early matching has a separate travel permission.
    pub tolerance: f32,
    pub early_match: Option<(f32, super::BooleanCleanup)>,
    pub cleanup: Option<super::BooleanCleanup>,
    pub deferred_quality: bool,
    pub adaptive_retry: bool,
}

impl BooleanOptions {
    /// Ranked Fast without independent contact verification. Use 32 corners
    /// per source face. Set layout to Compact to trade coverage for memory.
    /// A closed output can still represent the wrong region.
    pub fn fast() -> Self {
        Self {
            effort: 0.,
            layout: Some(SplitLayout::Wide),
            ..Default::default()
        }
    }

    pub fn policy(self) -> Result<BooleanPolicy, SetupError> {
        if !(0.0..=1.0).contains(&self.effort) {
            return Err(SetupError::InvalidEffort);
        }
        if self.tolerance != 0. && !(2f32.powi(-30)..=2f32.powi(30)).contains(&self.tolerance) {
            return Err(SetupError::InvalidTolerance);
        }
        Ok(BooleanPolicy {
            triangulation: self.triangulation,
            layout: self.layout.unwrap_or(if self.effort >= 0.75 {
                SplitLayout::Wide
            } else {
                SplitLayout::Compact
            }),
            verify_contacts: self.verify_contacts.unwrap_or(self.effort >= 0.25),
            adaptive_verification: false,
            reuse_contacts: false,
            tolerance: self.tolerance,
            early_match: None,
            cleanup: None,
            deferred_quality: true,
            adaptive_retry: false,
        })
    }
}

/// Subdivision into matching triangles. Keep the intersection handle
/// and input snapshots unchanged while consuming the split faces.
#[derive(Debug)]
#[must_use = "encode the subdivision before reading split faces"]
pub struct Refinement {
    layout: SplitLayout,
    policy: BooleanPolicy,
    configured: bool,
    retry: Option<ReportPass<RefinementReport>>,
    defaults: std::sync::Arc<super::Defaults>,
    descriptors: wgpu::Buffer,
    split: ReportPass<RefinementReport>,
    verify: ReportPass<RefinementReport>,
    /// Directed contact predicates eligible for reuse, per pair.
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub eligible_contacts: Option<wgpu::Buffer>,
    links: wgpu::Buffer,
    faces: wgpu::Buffer,
}
impl Intersections {
    /// Reserve the total original faces of both operands per job,
    /// with at least one physical row. No CPU readback is required.
    pub fn corefine(&self, face_capacity: u32) -> Result<Refinement, SetupError> {
        self.corefine_with_policy(face_capacity, SplitPolicy::Compact)
    }

    /// All jobs share one storage layout. Adaptive reserves wide rows,
    /// keeps compact successes, and retries eligible jobs in a second
    /// GPU dispatch before the usual verification. No host decisions.
    pub fn corefine_with_policy(
        &self,
        face_capacity: u32,
        policy: SplitPolicy,
    ) -> Result<Refinement, SetupError> {
        self.refinement(face_capacity, policy, false, None)
    }

    /// Defer the triangle altitude requirement until the output is selected.
    /// Intermediate pieces can be unsuitable for projection. Their stored
    /// orientation, edge consistency and geometric contacts are still
    /// checked, and final solid capture keeps the full quality threshold.
    /// Uses a fixed compact or wide layout and the exhaustive verifier.
    /// Uses lexicographic diagonals without snapping, tolerance changes or an
    /// automatic retry. For ranked ears use [`Self::corefine_with_options`].
    pub fn corefine_for_selection(
        &self,
        face_capacity: u32,
        layout: SplitLayout,
    ) -> Result<Refinement, SetupError> {
        let policy = match layout {
            SplitLayout::Compact => SplitPolicy::Compact,
            SplitLayout::Wide => SplitPolicy::Wide,
        };
        self.refinement(face_capacity, policy, true, None)
    }

    /// Record intersections, refinement and classification, in order.
    /// The returned pair is ready for any number of selections after
    /// these commands execute. Keep its captures and job epochs fixed.
    ///
    /// Record capture and any requested input validation first. Choose
    /// a capacity at least as large as the combined original face count
    /// of each job to avoid a capacity refusal.
    /// Setup finishes before writing commands. GPU refusals are still
    /// per job and propagate to the selected meshes.
    ///
    /// For separate stage reports or timing, use
    /// [`Self::corefine_with_options`] and [`Refinement::classify`].
    /// This convenience method records the same staged dispatches.
    pub fn encode_pair(
        self,
        encoder: &mut wgpu::CommandEncoder,
        face_capacity: u32,
        options: BooleanOptions,
    ) -> Result<PreparedPair, SetupError> {
        let split = self.corefine_with_options(face_capacity, options)?;
        let pair = split.classify()?;
        self.encode(encoder);
        split.encode(encoder);
        pair.encode(encoder);
        Ok(pair)
    }

    /// Apply the batch policy before splitting. Classification remains
    /// reusable across operations. The same policy drives seam cleanup.
    pub fn corefine_with_options(
        &self,
        face_capacity: u32,
        options: BooleanOptions,
    ) -> Result<Refinement, SetupError> {
        let config = options.policy()?;
        let policy = match config.layout {
            SplitLayout::Compact => SplitPolicy::Compact,
            SplitLayout::Wide => SplitPolicy::Wide,
        };
        self.refinement(face_capacity, policy, true, Some(config))
    }

    fn face_slots(&self, face_capacity: u32, layout: SplitLayout) -> Result<u64, SetupError> {
        let count = self.count;
        let slots = u64::from(count.max(1)) * u64::from(face_capacity.max(1));
        let device = &self.defaults.device;
        require(
            "refinement slots",
            slots,
            (storage_limit(&device.limits()) / layout.face_bytes()).min(u64::from(u32::MAX)),
        )?;
        Ok(slots)
    }

    fn refinement(
        &self,
        face_capacity: u32,
        policy: SplitPolicy,
        deferred: bool,
        config: Option<BooleanPolicy>,
    ) -> Result<Refinement, SetupError> {
        let defaults = &self.defaults;
        let layout = policy.layout();
        let mut effective = config.unwrap_or(BooleanPolicy {
            triangulation: BooleanTriangulation::Lexicographic,
            layout,
            verify_contacts: true,
            adaptive_verification: false,
            reuse_contacts: false,
            tolerance: 0.,
            early_match: None,
            cleanup: None,
            deferred_quality: deferred,
            adaptive_retry: policy == SplitPolicy::Adaptive,
        });
        #[cfg(feature = "workgroup-bench")]
        if let Some(expected) = defaults.boolean_control
            && (!deferred
                || (layout, effective.verify_contacts) != expected
                || (defaults.split_variants.fixed_split
                    && effective.triangulation != BooleanTriangulation::Lexicographic))
        {
            return Err(SetupError::IncompatibleBenchmarkLayout);
        }
        #[cfg(feature = "workgroup-bench")]
        if deferred
            && (defaults.effort_layout.is_some()
                || defaults.indexed_experiment.is_some()
                || defaults.contact_experiment)
        {
            return Err(SetupError::IncompatibleBenchmarkLayout);
        }
        #[cfg(feature = "workgroup-bench")]
        if let Some(expected) = defaults.effort_layout
            && (layout != expected || policy == SplitPolicy::Adaptive)
        {
            return Err(SetupError::IncompatibleBenchmarkLayout);
        }
        // These benchmark verifiers install a compact-only row layout
        // and extra bindings. Never pair either with wide face storage.
        #[cfg(feature = "workgroup-bench")]
        if layout == SplitLayout::Wide
            && (defaults.indexed_experiment.is_some() || defaults.contact_experiment)
        {
            return Err(SetupError::IncompatibleBenchmarkLayout);
        }
        let count = self.count;
        let device = &defaults.device;
        let slots = self.face_slots(face_capacity, layout)?;
        let faces = storage(device, "split faces", slots * layout.face_bytes());
        let bindings = [
            input("descriptors", &self.descriptors),
            input("triangles", &self.triangles),
            input("features", &self.features),
            input("pair reports", self.reports()),
            input("face pairs", self.faces()),
            input("triangle cuts", self.cuts()),
            input("split faces", &faces),
        ];
        let cache = &defaults.split_variants;
        let first = if deferred {
            Stage::Corefine.split_for_jobs(
                defaults,
                layout,
                count,
                face_capacity,
                effective.triangulation,
            )?
        } else if policy == SplitPolicy::Adaptive {
            Stage::Corefine.specialize(defaults, &cache.first, split_source!("corefine_first"))?
        } else {
            Stage::Corefine.split_kernel(defaults, layout)?
        };
        let split = first.bind_rows(count, count.into(), bindings, None, None)?;
        let retry = if policy == SplitPolicy::Adaptive {
            let kernel = Stage::Corefine.specialize(
                defaults,
                &cache.retry,
                split_source!("corefine_retry"),
            )?;
            Some(kernel.bind_rows(count, count.into(), bindings, Some(split.reports()), None)?)
        } else {
            None
        };
        let links = storage(device, "piece neighbors", slots * layout.link_bytes());
        let scan = || Stage::Verify.split_kernel(defaults, layout);
        let inputs = [
            input("descriptors", &self.descriptors),
            input("split reports", split.reports()),
            input("split faces", &faces),
            input("piece neighbors", &links),
        ];
        #[cfg(feature = "workgroup-bench")]
        let eligible_contacts = defaults
            .contact_experiment
            .then(|| storage(device, "eligible contacts", u64::from(count.max(1)) * 4));
        let verify = if !effective.verify_contacts {
            Stage::Verify.link_kernel(defaults, layout)?.bind_rows(
                count,
                count.into(),
                inputs,
                None,
                None,
            )?
        } else if let Some(cache) = &defaults.reuse_verifier {
            effective.reuse_contacts = true;
            let op = super::Operation::Prepared(Stage::Verify);
            const MASK_BYTES: u64 = 512;
            let lanes = Stage::Verify.lanes_reserving(&device.limits(), MASK_BYTES);
            let kernel = cache[layout as usize][usize::from(deferred)]
                .get_or_init(|| {
                    let source = match (layout, deferred) {
                        (SplitLayout::Compact, false) => split_source!("verify_reuse"),
                        (SplitLayout::Wide, false) => split_source!("verify_reuse_wide"),
                        (SplitLayout::Compact, true) => split_source!("verify_reuse_deferred"),
                        (SplitLayout::Wide, true) => split_source!("verify_reuse_deferred_wide"),
                    };
                    super::ReportKernel::with_layout(
                        device,
                        op,
                        lanes,
                        source,
                        &[],
                        8,
                        op.workgroup_bytes(lanes) + MASK_BYTES,
                    )
                })
                .as_ref()
                .map_err(Clone::clone)?;
            let [a, b, c, d] = inputs;
            kernel.bind_rows(
                count,
                count.into(),
                [
                    a,
                    b,
                    c,
                    d,
                    input("solid reports", &self.solid_reports),
                    input("source triangles", &self.triangles),
                    input("source features", &self.features),
                ],
                None,
                None,
            )?
        } else if deferred {
            Stage::Verify.deferred_kernel(defaults, layout)?.bind_rows(
                count,
                count.into(),
                inputs,
                None,
                None,
            )?
        } else if let Some(kernel) = self.indexed_verifier(defaults, face_capacity, layout)? {
            effective.adaptive_verification = true;
            let [a, b, c, d] = inputs;
            kernel.bind_rows(
                count,
                count.into(),
                [
                    a,
                    b,
                    c,
                    d,
                    input("source nodes", &self.nodes),
                    input("source triangles", &self.triangles),
                ],
                None,
                None,
            )?
        } else {
            #[cfg(feature = "workgroup-bench")]
            if let Some(eligible) = &eligible_contacts {
                let [a, b, c, d] = inputs;
                scan()?.bind_rows(
                    count,
                    count.into(),
                    [
                        a,
                        b,
                        c,
                        d,
                        input("solid reports", &self.solid_reports),
                        input("eligible contacts", eligible),
                    ],
                    None,
                    None,
                )?
            } else {
                scan()?.bind_rows(count, count.into(), inputs, None, None)?
            }
            #[cfg(not(feature = "workgroup-bench"))]
            scan()?.bind_rows(count, count.into(), inputs, None, None)?
        };
        Ok(Refinement {
            layout,
            policy: effective,
            configured: config.is_some(),
            retry,
            defaults: defaults.clone(),
            descriptors: self.descriptors.clone(),
            split,
            faces,
            verify,
            #[cfg(feature = "workgroup-bench")]
            eligible_contacts,
            links,
        })
    }
    fn indexed_verifier<'a>(
        &self,
        defaults: &'a super::Defaults,
        face_capacity: u32,
        layout: SplitLayout,
    ) -> Result<Option<&'a super::ReportKernel>, SetupError> {
        let fits = |threshold: u32| {
            face_capacity >= threshold && self.triangles.size() / 64 >= u64::from(threshold)
        };
        #[cfg(feature = "workgroup-bench")]
        if let Some((threshold, kernel)) = &defaults.indexed_experiment {
            return Ok(fits(*threshold).then_some(kernel));
        }
        let Some(cache) = &defaults.adaptive_verifier else {
            return Ok(None);
        };
        if !fits(1024) {
            return Ok(None);
        }
        let op = super::Operation::Prepared(Stage::Verify);
        let lanes = Stage::Verify.lanes(&defaults.device.limits());
        cache[layout as usize]
            .get_or_init(|| {
                super::ReportKernel::with_layout(
                    &defaults.device,
                    op,
                    lanes,
                    match layout {
                        SplitLayout::Compact => split_source!("verify_indexed"),
                        SplitLayout::Wide => split_source!("verify_indexed_wide"),
                    },
                    &[],
                    7,
                    op.workgroup_bytes(lanes),
                )
            })
            .as_ref()
            .map(Some)
            .map_err(Clone::clone)
    }
}
impl Refinement {
    /// Compact only. Use `split.layout().face_bytes()` for the active stride.
    pub const FACE_BYTES: u64 = SplitLayout::Compact.face_bytes();
    /// Compact only. Use `split.layout().link_bytes()` for the active stride.
    pub const LINK_BYTES: u64 = SplitLayout::Compact.link_bytes();
    pub fn layout(&self) -> SplitLayout {
        self.layout
    }
    fn encode_split(&self, e: &mut wgpu::CommandEncoder) {
        self.split.encode(e);
        if let Some(retry) = &self.retry {
            retry.encode(e);
        }
    }
    pub fn links(&self) -> &wgpu::Buffer {
        &self.links
    }
    pub fn encode(&self, e: &mut wgpu::CommandEncoder) {
        self.encode_split(e);
        self.verify.encode(e);
    }
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_index_bound(&self) -> bool {
        self.defaults
            .indexed_experiment
            .as_ref()
            .map(|(_, kernel)| kernel)
            .or_else(|| {
                self.defaults.adaptive_verifier.as_ref()?[self.layout as usize]
                    .get()?
                    .as_ref()
                    .ok()
            })
            .is_some_and(|kernel| self.verify.pipeline == kernel.pipeline)
    }
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_verify(&self, e: &mut wgpu::CommandEncoder) {
        // A mixed subdivision has moved corners. Never reuse original
        // contact stamps for those rows.
        assert_eq!(self.split.len(), self.verify.len());
        assert!(self.eligible_contacts.is_none());
        self.verify.encode(e);
    }
    /// Keep only immutable inputs for a later diagnostic contact scan.
    /// This experiment cannot reclassify a pair or certify geometry.
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_retain(self) -> RetainedSplit {
        assert!(self.configured && !self.policy.verify_contacts && self.retry.is_none());
        RetainedSplit {
            defaults: self.defaults,
            layout: self.layout,
            count: self.split.len(),
            descriptors: self.descriptors,
            prior: self.split.reports().clone(),
            faces: self.faces,
            link_bytes: self.links.size(),
        }
    }

    /// Replay just the adaptive gate on a disposable plan after auditing its result.
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_first_attempt(&self, e: &mut wgpu::CommandEncoder) -> &wgpu::Buffer {
        assert!(self.retry.is_some());
        self.split.encode(e);
        self.split.reports()
    }

    /// Benchmark alternate verifiers against the same subdivision.
    #[cfg(feature = "workgroup-bench")]
    #[doc(hidden)]
    pub fn benchmark_split(&self, e: &mut wgpu::CommandEncoder) -> &wgpu::Buffer {
        self.encode_split(e);
        self.split.reports()
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.verify.reports()
    }
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.faces
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<RefinementReport>, SetupError> {
        let reader = self.verify.prepare_readback()?;
        Ok(match self.layout {
            SplitLayout::Compact => reader,
            SplitLayout::Wide => reader.with_decoder(|slot| {
                RefinementReport::from_bytes_with_layout(slot, SplitLayout::Wide)
            }),
        })
    }
}

use crate::workgroup::ClassificationReport;

/// One operation-independent classification for each ordered pair.
/// Keep the two sources and refinement unchanged during reuse.
/// [Intersections::encode_pair] records the whole preparation.
/// If you planned the stages individually, record [Self::encode]
/// after encoding the refinement.
#[derive(Debug)]
#[must_use = "use the prepared pair for selections or classification reports"]
pub struct PreparedPair {
    pub(super) policy: BooleanPolicy,
    pub(super) configured: bool,
    layout: SplitLayout,
    pub(super) defaults: std::sync::Arc<super::Defaults>,
    pub(super) descriptors: wgpu::Buffer,
    pub(super) links: wgpu::Buffer,
    pub(super) pass: ReportPass<ClassificationReport>,
    labels: wgpu::Buffer,
    sides: wgpu::Buffer,
    faces: wgpu::Buffer,
}

impl Refinement {
    /// Classify a single seed per noncoincident region. Requires a
    /// full set of links and both original snapshots at the same epochs.
    pub fn classify(&self) -> Result<PreparedPair, SetupError> {
        self.classification(self.reports())
    }

    fn classification(&self, reports: &wgpu::Buffer) -> Result<PreparedPair, SetupError> {
        let count = self.verify.len();
        let device = &self.defaults.device;
        // Smaller than the checked face allocation, including its dummy slot.
        let bytes =
            (self.faces.size() / self.layout.face_bytes()) * u64::from(self.layout.pieces()) * 4;
        let labels = storage(device, "piece regions", bytes);
        let sides = storage(device, "piece membership", bytes);
        let kernel = if !self.policy.verify_contacts {
            Stage::Classify.link_kernel(&self.defaults, self.layout)?
        } else if self.policy.deferred_quality {
            Stage::Classify.deferred_kernel(&self.defaults, self.layout)?
        } else {
            Stage::Classify.split_kernel(&self.defaults, self.layout)?
        };
        let pass = kernel.bind_rows(
            count,
            count.into(),
            [
                input("descriptors", &self.descriptors),
                input("refinement reports", reports),
                input("pieces", self.faces()),
                input("piece neighbors", self.links()),
                input("piece regions", &labels),
                Input {
                    name: "contraction scratch",
                    buffer: None,
                    bytes,
                },
                input("piece membership", &sides),
            ],
            None,
            None,
        )?;
        Ok(PreparedPair {
            policy: self.policy,
            configured: self.configured,
            layout: self.layout,
            defaults: self.defaults.clone(),
            descriptors: self.descriptors.clone(),
            links: self.links.clone(),
            pass,
            labels,
            sides,
            faces: self.faces.clone(),
        })
    }
}

impl PreparedPair {
    pub fn policy(&self) -> BooleanPolicy {
        self.policy
    }
    pub fn layout(&self) -> SplitLayout {
        self.layout
    }
    /// Record just the classification pass. [Intersections::encode_pair]
    /// has already recorded it. Reuse the result across selections
    /// without recording this pass again.
    pub fn encode(&self, e: &mut wgpu::CommandEncoder) {
        self.pass.encode(e);
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<ClassificationReport>, SetupError> {
        let reader = self.pass.prepare_readback()?;
        Ok(match self.layout {
            SplitLayout::Compact => reader,
            SplitLayout::Wide => reader.with_decoder(|slot| {
                ClassificationReport::from_bytes_with_layout(slot, SplitLayout::Wide)
            }),
        })
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }
    /// The same FaceSplit rows as in the refinement.
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.faces
    }
    /// One neighbor row per original face, only for live pieces.
    pub fn links(&self) -> &wgpu::Buffer {
        &self.links
    }
    /// A u32 per live piece. Unused slots are scratch, with undefined contents.
    /// Index by absolute source face row times `layout().pieces()`
    /// plus local piece. Roots are relative to the start of the job.
    pub fn labels(&self) -> &wgpu::Buffer {
        &self.labels
    }
    /// A [crate::workgroup::Side] per live piece in label order.
    pub fn sides(&self) -> &wgpu::Buffer {
        &self.sides
    }
}

/// Private experiment. Consumes the refinement so its commands cannot
/// be recorded again. Keep the original buffers immutable.
#[cfg(feature = "workgroup-bench")]
#[doc(hidden)]
pub struct RetainedSplit {
    defaults: std::sync::Arc<super::Defaults>,
    layout: SplitLayout,
    count: u32,
    descriptors: wgpu::Buffer,
    prior: wgpu::Buffer,
    faces: wgpu::Buffer,
    link_bytes: u64,
}

#[cfg(feature = "workgroup-bench")]
impl RetainedSplit {
    /// Bytes beyond the original prepared inputs. No extra copies.
    pub fn bytes(&self) -> u64 {
        self.prior.size() + self.faces.size()
    }
    /// Fresh neighbor storage on a later diagnostic request.
    pub fn neighbor_bytes(&self) -> u64 {
        self.link_bytes
    }
    /// Require the original allocation. The verifier checks the capture
    /// epochs on device. Fresh scratch leaves the original links intact.
    pub fn diagnose(
        &self,
        operands: &super::PreparedSolid,
    ) -> Result<ReportPass<RefinementReport>, SetupError> {
        if operands.surface().descriptors() != &self.descriptors
            || self.defaults.boolean_control.is_some()
        {
            return Err(SetupError::IncompatibleBenchmarkLayout);
        }
        Stage::Verify
            .deferred_kernel(&self.defaults, self.layout)?
            .bind_rows(
                self.count,
                self.count.into(),
                [
                    input("descriptors", &self.descriptors),
                    input("split reports", &self.prior),
                    input("split faces", &self.faces),
                    Input {
                        name: "diagnostic neighbors",
                        buffer: None,
                        bytes: self.link_bytes,
                    },
                ],
                None,
                None,
            )
    }
}

#[cfg(test)]
mod policy_tests {
    use super::*;
    #[test]
    fn effort_and_permission_are_independent() {
        for (effort, verify_contacts, layout) in [
            (0., false, SplitLayout::Compact),
            (0.25, true, SplitLayout::Compact),
            (0.5, true, SplitLayout::Compact),
            (0.75, true, SplitLayout::Wide),
            (1., true, SplitLayout::Wide),
        ] {
            let p = BooleanOptions {
                effort,
                ..Default::default()
            }
            .policy()
            .unwrap();
            assert_eq!(
                (p.verify_contacts, p.layout, p.tolerance, p.triangulation),
                (verify_contacts, layout, 0., BooleanTriangulation::Ranked)
            );
        }
        for bad in [-1., f32::NAN, f32::INFINITY] {
            assert!(
                BooleanOptions {
                    effort: bad,
                    ..Default::default()
                }
                .policy()
                .is_err()
            );
            assert!(
                BooleanOptions {
                    tolerance: bad,
                    ..Default::default()
                }
                .policy()
                .is_err()
            );
        }
        let p = BooleanOptions {
            effort: 1.,
            layout: Some(SplitLayout::Compact),
            verify_contacts: Some(false),
            tolerance: 0.1,
            triangulation: BooleanTriangulation::Lexicographic,
        }
        .policy()
        .unwrap();
        assert_eq!(
            (p.verify_contacts, p.layout, p.tolerance),
            (false, SplitLayout::Compact, 0.1)
        );
        assert_eq!(p.triangulation, BooleanTriangulation::Lexicographic);
    }
}
