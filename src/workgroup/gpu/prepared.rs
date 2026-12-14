//! Immutable snapshot, optional source identities and a Nibe index.
mod boolean;
mod checks;
pub use checks::Imported;
mod cleanup;
pub use cleanup::{BooleanAttributes, BooleanCleanup, BooleanEdits, CleanupReport};
mod compose;
pub use compose::{BlendPass, ClosedFields, ClosingPass, ComposedFields, SampledFields};
mod field;
pub use boolean::{
    BooleanPass, BooleanSource, CheckedMesh, IndexedMesh, IndexedPreparation, SolidPreparation,
};
pub use field::{FieldOutput, FieldPass};
mod solid;
use super::{
    BatchLayout, DEFAULT_LANES, Defaults, GpuBatch, Input, Operation, Positions, ReferenceSurface,
    ReportKernel, ReportPass, ReportReadback, SetupError, require, smooth::params, storage,
    storage_limit,
};
use crate::workgroup::{
    BoxJob, BoxReport, ContactReport, PointJob, PreparedReport, QueryHit, RayHit, RayJob,
};
pub use pair::{
    BooleanOptions, BooleanPolicy, BooleanResult, BooleanTriangulation, BooleanWorkspace,
    Intersections, PackedSolids, PreparedPair, Refinement, SeamPair, SeamReport, SeamStatus,
};
pub use solid::{PreparedGeometry, PreparedSolid};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub(super) enum Stage {
    Begin,
    Gather,
    Plan,
    Fit,
    Nearest,
    Raycast,
    Overlaps,
    Contacts,
    Solid,
    Distance,
    Candidates,
    One,
    OneSubgroups,
    Cuts,
    Corefine,
    Verify,
    Classify,
    Select,
    Index,
    Match,
    Zip,
    Resolve,
    Cleanup,
    Repack,
    Certify,
    PublishIndexed,
    XorCaptures,
    XorChecks,
    MeshChecks,
    Extract,
    CheckField,
    Compose,
    Close,
    Rebase,
}
pub(super) const STAGE_COUNT: usize = Stage::Rebase as usize + 1;

use super::defaults::Pipeline;
use crate::workgroup::SplitLayout;

#[derive(Debug, Default)]
pub(super) struct SplitKernels {
    linked: [[Pipeline<ReportKernel>; 2]; 2],
    deferred: [[Pipeline<ReportKernel>; 3]; 2],
    single: [Pipeline<ReportKernel>; 2],
    // [layout][ordinary or single-job width]. Pipelines are lazy.
    ranked: [[Pipeline<ReportKernel>; 2]; 2],
    #[cfg(feature = "workgroup-bench")]
    fixed_split: bool,
    first: Pipeline<ReportKernel>,
    retry: Pipeline<ReportKernel>,
    one_wide: Pipeline<ReportKernel>,
    #[cfg(feature = "workgroup-bench")]
    cells: [Pipeline<ReportKernel>; 2],
    corefine: Pipeline<ReportKernel>,
    verify: Pipeline<ReportKernel>,
    classify: Pipeline<ReportKernel>,
    select: Pipeline<ReportKernel>,
    index: Pipeline<ReportKernel>,
    cleanup: Pipeline<ReportKernel>,
}

macro_rules! split_source {
    ($name:literal) => {
        include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_", $name, ".wgsl"))
    };
}

mod pair;

/// Override the candidate traversal alone. The collective experiment
/// sets the splitter width and uses device defaults for this pass.
#[cfg(feature = "workgroup-bench")]
pub fn candidate_experiment(
    device: &wgpu::Device,
    width: u32,
    source: &str,
) -> Result<super::Runtime, SetupError> {
    let mut runtime = super::Runtime::new(device);
    let defaults = Arc::get_mut(&mut runtime.0).unwrap();
    let stage = Stage::Candidates;
    stage.specialize_at(defaults, &defaults.prepared[stage as usize], source, width)?;
    Ok(runtime)
}

/// Specialize only the passes that can widen independently of splitting
/// and verification. Keep a distinct runtime for each control.
#[cfg(feature = "workgroup-bench")]
pub fn lane_experiment(
    device: &wgpu::Device,
    layout: SplitLayout,
    contacts: bool,
    width: u32,
    classifier: &str,
) -> Result<super::Runtime, SetupError> {
    let mut runtime = super::Runtime::new(device);
    let defaults = Arc::get_mut(&mut runtime.0).unwrap();
    defaults.boolean_control = Some((layout, contacts));
    let w = usize::from(layout == SplitLayout::Wide);
    let cache = &defaults.split_variants;
    for stage in [
        Stage::Candidates,
        Stage::Cuts,
        Stage::Index,
        Stage::Classify,
    ] {
        let (cell, source) = match stage {
            Stage::Index if w == 1 => (&cache.index, split_source!("index_wide")),
            Stage::Classify if contacts => (&cache.deferred[w][2], classifier),
            Stage::Classify => (&cache.linked[w][1], classifier),
            _ => (&defaults.prepared[stage as usize], stage.source()),
        };
        stage.specialize_at(defaults, cell, source, width)?;
    }
    Ok(runtime)
}

/// Isolate the splitter. Use the production verifier, classification
/// and selection kernels for the same layout and contact policy.
/// Fixed split sources require lexicographic order.
#[cfg(feature = "workgroup-bench")]
pub fn deferred_split_experiment(
    device: &wgpu::Device,
    layout: SplitLayout,
    contacts: bool,
    lanes: u32,
    source: &str,
) -> Result<super::Runtime, SetupError> {
    let mut runtime = super::Runtime::new(device);
    let defaults = Arc::get_mut(&mut runtime.0).unwrap();
    defaults.boolean_control = Some((layout, contacts));
    let wide = usize::from(layout == SplitLayout::Wide);
    defaults.split_variants.fixed_split = true;
    let cell = &defaults.split_variants.deferred[wide][0];
    Stage::Corefine.specialize_at(defaults, cell, source, lanes)?;
    Ok(runtime)
}

/// Compare the Nibe subgroup path at fixed launch widths with the
/// portable kernels. Keep the device, scratch and durable rows identical.
/// Fixed split sources require lexicographic order.
#[cfg(feature = "workgroup-bench")]
pub fn collective_experiment(
    device: &wgpu::Device,
    layout: SplitLayout,
    contacts: bool,
    split_width: u32,
    sources: [&str; 7],
) -> Result<super::Runtime, SetupError> {
    let mut runtime = super::Runtime::new(device);
    let defaults = Arc::get_mut(&mut runtime.0).unwrap();
    defaults.boolean_control = Some((layout, contacts));
    defaults.split_variants.fixed_split = true;
    let w = usize::from(layout == SplitLayout::Wide);
    let cache = &defaults.split_variants;
    for (stage, source) in [
        Stage::Candidates,
        Stage::Cuts,
        Stage::Corefine,
        Stage::Verify,
        Stage::Classify,
        Stage::Select,
        Stage::Index,
    ]
    .into_iter()
    .zip(sources)
    {
        let cell = match stage {
            Stage::Corefine => &cache.deferred[w][0],
            Stage::Verify if contacts => &cache.deferred[w][1],
            Stage::Verify => &cache.linked[w][0],
            Stage::Classify if contacts => &cache.deferred[w][2],
            Stage::Classify => &cache.linked[w][1],
            Stage::Select if w == 1 => &cache.select,
            Stage::Index if w == 1 => &cache.index,
            _ => &defaults.prepared[stage as usize],
        };
        let lanes = if matches!(stage, Stage::Corefine) {
            split_width
        } else {
            stage.lanes(&device.limits())
        };
        let op = Operation::Prepared(stage);
        let extra = if matches!(stage, Stage::Verify) {
            LINK_INDEX_BYTES
        } else {
            0
        };
        cell.get_or_init(|| {
            ReportKernel::with_layout(
                device,
                op,
                lanes,
                source,
                &[],
                op.slots(),
                op.workgroup_bytes(lanes) + extra + 48,
            )
        })
        .as_ref()
        .map_err(Clone::clone)?;
    }
    Ok(runtime)
}

/// Benchmark only verification, keeping the production
/// split schedule and all remaining passes unchanged.
#[cfg(feature = "workgroup-bench")]
pub fn link_experiment(
    device: &wgpu::Device,
    layout: SplitLayout,
    source: &str,
    contacts: bool,
    limit_case: Option<u32>,
) -> Result<super::Runtime, SetupError> {
    let mut runtime = super::Runtime::new(device);
    let defaults = Arc::get_mut(&mut runtime.0).unwrap();
    defaults.boolean_control = Some((layout, contacts));
    let wide = usize::from(layout == SplitLayout::Wide);
    let cache = &defaults.split_variants;
    let cell = if contacts {
        &cache.deferred[wide][1]
    } else {
        &cache.linked[wide][0]
    };
    // Require room for the indexed kernel on every control, even
    // the scan. A silent device fallback would mask the comparison.
    let lanes = Stage::Verify.lanes(&device.limits());
    let op = Operation::Prepared(Stage::Verify);
    let limit = limit_case.map(|value| ("1004", f64::from(value)));
    let kernel = ReportKernel::with_layout(
        device,
        op,
        lanes,
        source,
        limit.as_slice(),
        op.slots(),
        op.workgroup_bytes(lanes) + LINK_INDEX_BYTES,
    )?;
    cell.set(Ok(kernel)).expect("fresh runtime");
    Ok(runtime)
}

#[cfg(feature = "workgroup-bench")]
pub(super) fn boolean_kernels(
    defaults: &mut Defaults,
    layout: SplitLayout,
    contacts: bool,
    sources: [&str; 3],
) -> Result<(), SetupError> {
    defaults.split_variants.fixed_split = true;
    let cache = &defaults.split_variants;
    let w = usize::from(layout == SplitLayout::Wide);
    let [split, verify, classify] = sources;
    Stage::Corefine.specialize(defaults, &cache.deferred[w][0], split)?;
    for (i, (stage, source)) in [(Stage::Verify, verify), (Stage::Classify, classify)]
        .into_iter()
        .enumerate()
    {
        let cell = if contacts {
            &cache.deferred[w][i + 1]
        } else {
            &cache.linked[w][i]
        };
        stage.specialize(defaults, cell, source)?;
    }
    Ok(())
}

#[cfg(feature = "workgroup-bench")]
pub(super) fn effort_kernels(
    defaults: &Defaults,
    layout: SplitLayout,
    sources: [&str; 3],
) -> Result<(), SetupError> {
    let cache = &defaults.split_variants;
    for ((stage, wide), source) in [
        (Stage::Corefine, &cache.corefine),
        (Stage::Verify, &cache.verify),
        (Stage::Classify, &cache.classify),
    ]
    .into_iter()
    .zip(sources)
    {
        let cell = if layout == SplitLayout::Wide {
            wide
        } else {
            &defaults.prepared[stage as usize]
        };
        stage.specialize(defaults, cell, source)?;
    }
    Ok(())
}

// One atomic head per bucket in verify_split.wesl.
const LINK_INDEX_BYTES: u64 = 2048 * 4;

impl Stage {
    // Retain the same width and admission budgets on low-memory devices.
    fn has_link_index(self, limits: &wgpu::Limits) -> bool {
        matches!(self, Self::Verify)
            && Operation::Prepared(self).workgroup_bytes(self.lanes(limits)) + LINK_INDEX_BYTES
                <= u64::from(limits.max_compute_workgroup_storage_size)
    }

    fn link_kernel(
        self,
        defaults: &Defaults,
        layout: SplitLayout,
    ) -> Result<&ReportKernel, SetupError> {
        let wide = layout == SplitLayout::Wide;
        let local = self.has_link_index(&defaults.device.limits());
        let src = match (self, wide) {
            (Self::Verify, false) if local => split_source!("verify_incident"),
            (Self::Verify, true) if local => split_source!("verify_incident_wide"),
            (Self::Verify, false) => split_source!("verify_linked"),
            (Self::Verify, true) => split_source!("verify_linked_wide"),
            (Self::Classify, false) => split_source!("classify_linked"),
            (Self::Classify, true) => split_source!("classify_linked_wide"),
            _ => unreachable!(),
        };
        let cell = &defaults.split_variants.linked[usize::from(wide)]
            [usize::from(matches!(self, Self::Classify))];
        if local {
            return self.indexed_links(defaults, cell, src);
        }
        self.specialize(defaults, cell, src)
    }

    fn indexed_links<'a>(
        self,
        defaults: &Defaults,
        cell: &'a Pipeline<ReportKernel>,
        source: &str,
    ) -> Result<&'a ReportKernel, SetupError> {
        let device = &defaults.device;
        let lanes = self.lanes(&device.limits());
        let op = Operation::Prepared(self);
        cell.get_or_init(|| {
            ReportKernel::with_layout(
                device,
                op,
                lanes,
                source,
                &[],
                op.slots(),
                op.workgroup_bytes(lanes) + LINK_INDEX_BYTES,
            )
        })
        .as_ref()
        .map_err(Clone::clone)
    }

    fn split_for_jobs(
        self,
        defaults: &Defaults,
        layout: SplitLayout,
        jobs: u32,
        capacity: u32,
        triangulation: BooleanTriangulation,
    ) -> Result<&ReportKernel, SetupError> {
        let cache = &defaults.split_variants;
        #[cfg(feature = "workgroup-bench")]
        if cache.fixed_split {
            return self.deferred_kernel(defaults, layout);
        }
        let limits = defaults.device.limits();
        let single = self.single_width(&limits, jobs, capacity);
        if triangulation == BooleanTriangulation::Ranked {
            let wide = layout == SplitLayout::Wide;
            let source = if wide {
                split_source!("corefine_ranked_wide")
            } else {
                split_source!("corefine_ranked")
            };
            let cell = &cache.ranked[usize::from(wide)][usize::from(single)];
            let lanes = if single {
                256
            } else {
                self.deferred_lanes(&limits)
            };
            return self.specialize_at(defaults, cell, source, lanes);
        }
        if single {
            let wide = layout == SplitLayout::Wide;
            let source = if wide {
                split_source!("corefine_deferred_wide")
            } else {
                split_source!("corefine_deferred")
            };
            return self.specialize_at(defaults, &cache.single[usize::from(wide)], source, 256);
        }
        self.deferred_kernel(defaults, layout)
    }

    // Extra lanes cut the second round on large single jobs. Batches
    // keep 128 to allow more pairs to run concurrently. Face capacity
    // is a host-side upper bound, so no device counts are read back.
    fn single_width(self, limits: &wgpu::Limits, jobs: u32, capacity: u32) -> bool {
        jobs == 1 && capacity > 128 && self.fits(limits, 256, 0)
    }

    fn deferred_kernel(
        self,
        defaults: &Defaults,
        layout: SplitLayout,
    ) -> Result<&ReportKernel, SetupError> {
        let wide = layout == SplitLayout::Wide;
        let cells = &defaults.split_variants.deferred[usize::from(wide)];
        if self.has_link_index(&defaults.device.limits()) {
            let src = if wide {
                split_source!("verify_sweep_wide")
            } else {
                split_source!("verify_sweep")
            };
            return self.indexed_links(defaults, &cells[1], src);
        }
        let (id, source) = match self {
            Self::Corefine => (
                0,
                if wide {
                    split_source!("corefine_deferred_wide")
                } else {
                    split_source!("corefine_deferred")
                },
            ),
            Self::Verify => (
                1,
                if wide {
                    split_source!("verify_deferred_wide")
                } else {
                    split_source!("verify_deferred")
                },
            ),
            Self::Classify => (
                2,
                if wide {
                    split_source!("classify_deferred_wide")
                } else {
                    split_source!("classify_deferred")
                },
            ),
            _ => unreachable!("only stages consuming intermediate geometry"),
        };
        self.specialize_at(
            defaults,
            &cells[id],
            source,
            self.deferred_lanes(&defaults.device.limits()),
        )
    }

    #[cfg(feature = "workgroup-bench")]
    pub(super) fn cell_source(self, layout: SplitLayout) -> &'static str {
        match (self, layout) {
            (Self::One, SplitLayout::Compact) => split_source!("cells"),
            (Self::One, SplitLayout::Wide) => split_source!("cells_wide"),
            (Self::OneSubgroups, SplitLayout::Compact) => split_source!("cells_subgroups"),
            (Self::OneSubgroups, SplitLayout::Wide) => split_source!("cells_wide_subgroups"),
            _ => unreachable!("cell benchmark uses a one-shot stage"),
        }
    }

    #[cfg(feature = "workgroup-bench")]
    fn cell_kernel(
        self,
        defaults: &Defaults,
        layout: SplitLayout,
    ) -> Result<&ReportKernel, SetupError> {
        let slot = usize::from(layout == SplitLayout::Wide);
        self.specialize(
            defaults,
            &defaults.split_variants.cells[slot],
            self.cell_source(layout),
        )
    }

    pub(super) fn wide_one_source(self) -> &'static str {
        match self {
            Self::One => split_source!("one_wide"),
            Self::OneSubgroups => split_source!("one_wide_subgroups"),
            _ => unreachable!("only one-shot stages use wide one-shot shaders"),
        }
    }

    fn split_kernel(
        self,
        defaults: &Defaults,
        layout: SplitLayout,
    ) -> Result<&ReportKernel, SetupError> {
        if layout == SplitLayout::Compact {
            return self.kernel(defaults);
        }
        let cache = &defaults.split_variants;
        let (cell, source) = match self {
            Self::One | Self::OneSubgroups => (&cache.one_wide, self.wide_one_source()),
            Self::Corefine => (&cache.corefine, split_source!("corefine_wide")),
            Self::Verify => (&cache.verify, split_source!("verify_wide")),
            Self::Classify => (&cache.classify, split_source!("classify_wide")),
            Self::Select => (&cache.select, split_source!("select_wide")),
            Self::Index => (&cache.index, split_source!("index_wide")),
            Self::Cleanup => (&cache.cleanup, split_source!("cleanup_wide")),
            _ => unreachable!("only split consumers vary with layout"),
        };
        self.specialize(defaults, cell, source)
    }

    fn specialize<'a>(
        self,
        defaults: &Defaults,
        cell: &'a Pipeline<ReportKernel>,
        source: &str,
    ) -> Result<&'a ReportKernel, SetupError> {
        self.specialize_at(
            defaults,
            cell,
            source,
            self.lanes(&defaults.device.limits()),
        )
    }

    fn specialize_at<'a>(
        self,
        defaults: &Defaults,
        cell: &'a Pipeline<ReportKernel>,
        source: &str,
        lanes: u32,
    ) -> Result<&'a ReportKernel, SetupError> {
        cell.get_or_init(|| {
            ReportKernel::specialized(
                &defaults.device,
                Operation::Prepared(self),
                lanes,
                source,
                &[],
            )
        })
        .as_ref()
        .map_err(Clone::clone)
    }

    pub(super) fn entry(self) -> &'static str {
        match self {
            Self::Begin => "prepared_begin",
            Self::Gather => "prepared_gather",
            Self::Plan => "prepared_plan",
            Self::Fit => "prepared_fit",
            Self::Nearest => "prepared_nearest",
            Self::Raycast => "prepared_raycast",
            Self::Overlaps => "prepared_overlaps",
            Self::Contacts => "prepared_contacts",
            Self::Rebase => "prepared_rebase",
            Self::Close => "prepared_close",
            Self::Compose => "prepared_compose",
            Self::CheckField => "prepared_check_field",
            Self::Extract => "prepared_extract",
            Self::Certify => "prepared_certify",
            Self::PublishIndexed => "prepared_publish_indexed",
            Self::XorCaptures => "prepared_xor_captures",
            Self::XorChecks => "prepared_xor_checks",
            Self::MeshChecks => "prepared_mesh_checks",
            Self::Index => "prepared_index",
            Self::Match => "prepared_match",
            Self::Zip => "prepared_zip",
            Self::Resolve => "prepared_resolve",
            Self::Cleanup => "prepared_cleanup",
            Self::Repack => "prepared_repack",
            Self::Select => "prepared_select",
            Self::Classify => "prepared_classify",
            Self::Verify => "prepared_verify",
            Self::Corefine => "prepared_corefine",
            Self::Cuts => "prepared_cuts",
            Self::One | Self::OneSubgroups => "prepared_one",
            Self::Candidates => "prepared_candidates",
            Self::Distance => "prepared_distance",
            Self::Solid => "prepared_solid",
        }
    }
    pub(super) fn source(self) -> &'static str {
        match self {
            Self::Solid => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_solid.wgsl")),
            Self::Distance => {
                include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_distance.wgsl"))
            }
            Self::One => split_source!("one"),
            Self::OneSubgroups => split_source!("one_subgroups"),
            Self::Candidates => {
                include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_candidates.wgsl"))
            }
            Self::Cuts => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_cuts.wgsl")),
            Self::Corefine => {
                include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_corefine.wgsl"))
            }
            Self::Verify => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_verify.wgsl")),
            Self::Classify => {
                include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_classify.wgsl"))
            }
            Self::Select => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_select.wgsl")),
            Self::Match => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_match.wgsl")),
            Self::Zip => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_zip.wgsl")),
            Self::Resolve => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_resolve.wgsl")),
            Self::Cleanup => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_cleanup.wgsl")),
            Self::Repack => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_repack.wgsl")),
            Self::Index => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_index.wgsl")),
            Self::PublishIndexed => split_source!("publish_indexed"),
            Self::XorCaptures => split_source!("xor_captures"),
            Self::XorChecks => split_source!("xor_checks"),
            Self::MeshChecks => split_source!("mesh_checks"),
            Self::Certify => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_certify.wgsl")),
            Self::Extract => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_extract.wgsl")),
            Self::CheckField => {
                include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_check_field.wgsl"))
            }
            Self::Compose => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_compose.wgsl")),
            Self::Close => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_close.wgsl")),
            Self::Rebase => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_rebase.wgsl")),
            Self::Begin => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_begin.wgsl")),
            Self::Gather => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_gather.wgsl")),
            Self::Plan => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_plan.wgsl")),
            Self::Fit => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_fit.wgsl")),
            Self::Nearest => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_nearest.wgsl")),
            Self::Raycast => include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_raycast.wgsl")),
            Self::Contacts => {
                include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_contacts.wgsl"))
            }
            Self::Overlaps => {
                include_str!(concat!(env!("OUT_DIR"), "/flat_prepared_overlaps.wgsl"))
            }
        }
    }
    pub(super) fn slots(self) -> u64 {
        match self {
            Self::Begin | Self::XorCaptures | Self::XorChecks => 1,
            Self::Rebase => 2,
            Self::Close => 5,
            Self::Compose => 8,
            Self::CheckField => 6,
            Self::Extract => 7,
            Self::Certify => 6,
            Self::MeshChecks | Self::PublishIndexed => 7,
            Self::Match => 8,
            Self::Zip => 7,
            Self::Resolve => 4,
            Self::Index | Self::Cleanup | Self::Repack => 8,
            Self::Select => 8,
            Self::Classify => 8,
            Self::Verify => 5,
            Self::Corefine => 8,
            Self::Cuts => 8,
            Self::One | Self::OneSubgroups => 20,
            Self::Candidates => 8,
            Self::Distance => 7,
            Self::Solid => 7,
            Self::Gather => 7,
            Self::Plan => 3,
            Self::Fit => 5,
            Self::Nearest | Self::Raycast | Self::Contacts => 6,
            Self::Overlaps => 7,
        }
    }
    // Only the deferred splitter uses an active-face bitmap. A second
    // wave at 128 lanes improves large batches without the small-mesh
    // cost of 256 lanes. Keep the retry pair on its original schedule.
    fn deferred_lanes(self, limits: &wgpu::Limits) -> u32 {
        if matches!(self, Self::Corefine) && self.fits(limits, 128, 0) {
            return 128;
        }
        self.lanes(limits)
    }

    fn fits(self, limits: &wgpu::Limits, width: u32, extra_bytes: u64) -> bool {
        width <= limits.max_compute_workgroup_size_x
            && width <= limits.max_compute_invocations_per_workgroup
            && Operation::Prepared(self).workgroup_bytes(width) + extra_bytes
                <= u64::from(limits.max_compute_workgroup_storage_size)
    }

    fn lanes(self, limits: &wgpu::Limits) -> u32 {
        self.lanes_reserving(limits, 0)
    }

    fn lanes_reserving(self, limits: &wgpu::Limits, extra_bytes: u64) -> u32 {
        if matches!(
            self,
            Self::Contacts
                | Self::Solid
                | Self::Verify
                | Self::MeshChecks
                | Self::Candidates
                | Self::One
                | Self::OneSubgroups
                | Self::Cuts
                | Self::Classify
                | Self::Index
        ) {
            for width in [256, 128] {
                if self.fits(limits, width, extra_bytes) {
                    return width;
                }
            }
        }
        // ReportKernel validates the minimum width and scratch as well.
        DEFAULT_LANES
    }

    fn validation_kernel(
        self,
        defaults: &Defaults,
        preferred: u32,
    ) -> Result<&ReportKernel, SetupError> {
        let stage = match self {
            Self::Contacts => 0,
            Self::Solid => 1,
            _ => unreachable!(),
        };
        #[cfg(feature = "workgroup-bench")]
        if defaults.fixed_validation {
            return self.kernel(defaults);
        }
        let width = preferred.min(self.lanes(&defaults.device.limits()));
        if width == 256 {
            return self.kernel(defaults);
        }
        defaults.narrow_validation[stage][usize::from(width == 128)]
            .get_or_init(|| ReportKernel::new(&defaults.device, Operation::Prepared(self), width))
            .as_ref()
            .map_err(Clone::clone)
    }

    fn kernel(self, defaults: &Defaults) -> Result<&ReportKernel, SetupError> {
        defaults.prepared[self as usize]
            .get_or_init(|| {
                let lanes = self.lanes(&defaults.device.limits());
                ReportKernel::new(&defaults.device, Operation::Prepared(self), lanes)
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

// A single width serves every mesh in this dispatch. On M1 Max, the
// seventh concurrent mesh made 128 lanes faster than 256 even for
// large surfaces. See docs/boolean_validation.md for the crossover.
fn validation_width(max_faces: u32, meshes: usize) -> u32 {
    let ceiling = if meshes > 6 { 128 } else { 256 };
    max_faces.clamp(DEFAULT_LANES, ceiling).next_power_of_two()
}

#[test]
fn only_deferred_split_uses_wider_queue() {
    let stage = Stage::Corefine;
    let mut limits = wgpu::Limits::default();
    assert_eq!(stage.lanes(&limits), DEFAULT_LANES);
    assert_eq!(stage.deferred_lanes(&limits), 128);
    assert!(!stage.single_width(&limits, 1, 128));
    assert!(stage.single_width(&limits, 1, 129));
    assert!(!stage.single_width(&limits, 2, 2150));
    limits.max_compute_invocations_per_workgroup = 128;
    assert!(!stage.single_width(&limits, 1, 2150));
    limits.max_compute_invocations_per_workgroup = 256;
    limits.max_compute_workgroup_storage_size =
        Operation::Prepared(stage).workgroup_bytes(256) as u32 - 1;
    assert!(!stage.single_width(&limits, 1, 2150));
    limits.max_compute_workgroup_storage_size =
        Operation::Prepared(stage).workgroup_bytes(128) as u32 - 1;
    assert_eq!(stage.deferred_lanes(&limits), DEFAULT_LANES);
}

#[test]
fn link_index_fits_without_narrowing_the_group() {
    let mut limits = wgpu::Limits::default();
    let stage = Stage::Verify;
    let op = Operation::Prepared(stage);
    for width in [256, 128, 64] {
        limits.max_compute_workgroup_size_x = width;
        limits.max_compute_workgroup_storage_size =
            (op.workgroup_bytes(width) + LINK_INDEX_BYTES) as u32;
        assert!(stage.has_link_index(&limits));
        assert!(!Stage::Classify.has_link_index(&limits));
        limits.max_compute_workgroup_storage_size -= 1;
        assert!(!stage.has_link_index(&limits));
        assert_eq!(stage.lanes(&limits), width);
    }
}

#[test]
fn validation_width_respects_device_limits() {
    for stage in [
        Stage::Contacts,
        Stage::Solid,
        Stage::Verify,
        Stage::Candidates,
        Stage::Cuts,
        Stage::Classify,
        Stage::Index,
    ] {
        let mut limits = wgpu::Limits::default();
        assert_eq!(stage.lanes(&limits), 256);
        limits.max_compute_workgroup_size_x = 255;
        assert_eq!(stage.lanes(&limits), 128);
        limits.max_compute_invocations_per_workgroup = 127;
        assert_eq!(stage.lanes(&limits), 64);
        let mut limits = wgpu::Limits::default();
        for width in [256, 128] {
            limits.max_compute_workgroup_storage_size =
                Operation::Prepared(stage).workgroup_bytes(width) as u32;
            assert_eq!(stage.lanes(&limits), width);
            limits.max_compute_workgroup_storage_size -= 1;
            assert_eq!(stage.lanes(&limits), width / 2);
        }
    }
    assert_eq!(Stage::Select.lanes(&wgpu::Limits::default()), 64);
    let mut limits = wgpu::Limits::default();
    limits.max_compute_workgroup_storage_size =
        Operation::Prepared(Stage::Verify).workgroup_bytes(256) as u32 + 511;
    assert_eq!(Stage::Verify.lanes_reserving(&limits, 512), 128);
    limits.max_compute_workgroup_storage_size += 1;
    assert_eq!(Stage::Verify.lanes_reserving(&limits, 512), 256);
}

#[test]
fn validation_width_accounts_for_mesh_count_and_capacity() {
    let faces = [0, 64, 65, 128, 129, u32::MAX];
    assert_eq!(validation_width(0, 0), 64);
    assert_eq!(
        faces.map(|n| validation_width(n, 6)),
        [64, 64, 128, 128, 256, 256]
    );
    assert_eq!(
        faces.map(|n| validation_width(n, 7)),
        [64, 64, 128, 128, 128, 128]
    );
}

/// Capabilities to prepare. Plain captures support point queries by scan.
#[derive(Clone, Copy, Debug)]
pub struct Preparation {
    face_limit: u32,
    features: bool,
    indexed: bool,
    refit: bool,
}

/// Bytes in each binding, including a dummy row where necessary.
/// Excludes input buffers and per-query storage. The reusable pass
/// retains build scratch for recapture.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparedStorage {
    pub triangles: u64,
    pub captures: u64,
    pub descriptors: u64,
    pub features: u64,
    pub items: u64,
    pub branches: u64,
    pub nodes: u64,
    pub reservations: u64,
    pub levels: u32,
}

fn node_count(leaves: u32) -> u32 {
    leaves - u32::from(leaves >= 2)
}

impl Preparation {
    /// Refuse meshes with more live faces than this, before reading corners.
    pub fn new(face_limit: u32) -> Self {
        Self {
            face_limit,
            features: false,
            indexed: false,
            refit: false,
        }
    }

    /// Retain vertex and packed directed edge IDs in original face order.
    #[must_use]
    pub fn with_features(mut self) -> Self {
        self.features = true;
        self
    }

    /// Build an equal-key hierarchy in original face order.
    #[must_use]
    pub fn with_index(mut self) -> Self {
        self.indexed = true;
        self
    }

    /// Build an index and reuse its branch plan on later captures
    /// when topology and the usable face sequence still match.
    /// Otherwise rebuild automatically, independently per mesh.
    #[must_use]
    pub fn with_refit(mut self) -> Self {
        self.indexed = true;
        self.refit = true;
        self
    }

    fn capacity(self, faces: u32) -> u32 {
        if self.indexed {
            faces.min(self.face_limit)
        } else {
            0
        }
    }

    /// Plan storage before allocation. Index subranges are consecutive
    /// even if the captured topology has gaps between face ranges.
    pub fn storage(self, layout: &BatchLayout) -> PreparedStorage {
        let count = layout.meshes().len().max(1) as u64;
        let slots = u64::from(layout.sizes().rows.faces.max(1));
        let mut leaves = 0u64;
        let mut nodes = 0u64;
        let mut levels = 0;
        for mesh in layout.meshes() {
            let n = self.capacity(mesh.face_capacity);
            if n != 0 {
                levels = levels.max(n.max(2).ilog2() + u32::from(!n.is_power_of_two()));
                nodes = leaves + u64::from(node_count(n));
                leaves += u64::from(n);
            }
        }
        PreparedStorage {
            triangles: slots * 64,
            captures: count * super::SurfaceReport::BYTES as u64,
            descriptors: count * PreparedReport::BYTES as u64,
            features: if self.features { slots * 32 } else { 32 },
            items: leaves.max(1) * 32,
            branches: if self.indexed { nodes.max(1) * 16 } else { 0 },
            nodes: nodes.max(1) * 64,
            reservations: count * 12,
            levels,
        }
    }
}

fn input<'a>(name: &'static str, buffer: &'a wgpu::Buffer) -> Input<'a> {
    Input::bound(name, buffer, buffer.size())
}

/// A batch of captures owned by this handle. Keep descriptor, feature,
/// triangle and node buffers read-only outside the capture sequence.
/// Record all uses on one queue. Slots start at epoch one after the
/// first execution. Re-encoding replaces all slots, including failures.
#[derive(Debug)]
#[must_use = "encode the prepared surface before recording queries"]
pub struct PreparedSurface {
    defaults: Arc<Defaults>,
    capture: ReferenceSurface,
    validation_lanes: u32,
    begin: ReportPass<PreparedReport>,
    gather: ReportPass<PreparedReport>,
    build: Vec<ReportPass<PreparedReport>>,
    features: Option<wgpu::Buffer>,
    nodes: wgpu::Buffer,
}

impl GpuBatch {
    /// Prepare a reusable GPU capture of validated topology and
    /// published positions. Same numeric limits as [Self::capture_surface].
    pub fn prepare_surface(
        &self,
        source: &Positions,
        options: Preparation,
    ) -> Result<PreparedSurface, SetupError> {
        source.check(self)?;
        let defaults = &self.scratch.defaults;
        let device = &defaults.device;
        let layout = self.layout();
        let sizes = options.storage(layout);
        let limit = storage_limit(&device.limits());
        for (label, size) in [
            ("prepared descriptors", sizes.descriptors),
            ("prepared features", sizes.features),
            ("BVH items", sizes.items),
            ("BVH branches", sizes.branches),
            ("BVH nodes", sizes.nodes),
            ("prepared reservations", sizes.reservations),
        ] {
            require(label, size, limit)?;
        }
        let capture = self.capture_surface(source, options.face_limit)?;
        let begin = Stage::Begin
            .kernel(defaults)?
            .bind_reports(layout, [], None)?;
        let out = Some(begin.reports());
        let mut ranges = Vec::with_capacity(layout.meshes().len().max(1));
        let mut offset = 0;
        let mut max_faces = 0;
        for mesh in layout.meshes() {
            let capacity = options.capacity(mesh.face_capacity);
            max_faces = max_faces.max(capacity);
            ranges.push([
                offset,
                capacity,
                (2 * u32::from(options.features))
                    | (4 * u32::from(options.indexed))
                    | (8 * u32::from(options.refit)),
            ]);
            // Disjoint face capacities together fit the layout's row count.
            offset += capacity;
        }
        if ranges.is_empty() {
            ranges.push([0; 3]);
        }
        let ranges = params(device, ranges.as_flattened());
        let features = storage(device, "prepared features", sizes.features);
        let items = storage(device, "BVH items", sizes.items);
        let nodes = storage(device, "BVH nodes", sizes.nodes);
        let gather = Stage::Gather.kernel(defaults)?.bind_reports(
            layout,
            [
                self.topology(),
                input("capture reports", capture.reports()),
                input("reference triangles", capture.triangles()),
                input("reservations", &ranges),
                input("features", &features),
                input("BVH items", &items),
            ],
            out,
        )?;
        let mut build = Vec::new();
        if options.indexed {
            let branches = storage(device, "BVH branches", sizes.branches);
            let items = input("BVH items", &items);
            let plan = input("BVH branches", &branches);
            build.push(
                Stage::Plan
                    .kernel(defaults)?
                    .bind_reports(layout, [items, plan], out)?,
            );
            for level in 0..sizes.levels {
                let param = params(device, &[level]);
                build.push(Stage::Fit.kernel(defaults)?.bind_reports(
                    layout,
                    [
                        items,
                        plan,
                        input("BVH nodes", &nodes),
                        input("refit level", &param),
                    ],
                    out,
                )?);
            }
        }
        Ok(PreparedSurface {
            defaults: defaults.clone(),
            capture,
            validation_lanes: validation_width(max_faces, layout.meshes().len()),
            begin,
            gather,
            build,
            features: options.features.then_some(features),
            nodes,
        })
    }
}

impl PreparedSurface {
    /// Invalidate, capture, gather optional features and build the requested index.
    /// Use only the query passes for repeated queries on a fixed snapshot.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.begin.encode(encoder);
        self.capture.encode(encoder);
        self.gather.encode(encoder);
        for stage in &self.build {
            stage.encode(encoder);
        }
    }

    /// WESL PreparedDesc array, one row per mesh. Check epoch and status first.
    pub fn descriptors(&self) -> &wgpu::Buffer {
        self.begin.reports()
    }
    /// WESL SourceTriangle rows, addressed by the original face base.
    pub fn triangles(&self) -> &wgpu::Buffer {
        self.capture.triangles()
    }
    /// WESL FaceFeatures rows, addressed like triangles when requested.
    pub fn features(&self) -> Option<&wgpu::Buffer> {
        self.features.as_ref()
    }
    /// Nibe BvhNode rows. A dummy binding for scan-only captures.
    pub fn nodes(&self) -> &wgpu::Buffer {
        &self.nodes
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<PreparedReport>, SetupError> {
        self.begin.prepare_readback()
    }

    /// Check the latest capture for unexpected triangle contacts.
    /// Requires both features and an index. This covers geometry only.
    /// Also inspect topology and check orientation before treating a mesh as solid.
    /// Allows 8,192 triangle tests and 262,144 node visits per lane.
    /// Large meshes can exceed this even without self-intersections.
    pub fn self_contacts(&self) -> Result<ReportPass<ContactReport>, SetupError> {
        self.self_contacts_with_budget(8192, 262144)
    }

    /// Limit triangle tests and node visits per lane across all its
    /// source faces. The batch and device determine the number of lanes
    /// (64, 128 or 256). Exhaustion discards counts for the whole mesh.
    pub fn self_contacts_with_budget(
        &self,
        tests: u32,
        visits: u32,
    ) -> Result<ReportPass<ContactReport>, SetupError> {
        let features = self
            .features()
            .filter(|_| !self.build.is_empty())
            .ok_or(SetupError::MissingPreparedCapabilities)?;
        let budget = params(&self.defaults.device, &[tests, visits]);
        let count = self.begin.len();
        Stage::Contacts
            .validation_kernel(&self.defaults, self.validation_lanes)?
            .bind_rows(
                count,
                u64::from(count),
                [
                    input("descriptors", self.descriptors()),
                    input("triangles", self.triangles()),
                    input("features", features),
                    input("BVH nodes", self.nodes()),
                    input("contact budget", &budget),
                ],
                None,
                None,
            )
    }

    /// One [PointJob] per input row. Use the index if requested at
    /// preparation time. Bind a dummy job even for a zero-length pass.
    /// Consume hits before the next capture or reuse of the hit buffer.
    pub fn nearest(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<QueryHit>, SetupError> {
        self.query(Stage::Nearest, jobs, count, !self.build.is_empty())
    }

    /// Compare with a full scan of the same snapshot.
    pub fn nearest_scan(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<QueryHit>, SetupError> {
        self.query(Stage::Nearest, jobs, count, false)
    }

    /// Closest two-sided hit for each [RayJob]. Uses the index when present.
    pub fn raycast(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<RayHit>, SetupError> {
        self.query(Stage::Raycast, jobs, count, !self.build.is_empty())
    }

    /// Run the same picking tests in original face order without a tree.
    pub fn raycast_scan(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
    ) -> Result<ReportPass<RayHit>, SetupError> {
        self.query(Stage::Raycast, jobs, count, false)
    }

    fn query<R>(
        &self,
        stage: Stage,
        jobs: &wgpu::Buffer,
        count: u32,
        indexed: bool,
    ) -> Result<ReportPass<R>, SetupError> {
        let (name, stride) = match stage {
            Stage::Nearest => ("point jobs", PointJob::BYTES),
            Stage::Raycast => ("ray jobs", RayJob::BYTES),
            _ => unreachable!(),
        };
        let param = params(&self.defaults.device, &[u32::from(indexed), count]);
        stage.kernel(&self.defaults)?.bind_rows(
            count,
            u64::from(count.div_ceil(DEFAULT_LANES)),
            [
                input("descriptors", self.descriptors()),
                input("triangles", self.triangles()),
                input("BVH nodes", self.nodes()),
                Input::bound(name, jobs, u64::from(count.max(1)) * stride as u64),
                input("query parameters", &param),
            ],
            None,
            None,
        )
    }

    /// Find usable triangle boxes overlapping each [BoxJob], including
    /// touching boxes. Use capacity zero to obtain required counts.
    pub fn overlaps(
        &self,
        jobs: &wgpu::Buffer,
        count: u32,
        capacity: u32,
    ) -> Result<OverlapPass, SetupError> {
        let device = &self.defaults.device;
        let limits = device.limits();
        let groups = u64::from(count.div_ceil(DEFAULT_LANES));
        let rows = u64::from(count) * u64::from(capacity);
        let bytes = u64::from(count.max(1)) * BoxJob::BYTES as u64;
        super::binding("box jobs", jobs, bytes, &limits)?;
        require(
            "dispatch groups",
            groups,
            u64::from(limits.max_compute_workgroups_per_dimension),
        )?;
        require("box output IDs", rows, storage_limit(&limits) / 4)?;
        require(
            "report bytes",
            u64::from(count.max(1)) * BoxReport::BYTES as u64,
            storage_limit(&limits),
        )?;
        let kernel = Stage::Overlaps.kernel(&self.defaults)?;
        let param = params(
            device,
            &[u32::from(!self.build.is_empty()), count, capacity],
        );
        let faces = storage(device, "box output IDs", rows.max(1) * 4);
        let pass = kernel.bind_rows(
            count,
            groups,
            [
                input("descriptors", self.descriptors()),
                input("triangles", self.triangles()),
                input("BVH nodes", self.nodes()),
                Input::bound("box jobs", jobs, bytes),
                input("query parameters", &param),
                input("box output IDs", &faces),
            ],
            None,
            None,
        )?;
        Ok(OverlapPass { pass, faces })
    }
}

/// Reusable box queries with bounded output. Read the report before
/// consuming face IDs. Rerecord after increasing capacity to retry.
#[derive(Debug)]
#[must_use = "encode the query before reading reports or face IDs"]
pub struct OverlapPass {
    pass: ReportPass<BoxReport>,
    faces: wgpu::Buffer,
}

impl OverlapPass {
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        self.pass.encode(encoder);
    }
    pub fn reports(&self) -> &wgpu::Buffer {
        self.pass.reports()
    }
    pub fn prepare_readback(&self) -> Result<ReportReadback<BoxReport>, SetupError> {
        self.pass.prepare_readback()
    }
    /// Local u32 face IDs. For a successful hit read count entries
    /// at job index times capacity. No order is guaranteed.
    pub fn faces(&self) -> &wgpu::Buffer {
        &self.faces
    }
}
