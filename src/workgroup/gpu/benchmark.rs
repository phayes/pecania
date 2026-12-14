//! Private hooks for integration benchmarks. Each variant has its own
//! runtime and pipeline cache. Never install a process-wide mode switch.
pub use super::prepared::{
    candidate_experiment, collective_experiment, deferred_split_experiment, lane_experiment,
    link_experiment,
};
pub use crate::compute::instrument::{PASS_TIMESTAMPS, PassTimestamps};

use super::{Operation, ReportKernel, Runtime, SetupError, prepared::Stage};

/// Install a matched control for the options-based pipeline on a fresh
/// runtime. Sources must use lexicographic order, deferred quality and the specified layout,
/// and use `linked_only` for both verification and classification iff
/// independent contact tests are disabled.
pub fn boolean_experiment(
    device: &wgpu::Device,
    layout: crate::workgroup::SplitLayout,
    contacts: bool,
    sources: [&str; 3],
) -> Result<Runtime, SetupError> {
    let mut runtime = Runtime::new(device);
    let defaults = std::sync::Arc::get_mut(&mut runtime.0).unwrap();
    defaults.boolean_control = Some((layout, contacts));
    super::prepared::boolean_kernels(defaults, layout, contacts, sources)?;
    Ok(runtime)
}

/// Install matched split, verification, classification and certification
/// kernels for one layout. With bench_links, require the diagnostic finish
/// and inspect raw refinement status 9. Adaptive retries are unavailable.
/// No ordinary refinement decoder accepts that as a verified split.
pub fn effort_experiment(
    device: &wgpu::Device,
    layout: crate::workgroup::SplitLayout,
    sources: [&str; 4],
) -> Result<Runtime, SetupError> {
    let mut runtime = Runtime::new(device);
    std::sync::Arc::get_mut(&mut runtime.0)
        .unwrap()
        .effort_layout = Some(layout);
    let [split, verify, classify, source] = sources;
    {
        let stage = Stage::Certify;
        let kernel =
            ReportKernel::specialized(device, Operation::Prepared(stage), 64, source, &[])?;
        runtime.0.prepared[stage as usize]
            .set(Ok(kernel))
            .expect("fresh runtime");
    }
    super::prepared::effort_kernels(&runtime.0, layout, [split, verify, classify])?;
    Ok(runtime)
}

/// Direct comparison against the captured positions and incidence in
/// this immutable allocation. Reserve the extra workgroup bitset.
pub fn source_proof(device: &wgpu::Device, verify: &str) -> Result<Runtime, SetupError> {
    let mut runtime = Runtime::with_contact_reuse(device);
    let defaults = std::sync::Arc::get_mut(&mut runtime.0).unwrap();
    defaults.effort_layout = Some(crate::workgroup::SplitLayout::Compact);
    let op = Operation::Prepared(Stage::Verify);
    let kernel = ReportKernel::with_layout(
        device,
        op,
        256,
        verify,
        &[],
        8,
        // Include the optional proof counter when checking device limits.
        op.workgroup_bytes(256) + 512 + 16,
    )?;
    defaults.reuse_verifier.as_ref().unwrap()[0][0]
        .set(Ok(kernel))
        .expect("fresh runtime");
    Ok(runtime)
}

/// Keep custom comparison kernels in the same timestamp stream.
pub fn pass<'a>(encoder: &'a mut wgpu::CommandEncoder, name: &str) -> wgpu::ComputePass<'a> {
    crate::compute::begin_pass(encoder, name)
}

/// Load the actual pre-optimization pair of kernels, including the old
/// classifier. Require the same bindings and report ABI as this checkout.
pub fn reference(
    device: &wgpu::Device,
    verify: &str,
    classify: &str,
) -> Result<Runtime, SetupError> {
    let runtime = Runtime::new(device);
    for (stage, source) in [(Stage::Verify, verify), (Stage::Classify, classify)] {
        let kernel =
            ReportKernel::specialized(device, Operation::Prepared(stage), 64, source, &[])?;
        runtime.0.prepared[stage as usize]
            .set(Ok(kernel))
            .expect("fresh runtime");
    }
    Ok(runtime)
}

pub fn guarded(mut runtime: Runtime) -> Runtime {
    let defaults = std::sync::Arc::get_mut(&mut runtime.0).expect("private runtime");
    assert!(defaults.indexed_experiment.is_none() && !defaults.contact_experiment);
    assert!(defaults.effort_layout.is_none() && defaults.reuse_verifier.is_none());
    defaults.adaptive_verifier = Some(Default::default());
    runtime
}

pub fn runtime(
    device: &wgpu::Device,
    lanes: u32,
    striped: bool,
    early: bool,
    classifier: u32,
) -> Result<Runtime, SetupError> {
    let runtime = Runtime::new(device);
    let kernel = ReportKernel::specialized(
        device,
        Operation::Prepared(Stage::Verify),
        lanes,
        Stage::Verify.source(),
        &[
            ("1002", u32::from(striped) as f64),
            ("1003", u32::from(early) as f64),
        ],
    )?;
    runtime.0.prepared[Stage::Verify as usize]
        .set(Ok(kernel))
        .expect("fresh runtime");
    let classify = ReportKernel::new(device, Operation::Prepared(Stage::Classify), classifier)?;
    runtime.0.prepared[Stage::Classify as usize]
        .set(Ok(classify))
        .expect("fresh runtime");
    Ok(runtime)
}

/// The shared 1,024-entry row offset table is additional workgroup storage.
pub fn prefix256(device: &wgpu::Device, source: &str) -> Result<Runtime, SetupError> {
    let runtime = Runtime::new(device);
    let op = Operation::Prepared(Stage::Verify);
    let kernel = ReportKernel::with_layout(
        device,
        op,
        256,
        source,
        &[("1002", 1.), ("1003", 1.)],
        op.slots(),
        op.workgroup_bytes(256) + 4096,
    )?;
    runtime.0.prepared[Stage::Verify as usize]
        .set(Ok(kernel))
        .expect("fresh runtime");
    Ok(runtime)
}

/// Compare face triangulations and candidate scans with the normal verifier,
/// classifier and output checks. This override applies only to Compact.
/// The host retry control uses Wide on these same cuts to reach the
/// ordinary wide splitter without the compact experiment's hint.
/// Both variants use the production device-limit check. This reserves
/// headroom for the index even when a linear control omits it.
pub fn split_experiment(device: &wgpu::Device, source: &str) -> Result<Runtime, SetupError> {
    let runtime = Runtime::new(device);
    let stage = Stage::Corefine;
    let kernel = ReportKernel::specialized(device, Operation::Prepared(stage), 64, source, &[])?;
    runtime.0.prepared[stage as usize]
        .set(Ok(kernel))
        .expect("fresh runtime");
    Ok(runtime)
}

/// Install a matched producer and verifier, both built with bench_contact_reuse.
/// The ordinary pipeline neither produces nor consumes identity stamps.
pub fn contact_experiment(
    device: &wgpu::Device,
    split: &str,
    verify: &str,
    skip: bool,
) -> Result<Runtime, SetupError> {
    let mut runtime = Runtime::new(device);
    std::sync::Arc::get_mut(&mut runtime.0)
        .unwrap()
        .contact_experiment = true;
    let mode = [("1004", u32::from(skip) as f64)];
    for (stage, lanes, source, options) in [
        (Stage::Corefine, 64, split, &[][..]),
        (Stage::Verify, 256, verify, mode.as_slice()),
    ] {
        let op = Operation::Prepared(stage);
        let bindings = if matches!(stage, Stage::Verify) {
            7
        } else {
            op.slots()
        };
        let kernel = ReportKernel::with_layout(
            device,
            op,
            lanes,
            source,
            options,
            bindings,
            op.workgroup_bytes(lanes),
        )?;
        runtime.0.prepared[stage as usize]
            .set(Ok(kernel))
            .expect("fresh runtime");
    }
    Ok(runtime)
}

/// Install a verifier on an unused benchmark runtime. The indexed
/// variant gets the original nodes and triangles of this very capture.
pub fn fragment_verifier(
    runtime: Runtime,
    source: &str,
    indexed: bool,
) -> Result<Runtime, SetupError> {
    install_verifier(runtime, source, indexed.then_some(0))
}

/// Benchmark a bind-time choice. The host only knows the allocation
/// bounds, so the selected pipeline serves every pair in the dispatch.
pub fn adaptive_fragment_verifier(
    runtime: Runtime,
    source: &str,
    min_rows: u32,
) -> Result<Runtime, SetupError> {
    install_verifier(runtime, source, Some(min_rows))
}

fn install_verifier(
    mut runtime: Runtime,
    source: &str,
    min_rows: Option<u32>,
) -> Result<Runtime, SetupError> {
    let defaults = std::sync::Arc::get_mut(&mut runtime.0).expect("private runtime");
    assert!(!defaults.contact_experiment);
    assert!(defaults.effort_layout.is_none() && defaults.reuse_verifier.is_none());
    assert!(defaults.indexed_experiment.is_none());
    let op = Operation::Prepared(Stage::Verify);
    let kernel = ReportKernel::with_layout(
        &defaults.device,
        op,
        256,
        source,
        &[],
        if min_rows.is_some() { 7 } else { 5 },
        op.workgroup_bytes(256),
    )?;
    if let Some(threshold) = min_rows {
        defaults.indexed_experiment = Some((threshold, kernel));
    } else {
        defaults.prepared[Stage::Verify as usize]
            .set(Ok(kernel))
            .expect("fresh runtime");
    }
    Ok(runtime)
}

/// Pin self-contact and orientation independently. An explicit 64 must
/// reproduce the old controls even when the runtime prefers 256.
pub fn validation(
    device: &wgpu::Device,
    validation_lanes: [u32; 2],
) -> Result<Runtime, SetupError> {
    let mut runtime = Runtime::new(device);
    std::sync::Arc::get_mut(&mut runtime.0)
        .unwrap()
        .fixed_validation = true;
    // Prepared inputs and the newly built output share these kernels.
    for (stage, width) in [Stage::Contacts, Stage::Solid]
        .into_iter()
        .zip(validation_lanes)
    {
        let kernel = ReportKernel::new(device, Operation::Prepared(stage), width)?;
        runtime.0.prepared[stage as usize]
            .set(Ok(kernel))
            .expect("fresh runtime");
    }
    Ok(runtime)
}

/// Compare bounded seam proposals with the ordinary exact fallback.
/// No production caller supplies these shader feature flags. The loops
/// variant requires SeamPair::benchmark_loops with the ordinary exhaustive
/// verifier. Ordinary encode() cannot consume the interim proposal status.
/// Pass None for production validation widths or a pair to pin them.
pub fn seam_experiment(
    device: &wgpu::Device,
    plan: &str,
    zip: &str,
    rounds: Option<u32>,
    resolve: Option<&str>,
    validation_lanes: impl Into<Option<[u32; 2]>>,
) -> Result<Runtime, SetupError> {
    let runtime = match validation_lanes.into() {
        Some(widths) => validation(device, widths)?,
        None => Runtime::new(device),
    };
    let mode = [("1005", rounds.unwrap_or(0) as f64)];
    let options = if rounds.is_some() { &mode[..] } else { &[] };
    for (stage, source, overrides) in [
        (Stage::Match, Some(plan), options),
        (Stage::Zip, Some(zip), &[]),
        (Stage::Resolve, resolve, &[]),
    ] {
        let Some(source) = source else { continue };
        let kernel =
            ReportKernel::specialized(device, Operation::Prepared(stage), 64, source, overrides)?;
        runtime.0.prepared[stage as usize]
            .set(Ok(kernel))
            .expect("fresh runtime");
    }
    Ok(runtime)
}
