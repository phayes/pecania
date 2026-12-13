//! Private hooks for integration benchmarks. Each variant has its own
//! runtime and pipeline cache. Never install a process-wide mode switch.
pub use crate::compute::instrument::{PASS_TIMESTAMPS, PassTimestamps};

use super::{Operation, ReportKernel, Runtime, SetupError, prepared::Stage};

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
