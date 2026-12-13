//! Private hooks for integration benchmarks. Each variant has its own
//! runtime and pipeline cache. Never install a process-wide mode switch.
pub use crate::compute::instrument::{PASS_TIMESTAMPS, PassTimestamps};

use super::{Operation, ReportKernel, Runtime, SetupError, prepared::Stage};

pub fn runtime(device: &wgpu::Device, lanes: u32) -> Result<Runtime, SetupError> {
    let runtime = Runtime::new(device);
    let kernel = ReportKernel::new(device, Operation::Prepared(Stage::Verify), lanes)?;
    runtime.0.prepared[Stage::Verify as usize]
        .set(Ok(kernel))
        .expect("fresh runtime");
    Ok(runtime)
}
