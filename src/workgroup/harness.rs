//! Workgroup test harnesses and benchmarks. The public `crate::workgroup`
//! packer supplies the topology. Tests add positions, a CPU edit model,
//! GPU drivers, and checks on the edited surfaces.
mod bench;
mod face_rows;
#[cfg(feature = "patch-gpu")]
pub(crate) use {face_rows::check_face, tests::link_test_shader};
pub mod kernel;
pub mod layout;
pub mod model;
mod nibe_link;
mod smoothing;
pub(crate) mod spike_mesh;
pub(crate) mod timing;
pub(crate) use crate::workgroup::packed;
mod packed_tests;
mod prepared;
pub mod query;
mod query_tests;
mod tests;
pub mod validate;
pub mod validation;

/// Own the linked override names while wgpu borrows them for pipeline creation.
pub struct WorkgroupConstants(Vec<(String, f64)>);

impl WorkgroupConstants {
    pub fn new(config: workgroup::config::WorkgroupConfig) -> Self {
        Self(
            config
                .pipeline_constants(&wesl::mangler::EscapeMangler)
                .unwrap(),
        )
    }

    pub fn as_wgpu(&self) -> Vec<(&str, f64)> {
        self.0
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect()
    }
}
