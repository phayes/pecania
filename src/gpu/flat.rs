//! Workgroup test harnesses and benchmarks. The public `crate::workgroup`
//! packer supplies the topology. Tests add positions, a CPU edit model,
//! GPU drivers, and checks on the edited surfaces.
mod bench;
#[cfg(test)]
mod face_rows;
pub mod kernel;
pub mod layout;
pub mod model;
pub(crate) use crate::workgroup::packed;
#[cfg(test)]
mod packed_tests;
pub mod query;
#[cfg(test)]
mod query_tests;
#[cfg(test)]
mod tests;
pub mod validate;
pub mod validation;
