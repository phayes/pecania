//! The workgroup tier's flat mesh layout on the CPU, test-only for now:
//! building a packed batch of meshes (`shaders/flat/layout.wesl`), a CPU
//! model of a flip batch, the crate's flip and query kernels and their
//! buffers, checks that tests run on the results, and the GPU tests.
mod bench;
pub mod kernel;
pub mod layout;
pub mod model;
pub mod packed;
#[cfg(test)]
mod packed_tests;
pub mod query;
#[cfg(test)]
mod query_tests;
#[cfg(test)]
mod tests;
pub mod validate;
pub mod validation;
