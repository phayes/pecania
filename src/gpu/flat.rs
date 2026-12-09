//! The workgroup tier's flat mesh layout on the CPU, test-only for now:
//! building a packed batch of meshes (`shaders/flat/layout.wesl`), a CPU
//! model of a flip batch, the crate's flip kernel and its buffers, checks
//! that tests run on the results, and the GPU tests.
pub mod kernel;
pub mod layout;
pub mod model;
#[cfg(test)]
mod tests;
pub mod validate;
pub mod variants;
