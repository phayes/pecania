//! The workgroup tier's flat mesh layout on the CPU: building a packed batch
//! of meshes (`shaders/flat/layout.wesl`), and checks that test code runs on
//! the results.
pub mod kernel;
pub mod layout;
pub mod model;
#[cfg(test)]
mod tests;
pub mod validate;
