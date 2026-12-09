//! The workgroup tier's flat mesh layout on the CPU: building a packed batch
//! of meshes (`shaders/flat/layout.wesl`), and checks that test code runs on
//! the results.
pub mod layout;
pub mod model;
pub mod validate;
