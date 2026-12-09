//! Triangle meshes stored as patches with ribbons, for processing on the GPU.
//!
//! The crate exports a WESL shader package and a Rust/wgpu runtime that
//! builds meshes, runs connectivity and geometry queries, and flips edges.
//! See the README for the API and the refactor plan in `docs/` for where the
//! design is heading.
mod attribute;
pub mod gpu;
mod handle;
mod mesh;
mod patch;

pub use attribute::{
    Attribute, EdgeAttribute, Element, ElementKind, FaceAttribute, VertexAttribute,
};
pub use handle::{EdgeHandle, FaceHandle, VertexHandle};
pub use mesh::{BuildError, Mesh, MeshBuilder, MeshId};
pub use patch::{DirectedEdge, Patch};

// Packaged sources can be linked by downstream WESL compilers independently
// of the host mesh API. No GPU device or MOPMesh entry point is required.
wesl_core::wesl_pkg!(pub mopmesh);
