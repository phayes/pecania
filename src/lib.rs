//! GPU triangle meshes with one workgroup per mesh.
//!
//! Start with [flat] to pack indexed triangles and check connectivity.
//! Link the WESL library through [shader_packages] or enable `flat-gpu`
//! for construction, validation, summaries and projected edits in `flat::gpu`. Callers
//! own positions, attributes, submission and readback.
//!
//! The original patch runtime is available as `gpu` with the default
//! `patch-gpu` feature. The two representations use different buffers.
mod attribute;
pub mod flat;
#[cfg(feature = "patch-gpu")]
pub mod gpu;

/// The wgpu version used by the enabled runtimes.
#[cfg(any(feature = "patch-gpu", feature = "flat-gpu"))]
pub use wgpu;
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

/// MOPMesh, Nibe and their shared workgroup configuration, ready to register
/// with a WESL resolver. This lets application shaders import all three by
/// name and use the same workgroup size and scratch memory as the library.
///
/// ```
/// let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
/// for package in mopmesh::shader_packages() {
///     resolver.add_package(package);
/// }
/// ```
pub fn shader_packages() -> impl Iterator<Item = &'static wesl_core::StaticPackage> {
    std::iter::once(&mopmesh::PACKAGE).chain(mopmesh::PACKAGE.dependencies.iter().copied())
}
