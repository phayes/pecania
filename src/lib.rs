//! GPU triangle meshes with one workgroup per mesh.
//!
//! Start with [`workgroup`] to pack triangles and check
//! connectivity. The default `workgroup-gpu` feature provides construction,
//! validation, queries and projected edits in `workgroup::gpu`. Callers
//! own positions, attributes, submission and readback.
//!
//! Link the WESL library through [shader_packages] with or without a GPU
//! runtime. Enable `patch-gpu` for the original patch API in `gpu`.
//! The two representations use different buffers.
mod attribute;
#[cfg(any(feature = "patch-gpu", all(test, feature = "workgroup-gpu")))]
mod compute;
#[cfg(feature = "patch-gpu")]
pub mod gpu;
#[cfg(all(test, any(feature = "patch-gpu", feature = "workgroup-gpu")))]
mod test_support;
pub mod workgroup;

/// The wgpu version used by the enabled runtimes.
#[cfg(any(feature = "patch-gpu", feature = "workgroup-gpu"))]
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

// The WESL module `mopmesh::workgroup` shadows the dependency inside the
// generated Rust. Put the alias used by build.rs in the extern prelude.
extern crate workgroup as workgroup_crate;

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
