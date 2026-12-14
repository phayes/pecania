//! WESL functions and kernels for triangle meshes. Register the package
//! and its dependencies through [shader_packages]. Enable `workgroup-gpu`
//! for optional wgpu bindings. Mesh processing runs in the shaders.
#[cfg(feature = "workgroup-gpu")]
pub mod workgroup;

/// The wgpu version used by the host bindings.
#[cfg(feature = "workgroup-gpu")]
pub use wgpu;

/// Compile geometry with workgroup initialization and safe Metal arithmetic.
///
/// Pass the same overrides used to specialize the linked WESL shader.
/// On Metal this requests safe arithmetic and precise FP32 functions from
/// the pinned wgpu fork. Other backends keep their own arithmetic rules.
///
/// ```
/// let options = pecania::geometry_pipeline_options(&[("lanes", 32.0)]);
/// assert!(options.metal_strict_math && options.zero_initialize_workgroup_memory);
/// assert_eq!(options.constants, &[("lanes", 32.0)]);
/// ```
#[cfg(feature = "workgroup-gpu")]
pub const fn geometry_pipeline_options<'a>(
    constants: &'a [(&'a str, f64)],
) -> wgpu::PipelineCompilationOptions<'a> {
    wgpu::PipelineCompilationOptions {
        constants,
        metal_strict_math: true,
        ..wgpu::PipelineCompilationOptions::default()
    }
}

/// Attribute domain of a buffer or validation diagnostic.
#[cfg(feature = "workgroup-gpu")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElementKind {
    Vertex,
    Edge,
    Face,
}

// The WESL module `pecania::workgroup` shadows the dependency inside the
// generated Rust. Put the alias used by build.rs in the extern prelude.
extern crate workgroup as workgroup_crate;

// Packaged sources can be linked by downstream WESL compilers independently
// of the optional bindings. No GPU device or Pecania entry point is required.
wesl_core::wesl_pkg!(pub pecania);

/// Pecania, Nibe and their shared workgroup configuration, ready to register
/// with a WESL resolver. This lets application shaders import all three by
/// name and use the same workgroup size and scratch memory as the library.
///
/// ```
/// let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
/// for package in pecania::shader_packages() {
///     resolver.add_package(package);
/// }
/// ```
pub fn shader_packages() -> impl Iterator<Item = &'static wesl_core::StaticPackage> {
    std::iter::once(&pecania::PACKAGE).chain(pecania::PACKAGE.dependencies.iter().copied())
}
