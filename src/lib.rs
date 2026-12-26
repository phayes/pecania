//! Triangle mesh data and processing. [meshlets] contains Rust tables and validation.
//! Disable default features for a data-only build. The default `shaders` feature
//! packages WESL sources. Enable `workgroup-gpu` to also run kernels using wgpu.
pub mod meshlets;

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

// Packaged sources can be linked by downstream WESL compilers independently
// of the optional bindings. No GPU device or Pecania entry point is required.
#[cfg(feature = "shaders")]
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
#[cfg(feature = "shaders")]
pub fn shader_packages() -> impl Iterator<Item = &'static wesl_core::StaticPackage> {
    std::iter::once(&pecania::PACKAGE).chain(pecania::PACKAGE.dependencies.iter().copied())
}
