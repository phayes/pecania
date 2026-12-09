//! WESL compile options for linking shaders against MOPMesh's package.

/// Returns `wesl`'s default compile options with the
/// `unrestricted_pointer_parameters` flag on. Every compiler that links
/// MOPMesh's shaders, or Nibe's through them, needs this flag; without it,
/// imports of functions taking storage or workgroup pointers fail to resolve.
pub fn wesl_options() -> wesl::CompileOptions {
    let mut options = wesl::CompileOptions::default();
    options
        .features
        .set("unrestricted_pointer_parameters", true);
    options
}
