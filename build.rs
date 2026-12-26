#[cfg(not(feature = "shaders"))]
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}

#[cfg(feature = "shaders")]
fn main() {
    println!("cargo:rerun-if-changed=wesl.toml");
    println!("cargo:rerun-if-changed=shaders");

    // Give top-level shader modules names distinct from dependency crates.
    // WESL 0.6 generates relative Rust paths, so a module can hide a crate.
    wesl::package::PackageBuilder::new("pecania")
        .add_packages([&nibe_gpu::nibe_gpu::PACKAGE, &workgroup::workgroup::PACKAGE])
        .scan_toml(".")
        .expect("scan Pecania shader package")
        .validate()
        .expect("validate Pecania shader modules")
        .build_artifact()
        .expect("emit Pecania shader package");

    #[cfg(feature = "workgroup-gpu")]
    link::link_kernels();
}

#[cfg(feature = "workgroup-gpu")]
#[path = "src/link.rs"]
mod link;
