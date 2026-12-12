fn main() {
    println!("cargo:rerun-if-changed=runtime_shaders");
    println!("cargo:rerun-if-changed=wesl.toml");
    println!("cargo:rerun-if-changed=shaders");

    // Register the same workgroup instance for direct and transitive imports.
    let dependencies = [&nibe_gpu::nibe_gpu::PACKAGE, &workgroup::workgroup::PACKAGE];
    wesl::package::PackageBuilder::new("mopmesh")
        .add_packages(dependencies)
        .scan_toml(".")
        .expect("scan MOPMesh shader package")
        .validate()
        .expect("validate MOPMesh shader modules")
        .build_artifact()
        .expect("emit MOPMesh shader package");

    // Link each runtime shader to WGSL in `OUT_DIR`.
    let patch = [
        "fill",
        "face_vertices",
        "vertex_faces",
        "face_centroids",
        "face_normals",
        "face_areas",
        "vertex_normals",
        "boundary",
        "reduce",
        "smooth",
        "edge_flip",
        "cavity_rounds",
        "cavity_migrate",
        "cross_patch_flip",
        "flip_selected",
        "scan",
        "edges",
        "vertex_neighbors",
        "build_elements",
        "build_connectivity",
        "build_patch_members",
        "build_patch_rows",
        "build_patch_local",
        "build_arena",
        "build_split",
        "radix_sort",
        "baseline_face_vertices",
        "baseline_edges",
        "baseline_face_neighbors",
        "nibe_link",
        "flat_flip",
    ];
    let flat = ["flat_validate"];
    let enabled = |feature| std::env::var_os(feature).is_some();
    for name in patch
        .into_iter()
        .filter(|_| enabled("CARGO_FEATURE_PATCH_GPU"))
        .chain(
            flat.into_iter()
                .filter(|_| enabled("CARGO_FEATURE_FLAT_GPU")),
        )
    {
        let mut resolver = wesl::resolver::StandardResolver::new(".");
        for package in dependencies {
            resolver.add_package(package);
        }
        let mut options = wesl::CompileOptions::default();
        if name == "flat_validate" {
            options.features.set("mesh_read_only", true);
        }
        let compiled = wesl::Compiler::new(options)
            .with_resolver(resolver)
            .compile_module(&format!("package::runtime_shaders::{name}").parse().unwrap())
            .unwrap_or_else(|e| panic!("compile runtime shader {name}: {e}"));
        std::fs::write(
            std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap())
                .join(format!("{name}.wgsl")),
            compiled.to_string(),
        )
        .expect("write compiled runtime shader");
    }
}
