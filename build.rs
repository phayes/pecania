/// The WESL flag that compiles Nibe's functions taking storage or workgroup
/// pointers. MOPMesh's shaders need it, and the WGSL compiler must support the
/// language feature of the same name.
const POINTERS_FEATURE: &str = "unrestricted_pointer_parameters";

fn main() {
    println!("cargo:rerun-if-changed=runtime_shaders");
    println!("cargo:rerun-if-changed=wesl.toml");
    println!("cargo:rerun-if-changed=shaders");

    // Package `shaders/`, with Nibe as a dependency its modules can import.
    wesl::package::PackageBuilder::new("mopmesh")
        .add_package(&nibe_gpu::nibe_gpu::PACKAGE)
        .scan_toml(".")
        .expect("scan MOPMesh shader package")
        .validate()
        .expect("validate MOPMesh shader modules")
        .build_artifact()
        .expect("emit MOPMesh shader package");

    // Link each runtime shader to WGSL in `OUT_DIR`.
    for name in [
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
    ] {
        let mut options = wesl::CompileOptions::default();
        options.features.set(POINTERS_FEATURE, true);
        let mut resolver = wesl::resolver::StandardResolver::new(".");
        resolver.add_package(&nibe_gpu::nibe_gpu::PACKAGE);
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
