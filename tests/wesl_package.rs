#[test]
fn downstream_shader_can_link_packaged_library() {
    for name in [
        "consumer",
        "flat_priority",
        "flat_collapse",
        "flat_select",
        "flat_qem",
        "flat_compact",
        "flat_retire",
        "scan_consumer",
        "geometry_consumer",
        "patch_consumer",
        "patch_arena_consumer",
        "flip_consumer",
        "local_query_consumer",
        "patch_map_consumer",
    ] {
        validate(&compile_consumer(name));
    }
    for name in [
        "generated",
        "contract",
        "coarsen",
        "simplify",
        "patch_pair",
        "weighted_boundary",
        "neighborhood",
        "bending",
        "delaunay",
        "flat_counts",
        "workgroup",
        "insert",
        "split",
    ] {
        let mut resolver = wesl::resolver::StandardResolver::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/shaders"
        ));
        for package in mopmesh::shader_packages() {
            resolver.add_package(package);
        }
        let mut compiler = wesl::Compiler::default();
        if name == "flat_counts" {
            compiler.options.features.set("mesh_read_only", true);
        }
        let compiled = compiler
            .with_resolver(resolver)
            .compile_module(&format!("package::{name}").parse().unwrap())
            .unwrap();
        validate(&compiled.to_string());
    }
}

fn compile_consumer(name: &str) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shaders"
    ));
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    let compiled = wesl::Compiler::default()
        .with_resolver(resolver)
        .compile_module(&format!("package::{name}").parse().unwrap())
        .expect("downstream shader should link against packaged MOPMesh modules");
    let wgsl = compiled.to_string();
    assert!(wgsl.contains("@compute"));
    assert!(!wgsl.contains("import "));
    assert!(!wgsl.contains("public "));
    wgsl
}

fn validate(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).expect("valid WGSL syntax");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("portable WGSL validation");
}

#[cfg(feature = "flat-gpu")]
#[test]
fn flat_validator_is_valid_wgsl() {
    validate(include_str!(concat!(
        env!("OUT_DIR"),
        "/flat_validate.wgsl"
    )));
}

#[cfg(feature = "patch-gpu")]
#[test]
fn built_in_gpu_query_is_valid_portable_wgsl() {
    validate(include_str!(concat!(
        env!("OUT_DIR"),
        "/vertex_neighbors.wgsl"
    )));
    validate(include_str!(concat!(
        env!("OUT_DIR"),
        "/baseline_face_neighbors.wgsl"
    )));
    validate(include_str!(concat!(env!("OUT_DIR"), "/edges.wgsl")));
    validate(include_str!(concat!(env!("OUT_DIR"), "/scan.wgsl")));
    validate(include_str!(concat!(
        env!("OUT_DIR"),
        "/face_centroids.wgsl"
    )));
    validate(include_str!(concat!(
        env!("OUT_DIR"),
        "/face_vertices.wgsl"
    )));
    for wgsl in [
        include_str!(concat!(env!("OUT_DIR"), "/face_normals.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/face_areas.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/vertex_normals.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/boundary.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/reduce.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/smooth.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/edge_flip.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/cavity_rounds.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/cavity_migrate.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/cross_patch_flip.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/flip_selected.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/fill.wgsl")),
    ] {
        validate(wgsl);
    }
    validate(include_str!(concat!(env!("OUT_DIR"), "/vertex_faces.wgsl")));
    validate(include_str!(concat!(
        env!("OUT_DIR"),
        "/build_elements.wgsl"
    )));
    validate(include_str!(concat!(
        env!("OUT_DIR"),
        "/build_connectivity.wgsl"
    )));
    for wgsl in [
        include_str!(concat!(env!("OUT_DIR"), "/build_patch_members.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/build_patch_rows.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/build_patch_local.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/build_arena.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/build_split.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/radix_sort.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/baseline_face_vertices.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/baseline_edges.wgsl")),
    ] {
        validate(wgsl);
    }
}

#[test]
fn workgroup_consumers_are_valid_wgsl() {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/shaders"
    ));
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    let compiler = wesl::Compiler::default().with_resolver(resolver);
    for name in ["heightfield", "recover", "workgroup", "insert", "split"] {
        let wgsl = compiler
            .compile_module(&format!("package::{name}").parse().unwrap())
            .unwrap()
            .to_string();
        validate(&wgsl);
    }
}

#[test]
fn packaged_kernels_compile_as_roots_without_an_application_shader() {
    let mut resolver = wesl::resolver::StandardResolver::new("unused");
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    for (module, entry) in [
        ("validate", "validate"),
        ("summary", "summarize"),
        ("legalize", "legalize"),
        ("build", "build"),
        ("faces", "by_mesh"),
    ] {
        let mut compiler = wesl::Compiler::default();
        if matches!(module, "validate" | "summary" | "faces") {
            compiler.options.features.set("mesh_read_only", true);
        }
        let compiler = compiler.with_resolver(&resolver);
        let wgsl = compiler
            .compile_module(&format!("mopmesh::kernels::{module}").parse().unwrap())
            .unwrap()
            .to_string();
        validate(&wgsl);
        let linked = naga::front::wgsl::parse_str(&wgsl).unwrap();
        let mut names: Vec<_> = linked
            .entry_points
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        names.sort_unstable();
        if module == "faces" {
            assert_eq!(names, ["by_job", entry]);
        } else {
            assert_eq!(names, [entry]);
        }
    }
}
