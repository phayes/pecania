fn main() {
    println!("cargo:rerun-if-changed=runtime_shaders");
    println!("cargo:rerun-if-changed=wesl.toml");
    println!("cargo:rerun-if-changed=shaders");

    // WESL 0.6 generates relative Rust paths. Its child module `workgroup`
    // shadows the dependency. Use the crate alias in lib.rs for codegen
    // only, so the generated dependency points at the original static.
    // Remove this alias when WESL emits absolute dependency paths.
    static WORKGROUP_FOR_CODEGEN: wesl::package::StaticPackage = wesl::package::StaticPackage {
        crate_name: "workgroup_crate",
        ..workgroup::workgroup::PACKAGE
    };
    wesl::package::PackageBuilder::new("mopmesh")
        .add_packages([&nibe_gpu::nibe_gpu::PACKAGE, &WORKGROUP_FOR_CODEGEN])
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
    ];
    let enabled = |feature| std::env::var_os(feature).is_some();
    let runtime = patch
        .into_iter()
        .filter(|_| enabled("CARGO_FEATURE_PATCH_GPU"))
        .chain(
            ["nibe_link", "flat_flip"]
                .into_iter()
                .filter(|_| enabled("CARGO_FEATURE_WORKGROUP_GPU")),
        )
        .map(|name| {
            (
                name.to_owned(),
                format!("package::runtime_shaders::{name}"),
                false,
            )
        });
    let kernels = [
        "validate",
        "summary",
        "legalize",
        "build",
        "faces",
        "positions",
        "smooth",
        "normals",
        "analysis",
        "frozen",
        "relax_start",
        "relax_step",
        "surface_capture",
        "prepared_begin",
        "prepared_gather",
        "prepared_plan",
        "prepared_fit",
        "prepared_nearest",
        "prepared_raycast",
        "prepared_overlaps",
        "prepared_contacts",
        "prepared_rebase",
        "prepared_close",
        "prepared_compose",
        "prepared_check_field",
        "prepared_extract",
        "prepared_certify",
        "prepared_publish_indexed",
        "prepared_xor_captures",
        "prepared_xor_checks",
        "prepared_mesh_checks",
        "prepared_index",
        "prepared_match",
        "prepared_zip",
        "prepared_resolve",
        "prepared_cleanup",
        "prepared_repack",
        "prepared_select",
        "prepared_classify",
        "prepared_verify",
        "prepared_corefine",
        "prepared_cuts",
        "prepared_candidates",
        "prepared_distance",
        "prepared_solid",
        "surface_project",
        "surface_publish",
        "relax_finish",
        "simplify_prepare",
        "simplify_start",
        "simplify_one",
        "simplify_batch",
        "simplify_finish",
        "remesh_start",
        "remesh_seed",
        "remesh_tags",
        "remesh_prepare",
        "remesh_choose",
        "remesh_edit",
        "remesh_begin",
        "remesh_relax",
        "remesh_assess",
        "remesh_decide",
        "remesh_save",
        "remesh_finish",
        "boundaries",
        "components",
        "regions",
        "inspection",
        "curvature",
    ]
    .into_iter()
    .filter(|_| enabled("CARGO_FEATURE_WORKGROUP_GPU"))
    .map(|name| {
        (
            format!("flat_{name}"),
            format!("package::shaders::kernels::{name}"),
            matches!(
                name,
                "validate"
                    | "summary"
                    | "faces"
                    | "positions"
                    | "smooth"
                    | "normals"
                    | "analysis"
                    | "frozen"
                    | "relax_start"
                    | "relax_step"
                    | "surface_capture"
                    | "prepared_gather"
                    | "prepared_publish_indexed"
                    | "surface_project"
                    | "surface_publish"
                    | "relax_finish"
                    | "simplify_prepare"
                    | "simplify_finish"
                    | "remesh_seed"
                    | "remesh_tags"
                    | "remesh_prepare"
                    | "remesh_choose"
                    | "remesh_begin"
                    | "remesh_relax"
                    | "remesh_assess"
                    | "remesh_decide"
                    | "remesh_finish"
                    | "boundaries"
                    | "components"
                    | "regions"
                    | "inspection"
                    | "curvature"
            ),
        )
    });
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let mut shaders = String::from("&[\n");
    let variants: &[(&str, &str, &[&str])] = &[
        (
            "verify_indexed",
            "verify",
            &["indexed_verify", "adaptive_verify"],
        ),
        (
            "verify_indexed_wide",
            "verify",
            &["indexed_verify", "adaptive_verify", "wide_split"],
        ),
        ("one", "one", &["optional_weights"]),
        ("one_wide", "one", &["optional_weights", "wide_split"]),
        ("one_subgroups", "one", &["optional_weights", "subgroups"]),
        (
            "one_wide_subgroups",
            "one",
            &["optional_weights", "wide_split", "subgroups"],
        ),
        ("cells", "one", &["bench_cells"]),
        ("cells_wide", "one", &["bench_cells", "wide_split"]),
        ("cells_subgroups", "one", &["bench_cells", "subgroups"]),
        (
            "cells_wide_subgroups",
            "one",
            &["bench_cells", "wide_split", "subgroups"],
        ),
        ("corefine_first", "corefine", &["compact_first"]),
        ("corefine_retry", "corefine", &["wide_split", "retry_dense"]),
        ("corefine_wide", "corefine", &["wide_split"]),
        ("verify_wide", "verify", &["wide_split"]),
        ("classify_wide", "classify", &["wide_split"]),
        ("select_wide", "select", &["wide_split"]),
        ("index_wide", "index", &["wide_split"]),
        ("cleanup_wide", "cleanup", &["wide_split"]),
        ("verify_reuse", "verify", &["reuse_contacts"]),
        (
            "verify_reuse_wide",
            "verify",
            &["reuse_contacts", "wide_split"],
        ),
        (
            "verify_reuse_deferred",
            "verify",
            &["reuse_contacts", "deferred_quality"],
        ),
        (
            "verify_reuse_deferred_wide",
            "verify",
            &["reuse_contacts", "deferred_quality", "wide_split"],
        ),
        (
            "verify_linked",
            "verify",
            &["deferred_quality", "linked_only"],
        ),
        (
            "verify_linked_wide",
            "verify",
            &["deferred_quality", "linked_only", "wide_split"],
        ),
        (
            "verify_incident",
            "verify",
            &["deferred_quality", "linked_only", "local_links"],
        ),
        (
            "verify_incident_wide",
            "verify",
            &[
                "deferred_quality",
                "linked_only",
                "local_links",
                "wide_split",
            ],
        ),
        (
            "classify_linked",
            "classify",
            &["deferred_quality", "linked_only"],
        ),
        (
            "classify_linked_wide",
            "classify",
            &["deferred_quality", "linked_only", "wide_split"],
        ),
        (
            "corefine_ranked",
            "corefine",
            &[
                "deferred_quality",
                "packed_split",
                "path_split",
                "fine_cut_ranges",
                "ranked_ears",
                "boundary_order",
            ],
        ),
        (
            "corefine_ranked_wide",
            "corefine",
            &[
                "deferred_quality",
                "packed_split",
                "path_split",
                "fine_cut_ranges",
                "ranked_ears",
                "boundary_order",
                "wide_split",
            ],
        ),
        (
            "corefine_deferred",
            "corefine",
            &[
                "deferred_quality",
                "packed_split",
                "path_split",
                "fine_cut_ranges",
            ],
        ),
        ("verify_deferred", "verify", &["deferred_quality"]),
        (
            "verify_sweep",
            "verify",
            &["deferred_quality", "local_links"],
        ),
        (
            "verify_sweep_wide",
            "verify",
            &[
                "deferred_quality",
                "local_links",
                "wide_split",
                "local_contact_signs",
            ],
        ),
        ("classify_deferred", "classify", &["deferred_quality"]),
        (
            "corefine_deferred_wide",
            "corefine",
            &[
                "deferred_quality",
                "packed_split",
                "path_split",
                "fine_cut_ranges",
                "wide_split",
            ],
        ),
        (
            "verify_deferred_wide",
            "verify",
            &["deferred_quality", "wide_split"],
        ),
        (
            "classify_deferred_wide",
            "classify",
            &["deferred_quality", "wide_split"],
        ),
    ];
    let extra = variants
        .iter()
        .filter(|_| enabled("CARGO_FEATURE_WORKGROUP_GPU"))
        .filter(|(name, _, _)| {
            !name.starts_with("cells") || enabled("CARGO_FEATURE_WORKGROUP_BENCH")
        })
        .map(|(name, kernel, _)| {
            (
                format!("flat_prepared_{name}"),
                format!("package::shaders::kernels::prepared_{kernel}"),
                false,
            )
        });
    for (name, path, read_only) in runtime.chain(kernels).chain(extra) {
        let mut resolver = wesl::resolver::StandardResolver::new(".");
        for package in [&nibe_gpu::nibe_gpu::PACKAGE, &workgroup::workgroup::PACKAGE] {
            resolver.add_package(package);
        }
        let mut options = wesl::CompileOptions::default();
        if read_only {
            options.features.set("mesh_read_only", true);
        }
        for (_, kernel, features) in variants
            .iter()
            .filter(|(suffix, _, _)| name == format!("flat_prepared_{suffix}"))
        {
            if *kernel == "one" {
                for feature in [
                    "fused_boolean",
                    "one_shot",
                    "shared_boolean_scratch",
                    "compact_link_heads",
                    "linked_only",
                    "deferred_quality",
                    "local_links",
                    "packed_split",
                    "path_split",
                    "fine_cut_ranges",
                    "ranked_ears",
                    "boundary_order",
                ] {
                    options.features.set(feature, true);
                }
            }
            for feature in *features {
                options.features.set(*feature, true);
            }
        }
        let compiled = wesl::Compiler::new(options)
            .with_resolver(resolver)
            .compile_module(&path.parse().unwrap())
            .unwrap_or_else(|e| panic!("compile runtime shader {name}: {e}"));
        let file = format!("{name}.wgsl");
        std::fs::write(out.join(&file), compiled.to_string())
            .expect("write compiled runtime shader");
        shaders.push_str(&format!("    ({file:?}, include_str!({file:?})),\n"));
    }
    // Embed exactly this build's sources in the portability test. It must
    // still test the same bytes if the binary moves or OUT_DIR is reused.
    shaders.push_str("]\n");
    std::fs::write(out.join("runtime_shaders.rs"), shaders)
        .expect("write runtime shader inventory");
}
