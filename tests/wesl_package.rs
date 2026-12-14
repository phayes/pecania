#[test]
fn downstream_shader_can_link_packaged_library() {
    for name in [
        "consumer",
        "flat_priority",
        "flat_collapse",
        "flat_select",
        "flat_qem",
        "flat_endpoint",
        "flat_projection",
        "flat_contact",
        "flat_cuts",
        "volume_identity",
        "cleanup_limits",
        "flat_tolerance",
        "flat_field",
        "flat_remesh",
        "flat_remesh_trial",
        "flat_remesh_motion",
        "flat_greedy",
        "flat_compact",
        "flat_retire",
        "flat_legalize_lanes",
        "scan_consumer",
        "geometry_consumer",
        "patch_consumer",
        "patch_arena_consumer",
        "flip_consumer",
        "local_query_consumer",
        "patch_map_consumer",
    ] {
        validate(&compile_consumer(name, false));
    }
    validate(&compile_consumer("flat_remesh", true));
    validate(&compile_consumer("flat_prepared_bench", true));
    validate(&compile_consumer("flat_remesh_motion", true));
    for name in [
        "generated",
        "contract",
        "coarsen",
        "simplify",
        "patch_pair",
        "patch_junction",
        "patch_junction_edit",
        "weighted_boundary",
        "neighborhood",
        "bending",
        "delaunay",
        "workgroup_counts",
        "workgroup_smooth",
        "workgroup_analysis",
        "workgroup_relax",
        "workgroup_projection",
        "workgroup_prepared",
        "workgroup_curves",
        "workgroup_boolean",
        "workgroup_indexed",
        "workgroup_mesh_checks",
        "workgroup_sign_comparison",
        "workgroup_remeshing",
        "workgroup_simplification",
        "workgroup_curvature",
        "workgroup_inspection",
        "workgroup_components",
        "workgroup_boundaries",
        "workgroup_legalize",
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
        if matches!(
            name,
            "workgroup_counts"
                | "workgroup_smooth"
                | "workgroup_analysis"
                | "workgroup_relax"
                | "workgroup_projection"
                | "workgroup_remeshing"
                | "workgroup_simplification"
                | "workgroup_curvature"
                | "workgroup_inspection"
                | "workgroup_components"
                | "workgroup_boundaries"
        ) {
            compiler.options.features.set("mesh_read_only", true);
        }
        let compiled = compiler
            .with_resolver(resolver)
            .compile_module(&format!("package::{name}").parse().unwrap())
            .unwrap();
        validate(&compiled.to_string());
    }
}

#[test]
fn caller_owned_one_shot_preserves_four_word_options() {
    let mut resolver = wesl::resolver::StandardResolver::new("unused");
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    for (groups, shared, compact) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, true, true),
        (true, true, true),
    ] {
        let mut compiler = wesl::Compiler::default();
        for flag in [
            "fused_boolean",
            "one_shot",
            "linked_only",
            "deferred_quality",
            "local_links",
            "packed_split",
            "path_split",
            "fine_cut_ranges",
            "ranked_ears",
            "boundary_order",
        ] {
            compiler.options.features.set(flag, true);
        }
        compiler.options.features.set("subgroups", groups);
        compiler
            .options
            .features
            .set("shared_boolean_scratch", shared);
        compiler.options.features.set("compact_link_heads", compact);
        let wgsl = compiler
            .with_resolver(&resolver)
            .compile_module(&"mopmesh::kernels::prepared_one".parse().unwrap())
            .unwrap()
            .to_string();
        validate_with(
            &wgsl,
            if groups {
                naga::valid::Capabilities::SUBGROUP
            } else {
                naga::valid::Capabilities::empty()
            },
        );
        let module = naga::front::wgsl::parse_str(&wgsl).unwrap();
        let options = module
            .global_variables
            .iter()
            .find(|(_, v)| {
                v.binding
                    .as_ref()
                    .is_some_and(|b| b.group == 0 && b.binding == 18)
            })
            .unwrap()
            .1;
        assert!(matches!(
            module.types[options.ty].inner,
            naga::TypeInner::Struct { span: 16, .. }
        ));
    }
}

#[test]
fn caller_owned_booleans_link_with_both_layouts_and_verifiers() {
    for fine in [false, true] {
        for (ranked, boundary) in [(false, false), (true, false), (true, true)] {
            check_linked_booleans(fine, ranked, boundary);
        }
    }
}

fn check_linked_booleans(fine: bool, ranked: bool, boundary: bool) {
    for wide in [false, true] {
        for (fast, local, subgroups) in [
            (false, false, false),
            (false, true, false),
            (true, true, false),
            (false, false, true),
            (false, true, true),
            (true, true, true),
        ] {
            let mut resolver = wesl::resolver::StandardResolver::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/examples/shaders"
            ));
            for package in mopmesh::shader_packages() {
                resolver.add_package(package);
            }
            let mut compiler = wesl::Compiler::default();
            for feature in [
                "fused_boolean",
                "deferred_quality",
                "packed_split",
                "path_split",
            ] {
                compiler.options.features.set(feature, true);
            }
            compiler.options.features.set("wide_split", wide);
            compiler.options.features.set("linked_only", fast);
            compiler.options.features.set("local_links", local);
            compiler
                .options
                .features
                .set("local_contact_signs", wide && local && !fast && fine);
            compiler.options.features.set("subgroups", subgroups);
            compiler.options.features.set("bench_retained_check", true);
            compiler.options.features.set("fine_cut_ranges", fine);
            compiler.options.features.set("ranked_ears", ranked);
            compiler.options.features.set("boundary_order", boundary);
            let compiler = compiler.with_resolver(resolver);
            if local {
                let retained = compiler
                    .compile_module(&"package::workgroup_retained".parse().unwrap())
                    .unwrap()
                    .to_string();
                if subgroups {
                    validate_with(&retained, naga::valid::Capabilities::SUBGROUP);
                } else {
                    validate(&retained);
                }
            }
            let compiled = compiler
                .compile_module(&"package::workgroup_fused".parse().unwrap())
                .unwrap();
            let source = compiled.to_string();
            assert_eq!(source.contains("@builtin(subgroup_id)"), subgroups);
            assert_eq!(source.contains("subgroupInclusiveAdd"), subgroups);
            if subgroups {
                validate_with(&source, naga::valid::Capabilities::SUBGROUP);
            } else {
                validate(&source);
            }
        }
    }
}

#[test]
fn fused_workgroup_storage_tracks_live_allocations() {
    for fine in [false, true] {
        for (ranked, boundary) in [(false, false), (true, false), (true, true)] {
            check_workgroup_storage(fine, ranked, boundary);
        }
    }
}

fn check_workgroup_storage(fine: bool, ranked: bool, boundary: bool) {
    for subgroups in [false, true] {
        for fast in [false, true] {
            for (words, small) in [(0u32, false), (0, true), (2048, false), (1024, true)] {
                let mut resolver = wesl::resolver::StandardResolver::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/examples/shaders"
                ));
                for package in mopmesh::shader_packages() {
                    resolver.add_package(package);
                }
                let mut compiler = wesl::Compiler::default();
                for feature in [
                    "fused_boolean",
                    "deferred_quality",
                    "packed_split",
                    "path_split",
                    "wide_split",
                    "local_links",
                ] {
                    compiler.options.features.set(feature, true);
                }
                compiler.options.features.set("linked_only", fast);
                compiler.options.features.set("subgroups", subgroups);
                compiler
                    .options
                    .features
                    .set("shared_boolean_scratch", words != 0);
                compiler.options.features.set("compact_link_heads", small);
                compiler.options.features.set("fine_cut_ranges", fine);
                compiler.options.features.set("ranked_ears", ranked);
                compiler.options.features.set("boundary_order", boundary);
                let source = compiler
                    .with_resolver(resolver)
                    .compile_module(&"package::workgroup_fused".parse().unwrap())
                    .unwrap()
                    .to_string();
                let module = naga::front::wgsl::parse_str(&source).unwrap();
                let mut caps = naga::valid::Capabilities::empty();
                if subgroups {
                    caps |= naga::valid::Capabilities::SUBGROUP;
                }
                let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
                    .validate(&module)
                    .unwrap();
                for width in [64, 128, 256] {
                    let mut config =
                        workgroup::config::WorkgroupConfig::linear(width).with_scratch_words(width);
                    if words > 0 {
                        config = config.with_atomic_scratch_words(words);
                    }
                    let constants = config
                        .pipeline_constants(&wesl::mangler::EscapeMangler)
                        .unwrap()
                        .into_iter()
                        .collect();
                    let (linked, _) = naga::back::pipeline_constants::process_overrides(
                        &module,
                        &info,
                        Some((naga::ShaderStage::Compute, "subtract_or_combine")),
                        &constants,
                    )
                    .unwrap();
                    let mut layouts = naga::proc::Layouter::default();
                    layouts.update(linked.to_ctx()).unwrap();
                    let bytes: u32 = linked
                        .global_variables
                        .iter()
                        .filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup)
                        .map(|(_, v)| layouts[v.ty].size.next_multiple_of(16))
                        .sum();
                    let atomic = if words == 0 {
                        if small { 8192 } else { 12288 }
                    } else {
                        32 + words * 4
                    };
                    assert_eq!(
                        bytes,
                        atomic + 48 + width * 4 + 256 + 48 * u32::from(subgroups),
                        "fast={fast} subgroups={subgroups} words={words} width={width} fine={fine}"
                    );
                }
            }
        }
    }
}

fn compile_consumer(name: &str, read_only: bool) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shaders"
    ));
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = wesl::Compiler::default();
    if read_only {
        compiler.options.features.set("mesh_read_only", true);
    }
    let compiled = compiler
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
    validate_with(wgsl, naga::valid::Capabilities::empty());
}

fn validate_with(wgsl: &str, capabilities: naga::valid::Capabilities) {
    let module = naga::front::wgsl::parse_str(wgsl).expect("valid WGSL syntax");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
        .validate(&module)
        .expect("WGSL validation with requested capabilities");
}

#[cfg(any(feature = "workgroup-gpu", feature = "patch-gpu"))]
#[test]
fn all_linked_runtime_shaders_match_required_capabilities() {
    let shaders: &[(&str, &str)] = include!(concat!(env!("OUT_DIR"), "/runtime_shaders.rs"));
    // Guard against a dropped output hidden by an old include in OUT_DIR.
    let patch = if cfg!(feature = "patch-gpu") { 29 } else { 0 };
    let workgroup = if cfg!(feature = "workgroup-gpu") {
        106 + if cfg!(feature = "workgroup-bench") {
            4
        } else {
            0
        }
    } else {
        0
    };
    let mut names = std::collections::BTreeSet::new();
    for &(name, wgsl) in shaders {
        assert!(names.insert(name), "duplicate runtime shader {name}");
        eprintln!("Checking {name}");
        match name {
            "flat_prepared_one_subgroups.wgsl"
            | "flat_prepared_one_wide_subgroups.wgsl"
            | "flat_prepared_cells_subgroups.wgsl"
            | "flat_prepared_cells_wide_subgroups.wgsl" => {
                validate_with(wgsl, naga::valid::Capabilities::SUBGROUP);
            }
            _ => validate(wgsl),
        }
    }
    assert_eq!(names.len(), patch + workgroup);
    for name in [
        "nibe_link.wgsl",
        "flat_flip.wgsl",
        "flat_validate.wgsl",
        "flat_smooth.wgsl",
        "flat_positions.wgsl",
        "flat_normals.wgsl",
        "flat_analysis.wgsl",
        "flat_frozen.wgsl",
        "flat_relax_start.wgsl",
        "flat_relax_step.wgsl",
        "flat_surface_capture.wgsl",
        #[cfg(feature = "workgroup-bench")]
        "flat_prepared_cells.wgsl",
        #[cfg(feature = "workgroup-bench")]
        "flat_prepared_cells_wide.wgsl",
        #[cfg(feature = "workgroup-bench")]
        "flat_prepared_cells_subgroups.wgsl",
        #[cfg(feature = "workgroup-bench")]
        "flat_prepared_cells_wide_subgroups.wgsl",
        "flat_prepared_one.wgsl",
        "flat_prepared_one_wide.wgsl",
        "flat_prepared_one_subgroups.wgsl",
        "flat_prepared_one_wide_subgroups.wgsl",
        "flat_prepared_begin.wgsl",
        "flat_prepared_gather.wgsl",
        "flat_prepared_plan.wgsl",
        "flat_prepared_fit.wgsl",
        "flat_prepared_nearest.wgsl",
        "flat_prepared_raycast.wgsl",
        "flat_prepared_overlaps.wgsl",
        "flat_prepared_contacts.wgsl",
        "flat_prepared_rebase.wgsl",
        "flat_prepared_close.wgsl",
        "flat_prepared_compose.wgsl",
        "flat_prepared_check_field.wgsl",
        "flat_prepared_extract.wgsl",
        "flat_prepared_certify.wgsl",
        "flat_prepared_xor_captures.wgsl",
        "flat_prepared_xor_checks.wgsl",
        "flat_prepared_publish_indexed.wgsl",
        "flat_prepared_mesh_checks.wgsl",
        "flat_prepared_index.wgsl",
        "flat_prepared_match.wgsl",
        "flat_prepared_zip.wgsl",
        "flat_prepared_resolve.wgsl",
        "flat_prepared_cleanup.wgsl",
        "flat_prepared_repack.wgsl",
        "flat_prepared_select.wgsl",
        "flat_prepared_classify.wgsl",
        "flat_prepared_verify.wgsl",
        "flat_prepared_verify_indexed.wgsl",
        "flat_prepared_verify_indexed_wide.wgsl",
        "flat_prepared_verify_reuse.wgsl",
        "flat_prepared_verify_reuse_wide.wgsl",
        "flat_prepared_verify_reuse_deferred.wgsl",
        "flat_prepared_verify_reuse_deferred_wide.wgsl",
        "flat_prepared_verify_linked.wgsl",
        "flat_prepared_verify_linked_wide.wgsl",
        "flat_prepared_verify_incident.wgsl",
        "flat_prepared_verify_incident_wide.wgsl",
        "flat_prepared_classify_linked.wgsl",
        "flat_prepared_classify_linked_wide.wgsl",
        "flat_prepared_corefine_ranked.wgsl",
        "flat_prepared_corefine_ranked_wide.wgsl",
        "flat_prepared_corefine_deferred.wgsl",
        "flat_prepared_corefine_deferred_wide.wgsl",
        "flat_prepared_verify_deferred.wgsl",
        "flat_prepared_verify_deferred_wide.wgsl",
        "flat_prepared_verify_sweep.wgsl",
        "flat_prepared_verify_sweep_wide.wgsl",
        "flat_prepared_classify_deferred.wgsl",
        "flat_prepared_classify_deferred_wide.wgsl",
        "flat_prepared_corefine_first.wgsl",
        "flat_prepared_corefine_retry.wgsl",
        "flat_prepared_corefine_wide.wgsl",
        "flat_prepared_verify_wide.wgsl",
        "flat_prepared_classify_wide.wgsl",
        "flat_prepared_select_wide.wgsl",
        "flat_prepared_index_wide.wgsl",
        "flat_prepared_cleanup_wide.wgsl",
        "flat_prepared_corefine.wgsl",
        "flat_prepared_cuts.wgsl",
        "flat_prepared_candidates.wgsl",
        "flat_prepared_distance.wgsl",
        "flat_prepared_solid.wgsl",
        "flat_remesh_start.wgsl",
        "flat_remesh_seed.wgsl",
        "flat_remesh_tags.wgsl",
        "flat_remesh_prepare.wgsl",
        "flat_remesh_choose.wgsl",
        "flat_remesh_edit.wgsl",
        "flat_remesh_begin.wgsl",
        "flat_remesh_relax.wgsl",
        "flat_remesh_assess.wgsl",
        "flat_remesh_decide.wgsl",
        "flat_remesh_save.wgsl",
        "flat_remesh_finish.wgsl",
        "flat_surface_project.wgsl",
        "flat_surface_publish.wgsl",
        "flat_relax_finish.wgsl",
        "flat_simplify_prepare.wgsl",
        "flat_simplify_start.wgsl",
        "flat_simplify_one.wgsl",
        "flat_simplify_batch.wgsl",
        "flat_simplify_finish.wgsl",
        "flat_boundaries.wgsl",
        "flat_components.wgsl",
        "flat_regions.wgsl",
        "flat_inspection.wgsl",
        "flat_curvature.wgsl",
    ] {
        assert_eq!(
            names.contains(name),
            cfg!(feature = "workgroup-gpu"),
            "{name}"
        );
    }
    assert_eq!(names.contains("fill.wgsl"), cfg!(feature = "patch-gpu"));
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
    for name in [
        "heightfield",
        "recover",
        "workgroup",
        "insert",
        "split",
        "workgroup_indexed",
        "workgroup_mesh_checks",
    ] {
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
        ("positions", "publish"),
        ("smooth", "relax"),
        ("normals", "normals"),
        ("analysis", "analyze"),
        ("frozen", "relax_frozen"),
        ("relax_start", "start"),
        ("relax_step", "advance"),
        ("surface_capture", "capture"),
        ("prepared_begin", "prepared_begin"),
        ("prepared_gather", "prepared_gather"),
        ("prepared_plan", "prepared_plan"),
        ("prepared_fit", "prepared_fit"),
        ("prepared_nearest", "prepared_nearest"),
        ("prepared_raycast", "prepared_raycast"),
        ("prepared_overlaps", "prepared_overlaps"),
        ("prepared_contacts", "prepared_contacts"),
        ("prepared_rebase", "prepared_rebase"),
        ("prepared_close", "prepared_close"),
        ("prepared_compose", "prepared_compose"),
        ("prepared_check_field", "prepared_check_field"),
        ("prepared_extract", "prepared_extract"),
        ("prepared_certify", "prepared_certify"),
        ("prepared_xor_captures", "prepared_xor_captures"),
        ("prepared_xor_checks", "prepared_xor_checks"),
        ("prepared_publish_indexed", "prepared_publish_indexed"),
        ("prepared_mesh_checks", "prepared_mesh_checks"),
        ("prepared_index", "prepared_index"),
        ("prepared_select", "prepared_select"),
        ("prepared_classify", "prepared_classify"),
        ("prepared_verify", "prepared_verify"),
        ("prepared_corefine", "prepared_corefine"),
        ("prepared_cuts", "prepared_cuts"),
        ("prepared_candidates", "prepared_candidates"),
        ("prepared_distance", "prepared_distance"),
        ("prepared_solid", "prepared_solid"),
        ("surface_project", "project"),
        ("surface_publish", "publish"),
        ("relax_finish", "finish"),
        ("simplify_prepare", "prepare"),
        ("simplify_start", "initialize"),
        ("simplify_one", "advance"),
        ("simplify_batch", "advance"),
        ("simplify_finish", "finish"),
        ("curvature", "curvature"),
        ("inspection", "inspect"),
        ("components", "components"),
        ("regions", "regions"),
        ("boundaries", "boundaries"),
    ] {
        let mut compiler = wesl::Compiler::default();
        if matches!(
            module,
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
                | "boundaries"
                | "components"
                | "regions"
                | "inspection"
                | "curvature"
        ) {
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

#[test]
fn row_masks_require_an_exclusive_bitmap() {
    for (packed, bands) in [(true, false), (false, false), (true, true)] {
        let mut resolver = wesl::resolver::StandardResolver::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/shaders"
        ));
        for package in mopmesh::shader_packages() {
            resolver.add_package(package);
        }
        let mut compiler = wesl::Compiler::default();
        for flag in [
            "fused_boolean",
            "path_split",
            "fine_cut_ranges",
            "deferred_quality",
        ] {
            compiler.options.features.set(flag, true);
        }
        compiler.options.features.set("packed_split", packed);
        compiler.options.features.set("bench_face_bands", bands);
        let result = compiler
            .with_resolver(resolver)
            .compile_module(&"package::workgroup_fused".parse().unwrap());
        if packed && !bands {
            validate(&result.unwrap().to_string());
        } else {
            let compiled = result.unwrap().to_string();
            assert_eq!(compiled.matches("const_assert false").count(), 1);
            let err =
                naga::front::wgsl::parse_str(&compiled).expect_err("accepted incompatible masks");
            let message = err.emit_to_string(&compiled);
            assert!(message.contains("const_assert false"), "{message}");
        }
    }
}
