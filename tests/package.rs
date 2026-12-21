//! Test the generated package against the versions resolved by Cargo.
use workgroup::config::WorkgroupConfig;
#[test]
fn pecania_package_depends_on_nibe_and_workgroup() {
    let mut names: Vec<_> = pecania::pecania::PACKAGE
        .dependencies
        .iter()
        .map(|dependency| dependency.root.name)
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["nibe_gpu", "workgroup"]);

    // Check that Pecania and Nibe share the same workgroup package instance.
    // Otherwise linked shaders get two copies of the workgroup configuration.
    for package in [&pecania::pecania::PACKAGE, &nibe_gpu::nibe_gpu::PACKAGE] {
        assert!(
            package
                .dependencies
                .iter()
                .any(|dependency| { std::ptr::eq(*dependency, &workgroup::workgroup::PACKAGE) })
        );
    }
}

fn link_consumer(name: &str) -> String {
    let mut resolver = wesl::resolver::StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shaders"
    ));
    for package in pecania::shader_packages() {
        resolver.add_package(package);
    }
    wesl::Compiler::default()
        .with_resolver(resolver)
        .compile_module(&format!("package::{name}").parse().unwrap())
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .to_string()
}

fn validate(wgsl: &str) -> naga::Module {
    let module =
        naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| panic!("{}", e.emit_to_string(wgsl)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("valid WGSL");
    module
}

#[test]
fn morton_bit_spreading_is_private_to_the_encoder() {
    use wesl::error::{Diagnostic, UsageError};
    use wesl::syntax::Visibility;

    let mut resolver = wesl::resolver::VirtualResolver::new();
    resolver.add_module(
        "pecania::spatial::morton".parse().unwrap(),
        pecania::pecania::spatial::morton::MODULE.source.into(),
    );
    resolver.add_module(
        "package::consumer".parse().unwrap(),
        "import pecania::spatial::morton::morton_spread_10;
         @compute @workgroup_size(1) fn run() { let x = morton_spread_10(3u); }"
            .into(),
    );
    let result = wesl::Compiler::default()
        .with_resolver(resolver)
        .compile_module(&"package::consumer".parse().unwrap());
    let Err(error) = result else {
        panic!("imported a private helper");
    };
    assert!(matches!(
        *Diagnostic::from(error).error,
        wesl::Error::UsageError(UsageError::Visibility {
            decl_vis: Visibility::Private,
            ..
        })
    ));
}

#[test]
fn flat_consumer_and_library_share_the_workgroup_size() {
    let module = validate(&link_consumer("flat_consumer"));
    let config = WorkgroupConfig::linear(128);
    let constants = config
        .pipeline_constants(&wesl::mangler::EscapeMangler)
        .unwrap();
    // A second instance would leave an extra size override or use a name
    // that the host configuration cannot set.
    let sizes: Vec<_> = module
        .overrides
        .iter()
        .filter_map(|(_, item)| item.name.as_deref())
        .filter(|name| name.ends_with("WORKGROUP_SIZE"))
        .collect();
    assert_eq!(sizes, [constants[0].0.as_str()]);
}

#[test]
fn consumer_links_with_the_host_scratch_override() {
    let module = validate(&link_consumer("nibe_consumer"));
    let config = WorkgroupConfig::linear(64).with_scratch_words(32);
    for (name, _) in config
        .pipeline_constants(&wesl::mangler::EscapeMangler)
        .unwrap()
    {
        assert!(
            module
                .overrides
                .iter()
                .any(|(_, item)| item.name.as_ref() == Some(&name)),
            "{name}"
        );
    }
}
#[test]
fn caller_owned_one_shot_preserves_four_word_options() {
    let mut resolver = wesl::resolver::StandardResolver::new("unused");
    for package in pecania::shader_packages() {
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
            .compile_module(&"pecania::kernels::boolean::one_shot".parse().unwrap())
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
fn fused_workgroup_storage_tracks_live_allocations() {
    // Exercise all four storage layouts on both backends. The live buffers
    // depend on these switches, independently of the ear selection policy.
    let (fine, ranked, boundary) = (true, true, true);
    for subgroups in [false, true] {
        for fast in [false, true] {
            for (words, small) in [(0u32, false), (0, true), (2048, false), (1024, true)] {
                let mut resolver = wesl::resolver::StandardResolver::new(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/examples/shaders"
                ));
                for package in pecania::shader_packages() {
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

fn validate_with(wgsl: &str, capabilities: naga::valid::Capabilities) {
    let module = naga::front::wgsl::parse_str(wgsl).expect("valid WGSL syntax");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
        .validate(&module)
        .expect("WGSL validation with requested capabilities");
}

#[test]
fn row_masks_require_an_exclusive_bitmap() {
    for packed in [true, false] {
        let mut resolver = wesl::resolver::StandardResolver::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/shaders"
        ));
        for package in pecania::shader_packages() {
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
        let result = compiler
            .with_resolver(resolver)
            .compile_module(&"package::workgroup_fused".parse().unwrap());
        if packed {
            validate_with(
                &result.unwrap().to_string(),
                naga::valid::Capabilities::empty(),
            );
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
