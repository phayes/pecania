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

    if std::env::var_os("CARGO_FEATURE_WORKGROUP_GPU").is_none() {
        return;
    }

    // Only the optional host bindings embed linked WGSL.
    link_kernels();
}

const DEFERRED_SPLIT: &[&str] = &[
    "deferred_quality",
    "packed_split",
    "path_split",
    "fine_cut_ranges",
];
const ONE_SHOT: &[&str] = &[
    "fused_boolean",
    "one_shot",
    "shared_boolean_scratch",
    "compact_link_heads",
    "linked_only",
    "local_links",
    "ranked_ears",
    "boundary_order",
];

macro_rules! kernels {
    ($($id:ident $(($arg:ident: $ty:ty = $number:literal))? => $domain:ident::$module:ident $(.$suffix:ident)? [$($feature:ident),*]
       $entry:ident, [$($access:ident),*], $output:expr, $scratch:expr;)*) => {
        fn link_kernels() {
            let mut modules = std::collections::BTreeMap::new();
            $(
                let file = kernel_file!($domain::$module $(.$suffix)?);
                let features: &[&str] = &[$(stringify!($feature)),*];
                let spec = (concat!(stringify!($domain), "::", stringify!($module)), features);
                // Two entry points may share a linked module.
                if let Some(previous) = modules.insert(file, spec) {
                    assert_eq!(previous, spec, "conflicting variants for {file}");
                }
            )*
            link(modules);
        }
    };
}

include!("src/kernels.rs");

fn link(modules: std::collections::BTreeMap<&str, (&str, &[&str])>) {
    println!("cargo:rerun-if-changed=src/kernels.rs");
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    for (&file, &(name, features)) in &modules {
        let path = format!("package::kernels::{name}");
        let mut resolver = wesl::resolver::StandardResolver::new("shaders");
        for package in [&nibe_gpu::nibe_gpu::PACKAGE, &workgroup::workgroup::PACKAGE] {
            resolver.add_package(package);
        }
        let mut options = wesl::CompileOptions::default();
        for feature in features {
            let flags = match *feature {
                "ONE_SHOT" => ONE_SHOT,
                "DEFERRED_SPLIT" => DEFERRED_SPLIT,
                _ => std::slice::from_ref(feature),
            };
            for &flag in flags {
                options.features.set(flag, true);
            }
        }
        let compiled = wesl::Compiler::new(options)
            .with_resolver(resolver)
            .compile_module(&path.parse().unwrap())
            .unwrap_or_else(|e| panic!("compile runtime shader {file}: {e}"));
        std::fs::write(out.join(file), compiled.to_string())
            .expect("write compiled runtime shader");
    }
    // Exclude retired variants left over in a reused OUT_DIR.
    let inventory = modules.into_keys().collect::<Vec<_>>().join("\n");
    std::fs::write(out.join("kernels.txt"), inventory).expect("write kernel inventory");
}
