"""Build the private junction experiment and a separate Rust and WESL caller."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import check_consumer as cc


def link(library, readme, app, require_tint):
    cc.project(app, cc.block(readme, "## Import and compile WESL", "toml"))
    # Supply the value contract alone. Neither the producer shaders nor
    # the Rust experiment are visible to this shader-only application.
    shaders = app / "shaders"
    shaders.mkdir()
    shutil.copyfile(library / "examples/shaders/junction_result.wesl", shaders / "junction_result.wesl")
    shutil.copyfile(library / "tools/consumers/junction.wesl", shaders / "junction.wesl")
    source = """fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut resolver = wesl::resolver::StandardResolver::new("shaders");
    for package in mopmesh::shader_packages() {
        resolver.add_package(package);
    }
    let module = wesl::Compiler::default().with_resolver(resolver)
        .compile_module(&"package::junction".parse()?)?.to_string();
    assert!(module.contains("fn shade("));
    std::fs::write("shade.wgsl", module)?;
    Ok(())
}
"""
    (app / "src/main.rs").write_text(source, encoding="utf-8")
    dependencies = cc.resolve(app, library, set())
    cc.cargo(app, "run", "--locked", "--release")
    if shutil.which("tint"):
        subprocess.run(["tint", "--format", "wgsl", "-o", os.devnull, "shade.wgsl"],
                       cwd=app, check=True)
        print("Tint accepted the junction consumer.", flush=True)
    elif require_tint:
        raise RuntimeError("Tint is required but missing")
    else:
        print("Tint unavailable. Checked linking only.", flush=True)
    return dependencies, app / "shade.wgsl"


def prototype(library, dependencies, app):
    # The example doubles as an unpublished path dependency. Only the
    # device module is exported. Test-only files are never staged here.
    cc.project(app, dependencies + '\n[features]\ndefault = ["workgroup-gpu"]\nworkgroup-gpu = []')
    files = [
        "support/workgroup.rs", "support/buffers.rs",
        "shaders/patch_junction.wesl", "shaders/patch_junction_edit.wesl",
        "shaders/junction_result.wesl",
    ]
    files.extend(f"patch_junction/{name}.rs" for name in [
        "main", "reference", "surface", "split", "gpu", "gpu/edit",
        "gpu/edit/device", "gpu/edit/device/lookup", "gpu/edit/device/retry",
        "gpu/edit/growth",
    ])
    for path in files:
        target = app / "examples" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(library / "examples" / path, target)
    (app / "src/lib.rs").write_text("""// The demo entry and diagnostic helpers are unused here.
#[allow(dead_code)]
#[path = "../examples/patch_junction/main.rs"]
mod experiment;
pub use experiment::device;
""", encoding="utf-8")


def check(root, gpu, require_tint):
    library = root / "mopmesh"
    cc.stage_sources(library)
    original = cc.digest(library)
    readme = (library / "README.md").read_text(encoding="utf-8")
    linked, shader = link(library, readme, root / "junction-shaders", require_tint)
    dependencies = cc.block(readme, "### Run application shaders with Rust", "toml")
    prototype(library, dependencies, root / "junction-prototype")
    app = root / "junction-consumer"
    cc.project(app, dependencies + '\n[dependencies.junction-prototype]\npath = "../junction-prototype"')
    shutil.copyfile(shader, app / "shade.wgsl")
    shutil.copyfile(library / "examples/support/workgroup.rs", app / "src/lib.rs")
    shutil.copyfile(library / "examples/support/buffers.rs", app / "src/buffers.rs")
    shutil.copyfile(library / "tools/consumers/junction.rs", app / "src/main.rs")
    cc.check_binaries(library, app, [app.name], gpu, linked)
    if cc.digest(library) != original:
        raise RuntimeError("The junction experiment modified the staged library")
    print("Independent junction consumer passed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="execute the junction consumer")
    parser.add_argument("--require-tint", action="store_true", help="fail if Tint is missing")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mopmesh-junction-") as tmp:
        check(Path(tmp), args.gpu, args.require_tint)
