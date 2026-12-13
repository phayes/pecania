"""Check independent WESL, Rust, mixed and patch consumers against the guides."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EDIT_PROGRAMS = {
    "workgroup": ("measure_before", "edit", "measure_after", "consume"),
    "split": ("split", "retry"),
}
READ_PROGRAMS = {
    "workgroup_projection": ("capture", "project", "publish", "check_result"),
    "workgroup_simplification": ("ready_counts",),
    "workgroup_curvature": ("curvature", "lock_bends", "check_current"),
    "workgroup_inspection": ("inspect", "select_spheres", "read_genus", "check_current"),
    "workgroup_components": ("label", "count_faces", "check_labels"),
    "workgroup_boundaries": ("extract", "count_edges", "check_loops"),
    "workgroup_relax": ("start", "half_step", "start_per_mesh", "per_mesh", "start_pairs",
                        "paired_step", "finish", "check_draw"),
    "workgroup_analysis": ("classify", "protect_thin", "check_surface"),
    "workgroup_smooth": ("initialize", "publish", "half_step", "slide", "capped_step",
                         "refresh", "check_draw"),
}


def capture(directory, *args):
    return subprocess.check_output(args, cwd=directory, text=True)


def stage_sources(destination):
    """Only tracked files that Cargo would include. Keep the Git dependency."""
    candidates = capture(
        ROOT, "cargo", "package", "--locked", "--allow-dirty", "--list"
    ).splitlines()
    tracked = set(capture(ROOT, "git", "ls-files", "-z").split("\0"))
    skipped = set(candidates) - tracked - {".cargo_vcs_info.json", "Cargo.toml.orig"}
    if skipped:
        print(f"Excluding {len(skipped)} untracked package input(s).", flush=True)
    revision = capture(ROOT, "git", "rev-parse", "--short", "HEAD").strip()
    delta = capture(ROOT, "git", "diff", "--relative", "--no-renames", "--name-only",
                    "-z", "HEAD", "--", ".")
    changed = set(delta.split("\0")) - {""}
    edits = sorted(changed.intersection(candidates, tracked))
    omitted = len(changed) - len(edits)
    print(f"Staging tracked working files at {revision}. "
          f"Modified package inputs {len(edits)}, deleted or excluded changes {omitted}.",
          flush=True)
    for path in edits:
        print(f"  modified {path}", flush=True)
    for path in candidates:
        if path not in tracked:
            continue
        source = ROOT / path
        if source.is_symlink():
            raise ValueError(f"Unexpected package symlink {path}")
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def digest(library):
    return {
        path.relative_to(library): hashlib.sha256(path.read_bytes()).digest()
        for path in library.rglob("*") if path.is_file()
    }


def block(readme, heading, language="rust"):
    """Require a single complete fenced example in the named section."""
    active = False
    fence = None
    capture_block = False
    matches = []
    for line in readme.splitlines():
        marker = re.fullmatch(r" {0,3}(`{3,}|~{3,})(.*)", line)
        if fence is not None:
            # A shorter or different marker inside a block is literal text.
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = None
            elif capture_block:
                matches[-1].append(line)
        elif marker:
            fence = marker[1]
            capture_block = active and marker[2].strip() == language
            if capture_block:
                matches.append([])
        elif line.startswith("#"):
            if active:
                break
            active = line == heading
    if fence is not None or len(matches) != 1 or not any(s.strip() for s in matches[0]):
        raise ValueError(f"Expected one complete {language} example under {heading}")
    return "\n".join(matches[0])


def project(app, dependencies):
    (app / "src").mkdir(parents=True)
    manifest = f"""[package]
name = "{app.name}"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

{dependencies}
"""
    (app / "Cargo.toml").write_text(manifest, encoding="utf-8")


def cargo(app, *args):
    subprocess.run(["cargo", *args], cwd=app, check=True)


def resolve(app, library, expected):
    cargo(app, "generate-lockfile")
    # Resolve the host graph, including build dependencies. A cached
    # registry copy or a second Git checkout would invalidate the check.
    target = capture(app, "rustc", "-vV").split("host: ", 1)[1].splitlines()[0]
    metadata = json.loads(capture(
        app, "cargo", "metadata", "--format-version", "1", "--locked",
        "--filter-platform", target,
    ))
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    packages = [p for p in metadata["packages"] if p["id"] in nodes]
    sources = [p for p in packages if p["name"] == "mopmesh"]
    if len(sources) != 1 or not Path(sources[0]["manifest_path"]).samefile(library / "Cargo.toml"):
        raise RuntimeError("MOPMesh must resolve to the staged source alone")
    features = set(nodes[sources[0]["id"]]["features"])
    if features != expected:
        raise RuntimeError(f"Expected MOPMesh features {expected}, got {features}")
    runtime = bool(expected & {"workgroup-gpu", "patch-gpu"})
    versions = [p["id"] for p in packages if p["name"] == "wgpu"]
    if len(versions) != (1 if runtime else 0):
        raise RuntimeError(f"Unexpected wgpu dependency graph in {app.name}: {versions}")
    # The runner and linker must agree on the mangler and the package
    # providing the workgroup overrides, even with separate lockfiles.
    return {p["id"] for p in packages if p["name"] in {"wesl", "workgroup", "nibe_gpu"}}


def link_shaders(library, readme, app, require_tint):
    heading = "## Import and compile WESL"
    project(app, block(readme, heading, "toml"))
    (app / "my_shaders").mkdir()
    shader = block(readme, "### Summarize a mesh in WESL", "wgsl")
    example = library / "examples/shaders/workgroup_counts.wesl"
    if not example.read_text(encoding="utf-8").rstrip().endswith(shader):
        raise RuntimeError("README summary differs from the GPU-tested example")
    (app / "my_shaders/workgroup_counts.wesl").write_text(shader, encoding="utf-8")
    shutil.copyfile(library / "examples/shaders/workgroup_legalize.wesl",
                    app / "my_shaders/workgroup_legalize.wesl")
    source = "fn main() -> Result<(), Box<dyn std::error::Error>> {\n"
    source += block(readme, "## One workgroup per mesh") + "\n"
    kernels = [(heading, "count"), ("### Compile a packaged kernel", "summarize"),
               ("### Compile a custom grid edit", "update")]
    for section, entry in kernels:
        source += "{\n" + block(readme, section) + "\n"
        source += f'''assert!(wgsl.contains("@compute") && wgsl.contains("fn {entry}("));
std::fs::write("{entry}.wgsl", wgsl)?;
}}
'''
    # Link every entry even on hosts where no GPU is available. The two
    # Rust examples also link these application sources at run time.
    programs = EDIT_PROGRAMS | READ_PROGRAMS
    for module, entries in programs.items():
        shutil.copyfile(library / f"examples/shaders/{module}.wesl",
                        app / f"my_shaders/{module}.wesl")
        source += f"""
let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
for package in mopmesh::shader_packages() {{
    resolver.add_package(package);
}}
let mut compiler = wesl::Compiler::default();
compiler.options.features.set("mesh_read_only", {json.dumps(module in READ_PROGRAMS)});
let wgsl = compiler.with_resolver(resolver)
    .compile_module(&"package::{module}".parse()?)?.to_string();
for entry in {json.dumps(entries)} {{
    assert!(wgsl.contains(&format!("fn {{entry}}(")));
}}
std::fs::write("{module}.wgsl", wgsl)?;
"""
    # The same application edit must fail to link when the package's
    # topology writers are disabled. The positive build above runs first.
    source += """
let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
for package in mopmesh::shader_packages() {
    resolver.add_package(package);
}
let mut compiler = wesl::Compiler::default();
compiler.options.features.set("mesh_read_only", true);
let edit = compiler.with_resolver(resolver)
    .compile_module(&"package::workgroup_legalize".parse()?);
let Err(error) = edit else { panic!("read-only package accepted an edit") };
// The read-only count shader above must link. This shader uses a
// revision writer which is deliberately absent from that same package.
assert!(error.to_string().contains("set_mesh_revision"), "{error}");
Ok(())
}
"""
    (app / "src/main.rs").write_text(source, encoding="utf-8")
    dependencies = resolve(app, library, set())
    cargo(app, "run", "--locked", "--release")
    if shutil.which("tint"):
        modules = [entry for _, entry in kernels] + list(programs)
        for name in modules:
            subprocess.run(
                ["tint", "--format", "wgsl", "-o", os.devnull, f"{name}.wgsl"],
                cwd=app,
                check=True,
            )
        print(f"Tint accepted all {len(modules)} standalone shaders.", flush=True)
    elif require_tint:
        raise RuntimeError("Tint is required but missing")
    else:
        print("Tint unavailable. Checked linking only in the shader project.", flush=True)
    return dependencies, [app / f"{entry}.wgsl" for _, entry in kernels]


def check_binaries(library, app, programs, gpu, shader_dependencies=None):
    dependencies = resolve(app, library, {"default", "workgroup-gpu"})
    if shader_dependencies is not None and dependencies != shader_dependencies:
        raise RuntimeError(f"Shader and runner dependencies differ: {dependencies ^ shader_dependencies}")
    cargo(app, "build", "--locked", "--release", "--lib", "--bins")
    if gpu:
        for name in programs:
            cargo(app, "run", "--locked", "--release", "--bin", name)
    else:
        print(f"{app.name} linked. Skipped hardware execution.", flush=True)


def check_host(library, readme, app, gpu):
    project(app, block(readme, "## Rust host setup", "toml"))
    # These native programs use only the public Rust API. Keep their
    # dependencies separate from the library's own dev-dependencies.
    programs = ("summary", "legalize", "simplify_surface")
    binaries = app / "src/bin"
    (binaries / "support").mkdir(parents=True)
    for name in programs:
        shutil.copyfile(library / f"examples/{name}.rs", binaries / f"{name}.rs")
    shutil.copyfile(library / "examples/support/buffers.rs", binaries / "support/buffers.rs")
    # Each snippet gets a separate scope to keep its imports independent.
    examples = [
        "## Run a query from Rust",
        "### Upload and validate with wgpu",
        "### Reuse pipelines across uploads",
        "### Share scratch between ordered batches",
        "### Require a simplicial surface",
        "### Build small meshes from GPU triangle buffers",
        "### Record a live summary",
        "### Follow boundary loops",
        "### Label connected components",
        "### Inspect surface topology",
        "### Compute face geometry",
        "### Smooth a surface and refresh vertex normals",
        "### Stop each mesh independently",
        "### Simplify a surface",
        "### Project onto an original surface",
        "### Classify features and measure triangle quality",
        "### Measure cotangent weights and curvature",
        "### Legalize projected diagonals",
        "### Prepare a reusable grid pipeline",
    ]
    source = """use mopmesh::wgpu::Buffer;
#[allow(unused_variables)]
pub fn encode(
    device: mopmesh::wgpu::Device, mut encoder: mopmesh::wgpu::CommandEncoder,
    batch: mopmesh::workgroup::Batch, other: mopmesh::workgroup::Batch,
    buffers: mopmesh::workgroup::gpu::GpuBatch,
    gpu: mopmesh::workgroup::gpu::GpuBatch, counts: Buffer, triangles: Buffer,
    positions: Buffer, points: Buffer, protected_edges: Buffer, temporary: Buffer, locks: Buffer,
) -> Result<(), Box<dyn std::error::Error>> {
"""
    for heading in examples:
        source += "{\n" + block(readme, heading) + "\n}\n"
    (app / "src/lib.rs").write_text(source + "Ok(())\n}\n", encoding="utf-8")
    check_binaries(library, app, programs, gpu)


def check_mixed(library, readme, app, linked, gpu):
    # Keep wgpu out of the shader compiler's dependency graph. The runner
    # uses the exact files that the independent project emitted for Tint.
    project(app, block(readme, "### Run application shaders with Rust", "toml"))
    dependencies, shaders = linked
    (app / "shaders").mkdir()
    for path in shaders:
        shutil.copyfile(path, app / "shaders" / path.name)
    (app / "src/bin").mkdir()
    shutil.copyfile(library / "examples/support/workgroup.rs", app / "src/lib.rs")
    shutil.copyfile(library / "examples/support/buffers.rs", app / "src/buffers.rs")
    checks = ("storage", "shaders")
    for name in checks:
        shutil.copyfile(library / f"tools/consumers/{name}.rs", app / f"src/bin/{name}.rs")
    # The examples use the same application helpers as the WGSL runner.
    # Re-export them under their usual module path, with no test helpers.
    (app / "src/bin/support").mkdir()
    (app / "src/bin/support/workgroup.rs").write_text(
        "pub use mixed_consumer::*;\n", encoding="utf-8"
    )
    (app / "examples/shaders").mkdir(parents=True)
    for name in EDIT_PROGRAMS:
        shutil.copyfile(library / f"examples/{name}.rs", app / f"src/bin/{name}.rs")
        shader = f"examples/shaders/{name}.wesl"
        shutil.copyfile(library / shader, app / shader)
    check_binaries(library, app, [*checks, *EDIT_PROGRAMS], gpu, dependencies)


def check_patch(library, app):
    guide = (library / "docs/patch_runtime.md").read_text(encoding="utf-8")
    heading = "## Patch-only Rust setup"
    project(app, block(guide, heading, "toml"))
    (app / "src/lib.rs").write_text(block(guide, heading) + "\n", encoding="utf-8")
    resolve(app, library, {"patch-gpu"})
    cargo(app, "build", "--locked", "--release")


def check(root, gpu, require_tint):
    library = root / "mopmesh"
    stage_sources(library)
    readme = (library / "README.md").read_text(encoding="utf-8")
    baseline = digest(library)
    shaders = link_shaders(library, readme, root / "shader-consumer", require_tint)
    check_host(library, readme, root / "host-consumer", gpu)
    check_mixed(library, readme, root / "mixed-consumer", shaders, gpu)
    check_patch(library, root / "patch-consumer")
    if digest(library) != baseline:
        raise RuntimeError("The consumer builds modified the staged library")
    print("All four standalone consumers passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also execute the GPU examples")
    parser.add_argument("--require-tint", action="store_true", help="fail if Tint is missing")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mopmesh-consumer-") as tmp:
        check(Path(tmp), args.gpu, args.require_tint)
