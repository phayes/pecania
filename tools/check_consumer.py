"""Compile the documented consumer in a fresh project using only package inputs."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def block(path, language):
    source = (ROOT / path).read_text()
    snippet, = re.findall(r"```" + language + r"\n(.*?)```", source, re.DOTALL)
    return snippet


def check(root):
    library = root / "pecania"
    listed = subprocess.check_output(
        ["cargo", "package", "--list", "--allow-dirty", "--locked"], cwd=ROOT, text=True
    ).splitlines()
    for name in listed:
        if name in {".cargo_vcs_info.json", "Cargo.toml.orig"}:
            continue
        if not (name.startswith(("src/", "shaders/")) or name in {
            "Cargo.toml", "Cargo.lock", "README.md", "build.rs", "wesl.toml",
            "LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_NOTICES"
        }):
            raise RuntimeError(f"Unexpected package file {name}")
        path = library / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
    # Test the packaged CPU interface independently of the shader client's features.
    data = root / "tables"
    (data / "src").mkdir(parents=True)
    (data / "Cargo.toml").write_text(
        '[workspace]\n[package]\nname = "tables"\nversion = "0.0.0"\nedition = "2024"\n'
        '[features]\ngpu = ["pecania/workgroup-gpu"]\n'
        '[dependencies]\npecania = { path = "../pecania", default-features = false }\n'
    )
    (data / "src/main.rs").write_text(
        "use pecania::meshlets::{EncodedMeshlet, MeshletHierarchy};\n"
        "fn main() {\n"
        "    assert_eq!(size_of::<EncodedMeshlet>(), 16);\n"
        "    let mut hierarchy = MeshletHierarchy::default();\n"
        "    hierarchy.validate().unwrap();\n"
        '    #[cfg(feature = "gpu")]\n'
        "    {\n"
        "        let _: &pecania::workgroup::MeshletHierarchy = &hierarchy;\n"
        "        assert!(pecania::geometry_pipeline_options(&[]).metal_strict_math);\n"
        "    }\n"
        "    hierarchy.meshlets.push(pecania::meshlets::Meshlet {\n"
        "        first_vertex: 0, vertex_count: 3, first_triangle: 0, triangle_count: 1,\n"
        "        group: 0, source: u32::MAX,\n"
        "    });\n"
        "    assert_eq!(hierarchy.validate(), Err(pecania::meshlets::HierarchyFault::Tables));\n"
        "}\n"
    )
    env = {**os.environ, "CARGO_TARGET_DIR": str(ROOT / "target/consumer")}
    tree = subprocess.check_output(
        ["cargo", "tree", "--edges", "normal,build", "--prefix", "none", "--target", "all"],
        cwd=data, env=env, text=True,
    )
    if re.search(r"^(?:wgpu|wesl|naga|nibe_gpu|workgroup)\b", tree, re.MULTILINE):
        raise RuntimeError(f"Meshlet data pulled in shader or GPU dependencies\n{tree}")
    subprocess.run(["cargo", "run", "--release", "--locked"], cwd=data, env=env, check=True)
    print("Checked meshlet records without WESL or wgpu.")

    # Link the same client against the packaged GPU bindings, without opening a device.
    subprocess.run(["cargo", "run", "--release", "--locked", "--features", "gpu"],
                   cwd=data, env=env, check=True)
    print("Checked packaged GPU bindings with default features disabled.")

    app = root / "consumer"
    (app / "src").mkdir(parents=True)
    (app / "shaders").mkdir()
    (app / "shaders/count.wesl").write_text(block("README.md", "wesl"))
    (app / "src/main.rs").write_text(block("docs/host.md", "rust"))
    (app / "Cargo.toml").write_text(
        '[workspace]\n[package]\nname = "consumer"\nversion = "0.0.0"\nedition = "2024"\n'
        + block("docs/host.md", "toml")
    )
    tree = subprocess.check_output(["cargo", "tree", "--edges", "normal,build", "--prefix", "none"],
                                   cwd=app, env=env, text=True)
    if re.search(r"^wgpu v", tree, re.MULTILINE):
        raise RuntimeError("The shader-only consumer pulled in wgpu")
    subprocess.run(["cargo", "run", "--release", "--locked"], cwd=app, env=env, check=True)
    if "fn count(" not in (app / "count.wgsl").read_text():
        raise RuntimeError("Missing consumer entry point")
    print("Linked the README shader without wgpu.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="pecania-consumer-") as tmp:
        check(Path(tmp))
