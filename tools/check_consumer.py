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
    app = root / "consumer"
    (app / "src").mkdir(parents=True)
    (app / "shaders").mkdir()
    (app / "shaders/count.wesl").write_text(block("README.md", "wesl"))
    (app / "src/main.rs").write_text(block("docs/host.md", "rust"))
    (app / "Cargo.toml").write_text(
        '[workspace]\n[package]\nname = "consumer"\nversion = "0.0.0"\nedition = "2024"\n'
        + block("docs/host.md", "toml")
    )
    env = {**os.environ, "CARGO_TARGET_DIR": str(ROOT / "target/consumer")}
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
