"""Check the WESL package, optional Rust bindings and GPU dispatches."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ("--locked", "--release")
HOST = ("--features", "workgroup-gpu")


def run(*args, capture=False, **env):
    print("+", *args, flush=True)
    result = subprocess.run(args, cwd=ROOT, env={**os.environ, **env}, text=True,
                            stdout=subprocess.PIPE if capture else None)
    if result.returncode and capture:
        print(result.stdout, flush=True)
    result.check_returncode()
    return result.stdout


def rust():
    run("cargo", "fmt", "--all", "--check")
    no_defaults = ("--no-default-features",)
    for features in [no_defaults, (), HOST, (*no_defaults, *HOST)]:
        flags = (*RELEASE, *features)
        run("cargo", "clippy", *flags, "--all-targets", "--", "-D", "warnings")
        run("cargo", "doc", *flags, "--no-deps", "--lib", RUSTDOCFLAGS="-D warnings")
        run("cargo", "test", *flags, "--doc")
        run("cargo", "test", *flags, "--all-targets")
    run(sys.executable, "tools/check_consumer.py")


def expected_exports():
    config = tomllib.loads((ROOT / "niffer.toml").read_text())

    def modules_in(directories, suffix):
        return {p.relative_to(ROOT / directory).as_posix().removesuffix(suffix)
                for directory in directories for p in (ROOT / directory).rglob("*" + suffix)}

    tests = modules_in(config["tests"]["dirs"], ".test.wesl")
    modules = modules_in(config["compile"]["dirs"], ".wesl")
    variants = {(v["name"], name.removeprefix("package::"))
                for v in config["compile"]["variants"] for name in v["modules"]}
    unspecified = modules - {name for _, name in variants}
    exports = {f"{mode}/compile/package/{name}.wgsl" for mode, name in variants}
    for mode in config["modes"]:
        exports.update(f"{mode['name']}/package/{name}.wgsl" for name in tests)
        exports.update(f"{mode['name']}/compile/package/{name}.wgsl" for name in unspecified)
    return exports


def kernels():
    # Use the current build's inventory. The same OUT_DIR can contain older WGSL.
    package = run("cargo", "pkgid", "--locked", capture=True).strip()
    messages = run("cargo", "build", *RELEASE, *HOST,
                   "--message-format=json-render-diagnostics", capture=True)
    out, = (Path(m["out_dir"]) for m in map(json.loads, messages.splitlines())
            if m["reason"] == "build-script-executed" and m["package_id"] == package)
    files = (out / "kernels.txt").read_text().splitlines()
    folder = ROOT / "shaders/kernels"
    sources = {"_".join(p.relative_to(folder).with_suffix(".wgsl").parts)
               for p in folder.rglob("*.wesl")}
    missing = sources - set(files)
    if missing or not sources or len(files) != len(set(files)):
        raise RuntimeError(f"Missing or duplicate kernel exports, missing {sorted(missing)}")
    return [out / name for name in files]


def shaders():
    with tempfile.TemporaryDirectory(prefix="pecania-") as tmp:
        folder = Path(tmp) / "niffer"
        run("niffer", "check")
        run("niffer", "export-wgsl", folder)
        files = sorted(folder.rglob("*.wgsl"))
        missing = expected_exports() - {str(path.relative_to(folder)) for path in files}
        if missing or not files:
            raise RuntimeError(f"Missing Niffer exports {sorted(missing)}")
        linked = kernels()
        for path in files + linked:
            # Only Tint requires this directive. Leave Cargo's files untouched.
            source = path.read_text()
            if re.search(r"\bsubgroup[A-Z_]", source) and "enable subgroups;" not in source:
                path = Path(tmp) / path.name
                path.write_text("enable subgroups;\n" + source)
            subprocess.run(["tint", "--format", "wgsl", "-o", os.devnull, path], check=True)
        print(f"Tint accepted {len(files)} Niffer exports and {len(linked)} linked kernels.")


def gpu():
    result = run("niffer", "test", capture=True)
    print(result, flush=True)
    if not re.search(r"\b[1-9]\d* passed, 0 failed, 0 errored, 0 skipped", result):
        raise RuntimeError("Expected a nonempty Niffer run with no skips")
    result = run("cargo", "test", *RELEASE, *HOST, "--all-targets", "--", "--ignored",
                 capture=True)
    print(result, flush=True)
    if not re.search(r"test result: ok. [1-9]\d* passed", result):
        raise RuntimeError("No GPU binding tests ran")
    run("cargo", "run", *RELEASE, *HOST, "--example", "field_blend")


if __name__ == "__main__":
    suites = {"rust": rust, "shaders": shaders, "gpu": gpu}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", nargs="+", choices=suites)
    for name in parser.parse_args().suites:
        suites[name]()
