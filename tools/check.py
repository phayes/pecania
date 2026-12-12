"""Run one or more MOPMesh verification suites from a checkout."""

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FEATURES = (
    ("--no-default-features",),
    ("--no-default-features", "--features", "flat-gpu"),
    (),
    ("--all-features",),
)
RELEASE = ("--locked", "--release")
EXPORT = "gpu::flat::tests::flat_export_wgsl"
MANUAL = (
    EXPORT,
    "benchmark::growing_tiles_benchmark",
    "delaunay_settle_benchmark",
    "gpu::bench::gpu_build_benchmark",
    "gpu::bench_baseline::gpu_baseline_benchmark",
    "gpu::bench_flips::gpu_flip_benchmark",
    "gpu::bench_migration::growth::growth_simulation",
    "gpu::bench_migration::migration_simulation",
    "gpu::flat::bench::flat_paired_flip_benchmark",
    "gpu::flat::bench::flat_validation_reductions_benchmark",
    "gpu::flat::face_rows::flat_face_rows_benchmark",
    "gpu::flat::tests::priority::flat_ranked_benchmark",
    "gpu::spike_bench::spike_workgroup_mesh_benchmark",
)


def run(*args, **environment):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=ROOT, check=True, env={**os.environ, **environment},
                   timeout=3600)


def rust():
    run("cargo", "fmt", "--all", "--check")
    run("cargo", "test", "--locked", "--lib", "--no-default-features")
    for features in FEATURES:
        flags = (*RELEASE, *features)
        run("cargo", "clippy", *flags, "--all-targets", "--", "-D", "warnings")
        run("cargo", "doc", *flags, "--no-deps", "--lib", RUSTDOCFLAGS="-D warnings")
        run("cargo", "test", *flags, "--doc")
        run("cargo", "test", *flags, "--all-targets")


def expected_flat():
    # Derive the inventory from kernel, consumer and example sources.
    names = {"flat_flip", "flat_flip_fault", "flat_query", "flat_measure", "nibe_link"}
    names.update("flat_" + p.stem for p in (ROOT / "shaders/kernels").glob("*.wesl"))
    names.update(p.stem for p in (ROOT / "tests/shaders").glob("flat_*.wesl"))
    names.update(
        p.stem for p in (ROOT / "examples/shaders").glob("*.wesl")
        if "mopmesh::flat" in p.read_text(encoding="utf-8")
    )
    return names


def shaders():
    # Export into fresh directories. A missing export must not be
    # hidden by a previous compiler run or a renamed test filter.
    with tempfile.TemporaryDirectory(prefix="mopmesh-wgsl-") as temp:
        flat = Path(temp) / "flat"
        functions = Path(temp) / "functions"
        run("cargo", "test", *RELEASE, "--all-features", "--lib",
            EXPORT, "--", "--exact", "--ignored",
            MOPMESH_WGSL_EXPORT=str(flat))
        run("niffer", "check")
        run("niffer", "export-wgsl", functions)
        tests = {p.name.removesuffix(".test.wesl")
                 for p in (ROOT / "tests/niffer").glob("*.test.wesl")}
        for directory, expected in [(flat, expected_flat()), (functions, tests)]:
            exports = sorted(directory.rglob("*.wgsl"))
            missing = expected - {p.stem for p in exports}
            if not exports or missing:
                raise RuntimeError(f"Missing WGSL in {directory}: {sorted(missing)}")
            for path in exports:
                run("tint", "--format", "wgsl", "-o", os.devnull, path)
            print(f"Tint accepted {len(exports)} {directory.name} exports.", flush=True)


def listed_tests(*command):
    listing = subprocess.check_output(
        [*command, "--list"], cwd=ROOT, text=True, timeout=3600
    )
    # Names are local to a test binary. Preserve duplicates across targets.
    return Counter(line.removesuffix(": test") for line in listing.splitlines()
                   if line.endswith(": test"))


def check_selection(all_tests, selected):
    for name in MANUAL:
        if all_tests[name] != 1:
            raise RuntimeError(f"Expected one manual test named {name}, found {all_tests[name]}")
    expected = all_tests - Counter(MANUAL)
    if not selected or selected != expected:
        raise RuntimeError(f"Missing tests {expected - selected}, unexpected tests {selected - expected}")


def gpu():
    # Exercise the default adapter and print its name, type and backend.
    run("cargo", "run", *RELEASE, "--no-default-features", "--features",
        "flat-gpu", "--example", "summary")
    tests = ("cargo", "test", *RELEASE, "--all-features", "--all-targets",
             "--no-fail-fast", "--", "--include-ignored", "--exact")
    skips = [arg for name in MANUAL for arg in ("--skip", name)]
    check_selection(listed_tests(*tests), listed_tests(*tests, *skips))
    run(*tests, *skips)
    result = subprocess.run(
        ["niffer", "test"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=3600,
    )
    print(result.stdout, flush=True)
    result.check_returncode()
    if not re.search(r"\b[1-9]\d* passed, 0 failed, 0 errored, 0 skipped", result.stdout):
        raise RuntimeError("Expected a nonempty Niffer run with no skipped configurations")


if __name__ == "__main__":
    suites = {"rust": rust, "shaders": shaders, "gpu": gpu}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", choices=suites, nargs="+", help="run in order")
    selected = parser.parse_args().suites
    for name in selected:
        suites[name]()
    print("Passed suites", *selected)
