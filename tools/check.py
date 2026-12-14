"""Run one or more MOPMesh verification suites from a checkout."""

import argparse
from collections import Counter
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NIFFER = (sys.executable, "tools/run_niffer.py")
FEATURES = (
    ("--no-default-features",),
    ("--no-default-features", "--features", "patch-gpu"),
    (),
    ("--all-features",),
)
RELEASE = ("--locked", "--release")
EXPORT = "workgroup::harness::tests::flat_export_wgsl"
MANUAL = (
    EXPORT,
    "benchmark::growing_tiles_benchmark",
    "greedy::comparison::simplification_benchmark",
    "gpu::edit::bench::junction_benchmark",
    "gpu::edit::bench::schedule::deferred_benchmark",
    "delaunay_settle_benchmark",
    "gpu::bench::gpu_build_benchmark",
    "gpu::bench_baseline::gpu_baseline_benchmark",
    "gpu::bench_flips::gpu_flip_benchmark",
    "gpu::bench_migration::growth::growth_simulation",
    "gpu::bench_migration::migration_simulation",
    "workgroup::harness::bench::flat_paired_flip_benchmark",
    "workgroup::harness::bench::flat_validation_reductions_benchmark",
    "workgroup::harness::face_rows::flat_face_rows_benchmark",
    "workgroup::harness::prepared::prepared_benchmark",
    "workgroup::harness::smoothing::flat_smoothing_benchmark",
    "workgroup::harness::smoothing::comparison::motion_comparison_benchmark",
    "workgroup::harness::smoothing::normal_jobs::split_normal_benchmark",
    "workgroup::harness::smoothing::normal_jobs::fan::indexed_fan_benchmark",
    "workgroup::harness::tests::priority::flat_ranked_benchmark",
    "gpu::spike_bench::faces::cross_tier_face_benchmark",
    "gpu::spike_bench::spike_workgroup_mesh_benchmark",
)


def run(*args, **environment):
    print("+", *args, flush=True)
    subprocess.run(args, cwd=ROOT, check=True, env={**os.environ, **environment},
                   timeout=3600)


def rust():
    run("cargo", "fmt", "--all", "--check")
    # These programs belong to temporary consumers outside this workspace.
    for path in sorted((ROOT / "tools/consumers").glob("*.rs")):
        run("rustfmt", "--edition", "2024", "--check", path)
    run("cargo", "test", "--locked", "--lib", "--no-default-features")
    for features in FEATURES:
        flags = (*RELEASE, *features)
        run("cargo", "clippy", *flags, "--all-targets", "--", "-D", "warnings")
        run("cargo", "doc", *flags, "--no-deps", "--lib", RUSTDOCFLAGS="-D warnings")
        run("cargo", "test", *flags, "--doc")
        run("cargo", "test", *flags, "--all-targets")
    check_workgroup_tests()


def harness(tests):
    return Counter({name: n for name, n in tests.items()
                    if name.startswith("workgroup::harness::")})


def check_workgroup_tests():
    """Guard the original 55 cases even if a module vanishes from both builds."""
    def cases(*features):
        return listed_tests("cargo", "test", *RELEASE, *features, "--lib", "--",
                            "--include-ignored")

    combined = harness(cases("--all-features"))
    if len(combined) < 55 or combined[EXPORT] != 1:
        raise RuntimeError(f"Incomplete workgroup suite ({len(combined)} tests)")
    for flags in [(), ("--no-default-features", "--features", "workgroup-gpu")]:
        standalone = harness(cases(*flags))
        if standalone != combined:
            raise RuntimeError(f"Workgroup tests {flags}: missing {combined - standalone}, "
                               f"extra {standalone - combined}")
    for flags in [("--no-default-features",), ("--no-default-features", "--features", "patch-gpu")]:
        unexpected = [name for name in cases(*flags) if name.startswith(
            ("workgroup::harness::", "gpu::spike_", "gpu::flat::", "gpu::nibe_link::"))]
        if unexpected:
            raise RuntimeError(f"Unexpected workgroup tests {flags}: {unexpected}")


def expected_flat():
    # Derive the inventory from kernel, consumer and example sources.
    names = {"flat_flip", "flat_flip_fault", "flat_query", "flat_measure", "nibe_link"}
    names.update("flat_" + p.stem for p in (ROOT / "shaders/kernels").glob("*.wesl"))
    names.update(p.stem for p in (ROOT / "tests/shaders").glob("flat_*.wesl"))
    names.update(
        p.stem for p in (ROOT / "examples/shaders").glob("*.wesl")
        if re.search(r"mopmesh::workgroup|package::junction_result", p.read_text(encoding="utf-8"))
    )
    return names


def shaders():
    # Export into fresh directories. A missing export must not be
    # hidden by a previous compiler run or a renamed test filter.
    with tempfile.TemporaryDirectory(prefix="mopmesh-wgsl-") as temp:
        flat = Path(temp) / "flat"
        functions = Path(temp) / "functions"
        run("cargo", "test", *RELEASE, "--no-default-features", "--features",
            "workgroup-gpu", "--lib", EXPORT, "--", "--exact", "--ignored",
            MOPMESH_WGSL_EXPORT=str(flat))
        run(*NIFFER, "check")
        run(*NIFFER, "export-wgsl", functions)
        tests = {p.name.removesuffix(".test.wesl")
                 for p in (ROOT / "tests/niffer").glob("*.test.wesl")}
        for directory, expected in [(flat, expected_flat()), (functions, tests)]:
            exports = sorted(directory.rglob("*.wgsl"))
            missing = expected - {p.stem for p in exports}
            if not exports or missing:
                raise RuntimeError(f"Missing WGSL in {directory}: {sorted(missing)}")
            for path in exports:
                # Tint requires the subgroup directive. The pinned Naga
                # enables it via device features and rejects the directive.
                # Adapt only the temporary Tint input, as Nibe does.
                if directory == flat and path.name.endswith("_subgroups.wgsl"):
                    path.write_bytes(b"enable subgroups;\n" + path.read_bytes())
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


def standalone_gpu(expected):
    # Exercise the standalone binary on hardware too. Exact names keep
    # benchmarks out without skipping any similarly named regression tests.
    standalone = ("cargo", "test", *RELEASE, "--lib", "--", "--include-ignored", "--exact",
                  *expected)
    if not expected or listed_tests(*standalone) != expected:
        raise RuntimeError("Default build cannot run the selected workgroup tests")
    run(*standalone)


def gpu():
    # Exercise the default adapter and print its name, type and backend.
    run("cargo", "run", *RELEASE, "--example", "summary")
    tests = ("cargo", "test", *RELEASE, "--all-features", "--all-targets",
             "--no-fail-fast", "--", "--include-ignored", "--exact")
    skips = [arg for name in MANUAL for arg in ("--skip", name)]
    selected = listed_tests(*tests, *skips)
    check_selection(listed_tests(*tests), selected)
    standalone_gpu(harness(selected))
    run(*tests, *skips)
    result = subprocess.run(
        [*NIFFER, "test"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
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
