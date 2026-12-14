"""Repeat the f32 controls from docs/boolean_boolmesh_study.md."""

import csv
import hashlib
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
CHECKOUT = ROOT.parent / "boolmesh"
REVISION = "951372ea556fd5418e7087dc6f728cb3f4bb4768"
FIXTURE = "bunny-teapot-x"
INPUTS = {
    "a.off": "fc6367f6b604a5d7cba0546034c708442871594f02544ae91b085264d0bcb230",
    "b.off": "87778c0917c0b6a99859d8776b2226cb459dfe33d23b7ef8773010b66a7d3dd8",
}
WORKERS = [0, 1, 2, 4, 6, 8, 10]  # Zero selects the serial build.
COLUMNS = ["prepare_ms", "difference_ms", "four_ms"]


def main():
    def git(*args):
        return subprocess.check_output(["git", "-C", CHECKOUT, *args], text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain"):
        raise SystemExit(f"Use a clean {CHECKOUT} at {REVISION}")
    subprocess.run(["rustc", "--version"], check=True)
    work = Path(tempfile.mkdtemp(prefix="boolmesh-f32-"))
    print("Samples and exports in", work, flush=True)
    source = work / "original"
    env = dict(os.environ, MOPMESH_BOOLEAN_EXPORTS=str(source),
               MOPMESH_EXPORT_CASE=FIXTURE, MOPMESH_EXPORT_ENGINE="boolmesh")
    test = ["cargo", "test", "--locked", "--release", "--features", "workgroup-bench",
            "--test", "flat_cuts", "--", "--ignored", "--nocapture", "--test-threads=1"]
    subprocess.run(test + ["exports::prepared_inputs"], cwd=ROOT, env=env, check=True)
    for name, digest in INPUTS.items():
        if hashlib.sha256((source / FIXTURE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected placed input {name}")

    target = ROOT / "target/boolmesh"
    for program, flags in [("serial", []), ("parallel", ["--features", "rayon"])]:
        subprocess.run(["cargo", "build", "--locked", "--release", "--manifest-path",
                        Path(__file__).with_name("Cargo.toml").resolve(), "--target-dir",
                        target, *flags], cwd=ROOT, check=True)
        shutil.copy2(target / "release/boolmesh-control", work / program)

    samples = {n: [] for n in WORKERS}
    reference = work / "0-0" / FIXTURE
    for block, order in enumerate([WORKERS, WORKERS[::-1]]):
        for n in order:
            trial = work / f"{block}-{n}"
            shutil.copytree(source, trial)
            exe = work / ("parallel" if n else "serial")
            path = trial / "times.csv"
            with path.open("w") as out:
                subprocess.run([exe, trial / FIXTURE], check=True, stdout=out,
                               env=dict(os.environ, RAYON_NUM_THREADS=str(n)))
            with path.open() as data:
                rows = list(csv.DictReader(data))
            if [int(r["sample"]) for r in rows] != list(range(1, 22)):
                raise ValueError(f"Incomplete sample block in {path}")
            for op in ["difference", "reverse", "intersection", "union"]:
                name = f"boolmesh-{op}.off"
                if (trial / FIXTURE / name).read_bytes() != (reference / name).read_bytes():
                    raise ValueError(f"Different {name} in {trial}")
            samples[n].extend(rows)

    env["MOPMESH_BOOLEAN_EXPORTS"] = str(reference.parent)
    audit = subprocess.check_output(test + ["exports::native_outputs"], cwd=ROOT, env=env, text=True)
    print(audit)
    if "NATIVE_TOTAL,1,4,4" not in audit.splitlines():
        raise ValueError("The native audit did not check all four results")
    print("workers", *COLUMNS)
    for n, rows in samples.items():
        stats = []
        for column in COLUMNS:
            times = [float(r[column]) for r in rows]
            if not all(math.isfinite(x) and x > 0 for x in times):
                raise ValueError(f"Invalid timing for {n} workers in {column}")
            stats.append(f"{median(times):.3f} ({min(times):.3f}–{max(times):.3f})")
        print(n or "serial", *stats)


if __name__ == "__main__":
    main()
