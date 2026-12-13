#!/usr/bin/env python3
"""Summarize successful verification::profile logs, one complete run per file."""
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

TIMES = "wall prepare rebase search cuts split verify classify select index build check".split()
COUNTS = ["jobs", "pieces", "checks", "faces"]


# Warmups replay each directed pair on the CPU. Keep each job distinct,
# even in the mixed batch. The two lane distributions use the same boxes.
WORK = ("case job rows original_rows pieces visits checks contacts eligible "
        "max_visits_face64 max_visits_early256 max_checks_face64 max_checks_early256 "
        "workload_reserved_bytes").split()


def workload(case):
    return case.rsplit("_", 1)[0] if case.startswith("Chains_") else case


def work_rows(paths):
    data = {}
    peaks = {}
    for path in paths:
        log = path.read_text()
        if "test result: ok." not in log:
            raise ValueError(f"incomplete benchmark {path}")
        for line in log.splitlines():
            if line.startswith("ALLOCATION,0,"):
                _, _, _, name, size = line.split(",")
                if peaks.setdefault(name, int(size)) != int(size):
                    raise ValueError(f"inconsistent allocation for {name}")
            if not line.startswith("WORK,0,"):
                continue
            _, _, _, case, *fields = line.split(",")
            row = [case, *map(int, fields)]
            key = tuple(row[:2])
            if len(row) + 1 != len(WORK) or data.setdefault(key, row) != row:
                raise ValueError(f"inconsistent work for {key}")
    if not data:
        raise ValueError("no WORK rows")
    return [[*row, peaks[workload(row[0])]] for row in sorted(data.values())]


def read_run(path):
    records = {}
    allocations = {}
    header = None
    complete = False
    for line in path.read_text().splitlines():
        if line.startswith("FIELDS,"):
            header = line.split(",")[1:]
        elif line.startswith("TIMING,"):
            row = dict(zip(header, line.split(",")[1:], strict=True))
            key = int(row["round"]), row["mode"], row["case"]
            if key in records:
                raise ValueError(f"duplicate timing {key}")
            records[key] = {name: int(row[name]) for name in COUNTS}
            for name in TIMES:
                ms = float(row[name])
                if not math.isfinite(ms) or ms < 0:
                    raise ValueError(f"invalid {name} timing at {key}")
                records[key][name] = ms
        elif line.startswith("ALLOCATION,0,"):
            _, _, mode, case, size = line.split(",")
            allocations[mode, case] = int(size)
        elif line.startswith("test result: ok."):
            complete = True
    if not complete or not records:
        raise ValueError(f"incomplete benchmark {path}")

    modes = sorted({mode for _, mode, _ in records})
    cases = sorted({case for _, _, case in records})
    count = max(index for index, _, _ in records)
    if count < 1 or len(records) != (count + 1) * len(cases) * len(modes):
        raise ValueError(f"missing round, mode or case in {path}")
    # Counts must agree on each case (batch totals) before combining chain steps.
    for case in cases:
        expected = records[0, modes[0], case]
        for mode in modes:
            for index in range(count + 1):
                row = records[index, mode, case]
                if any(row[k] != expected[k] for k in COUNTS):
                    raise ValueError(f"counts changed for {index} {mode} {case}")

    grouped = defaultdict(list)
    for case in cases:
        key = workload(case)
        grouped[key].append(case)
    for name, steps in grouped.items():
        if name.startswith("Chains_") and steps != [f"{name}_{i}" for i in range(1, 10)]:
            raise ValueError(f"missing step in {name}")
        for mode in modes:
            # Sum within each measured round before computing the quantiles.
            def totals(field):
                return sorted(sum(records[n, mode, step][field] for step in steps)
                              for n in range(1, count + 1))

            wall = totals("wall")
            yield [
                name, mode, count, *(totals(field)[0] for field in COUNTS),
                allocations.get((mode, name), ""),
                f"{statistics.median(wall):.3f}", f"{wall[math.ceil(0.95 * count) - 1]:.3f}",
                *(f"{statistics.median(totals(field)):.3f}" for field in TIMES[1:])
            ]


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit("usage: python3 tools/boolean_verification.py [--work] run1.log [run2.log ...]")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if sys.argv[1] == "--work":
        writer.writerow(WORK)
        writer.writerows(work_rows(map(Path, sys.argv[2:])))
        sys.exit(0)
    writer.writerow(["run", "case", "mode", "trials", *COUNTS, "reserved_bytes",
                     "wall_median_ms", "wall_p95_ms", *(k + "_median_ms" for k in TIMES[1:])])
    for run, filename in enumerate(sys.argv[1:], 1):
        for result in read_run(Path(filename)):
            writer.writerow([run, *result])
