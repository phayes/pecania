#!/usr/bin/env python3
"""Summarize successful verification and mixed-seam benchmark logs."""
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


def seam_rows(path, reverse, retry):
    """Audit the four verifier schedules on either mixed seams or retries."""
    log = path.read_text()
    if "test result: ok." not in log:
        raise ValueError(f"incomplete benchmark {path}")
    rows = defaultdict(list)
    for line in log.splitlines():
        if line.startswith("LOOPS,"):
            _, case, n, mode, pieces, checks, verify, wall = line.split(",")
            fallback = "0"
        elif line.startswith("RETRY,"):
            _, n, mode, checks, fallback, verify, wall = line.split(",")
            case, pieces = "retry", ""
        else:
            continue
        if any(not math.isfinite(float(t)) or float(t) <= 0 for t in (verify, wall)):
            raise ValueError(f"invalid time {line}")
        rows[case].append((int(n), mode, (pieces, int(checks), int(fallback)),
                           float(verify), float(wall)))
    if set(rows) != ({"retry"} if retry else {"8", "16"}):
        raise ValueError(f"missing or unexpected cases in {path}")
    # Old logs called the two-sided scan default, and the new one once.
    modes = (["directed", "bvh", "default", "bvh_once"] if any(
        samples[0][1] == "directed" for samples in rows.values()
    ) else ["default", "bvh", "once", "bvh_once"])
    for case, samples in rows.items():
        count = max(row[0] for row in samples)
        order = modes[::-1] if reverse else modes
        expected = [(0, m) for m in modes]
        for n in range(1, count + 1):
            expected.extend((n, m) for m in order)
            order = order[1:] + order[:1]
        if count < 1 or [(n, m) for n, m, *_ in samples] != expected:
            raise ValueError(f"incomplete or misordered {case} in {path}")
        for mode in modes:
            group = [row for row in samples if row[1] == mode]
            pieces, checks, fallback = group[0][2]
            # A rejected proposal can stop at a different comparison count.
            if (checks <= 0 or retry != (fallback > 0)
                    or any(row[2] != group[0][2] for row in group)
                    or fallback != samples[0][2][2]
                    or (case != "retry" and group[0][2] != samples[0][2])):
                raise ValueError(f"work changed in {case} {mode}")
            yield [case, mode, count, pieces, checks, fallback,
                   *(f"{statistics.median(row[i] for row in group[1:]):.3f}" for i in (3, 4))]


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit("usage: python3 tools/boolean_verification.py [--work | --seams] log ...")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if sys.argv[1] == "--seams":
        if len(sys.argv) != 6:
            sys.exit("expected loops.log reverse-loops.log retry.log reverse-retry.log")
        writer.writerow(["run", "case", "mode", "trials", "pieces", "proposal_checks",
                         "fallback_checks", "verify_median_ms", "wall_median_ms"])
        work = {}
        for i, name in enumerate(sys.argv[2:]):
            for result in seam_rows(Path(name), i % 2, i >= 2):
                key = tuple(result[:2])
                if work.setdefault(key, result[2:6]) != result[2:6]:
                    raise ValueError(f"inconsistent runs for {key}")
                writer.writerow([i % 2 + 1, *result])
        sys.exit(0)
    if sys.argv[1] == "--work":
        writer.writerow(WORK)
        writer.writerows(work_rows(map(Path, sys.argv[2:])))
        sys.exit(0)
    writer.writerow(["run", "case", "mode", "trials", *COUNTS, "reserved_bytes",
                     "wall_median_ms", "wall_p95_ms", *(k + "_median_ms" for k in TIMES[1:])])
    for run, filename in enumerate(sys.argv[1:], 1):
        for result in read_run(Path(filename)):
            writer.writerow([run, *result])
