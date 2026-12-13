#!/usr/bin/env python3
"""Validate both shared-verification sweeps and emit per-order batch medians."""
import csv
import math
import statistics
import sys
from pathlib import Path

MODES = ("local", "mixed", "shared")
FIELDS = "face_capacity candidates cut_pairs checks pieces output_faces input_vertices".split()
STAGES = ("wall search match zip cuts split verify resolve classify select_index_build check "
          "filter filtered_cuts filtered_split merge filtered_verify commit first_verify second_verify").split()


def cases(reverse):
    main, sweep = [], []
    for size in [1, 4, 16]:
        for case in "full quarter half partial retry varied collision".split():
            if size == 1 and case not in {"full", "partial", "retry"}:
                continue
            main.append((4, case, size))
        main.append((8, "partial", size))
    for size in [4, 8, 12, 16, 24, 32]:
        sweep.append((4, "one_retry", size))
        if size not in (4, 16):
            sweep.extend([(4, "partial", size), (4, "varied", size)])
    for matrix in [main, sweep]:
        for n, case, size in (reversed(matrix) if reverse else matrix):
            yield n, case, size, "fresh"
            if n == 4 and size == 16 and case in {"full", "partial", "varied", "one_retry", "collision"}:
                yield n, case, size, "reuse"


def collect(path, reverse):
    log = Path(path).read_text()
    if "test result: ok." not in log or "FAILED" in log:
        raise ValueError(f"unsuccessful run in {path}")
    lines = [s.split(",")[1:] for s in log.splitlines() if s.startswith("SHARED,")]
    matrix = list(cases(reverse))
    repeats, remainder = divmod(len(lines), len(MODES) * len(matrix))
    if remainder or not repeats or repeats % len(MODES):
        raise ValueError(f"incomplete or unbalanced run in {path}")
    records = iter(lines)
    results = {}
    for key in matrix:
        counters = {}
        times = {m: [] for m in MODES}
        for k in range(1, repeats + 1):
            order = MODES[::-1] if reverse else MODES
            for j in range(len(order)):
                mode = order[(j + k) % len(order)]
                row = next(records)
                if len(row) != 6 + len(FIELDS) + len(STAGES) or row[:6] != list(map(str, (*key, mode, k))):
                    raise ValueError(f"wrong row or order in {path}: {row}")
                fields = list(map(int, row[6:-len(STAGES)]))
                if counters.setdefault(mode, fields) != fields:
                    raise ValueError(f"unstable counters in {path}: {row}")
                t = list(map(float, row[-len(STAGES):]))
                if not all(math.isfinite(v) and v >= 0 for v in t) or not t[0]:
                    raise ValueError(f"invalid timing in {path}: {row}")
                if abs(t[6] - t[-2] - t[-1]) > 0.00002 or t[4]+0.00002 < t[12] or t[5]+0.00002 < t[13]:
                    raise ValueError(f"invalid stage subsets in {path}: {row}")
                times[mode].append(t)
        # Early exits can change the check count of the collision witness.
        for mode, fields in counters.items():
            if fields[:2] != counters["local"][:2] or fields[-1] != counters["local"][-1]:
                raise ValueError(f"different inputs for {key}")
            if mode == "shared" and comparable(key, fields) != comparable(key, counters["mixed"]):
                raise ValueError(f"different schedules changed the result for {key}")
            per_job = {"local": 0, "mixed": 504*1024 + 2160*fields[0], "shared": 8*1024 + 4*64}
            medians = [f"{statistics.median(v):.5f}" for v in zip(*times[mode])]
            results[key, mode] = (repeats, fields, per_job[mode] * key[2], medians)
    return results


def comparable(key, fields):
    return fields[:3] + fields[4:] if key[1] == "collision" else fields


def main(forward, reverse):
    a = collect(forward, False)
    b = collect(reverse, True)
    output = []
    for (key, mode), (count, fields, _, _) in a.items():
        for order, data in [("forward", a), ("reverse", b)]:
            samples, values, payload, medians = data[key, mode]
            if count != samples or comparable(key, fields) != comparable(key, values):
                raise ValueError(f"runs differ for {key} {mode}")
            output.append([*key, mode, order, samples, *values, payload, *medians])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["n", "case", "jobs", "allocation", "mode", "order", "samples",
                     *FIELDS, "extra_payload_bytes", *(s + "_median_ms" for s in STAGES)])
    writer.writerows(output)


if __name__ == "__main__":
    main(*sys.argv[1:])
