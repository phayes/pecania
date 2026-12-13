#!/usr/bin/env python3
"""Check opposite-order 3.6m runs and summarize per-order medians."""
import csv
import math
import statistics
import sys
from pathlib import Path

MODES = "exact single direct wide loops strip curve zipper".split()
CASES = "regular dense missing sparse mid three uneven both short offset curved nearby dual".split()
FIELDS = ("status input_faces rounds paired inserted collapsed seam_checks fallback_checks "
          "max_move shortest_edge min_quality faces volume").split()
STAGES = "wall match zip cuts split verify check".split()


def collect(path, reverse, baseline):
    log = Path(path).read_text()
    if "test result: ok." not in log or "FAILED" in log:
        raise ValueError(f"unsuccessful run in {path}")
    rows = [line.split(",")[1:] for line in log.splitlines() if line.startswith("WHOLE,")]
    samples, remainder = divmod(len(rows), len(CASES) * len(MODES))
    if remainder or samples < 3:
        raise ValueError(f"incomplete run in {path}")
    stream = iter(rows)
    for case in CASES:
        values = {m: [] for m in MODES}
        for k in range(samples):
            order = MODES if k == 0 or not reverse else MODES[::-1]
            for j in range(len(order)):
                mode = order[(j + max(0, k - 1)) % len(order)]
                row = next(stream)
                if row[:3] != [case, str(k), mode] or len(row) != 3 + len(FIELDS) + len(STAGES):
                    raise ValueError(f"bad row or order in {path}: {row}")
                fields = row[3:-len(STAGES)]
                if baseline.setdefault((case, mode), fields) != fields:
                    raise ValueError(f"changed result in {path}: {row}")
                timing = list(map(float, row[-len(STAGES):]))
                if not all(math.isfinite(t) and t >= 0 for t in timing) or not timing[0]:
                    raise ValueError(f"invalid timing in {path}: {row}")
                if k:
                    values[mode].append(timing)
        for mode in MODES:
            medians = [f"{statistics.median(v):.4f}" for v in zip(*values[mode])]
            yield [case, mode, "reverse" if reverse else "forward", samples - 1,
                   *baseline[case, mode], *medians]


def main(forward, reverse):
    baseline = {}
    a = list(collect(forward, False, baseline))
    b = list(collect(reverse, True, baseline))
    if a[0][3] != b[0][3]:
        raise ValueError("different repetition counts")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "mode", "order", "samples", *FIELDS,
                     *(s + "_median_ms" for s in STAGES)])
    for left, right in zip(a, b):
        writer.writerows([left, right])


if __name__ == "__main__":
    main(*sys.argv[1:])
