#!/usr/bin/env python3
"""Read two opposite-order pairs of complete 3.6j strict Metal logs."""
import csv
import math
import statistics
import sys
from pathlib import Path

SCHEDULES = {
    "SEAM": "exact indexed aligned aligned_indexed weld".split(),
    "ADAPT": ("original automatic coarse drift fallback retry original_post unequal "
              "unequal_indexed insert collapse insert_post").split(),
}
COUNTS = "inserted collapsed post_collapsed before_post output_faces pieces directed_checks".split()
TIMES = ("wall discovery cleanup prepare search cuts split verify classify "
         "select index build check").split()


def read(path, kind, reverse):
    log = Path(path).read_text()
    if "test result: ok." not in log or "Metal" not in log:
        raise ValueError(f"incomplete Metal run in {path}")
    modes = SCHEDULES[kind]
    rounds = 21 if kind == "SEAM" else 12
    sizes = [1280, 2816] + ([3072, 3840] if kind == "SEAM" else [])
    rows = {}
    for line in log.splitlines():
        if not line.startswith(kind + ","):
            continue
        _, size, k, name, *data = line.split(",")
        size, k = int(size), int(k)
        key = (size, k, name)
        if key in rows:
            raise ValueError(f"duplicate {key}")
        if kind == "SEAM":
            split, status, pieces, checks, faces, wall, *stages = data
            limited = ((size == 3840 and name == "exact")
                       or (size > 2816 and name in ("aligned", "aligned_indexed")))
            expect = ("WorkLimit", "NoPair") if limited else ("Verified", "Valid")
            if (split, status) != expect or limited != (faces == pieces == checks == "0"):
                raise ValueError(f"unexpected result {key}")
            data = [0, 0, 0, faces, faces, pieces, checks, wall, 0, 0, *stages]
        counts = tuple(map(int, data[:len(COUNTS)]))
        times = tuple(map(float, data[len(COUNTS):]))
        if (len(times) != len(TIMES) or min(counts) < 0 or
                any(not math.isfinite(t) or t < 0 for t in times)):
            raise ValueError(f"bad measurement for {key}")
        rows[key] = counts, times

    expected = []
    for size in sizes:
        for k in range(1 + (rounds if size <= 2816 else 0)):
            order = modes
            if kind == "ADAPT" or k:
                shift = k if kind == "ADAPT" else k - 1
                order = modes[::-1] if reverse else modes
                shift %= len(order)
                order = order[shift:] + order[:shift]
            expected.extend((size, k, mode) for mode in order)
    if list(rows) != expected:
        raise ValueError(f"incomplete or out-of-order samples in {path}")
    return rows


def rims(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("RIM,"):
            _, size, name, count, shortest = line.split(",")
            key = (int(size), name)
            if key in result or int(count) < 4 or not 0 < float(shortest) < 1:
                raise ValueError(f"invalid rim for {key}")
            result[key] = int(count), float(shortest)
    return result


def summarize(kind, paths):
    runs = [read(p, kind, i == 1) for i, p in enumerate(paths)]
    lengths = {}
    if kind == "ADAPT":
        lengths = rims(paths[0])
        expected = {(n, m) for n in (1280, 2816) for m in SCHEDULES[kind]}
        if set(lengths) != expected or lengths != rims(paths[1]):
            raise ValueError("incomplete or inconsistent rim measurements")
        for n in (1280, 2816):
            if not (lengths[n, "collapse"] == lengths[n, "insert_post"] == lengths[n, "automatic"]):
                raise ValueError("cleanup paths produced different rim statistics")
    for size in (1280, 2816):
        for name in SCHEDULES[kind]:
            counts = runs[0][size, 0, name][0]
            if min(counts[-3:]) <= 0:
                raise ValueError(f"no geometry in {size} {name}")
            uneven = name.startswith("unequal") or name in ("insert", "collapse", "insert_post")
            a = size + ({1280: 64, 2816: 128}[size] if uneven else 0)
            for i, rows in enumerate(runs, 1):
                times = []
                for (f, k, m), (work, t) in rows.items():
                    if (f, m) != (size, name):
                        continue
                    if work != counts:
                        raise ValueError(f"changed work for {size} {k} {name}")
                    if k:
                        times.append(t)
                medians = [statistics.median(v) for v in zip(*times)]
                rim = lengths.get((size, name), ("", ""))
                yield [kind, i, a, size, name, len(times), *counts, *rim, *(f"{t:.3f}" for t in medians)]


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: boolean_seams.py seam1.log seam2.log adapt1.log adapt2.log")
    table = [*summarize("SEAM", sys.argv[1:3]), *summarize("ADAPT", sys.argv[3:5])]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["suite", "run", "input_a", "input_b", "schedule", "rounds",
                  *COUNTS, "rim_edges", "shortest_rim_edge", *(f"{t}_median_ms" for t in TIMES)])
    out.writerows(table)
