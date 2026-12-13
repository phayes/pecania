#!/usr/bin/env python3
"""Check two complete, opposite-order 3.6l Metal logs and emit medians."""
import csv
import math
import statistics
import sys
from pathlib import Path

ROUNDS = 8
MAIN = "exact trace angle short planar combined guarded post".split()
CASES = {
    "regular": ((1280, 1280), MAIN),
    "dense": ((2816, 2816), MAIN),
    "uneven": ((2944, 2816), "exact short combined guarded".split()),
    "near": ((1280, 1280), "exact short combined guarded".split()),
    "bent": ((2816, 2816), "exact planar angle combined".split()),
}
COUNTS = ("input_a input_b pieces checks faces post_collapses attempted "
          "short_collapses simplifications "
          "geometry_rejections attribute_rejections conflicts locked "
          "rim_edges small_edges").split()
QUALITY = "min_edge min_quality min_rim_edge max_move volume".split()
STAGES = ("wall cpu_post prepare search cuts split verify classify select "
          "index cleanup repack build check").split()


def expected_order(reverse):
    for case, (_, modes) in CASES.items():
        yield from ((case, 0, m) for m in modes)
        order = modes[::-1] if reverse else modes
        for k in range(1, ROUNDS + 1):
            offset = (k - 1) % len(order)
            yield from ((case, k, m) for m in order[offset:] + order[:offset])


def metal_log(path):
    log = Path(path).read_text()
    if "test result: ok." not in log or "test result: FAILED" in log or " Metal" not in log:
        raise ValueError(f"incomplete Metal run in {path}")
    return log.splitlines()


def read(path, reverse):
    results = {}
    for line in metal_log(path):
        if not line.startswith("CLEAN,"):
            continue
        _, case, k, mode, *fields = line.split(",")
        key = (case, int(k), mode)
        if key in results or len(fields) != len(COUNTS + QUALITY + STAGES):
            raise ValueError(f"duplicate or malformed sample {key}")
        counts = list(map(int, fields[:len(COUNTS)]))
        values = list(map(float, fields[len(COUNTS):]))
        if min(counts) < 0 or any(t < 0 or not math.isfinite(t) for t in values):
            raise ValueError(f"invalid value for {key}")
        results[key] = (counts + values[:len(QUALITY)], values[len(QUALITY):])
    if list(results) != list(expected_order(reverse)):
        raise ValueError(f"missing or reordered sample in {path}")
    return results


def check(case, mode, geometry, exact):
    work = dict(zip(COUNTS + QUALITY, geometry))
    baseline = dict(zip(COUNTS + QUALITY, exact))
    if tuple(geometry[:2]) != CASES[case][0] or geometry[:4] != exact[:4]:
        raise ValueError(f"changed upstream work on {case} {mode}")
    if min(work[k] for k in ("pieces", "checks", "faces", "min_edge", "min_quality", "volume")) <= 0:
        raise ValueError(f"missing output on {case} {mode}")
    if work["min_quality"] > 1.000001:
        raise ValueError(f"invalid quality on {case} {mode}")
    if case in ("regular", "dense", "uneven"):
        if work["volume"] != 11.537109375 or min(work["rim_edges"], work["min_rim_edge"]) <= 0:
            raise ValueError(f"changed pocket on {case} {mode}")
    elif work["rim_edges"] or work["min_rim_edge"]:
        raise ValueError(f"unexpected planar audit on {case} {mode}")
    if mode == "trace" and geometry != exact:
        raise ValueError(f"trace changed geometry on {case}")
    accepted = sum(work[k] for k in ("short_collapses",
                                     "simplifications"))
    rejected = sum(work[k] for k in ("geometry_rejections", "attribute_rejections", "conflicts"))
    if work["attempted"] != accepted + rejected or (accepted > 0) != (work["max_move"] > 0):
        raise ValueError(f"unaccounted edit on {case} {mode}")
    if mode in ("exact", "post") and work["attempted"]:
        raise ValueError(f"unexpected in-pipeline edit on {case} {mode}")
    if mode != "guarded" and work["attribute_rejections"]:
        raise ValueError(f"unexpected attribute veto on {case} {mode}")
    if (mode == "post") != (work["post_collapses"] > 0):
        raise ValueError(f"incorrect postprocessing on {case} {mode}")
    removed = baseline["faces"] - work["faces"]
    contractions = work["post_collapses"] + work["short_collapses"] + work["simplifications"]
    if removed != 2 * contractions:
        raise ValueError(f"incorrect face count on {case} {mode}")


def summarize(paths):
    runs = [read(path, i == 1) for i, path in enumerate(paths)]
    for case, (_, modes) in CASES.items():
        for mode in modes:
            reference = runs[0][case, 0, mode][0]
            check(case, mode, reference, runs[0][case, 0, "exact"][0])
            for i, rows in enumerate(runs, 1):
                times, deltas = [], []
                for k in range(ROUNDS + 1):
                    geometry, sample = rows[case, k, mode]
                    if geometry != reference:
                        raise ValueError(f"changed result on {case} {mode} run {i} round {k}")
                    if not k:
                        continue
                    t = dict(zip(STAGES, sample))
                    enabled = mode not in ("exact", "post")
                    if (min(t["wall"], t["verify"], t["build"], t["check"]) <= 0
                            or any((t[s] > 0) != enabled for s in ("cleanup", "repack"))
                            or (t["cpu_post"] > 0) != (mode == "post")):
                        raise ValueError(f"missing or unexpected stage on {case} {mode}")
                    times.append(sample + [t["cleanup"] + t["repack"]])
                    deltas.append(sample[0] - rows[case, k, "exact"][1][0])
                medians = [statistics.median(v) for v in zip(*times)]
                q1, q2, q3 = statistics.quantiles(deltas, n=4, method="inclusive")
                yield [case, mode, i, ROUNDS, *reference,
                       *(f"{t:.3f}" for t in [*medians, q1, q2, q3])]

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: boolean_cleanup.py forward.log reverse.log")
    table = list(summarize(sys.argv[1:]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["case", "mode", "run", "rounds", *COUNTS, *QUALITY,
                  *(f"{name}_median_ms" for name in STAGES + ["edit_total"]),
                  "wall_minus_exact_q1_ms", "wall_minus_exact_median_ms", "wall_minus_exact_q3_ms"])
    out.writerows(table)
