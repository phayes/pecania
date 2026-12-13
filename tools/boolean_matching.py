#!/usr/bin/env python3
"""Validate paired strict Metal runs of the early seam matcher and emit medians."""
import csv
import math
import statistics
import sys
from pathlib import Path

ROUNDS = 8
REGULAR = "exact late early tight".split()
CASES = {
    "regular": ((1280, 1280), REGULAR),
    "dense": ((2816, 2816), REGULAR),
    "uneven": ((2944, 2816), "exact early insert simplify".split()),
    "tapered": ((1280, 1280), "exact strict loose guarded".split()),
    "cavity": ((1292, 1280), "exact collision".split()),
}
STATUS = {
    "exact": "Off", "late": "Off", "tight": "Incomplete",
    "strict": "Distortion", "guarded": "Protected", "collision": "Contact",
}
COUNTS = ("input_a input_b candidates contacts paired short_collapses simplifications "
          "insertions vetoes changed_faces contact_checks exact_pieces exact_checks "
          "classified_pieces faces rim_edges").split()
METRICS = ["max_move", "volume"]
STAGES = ("wall prepare search match zip cuts split verify resolve classify "
          "select index cleanup repack build check").split()
PRODUCER = "match zip cuts split verify resolve".split()


def order(reverse, contact):
    for case, (_, modes) in CASES.items():
        if (case == "cavity") != contact:
            continue
        for k in range(ROUNDS + 1):
            names = modes[::-1] if reverse and k else modes
            start = (k - 1) % len(names) if k else 0
            yield from ((case, k, name) for name in names[start:] + names[:start])


def parse(path, reverse, contact=False):
    log = Path(path).read_text()
    metal = any("Adapter " in line and line.endswith(" Metal") for line in log.splitlines())
    if "test result: ok." not in log or "FAILED" in log or not metal:
        raise ValueError(f"missing successful Metal run in {path}")
    result = {}
    for line in log.splitlines():
        if not line.startswith("MATCH,"):
            continue
        _, case, k, name, status, *fields = line.split(",")
        key = case, int(k), name
        if (len(fields) != len(COUNTS + METRICS + STAGES)
                or status != STATUS.get(name, "Matched") or key in result):
            raise ValueError(f"unexpected attempt {key}")
        counts = list(map(int, fields[:len(COUNTS)]))
        values = list(map(float, fields[len(COUNTS):]))
        if min(counts) < 0 or any(v < 0 or not math.isfinite(v) for v in values):
            raise ValueError(f"invalid value {key}")
        times = dict(zip(STAGES, values[len(METRICS):]))
        if min(times[s] for s in ("wall", "prepare", "search", "classify", "check")) <= 0:
            raise ValueError(f"missing required stage {key}")
        for stage in ("match", "zip", "resolve", "cleanup", "repack"):
            expected = (name == "late") if stage in ("cleanup", "repack") else (status != "Off")
            if (times[stage] > 0) != expected:
                raise ValueError(f"unexpected {stage} timing {key}")
        times["producer"] = sum(times[s] for s in PRODUCER)
        result[key] = (counts + values[:len(METRICS)], times)
    if list(result) != list(order(reverse, contact)):
        raise ValueError(f"missing or misordered samples in {path}")
    return result


def check(case, name, metrics, baseline):
    w = dict(zip(COUNTS + METRICS, metrics))
    status = STATUS.get(name, "Matched")
    if tuple(metrics[:2]) != CASES[case][0] or min(w["volume"], w["faces"], w["classified_pieces"]) <= 0:
        raise ValueError(f"missing geometry {case} {name}")
    if status == "Off":
        if any(metrics[2:11]) or w["max_move"]:
            raise ValueError(f"spurious matching work {case} {name}")
    elif not 0 < w["contacts"] <= w["candidates"]:
        raise ValueError(f"unaccounted contacts {case} {name}")
    if (w["vetoes"] > 0) != (name == "guarded"):
        raise ValueError(f"unexpected attribute vetoes {case} {name}")
    if name == "collision" and min(w["changed_faces"], w["contact_checks"]) <= 0:
        raise ValueError("missing late contact rejection")
    if status == "Matched":
        retired = w["short_collapses"] + w["simplifications"]
        inserted = w["insertions"]
        if (w["exact_pieces"] or w["exact_checks"]
                or min(w["paired"], w["contact_checks"], w["changed_faces"], w["max_move"]) <= 0
                or w["max_move"] > 0.10000001
                or sum(metrics[:2]) + 2 * (inserted - retired) != w["classified_pieces"]):
            raise ValueError(f"bad match {case} {name}")
        if case == "uneven":
            edits = (w["short_collapses"], w["simplifications"], inserted)
            expected = {"early": (64, 0, 0), "insert": (0, 0, 64), "simplify": (0, 64, 0)}
            if edits != expected[name]:
                raise ValueError(f"incorrect sample reconciliation {case} {name}")
        if case != "tapered" and w["rim_edges"] != w["paired"] + inserted:
            raise ValueError(f"incorrect seam size {case} {name}")
    else:
        if (min(metrics[11:13]) <= 0 or metrics[11:14] != baseline[11:14]
                or w["classified_pieces"] != w["exact_pieces"]):
            raise ValueError(f"incorrect exact work {case} {name}")
        if name != "late" and (metrics[14:16] != baseline[14:16] or metrics[-1] != baseline[-1]):
            raise ValueError(f"changed fallback result {case} {name}")
    if case not in ("tapered", "cavity") and (w["volume"] != 11.537109375 or w["rim_edges"] <= 0):
        raise ValueError(f"changed planar pocket {case} {name}")
    if name == "loose" and not 0 < abs(w["volume"] - baseline[-1]) < 0.001:
        raise ValueError("unexpected drift on tapered pocket")


def summarize(paths):
    runs = [parse(paths[i], bool(i)) | parse(paths[i+2], bool(i), True) for i in range(2)]
    for case, (_, names) in CASES.items():
        baseline = runs[0][case, 0, "exact"][0]
        for name in names:
            reference = runs[0][case, 0, name][0]
            check(case, name, reference, baseline)
            for i, samples in enumerate(runs, 1):
                timings, deltas = [], []
                for k in range(ROUNDS + 1):
                    metrics, times = samples[case, k, name]
                    if metrics != reference:
                        raise ValueError(f"inconsistent counters on {case} {name}, run {i}, round {k}")
                    if k:
                        timings.append(times.values())
                        deltas.append(times["wall"] - samples[case, k, "exact"][1]["wall"])
                quartiles = statistics.quantiles(deltas, n=4, method="inclusive")
                medians = [statistics.median(v) for v in zip(*timings)]
                yield [case, name, i, ROUNDS, STATUS.get(name, "Matched"), *reference,
                       *(f"{t:.3f}" for t in medians + quartiles)]


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: boolean_matching.py forward.log reverse.log cavity.log cavity-reverse.log")
    table = list(summarize(sys.argv[1:]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["case", "mode", "run", "rounds", "status", *COUNTS, *METRICS,
                  *(f"{s}_median_ms" for s in STAGES + ["producer"]),
                  "wall_minus_exact_q1_ms", "wall_minus_exact_median_ms", "wall_minus_exact_q3_ms"])
    out.writerows(table)
