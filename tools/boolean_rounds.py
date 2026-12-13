#!/usr/bin/env python3
"""Audit two opposite-order runs of the 3.6l seam experiments."""
import csv
import math
import statistics
import sys
from pathlib import Path

REPEATS = 5
MODES = "exact single direct rounds loops".split()
CASES = {
    "regular": (1280, 1280),
    "dense": (2816, 2816),
    "one": (1344, 1280),
    "three": (1328, 1280),
    "bent": (1328, 1280),
    "seven": (3040, 2816),
    "limit": (1408, 1280),
    "dual": (1152, 1164),
    "dual_dense": (2816, 2828),
    "curved": (1280, 1280),
}
FIELDS = ("status input_a input_b candidates contacts paired inserted changed_faces "
          "seam_checks residual_pairs residual_cuts residual_split combined_checks "
          "fallback_checks pieces faces max_move volume").split()
STAGES = ("wall prepare search match zip cuts split verify resolve classify "
          "select index build check").split()
PRODUCER = "match zip cuts split verify resolve".split()


def order(reverse):
    for case in CASES:
        for k in range(REPEATS + 1):
            names = MODES[::-1] if reverse and k else MODES
            first = k - 1 if k else 0
            yield from ((case, k, name) for name in names[first:] + names[:first])


def metal_log(path):
    log = Path(path).read_text()
    adapters = [line.split("Adapter ")[-1] for line in log.splitlines() if "Adapter " in line]
    if ("test result: ok." not in log or "FAILED" in log or len(adapters) != 1
            or not adapters[0].endswith(" Metal")):
        raise ValueError(f"expected one successful Metal profile in {path}")
    return adapters[0], log.splitlines()


def parse(path, reverse):
    device, lines = metal_log(path)
    samples = {}
    for line in lines:
        if not line.startswith("ROUNDS,"):
            continue
        _, case, k, mode, *fields = line.split(",")
        key = case, int(k), mode
        if key in samples or len(fields) != len(FIELDS + STAGES):
            raise ValueError(f"invalid sample {key}")
        stats = {}
        for name, value in zip(FIELDS, fields):
            if name in ("status", "residual_cuts", "residual_split"):
                stats[name] = value
            else:
                x = float(value) if name in ("max_move", "volume") else int(value)
                if not math.isfinite(x) or x < 0:
                    raise ValueError(f"bad {name} for {key}")
                stats[name] = x
        times = dict(zip(STAGES, map(float, fields[len(FIELDS):])))
        for stage, t in times.items():
            present = mode != "exact" or stage not in ("match", "zip", "resolve")
            if not math.isfinite(t) or t < 0 or (t > 0) != present:
                raise ValueError(f"unexpected {stage} timing for {key}")
        times["producer"] = sum(times[s] for s in PRODUCER)
        samples[key] = stats, times
    if list(samples) != list(order(reverse)):
        raise ValueError(f"missing or misordered samples in {path}")
    return device, samples


def check(case, mode, row, exact):
    def require(condition, reason):
        if not condition:
            raise ValueError(f"{case} {mode} {reason}")

    a, b = CASES[case]
    require((row["input_a"], row["input_b"]) == (a, b), "wrong input")
    require(min(row["faces"], row["pieces"], row["volume"]) > 0, "missing geometry")
    require(abs(row["volume"] - exact["volume"]) < 1e-6, "changed volume")
    dual = case.startswith("dual")
    if case != "curved":
        require(row["volume"] == (11.490234375 if dual else 11.537109375), "wrong volume")
    long_chain = case in ("three", "bent", "seven")
    if mode == "exact":
        status = "Exact"
    elif dual:
        status = "Mixed" if mode == "loops" else "Incomplete"
    elif case == "limit" or (long_chain and mode in ("single", "loops")):
        status = "Distortion"
    else:
        status = "Matched"
    require(row["status"] == status, "unexpected verdict")
    if mode == "exact":
        require(not any(row[f] for f in FIELDS[3:9] + ["max_move"]), "unexpected matching")
    else:
        require(0 < row["contacts"] <= row["candidates"] and row["paired"] >= 3, "bad search")
        require(0 < row["max_move"] <= 0.1, "travel exceeded")
    if status == "Mixed":
        require(row["residual_cuts"] == "Intersections" and row["residual_split"] == "Verified",
                "missing combined verification")
        require(0 < row["residual_pairs"] < row["candidates"] and row["combined_checks"] > 0,
                "missing residual work")
        require(a + b < row["pieces"] < exact["pieces"], "bad mixed piece count")
    else:
        require(row["residual_cuts"] == ("Resource" if mode == "loops" else "Off")
                and row["residual_split"] == "NoPair" and not row["residual_pairs"]
                and not row["combined_checks"], "unexpected residual work")
    if status == "Matched":
        n = {"one": 32, "three": 24, "bent": 24, "seven": 112}.get(case, 0)
        require(row["inserted"] == n and row["pieces"] == a + b + 2 * n, "wrong splits")
        require(row["seam_checks"] > 0, "missing seam checks")
    else:
        require(row["seam_checks"] == 0, "wrong seam checks")
    if status in ("Matched", "Mixed"):
        require(row["fallback_checks"] == 0 and row["changed_faces"] > 0, "wrong fallback")
    else:
        require(row["fallback_checks"] > 0 and all(row[k] == exact[k] for k in
                ("fallback_checks", "pieces", "faces", "volume")), "changed exact fallback")


def summarize(paths):
    (first, forward), (second, reverse) = [parse(p, bool(i)) for i, p in enumerate(paths)]
    if first != second:
        raise ValueError("different adapters")
    for case in CASES:
        for mode in MODES:
            row = forward[case, 0, mode][0]
            check(case, mode, row, forward[case, 0, "exact"][0])
            for run, samples in enumerate((forward, reverse), 1):
                times, paired = [], {m: [] for m in ("exact", "single", "direct")}
                for k in range(REPEATS + 1):
                    stats, t = samples[case, k, mode]
                    if stats != row:
                        raise ValueError(f"inconsistent counters {case} {mode} run {run} round {k}")
                    if k == 0:
                        continue
                    times.append(t.values())
                    for baseline, values in paired.items():
                        values.append(t["wall"] - samples[case, k, baseline][1]["wall"])
                medians = [statistics.median(v) for v in zip(*times)]
                deltas = [v for series in paired.values()
                          for v in statistics.quantiles(series, n=4, method="inclusive")]
                yield [case, mode, run, REPEATS, *row.values(),
                       *(f"{v:.3f}" for v in medians + deltas)]


WIDTHS = [(64, 64), (256, 64), (64, 256), (256, 256)]
BREAKDOWN = "inspect self_contacts orientation other check verify prepare wall".split()


def widths(paths):
    adapter = None
    for run, path in enumerate(paths, 1):
        device, lines = metal_log(path)
        if adapter is not None and device != adapter:
            raise ValueError("different adapters")
        adapter = device
        samples = {}
        expected = []
        for k in range(5):
            names = WIDTHS[::-1] if run == 2 and k else WIDTHS
            i = k - 1 if k else 0
            expected.extend((k, *w) for w in names[i:] + names[:i])
        for line in lines:
            if not line.startswith("WIDTH,"):
                continue
            _, k, contacts, solid, tests, pieces, faces, *fields = line.split(",")
            key = int(k), int(contacts), int(solid)
            if key in samples or [tests, pieces, faces] != ["107164", "5756", "3246"]:
                raise ValueError(f"unexpected width result {key}")
            times = list(map(float, fields))
            if (len(times) != len(BREAKDOWN) or any(t <= 0 or not math.isfinite(t) for t in times)
                    or abs(sum(times[:4]) - times[4]) > 0.00003):
                raise ValueError(f"invalid breakdown {key}")
            samples[key] = times
        if list(samples) != expected:
            raise ValueError("incomplete width schedule")
        for contacts, solid in WIDTHS:
            group = [samples[k, contacts, solid] for k in range(1, 5)]
            medians = [statistics.median(v) for v in zip(*group)]
            yield [run, contacts, solid, 4, *(f"{v:.3f}" for v in medians)]


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--widths":
        table = list(widths(sys.argv[2:]))
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(["run", "contact_lanes", "orientation_lanes", "repeats",
                      *(f"{s}_median_ms" for s in BREAKDOWN)])
        out.writerows(table)
        sys.exit(0)
    if len(sys.argv) != 3:
        sys.exit("usage: boolean_rounds.py [--widths] forward.log reverse.log")
    table = list(summarize(sys.argv[1:]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["case", "mode", "run", "repeats", *FIELDS,
                  *(f"{s}_median_ms" for s in STAGES + ["producer"]),
                  *(f"wall_minus_{mode}_{q}_ms" for mode in ("exact", "single", "direct")
                    for q in ("q1", "median", "q3"))])
    out.writerows(table)
