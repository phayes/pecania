"""Check the all-face feasibility trace against ordinary and retried Booleans."""
import csv
import math
from pathlib import Path
from statistics import median
import sys

from diagonals import KEY, fault, key, records

REASONS = ("repaired", "unsupported", "exhausted", "budget", "excluded")


def main(trace, runs):
    names, faces = records(trace, "TRACE,")
    other, samples = records(runs, "RETILE,")
    if names != other:
        raise ValueError("Different models")
    with (Path(__file__).resolve().parents[2] / "docs/boolean_diagonals.csv").open() as f:
        cases = {key(r): r for r in csv.DictReader(f)
                 if r["group"] and r["a"] in names and r["b"] in names}
    reasons = [r[1:] for r in csv.reader(Path(trace).read_text().splitlines())
               if r and r[0] == "SEARCH"]
    probes = {}
    for f, r in zip(faces, reasons, strict=True):
        k = key(f)
        if tuple(r[:4]) != k or len(r) != 9 or k in probes:
            raise ValueError(f"Bad search row {k}")
        probes[k] = f, dict(zip(REASONS, map(int, r[4:]), strict=True))
    audits = [r[1:] for r in csv.reader(Path(runs).read_text().splitlines())
              if r and r[0] == "RETRIED"]
    readings = {}
    for s in samples:
        slot = (key(s), s["mode"], int(s["repeat"]))
        if slot in readings:
            raise ValueError(f"Duplicate sample {slot}")
        readings[slot] = s
    rows = []
    for k, audit in zip(cases, audits, strict=True):
        case = cases[k]
        f, counts = probes[k]
        before, after, n, m = audit[4:]
        original = {"Valid": "None", "dense": "Some(TooManyVertices)", "thin": "Some(Precision)"}
        if case["repair"] not in original:
            raise ValueError(f"Unexpected baseline error for {k}: {case['repair']}")
        expected = f"Some({fault(f)})" if fault(f) else "None"
        if (tuple(audit[:4]) != k or before != original[case["repair"]]
                or n != case["repair_faces"] or after != expected
                or (expected == "None") != (m != "0") or n != "0" and n != m
                or f["max_vertices"] != case["max_vertices"] or f["pair"] != "Intersections"):
            raise ValueError(f"Unexpected result {k}")
        failures = sum(int(f[col]) for col in ("thin", "flat", "flipped", "orientation"))
        previous = sum(int(case["repair_" + col]) for col in ("thin", "flat", "flipped", "orientation"))
        if (failures + counts["repaired"] != previous or previous != sum(counts.values())
                or f["dense"] != case["repair_dense"] or min(counts.values()) < 0):
            raise ValueError(f"Incomplete child diagnostics {k}")
        group = "retained" if n != "0" else ("refused" if m == "0" else "recovered")
        row = dict(zip(KEY, k, strict=True))
        row.update(group=group, max_vertices=f["max_vertices"], dense=f["dense"], **counts)
        for mode, shape, reason in (("greedy", n, before), ("search", m, after)):
            row[mode + "_faces"] = shape
            row[mode + "_result"] = "Valid" if reason == "None" else reason[5:-1]
            tests = [readings.pop((k, mode, j)) for j in range(4)]
            if any(s["group"] != group or s["faces"] != shape for s in tests):
                raise ValueError(f"Wrong timed output {k}")
            for stage in ("wall", "split", "verify", "classify"):
                times = [float(s[stage]) for s in tests]
                if not all(math.isfinite(t) and t > 0 for t in times):
                    raise ValueError(f"Bad timing {k}")
                row[mode + "_" + stage + "_ms"] = f"{median(times):.6f}"
        rows.append(row)
    if readings:
        raise ValueError("Extra timings")
    for col in REASONS:
        print(col, sum(r[col] for r in rows), sum(r[col] > 0 for r in rows), file=sys.stderr)
    for name in ("Valid", "Precision", "TooManyVertices"):
        group = [r for r in rows if r["greedy_result"] == name]
        for stage in ("split", "wall"):
            times = [[float(r[f"{m}_{stage}_ms"]) for r in group] for m in ("greedy", "search")]
            if group:
                print(name, len(group), stage, *map(median, times),
                      median(b/a - 1 for a, b in zip(*times, strict=True)), file=sys.stderr)
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
