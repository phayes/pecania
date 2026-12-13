"""Validate the direct/zipper boundary experiment and summarize six timed rotations."""
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median
import sys

from diagonals import KEY, key, records

MODES = ("direct", "zipper", "band_direct", "band_zipper", "grow_direct", "grow_zipper")
OPS = ("intersection", "difference", "reverse", "union")


def main(path):
    names, plans = records(path, "RING,")
    _, samples = records(path, "RING_MS,")
    with (Path(__file__).resolve().parents[2] / "docs/boolean_diagonals.csv").open() as f:
        cases = {key(r): r["repair_faces"] for r in csv.DictReader(f)
                 if r["group"] and r["a"] in names and r["b"] in names}
    control = ("control", "regular", "3", "x")
    expected = [control, *cases]
    times = {}
    for sample in samples:
        slot = key(sample), sample["mode"], int(sample["round"])
        if slot in times:
            raise ValueError(f"Duplicate sample {slot}")
        ms = float(sample["match"])
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"Bad GPU time {slot}")
        times[slot] = ms

    reach = [r[1:] for r in csv.reader(Path(path).read_text().splitlines())
             if r and r[0] == "REACH"]
    [snap] = [float(r[1]) for r in csv.reader(Path(path).read_text().splitlines())
              if r and r[0] == "RING_SNAP"]
    if not math.isfinite(snap) or snap <= 0:
        raise ValueError("Invalid snap distance")
    output = []
    gates = {m: Counter() for m in MODES}
    for i, (k, rims) in enumerate(zip(expected, reach, strict=True)):
        if tuple(rims[:4]) != k or len(rims) != 9:
            raise ValueError(f"Missing reach row {k}")
        if k == control and (rims[4] != "0" or any(
                abs(int(d) - target) > 1 for d, target in
                zip(rims[5:], (937, 937, 1288, 1288), strict=True))):
            raise ValueError(f"Unexpected regular control reach {rims}")
        row = dict(zip(KEY, k, strict=True))
        for m, r in zip(MODES, plans[6*i:6*i+6], strict=True):
            if key(r) != k or r["mode"] != m:
                raise ValueError(f"Missing result {k} {m}")
            matched = r["seam"] == "Matched"
            if matched and (r["gate"] != "proposed" or r["output"] != "Valid"):
                raise ValueError(f"Bad match {k} {m}")
            if k == control and (not matched or int(r["paired"]) != 16):
                raise ValueError(f"Lost control {m}")
            if not matched and (r["faces"] != cases[k] or (r["output"] == "Valid") != (cases[k] != "0")):
                raise ValueError(f"Different fallback {k} {m}")
            for name in ("boxes", "contacts", "strips"):
                if row.setdefault(name, r[name]) != r[name]:
                    raise ValueError(f"Different inputs {k} {m}")
            if k != control:
                gates[m][r["gate"]] += 1
            flags = int(r["diagnostic"])
            row[m] = r["gate"]
            row[m + "_size"] = (flags >> 4) & 65535
            row[m + "_paired"] = r["paired"]
            row[m + "_status"] = r["seam"]
            row[m + "_ms"] = f"{median(times.pop((k, m, j)) for j in range(6)):.6f}"
            if m.startswith("grow_") and row.setdefault("pinches", flags >> 20) != flags >> 20:
                raise ValueError(f"Growth mismatch {k}")
        if int(rims[4]) >= 0 and int(rims[4]) != row["pinches"]:
            raise ValueError(f"Different exposed rim {k}")
        for op, d in zip(OPS, map(int, rims[5:]), strict=True):
            row[op] = ("refused" if int(rims[4]) < 0 else "missing" if d == 65535 else
                       "limit" if d == 65534 else f"{d / 10000:.4f}")
        if k != control:
            output.append(row)
    if times or len(plans) != 6 * len(expected):
        raise ValueError("Unexpected data")
    for mode in MODES:
        print(mode, gates[mode], median(float(r[mode + "_ms"]) for r in output), file=sys.stderr)
        for gate in sorted(gates[mode]):
            ms = [float(r[mode + "_ms"]) for r in output if r[mode] == gate]
            print(" ", gate, len(ms), median(ms), file=sys.stderr)
    for op in OPS:
        distances = [float(r[op]) for r in output if r[op][0].isdigit()]
        print(op, len(distances), median(distances) if distances else None,
              sum(d <= 2*snap for d in distances), sum(d <= 4*snap for d in distances), file=sys.stderr)
    writer = csv.DictWriter(sys.stdout, fieldnames=output[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)


if __name__ == "__main__":
    main(*sys.argv[1:])
