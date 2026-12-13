"""Check the selective-width experiment and summarize paired singleton costs."""
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import median
import sys

from diagonals import KEY, key, records

MODES = ("compact", "wide", "retry", "hint")
STAGES = ("wall", "cuts", "split", "verify", "classify")


def summarize(rows):
    def log(*fields):
        print(*fields, file=sys.stderr)

    log("vetoes among dense", Counter(r["veto"] for r in rows if r["dense"]))
    for m in MODES:
        log(m, "valid", sum(int(r[m + "_faces"]) > 0 for r in rows),
            "wide", sum(r[m + "_wide"] for r in rows),
            "cumulative final buffers MiB", round(sum(
                int(r["large_bytes" if r[m + "_wide"] else "small_bytes"])
                for r in rows) / 2**20, 2),
            "cumulative split allocations MiB", round(sum(
                2676 * ((r["slots"] if m != "wide" else 0) +
                        (r["padded"] if r[m + "_wide"] else 0))
                for r in rows) / 2**20, 2))
    for group, items in [
        ("all", rows),
        ("valid", [r for r in rows if r["result_24"] == "Valid"]),
        ("precision", [r for r in rows if r["result_24"] == "Precision"]),
        ("dense", [r for r in rows if r["dense"]]),
        ("recovered", [r for r in rows if r["dense"] and r["result_32"] == "Valid"]),
        ("failed", [r for r in rows if r["dense"] and r["result_32"] != "Valid"]),
        ("vetoed", [r for r in rows if r["veto"] != 0]),
    ]:
        if not items:
            continue
        for stage in ("wall", "split"):
            times = [[float(r[f"{m}_{stage}_ms"]) for r in items] for m in MODES]
            log(group, len(items), stage, "median", *(round(median(t), 3) for t in times),
                "sum", *(round(sum(t), 2) for t in times))
            if stage == "wall":
                for i, j in ((0, 2), (0, 3), (1, 3), (2, 3)):
                    differences = [b/a-1 for a, b in zip(times[i], times[j], strict=True)]
                    log(" ", MODES[i], MODES[j], round(100*median(differences), 2),
                        "faster", sum(x < 0 for x in differences))


def main(path):
    names, choices = records(path, "ROUTE,")
    _, samples = records(path, "RETRY,")
    docs = Path(__file__).resolve().parents[2] / "docs"
    with (docs / "boolean_capacity.csv").open() as f:
        cases = [r for r in csv.DictReader(f) if r["a"] in names and r["b"] in names]
    with (docs / "boolean_retile.csv").open() as f:
        traced = {key(r): r for r in csv.DictReader(f)}
    with (docs / "boolean_boundary.csv").open() as f:
        boxes = {key(r): int(r["boxes"]) for r in csv.DictReader(f)}
    readings = {}
    for sample in samples:
        slot = (key(sample), sample["mode"], int(sample["round"]))
        if slot in readings:
            raise ValueError(f"Duplicate sample {slot}")
        readings[slot] = sample
    rows = []
    for case, route in zip(cases, choices, strict=True):
        k = key(case)
        veto = int(route["veto"])
        dense = case["result_24"] == "TooManyVertices"
        # Corpus-specific cross-check. Here all non-width split failures
        # came from bad children. Other inputs can fail earlier.
        bad = int(traced[k]["unsupported"]) + int(traced[k]["repaired"])
        if (key(route) != k or veto not in range(4) or veto and not dense
                or veto & 2 and int(case["max_vertices"]) <= 32
                or veto & 1 and bad == 0
                or veto and case["result_32"] == "Valid"):
            raise ValueError(f"Unexpected veto {k} {veto}")
        slots = int(route["slots"])
        small, large = int(route["small_bytes"]), int(route["large_bytes"])
        padded = (slots * 59 + 42) // 43
        shared = 3 * 64 + boxes[k] * (496 + 8)
        # Final reports, cuts, faces, links, regions and membership.
        if (slots <= 0 or small != shared + 2504 * slots
                or large != shared + 2504 * padded):
            raise ValueError(f"Invalid allocation {k}")
        row = dict(zip(KEY, k, strict=True))
        row.update(slots=slots, padded=padded, max_vertices=case["max_vertices"],
                   result_24=case["result_24"], result_32=case["result_32"],
                   dense=int(dense), veto=veto, small_bytes=small, large_bytes=large)
        for m, wide in zip(MODES, (False, True, dense, dense and veto == 0), strict=True):
            faces = route[m]
            if faces != case["faces_24" if m == "compact" else "faces_32"]:
                raise ValueError(f"Different output {k} {m}")
            row[m + "_wide"] = int(wide)
            row[m + "_faces"] = faces
            trials = [readings.pop((k, m, r)) for r in range(4)]
            if any(t["faces"] != faces for t in trials):
                raise ValueError(f"Wrong timed result {k} {m}")
            for stage in STAGES:
                times = [float(t[stage]) for t in trials]
                if not all(0 < t and math.isfinite(t) for t in times):
                    raise ValueError(f"Invalid timing {k} {m} {stage}")
                row[f"{m}_{stage}_ms"] = f"{median(times):.6f}"
        rows.append(row)
    if readings:
        raise ValueError("Extra samples")
    if not any(r["veto"] for r in rows):
        raise ValueError("Corpus did not exercise any hint veto")
    if not any(r["hint_wide"] and r["result_32"] == "Valid" for r in rows):
        raise ValueError("No successful wide retry")
    summarize(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
