"""Check GPU width decisions and summarize the six-order batch study."""
import csv
from pathlib import Path
from statistics import median
import sys

from diagonals import records, key
from lookup import table, timing

MODES = ("Compact", "Wide", "Adaptive")
FIELDS = ("wall", "cuts", "split", "verify", "classify")


def results(path):
    names, samples = records(path, "WIDTH,")
    with (Path(__file__).resolve().parents[2] / "docs/boolean_retry.csv").open() as f:
        cases = [row for row in csv.DictReader(f) if row["a"] in names and row["b"] in names]
    groups = [cases[i:i + 8] for i in range(0, len(cases), 8)]
    lines = Path(path).read_text().splitlines()
    routes = [row[1:] for row in csv.reader(lines) if row and row[0] == "ROUTE"]
    sizes = [row[1:] for row in csv.reader(lines) if row and row[0] == "RESERVED"]
    if len(routes) != len(cases) + 32 or len(sizes) != len(groups) + 1:
        raise ValueError("Missing results or reservations")
    for j, case in enumerate(cases):
        expect = [str(j // 8), *key(case), case["compact_faces"], case["wide_faces"],
                  case["hint_faces"], case["hint_wide"]]
        if routes[j] != expect:
            raise ValueError(f"Unexpected route or result {routes[j]}, expected {expect}")
    for route in routes[len(cases):]:
        if route != [str(len(groups)), "control", "boxes", "2", "x", "48", "48", "48", "0"]:
            raise ValueError(f"Unexpected box result {route}")
    data = {}
    for sample in samples:
        k = int(sample["batch"]), sample["mode"], int(sample["repeat"])
        if k in data:
            raise ValueError(f"Duplicate sample {k}")
        data[k] = sample
    for i, group in enumerate(groups + [[]]):
        batch, slots, small, large = map(int, sizes[i])
        count = len(group) or 32
        if (batch != i or slots != max((int(c["slots"]) for c in group), default=24)
                or small <= 0 or large - small != count * slots * (512 + 256 + 2 * 64)):
            raise ValueError(f"Inconsistent storage {sizes[i]}")
        result = dict(batch=i, pairs=count, source="models" if group else "boxes", slots=slots,
                      retried=sum(int(c["hint_wide"]) for c in group),
                      recovered=sum(c["compact_faces"] == "0" and c["hint_faces"] != "0"
                                    for c in group), compact_bytes=small, wide_bytes=large)
        for mode in MODES:
            runs = [data.pop((i, mode, j)) for j in range(6)]
            if any(int(r["pairs"]) != count for r in runs):
                raise ValueError(f"Wrong pair count in batch {i}")
            for field in FIELDS:
                result[f"{mode.lower()}_{field}_ms"] = timing(runs, field)
        yield result
    if data:
        raise ValueError("Unexpected samples")


def main(path):
    rows = list(results(path))
    table(sys.stdout, rows)
    for label, group in (("all", rows[:-1]), ("boxes", rows[-1:]),
                         ("retry", [r for r in rows[:-1] if r["retried"]]),
                         ("no retry", [r for r in rows[:-1] if not r["retried"]])):
        if not group:
            continue
        for field in ("wall", "split"):
            times = [[float(row[f"{mode.lower()}_{field}_ms"]) for row in group] for mode in MODES]
            changes = [100*(a/w - 1) for a, w in zip(times[2], times[1], strict=True)]
            print(label, len(group), field, "sum ms", *(round(sum(t), 2) for t in times),
                  "median ms", *(round(median(t), 2) for t in times),
                  "adaptive vs wide paired %", round(median(changes), 2),
                  "wins", sum(v < 0 for v in changes), file=sys.stderr)


if __name__ == "__main__":
    main(*sys.argv[1:])
