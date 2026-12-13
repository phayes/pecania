"""Validate the paired candidate-lookup trials and emit medians per placement."""
import csv
import math
from pathlib import Path
from statistics import median, quantiles
import sys

from diagonals import KEY, key, records


def index(samples, repeat):
    rows = {}
    for sample in samples:
        slot = (key(sample), sample["mode"], int(sample[repeat]))
        if slot in rows:
            raise ValueError(f"Duplicate timing {slot}")
        rows[slot] = sample
    return rows


def timing(rows, field):
    ms = [float(row[field]) for row in rows]
    if not all(math.isfinite(t) and t > 0 for t in ms):
        raise ValueError(f"Invalid {field} timing {ms}")
    return f"{median(ms):.6f}"


def batches(log, names, cases):
    other, samples = records(log, "BATCH,")
    if other != names:
        raise ValueError("Different batch fixtures")
    members = [row[1:] for row in csv.reader(Path(log).read_text().splitlines())
               if row and row[0] == "MEMBER"]
    yield from batch_rows(samples, members, cases, ("linear", "blocks"), ("wall", "split"))


def batch_rows(samples, members, cases, modes, fields):
    groups = [cases[i:i + 8] for i in range(0, len(cases), 8)]
    if len(members) != len(cases) + 32:
        raise ValueError("Missing batch members")
    for i, case in enumerate(cases):
        if members[i] != [str(i // 8), *key(case), case["repair_faces"]]:
            raise ValueError(f"Unexpected batch result for {key(case)}")
    for member in members[len(cases):]:
        if member[:-1] != [str(len(groups)), "control", "boxes", "2", "x"] or int(member[-1]) <= 0:
            raise ValueError(f"Unexpected control {member}")
    sizes = [len(g) for g in groups] + [32]
    data = {}
    for sample in samples:
        slot = int(sample["batch"]), sample["mode"], int(sample["repeat"])
        if slot in data:
            raise ValueError(f"Duplicate batch timing {slot}")
        data[slot] = sample
    for i, size in enumerate(sizes):
        row = dict(batch=i, pairs=size, source="boxes" if i == len(groups) else "models")
        for mode in modes:
            runs = [data.pop((i, mode, r)) for r in range(4)]
            if any(int(run["pairs"]) != size for run in runs):
                raise ValueError(f"Wrong batch size for {i}")
            for field in fields:
                row[f"{field}_{mode}_ms"] = timing(runs, field)
        yield row
    if data:
        raise ValueError("Unexpected batch timings")


def table(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def describe(name, rows, fields):
    for field in fields:
        a, b = [[float(row[f"{field}_{mode}_ms"]) for row in rows]
                for mode in ("linear", "blocks")]
        gains = [x - y for x, y in zip(a, b, strict=True)]
        relative = median(100 * gain / t for gain, t in zip(gains, a, strict=True))
        spread = ""
        if len(rows) > 1:
            q1, _, q3 = quantiles(gains, n=4, method="inclusive")
            spread = f" (quartiles {q1:.2f}, {q3:.2f})"
        print(f"{name} {field} ms {median(a):.2f} -> {median(b):.2f}, "
              f"faster {sum(g > 0 for g in gains)}/{len(rows)}, "
              f"paired saving {median(gains):.2f}{spread}, {relative:.1f}%", file=sys.stderr)


def main(isolated, pipeline, batched, summary):
    names, split = records(isolated, "BLOCKS,")
    other, total = records(pipeline, "LOOKUP,")
    if names != other:
        raise ValueError("Different fixtures")
    same = [row[1:] for row in csv.reader(Path(isolated).read_text().splitlines())
            if row and row[0] == "IDENTICAL"]
    with (Path(__file__).resolve().parents[2] / "docs/boolean_diagonals.csv").open() as f:
        cases = [row for row in csv.DictReader(f) if row["group"]
                 and row["a"] in names and row["b"] in names]
    stage = index(split, "round")
    full = index(total, "repeat")
    results = []
    for case, check in zip(cases, same, strict=True):
        k = key(case)
        valid = case["repair"] == "Valid"
        if tuple(check[:4]) != k or check[6:] != ["Split" if valid else "Failed"]:
            raise ValueError(f"Unexpected split outcome {k}")
        out = {field: case[field] for field in KEY + ["group", "repair_faces"]}
        out["batch"] = len(results) // 8
        out["candidates"], out["input_faces"] = check[4:6]
        for number, mode in enumerate(("linear", "blocks")):
            parts = [stage.pop((k, str(number), r)) for r in range(4)]
            runs = [full.pop((k, mode, r)) for r in range(4)]
            if any([s["candidates"], s["faces"], s["split"]] != check[4:] for s in parts):
                raise ValueError(f"Unexpected split sample {k}")
            if any(s["faces"] != case["repair_faces"]
                   or s["group"] != ("retained" if valid else "refused") for s in runs):
                raise ValueError(f"Unexpected Boolean sample {k}")
            out[f"isolated_{mode}_ms"] = timing(parts, "ms")
            for field in ("wall", "split", "verify", "classify"):
                out[f"{field}_{mode}_ms"] = timing(runs, field)
        results.append(out)
    if stage or full:
        raise ValueError("Unexpected timings")
    aggregate = list(batches(batched, names, cases))
    with Path(summary).open("w", newline="") as stream:
        table(stream, aggregate)
    table(sys.stdout, results)
    for group in ("retained", "recovered", "refused"):
        describe(group, [r for r in results if r["group"] == group], ("wall", "split"))
    describe("valid", [r for r in results if r["group"] != "refused"],
             ("wall", "split", "verify", "classify"))
    describe("all", results, ("isolated", "wall", "split"))
    describe("batches", aggregate[:-1], ("wall", "split"))
    describe("boxes", aggregate[-1:], ("wall", "split"))


if __name__ == "__main__":
    main(*sys.argv[1:])
