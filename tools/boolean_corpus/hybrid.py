"""Compare two GPU selection policies with their own interleaved scan controls."""
import csv
from pathlib import Path
from statistics import median
import sys

from diagonals import MODELS, KEY, key
from lookup import batch_rows, index, table, timing
from report import verify_models

MODES = ("scan", "hybrid")
FIELDS = ("wall", "verify")


def read(path, policy):
    lines = Path(path).read_text().splitlines()
    if not any(line.startswith("test result: ok. 2 passed;") for line in lines) or any(
            "FAILED" in line for line in lines):
        raise ValueError(f"Incomplete or failed comparison {path}")
    split, = [i for i, line in enumerate(lines) if line.startswith("HYBRID,a,")]
    if [line for line in lines if line.startswith("POLICY,")] != [f"POLICY,{policy}"] * 2:
        raise ValueError(f"Expected two {policy} runs in {path}")
    names = verify_models(lines[:split], MODELS)
    if names != verify_models(lines[split:], MODELS):
        raise ValueError("Different batch fixtures")
    with (Path(__file__).resolve().parents[2] / "docs/boolean_diagonals.csv").open() as f:
        cases = [r for r in csv.DictReader(f) if r["group"]
                 and r["a"] in names and r["b"] in names]

    def rows(tag):
        return [line[len(tag)+1:] for line in lines if line.startswith(tag + ",")]

    batches = list(batch_rows(csv.DictReader(rows("BATCH")), list(csv.reader(rows("MEMBER"))),
                              cases, MODES, FIELDS))
    samples = index(csv.DictReader(rows("HYBRID")), "repeat")
    singles = []
    for case, audit, counts in zip(cases, csv.reader(rows("AUDITED")),
                                   csv.reader(rows("ROWS")), strict=True):
        k = key(case)
        faces = case["repair_faces"]
        group = "retained" if faces != "0" else "refused"
        if audit != [*k, group, faces, faces] or tuple(counts[:4]) != k:
            raise ValueError(f"Different output {k}")
        n, pieces, checks = map(int, counts[4:])
        if n <= 0 or (faces == "0" and (pieces or checks)) or (
                faces != "0" and (pieces < n or checks == 0)):
            raise ValueError(f"Inconsistent work counts {k}")
        result = dict(zip(KEY, k, strict=True), faces=faces, rows=n, pieces=pieces, checks=checks)
        for mode in MODES:
            values = [samples.pop((k, mode, j)) for j in range(4)]
            if any(v["faces"] != faces or v["group"] != group for v in values):
                raise ValueError(f"Different timed output {k}")
            for field in FIELDS:
                result[f"{field}_{mode}_ms"] = timing(values, field)
        singles.append(result)
    if samples:
        raise ValueError("Unexpected samples")
    return singles, batches


def combine(first, second):
    out = []
    for left, right in zip(first, second, strict=True):
        base = {k: v for k, v in left.items() if not k.endswith("_ms")}
        if base != {k: v for k, v in right.items() if not k.endswith("_ms")}:
            raise ValueError("Different results or case order")
        for prefix, row in (("counts", left), ("guarded", right)):
            base.update({f"{prefix}_{k}": v for k, v in row.items() if k.endswith("_ms")})
        out.append(base)
    return out


def main(before, after, summary):
    a, b = read(before, "counts")
    c, d = read(after, "guarded")
    placements = combine(a, c)
    batches = combine(b, d)
    for name, group in (("valid", [r for r in placements if int(r["faces"])]),
                        ("refused", [r for r in placements if not int(r["faces"])]),
                        ("batches", batches[:-1]), ("boxes", batches[-1:])):
        for policy in ("counts", "guarded"):
            for field in FIELDS:
                old, new = [[float(r[f"{policy}_{field}_{m}_ms"]) for r in group] for m in MODES]
                change = [100*(y/x-1) for x, y in zip(old, new, strict=True)]
                print(name, len(change), policy, field, "median ms", median(old), median(new),
                      "paired %", round(median(change), 2), "worst %", round(max(change), 2),
                      "faster", sum(z < 0 for z in change), file=sys.stderr)
    with Path(summary).open("w") as f:
        table(f, batches)
    table(sys.stdout, placements)


if __name__ == "__main__":
    main(*sys.argv[1:])
