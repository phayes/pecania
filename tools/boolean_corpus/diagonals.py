"""Join the two all-face traces, the corpus report and the singleton timings."""
import csv
from pathlib import Path
import statistics
import sys

from report import expected, verify_models

MODELS = Path(__file__).resolve().parents[2] / "prior_art/boolean-corpus"
KEY = ["a", "b", "extent", "axis"]


def key(row):
    if None in row or None in row.values():
        raise ValueError(f"Malformed record {row}")
    return tuple(row[k] for k in KEY)


def records(path, prefix):
    lines = Path(path).read_text().splitlines()
    names = verify_models(lines, MODELS)
    if not any(line.startswith("test result: ok.") for line in lines) or any(
            "FAILED" in line for line in lines):
        raise ValueError(f"Failed or incomplete run {path}")
    records = csv.DictReader(line.removeprefix(prefix) for line in lines if line.startswith(prefix))
    return names, list(records)


def fault(row):
    if row["first"] == "dense":
        return "TooManyVertices"
    if row["first"] in {"round", "duplicate", "parent", "thin", "flat", "flipped", "orientation"}:
        return "Precision"
    if row["first"] or row["split"] == "Failed":
        raise ValueError(f"Unexpected fault {row}")
    return ""


def main(before, after, corpus, samples):
    names, first = records(before, "TRACE,")
    other, second = records(after, "TRACE,")
    timed, times = records(samples, "DIAGONALS,")
    if names != other or names != timed:
        raise ValueError("Different models")
    matrix = [k[:4] for k in expected(names) if k[2] == "3" and k[4] == "0"]
    # Compare to the original report even for the optional run without Bunny.
    def primary(path):
        with Path(path).open() as f:
            rows = [r for r in csv.DictReader(f) if r["extent"] == "3" and
                    r["turn"] == "0" and r["a"] in names and r["b"] in names]
        if [key(r) for r in rows] != matrix:
            raise ValueError(f"Incomplete corpus {path}")
        return rows

    original = primary(Path(__file__).resolve().parents[2] / "docs/boolean_corpus_results.csv")
    current = primary(corpus)
    costs = {}
    for sample in times:
        k = key(sample)
        mode = sample["mode"]
        where = (k, mode, int(sample["repeat"]))
        if where in costs:
            raise ValueError(f"Duplicate measurement {where}")
        costs[where] = sample
    columns = ["dense", "round", "duplicate", "parent", "thin", "flat", "flipped",
               "orientation", "other", "forced", "elective"]
    result = []
    for k, x, y, old, new in zip(matrix, first, second, original, current, strict=True):
        if k != key(x) or k != key(y) or x["max_vertices"] != y["max_vertices"]:
            raise ValueError(f"Mismatched trace at {k}")
        row = dict(zip(KEY, k))
        row["contacts"] = old["contacts"]
        row["max_vertices"] = x["max_vertices"]
        if old["contacts"] != new["contacts"]:
            raise ValueError(f"Different input at {k}")
        for mode, trace, answer in [("original", x, old), ("repair", y, new)]:
            if (fault(trace) != answer["first_fault"] or trace["pair"] != answer["cut"]
                    or (trace["split"] == "Split") != (answer["output"] == "Valid")):
                raise ValueError(f"Unexpected downstream outcome at {k}")
            row[mode] = trace["first"] or answer["output"]
            row[mode + "_faces"] = answer["faces"]
            for column in columns:
                row[mode + "_" + column] = trace[column]
        if old["output"] == "Valid" and (new["output"] != "Valid" or old["faces"] != new["faces"]):
            raise ValueError(f"Lost a valid output at {k}")
        eligible = x["pair"] == "Intersections" and k[3] != "copy" and int(row["contacts"]) > 0
        group = "retained" if old["output"] == "Valid" else (
            "recovered" if new["output"] == "Valid" else "refused")
        row["group"] = group if eligible else ""
        for mode, answer in [("original", old), ("repair", new)]:
            readings = [costs.pop((k, mode, i)) for i in range(4)] if eligible else []
            if any(r["group"] != group or r["faces"] != answer["faces"] for r in readings):
                raise ValueError(f"Timing and batch outcomes disagree at {k}")
            for col in ["wall", "split", "verify", "classify"]:
                row[f"{mode}_{col}_ms"] = (f"{statistics.median(float(r[col]) for r in readings):.6f}"
                                            if readings else "")
        result.append(row)
    if costs:
        raise ValueError("Unexpected timing samples")
    writer = csv.DictWriter(sys.stdout, fieldnames=result[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    main(*sys.argv[1:])
