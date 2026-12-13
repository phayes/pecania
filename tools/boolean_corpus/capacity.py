"""Check singleton capacity trials against the original 134 placements."""
import csv
from pathlib import Path
import statistics
import sys

from diagonals import key, records
from report import expected


def main(log, match_log):
    names, samples = records(log, "WIDE,")
    other, outcomes = records(match_log, "CORPUS,")
    if names != other:
        raise ValueError("Different fixtures")
    stages = [row[1:] for row in csv.reader(Path(match_log).read_text().splitlines())
              if row and row[0] == "PROPOSAL"]
    gates = {}
    for k, row, proposal in zip(expected(names), outcomes, stages, strict=True):
        if (key(row) + (row["turn"],) != k or tuple(proposal[:5]) != k
                or proposal[-2:] != [row["seam"], row["route"]]):
            raise ValueError(f"Unexpected proposal {k}")
        if k[0] == "control":
            if proposal[5] != "partial" or row["output"] != "Valid":
                raise ValueError(f"Missing partial control {k}")
            continue
        if row["route"] != "cut" or not int(row["contacts"]) or k[3] == "copy":
            continue
        gates[k] = (proposal[5], proposal[6], row["output"], row["faces"])

    with (Path(__file__).resolve().parents[2] / "docs/boolean_diagonals.csv").open() as f:
        cases = [row for row in csv.DictReader(f) if row["group"]
                 and row["a"] in names and row["b"] in names]
    checks = [row[1:] for row in csv.reader(Path(log).read_text().splitlines())
              if row and row[0] == "CAPACITY"]
    readings = {}
    for s in samples:
        slot = (key(s), s["mode"], int(s["repeat"]))
        if slot in readings:
            raise ValueError(f"Duplicate sample {slot}")
        readings[slot] = s
    results = []
    for case, check in zip(cases, checks, strict=True):
        k = key(case)
        narrow, wide, n, m = check[4:]
        before = {"Valid": "None", "dense": "Some(TooManyVertices)", "thin": "Some(Precision)"}
        if (tuple(check[:4]) != k or case["repair_faces"] != n
                or before[case["repair"]] != narrow):
            raise ValueError(f"Unexpected narrow outcome {k}")
        if (int(case["max_vertices"]) <= 24 and narrow != wide
                or int(case["max_vertices"]) > 32 and wide == "None"
                or n != "0" and m != n
                or wide == "None" and m == "0"
                or wide != "None" and m != "0"):
            raise ValueError(f"Unexpected wide outcome {k}")
        row = {field: case[field] for field in ("a", "b", "extent", "axis", "max_vertices")}
        row["group"] = "retained" if n != "0" else ("recovered" if m != "0" else "refused")
        for size, fault, faces in [("24", narrow, n), ("32", wide, m)]:
            row["result_" + size] = "Valid" if fault == "None" else fault[5:-1]
            row["faces_" + size] = faces
            values = [readings.pop((k, size, r)) for r in range(4)]
            if any(s["group"] != row["group"] or s["faces"] != faces for s in values):
                raise ValueError(f"Unexpected timing {k}")
            for col in ("wall", "split", "verify", "classify"):
                median = statistics.median(float(s[col]) for s in values)
                row[f"{col}_{size}_ms"] = f"{median:.6f}"
        for size in ["3", "1.5"]:
            for turn in ["0", "30"]:
                trial = (k[0], k[1], size, k[3], turn)
                if trial not in gates:
                    raise ValueError(f"Missing contact or unexpected seam route at {trial}")
                gate, paired, output, faces = gates.pop(trial)
                if (output == "Valid") != (n != "0") or faces != n:
                    raise ValueError(f"Different fallback at {k}")
                row[f"gate_{size}_{turn}"] = gate
                row[f"paired_{size}_{turn}"] = paired
        results.append(row)
    if gates or readings:
        raise ValueError("Unexpected trials")
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main(*sys.argv[1:])
