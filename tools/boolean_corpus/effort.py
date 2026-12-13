"""Validate audit and timing logs before publishing paired measurements.

python3 -B tools/boolean_corpus/effort.py LOG OUTPUT_PREFIX
For a full run include the Stanford model as in docs/boolean_corpus.md.
"""
import csv
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from diagonals import MODELS, key
from report import NAMES, verify_models

DOC = Path(__file__).resolve().parents[2] / "docs"
OPS = ("Difference", "Union", "Intersection", "ReverseDifference")
BASE = {key(r): r for r in csv.DictReader((DOC / "boolean_capacity.csv").read_text().splitlines())}
METRICS = "wall search cuts split verify classify select index build check".split()
LINKS = {"links", "lean", "fast", "wide_lean", "wide_fast"}


def passed(row):
    if row["mode"] not in LINKS:
        return row["solid"] == "Valid"
    if row["solid"] == "Valid":
        raise ValueError(f"Links-only route issued a certificate {row}")
    return (row["solid"] == "Indexed"
            and row["solid_code"] == ("5" if row["faces"] == "0" else "1"))


def save(path, rows):
    with open(path, "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def indexed(rows, columns):
    result = {}
    for row in rows:
        k = (*key(row), *(row[c] for c in columns))
        if k in result or key(row) not in BASE:
            raise ValueError(f"Duplicate or unexpected placement {k}")
        result[k] = row
    return result


def records(lines, prefix):
    return list(csv.DictReader(s.removeprefix(prefix) for s in lines if s.startswith(prefix)))


def check_four(audits, mode, k):
    group = [audits[k + (mode, op)] for op in OPS]
    if len({r["candidate"] for r in group}) != 1:
        raise ValueError(f"Unexpected selection refusal {mode} {k}")
    if group[0]["candidate"] != "Indexed":
        return
    d, u, i, r = group

    def ids(row):
        return Counter(filter(None, row["thin_pieces"].split("|")))

    # Corpus has transverse cuts. Every sliver belongs to one of union
    # and intersection and one of the two directed differences.
    if ids(d) + ids(r) != ids(u) + ids(i):
        raise ValueError(f"Sliver provenance mismatch {mode} {k}")
    if int(d["faces"]) + int(r["faces"]) != int(u["faces"]) + int(i["faces"]):
        raise ValueError(f"Selection count mismatch {mode} {k}")
    v = [float(x["volume"]) for x in group]
    if not math.isclose(v[1], v[0] + v[2] + v[3], abs_tol=1e-8, rel_tol=1e-9):
        raise ValueError(f"Inconsistent selected volumes {mode} {k}: {v}")


def main(log, output):
    lines = Path(log).read_text().replace(" ... MODEL,", "\nMODEL,").splitlines()
    if verify_models(lines, MODELS) != NAMES or not any(
        s.startswith("test result: ok. 1 passed;") for s in lines
    ) or any("FAILED" in s for s in lines):
        raise ValueError(f"Missing fixtures or failed run {log}")
    data = records(lines, "AUDIT,")
    audits = indexed(data, ["mode", "op"])
    modes = list(dict.fromkeys(r["mode"] for r in data))
    if not modes:
        raise ValueError("No modes")
    timed = [s.split(",")[1:] for s in lines if s.startswith("TIMED_END,")]
    four = len(set(r["op"] for r in data)) > 1
    ops = OPS if four else OPS[:1]
    if set(audits) != {(*k, m, o) for k in BASE for m in modes for o in ops}:
        raise ValueError("Incomplete corpus")
    if not timed and [s for s in lines if s.startswith("EFFORT_END,")] != [
        f"EFFORT_END,{m},{len(BASE)}" for m in modes
    ]:
        raise ValueError("Missing audit footer")
    for mode in modes:
        for k, ref in BASE.items():
            d = audits[k + (mode, "Difference")]
            width = "32" if mode.startswith("wide") or mode == "adaptive" else "24"
            if mode in ("strict", "wide", "adaptive", "thin", "wide_thin", "proof", "reuse", "guarded"):
                retained = ref["result_" + width] == "Valid"
                if retained and (d["solid"] != "Valid" or d["faces"] != ref["faces_" + width]):
                    raise ValueError(f"Lost baseline {mode} {k}")
                if mode not in ("thin", "wide_thin") and (d["solid"] == "Valid") != retained:
                    raise ValueError(f"Changed baseline {mode} {k}")
            if four:
                check_four(audits, mode, k)
    for k, r in audits.items():
        if r["mode"] in ("reuse", "proof", "guarded"):
            if "strict" not in modes:
                raise ValueError("Contact reuse and traversal require a strict control")
            other = audits[(*k[:4], "strict", k[-1])]
            for field in ("split", "fault", "class", "candidate", "solid", "faces",
                          "vertices", "digest", "solid_code"):
                if r[field] != other[field]:
                    raise ValueError(f"Changed {field} at {k}")
        r["solid_check"] = str(passed(r)).lower()
        r["certified"] = str(passed(r) and r["mode"] not in LINKS).lower()
        if r["candidate"] == "Indexed":
            if not r["digest"] or int(r["thin"]) != len(list(filter(None, r["thin_pieces"].split("|")))):
                raise ValueError(f"Incomplete audit {r}")
            if passed(r) and (r["topology"], r["flat"], r["contact_free"], r["winding"]) != (
                "true", "0", "true", "true"
            ):
                raise ValueError(f"Invalid certificate {r}")
        elif r["solid"] == "Valid" or r["digest"]:
            raise ValueError(f"Refusal with live geometry {r}")
    if timed:
        if len(timed) != 1 or int(timed[0][0]) != len(BASE):
            raise ValueError("Incomplete timing log")
        compare(lines, audits, modes, int(timed[0][1]), output)
    for mode in modes:
        for op in ops:
            group = [audits[k + (mode, op)] for k in BASE]
            print(mode, op, "indexed, checked, sample agreement, near misses, ties",
                  sum(r["candidate"] == "Indexed" for r in group),
                  sum(passed(r) for r in group),
                  sum(r["agrees"] == "true" for r in group),
                  sum(int(r["near_misses"] or 0) for r in group),
                  sum(int(r["ties"] or 0) for r in group))
    save(output + ".csv", data)


def compare(lines, audits, modes, repeats, output):
    if not any("Adapter " in s and s.endswith(" Metal") for s in lines):
        raise ValueError("Expected Metal")
    links = {}
    for line in lines:
        if line.startswith("LINKS,"):
            _, *k, digest = line.split(",")
            if tuple(k) in links:
                raise ValueError("Duplicate link digest")
            links[tuple(k)] = digest
    if set(links) != {k[:-1] for k, r in audits.items() if r["class"] == "1"}:
        raise ValueError("Missing or extra classification")
    for k, r in audits.items():
        r["links"] = links.get(k[:-1], "")
        control = {"links": "strict", "lean": "thin", "fast": "raw", "wide_lean": "wide_thin",
                   "reuse": "strict", "proof": "strict", "guarded": "strict"}.get(r["mode"])
        if control in modes:
            other = audits[(*k[:4], control, k[-1])]
            if other["class"] == "1" and r["links"] != links[(*k[:4], control)]:
                raise ValueError(f"Changed live links or sides at {k}")
            if other["candidate"] == "Indexed" and (
                r["digest"] != other["digest"]
                or passed(r) != passed(other) or r["solid_code"] != other["solid_code"]
            ):
                raise ValueError(f"Changed live links, sides, output or check at {k}")
    raw = indexed(records(lines, "TIMES,"), ["mode", "endpoint", "round"])
    if len(raw) != len(BASE) * len(modes) * 2 * repeats:
        raise ValueError("Unexpected sample count")
    if repeats == 0:
        return
    table = []
    for k in BASE:
        for mode in modes:
            for endpoint in ("checked", "preview"):
                diagnostic = mode in LINKS and endpoint == "checked"
                label = "diagnostic" if diagnostic else endpoint
                readings = [raw[(*k, mode, label, str(i))] for i in range(repeats)]
                for r in readings:
                    if any(not math.isfinite(float(r[f])) or float(r[f]) < 0 for f in METRICS):
                        raise ValueError(f"Invalid timing {r}")
                    if endpoint == "preview" and (float(r["build"]) or float(r["check"])):
                        raise ValueError("Validation leaked into preview")
                result = {f: readings[0][f] for f in ("a", "b", "extent", "axis", "mode", "endpoint")}
                result.update({f: f"{median(float(r[f]) for r in readings):.6f}" for f in METRICS})
                if diagnostic:
                    result["endpoint"] = "diagnostic"
                table.append(result)
    save(output + "_times.csv", table)


if __name__ == "__main__":
    main(*sys.argv[1:])
