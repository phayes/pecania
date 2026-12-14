"""Import one full Metal mixed, drift or cleanup run. See docs/boolean_effort.md."""
import csv
import math
import sys
from collections import Counter
from itertools import product
from pathlib import Path

from effort import BASE, DOC, LINKS, MODELS, NAMES, key, records, save, verify_models

DISTANCES = [0.1, 0.2, 0.4, 0.8]
LIMITS = [1 / n for n in (65536, 4096, 256, 64)]
METHODS = ["partial", "ring", "band", "zipper", "band_zipper", "curve"]


def check_mixed(rows, lines):
    production = "cleanup" in rows[0]
    prefix = "SHIP" if production else "MIX"
    ends = [int(s.split(",")[-1]) for s in lines if s.startswith(f"{prefix}_END,{len(BASE)},")]
    if len(ends) != 1 or ends[0] < 1:
        raise ValueError("Missing batch sizes or repeat count")
    modes = (["strict", "compact", "wide", "trim"] if production else
             ["strict", "reuse", "thin", "lean", "fast", "wide_thin"])
    sizes = [8] * 16 + [6, 32]
    expected = {(str(i), m, endpoint, str(j)) for i in range(len(sizes)) for m in modes
                for j in range(ends[0]) for endpoint in ("preview", "checked")
                if endpoint == "preview" or m not in LINKS}
    counts = {}
    for r in rows:
        b, mode, ep = r["batch"], r["mode"], r["endpoint"]
        expected.remove((b, mode, ep, r["round"]))
        n = int(r["jobs"])
        c = tuple(int(r[k]) for k in ("returned", "checked", "embedded", "agreement"))
        if (n != sizes[int(b)] or c != counts.setdefault((b, mode), c)
                or not 0 <= c[1] <= c[3] <= c[2] <= c[0] <= n or (mode in LINKS and c[1])):
            raise ValueError(f"Unexpected counts {r}")
        for metric in ["wall", "split", "verify", "classify", "build", "check"] + (["cleanup"] if production else []):
            t = float(r[metric])
            if not math.isfinite(t) or t < 0 or (ep == "preview" and metric in ("build", "check") and t):
                raise ValueError(f"Invalid timing {r}")
    if expected:
        raise ValueError("Missing measurements")
    if production:
        for mode, (n, ok) in zip(modes, [(51, 51), (91, 66), (112, 74), (112, 92)], strict=True):
            totals = [sum(counts[str(i), mode][k] for i in range(17)) for k in range(4)]
            if totals != [n, ok, n, n] or counts["17", mode] != (32, 32, 32, 32):
                raise ValueError(f"Unexpected production outcome {mode} {totals}")
    elif any(counts[str(i), "strict"] != counts[str(i), "reuse"] for i in range(len(sizes))):
        raise ValueError("Different batch results under contact reuse")
    for m in modes:
        print(m, [sum(counts[str(i), m][k] for i in range(17)) for k in range(4)])


def check_drift(rows, lines):
    if [s for s in lines if s.startswith("DRIFT_END,")] != [
        f"DRIFT_END,{m},{len(BASE)}" for m in METHODS
    ]:
        raise ValueError("Missing sweep footer")
    cases = set(product(BASE, METHODS, DISTANCES))
    controls = {"partial": "partial", "collision": "retry"}
    for r in rows:
        dist = float(r["distance"])
        if r["checked"] == "Valid":
            # A control or a new proposal outside the supported grid
            # needs another oracle before it can enter this data set.
            probes = r["probe_counts"].split("|")
            if len(probes) != 5 or int(probes[1]) <= 0 or int(probes[3]) <= 0:
                raise ValueError(f"Missing independent audit {r}")
        if r["a"] == "control":
            if (r["mode"] != "partial" or dist != 0.1 or r["path"] != controls.pop(r["b"])
                    or r["checked"] != "Valid"):
                raise ValueError(f"Missed positive control {r}")
            continue
        cases.remove((key(r), r["mode"], dist))
        if (r["proposal"] == "partial" or r["status"] == "Matched") != bool(r["checked"]):
            raise ValueError(f"Missing or extra replay {r}")
        if r["travel"] and not 0 <= float(r["travel"]) <= dist:
            raise ValueError(f"Exceeded travel {r}")
    if cases or controls:
        raise ValueError("Incomplete sweep")
    print(Counter((r["mode"], r["path"]) for r in rows if r["a"] != "control"))


def check_trim(rows, lines):
    with (DOC / "boolean_slivers.csv").open() as data:
        controls = {key(r): r for r in csv.DictReader(data)
                    if r["op"] == "Difference" and r["mode"] == "wide_thin"
                    and r["candidate"] == "Indexed"}
    if [s for s in lines if s.startswith("TRIM_END,")] != [f"TRIM_END,{len(controls)}"]:
        raise ValueError("Missing cleanup footer")
    cases = set(product(controls, LIMITS, ["collapse", "both"]))
    for r in rows:
        limit = float(r["limit"])
        cases.remove((key(r), limit, r["kind"]))
        ref = controls[key(r)]
        removed = int(r["collapses"]) + int(r["simplifications"])
        if (r["control"] != ref["solid"] or not 0 <= float(r["max_move"]) <= limit
                or not 0 <= float(r["bound"]) <= limit
                or int(r["faces"]) + 2 * removed != int(ref["faces"])
                or (r["solid"] == "Valid" and any(r[k] != "true" for k in
                    ("topology", "contact_free", "winding")))):
            raise ValueError(f"Unexpected edit {r}")
    if cases:
        raise ValueError("Missing cleanup trials")
    print(Counter((r["kind"], r["limit"], r["solid"]) for r in rows))


def check_frames(lines, output):
    data = records(lines, "FRAME,")
    costs = records(lines, "COST,")
    names = {("bunny", b, "3", ax) for b, ax in [
        ("teapot", "x"), ("cable", "x"), ("roller", "z"), ("holder", "y")
    ]}
    frames = [(1, 0), (0.5, 0), (1, 0.125), (2, -0.25)]
    expected = set(product(names, frames, [0.25, 256]))
    samples = set(product(names, frames, range(3)))
    for r in data:
        transform = float(r["scale"]), float(r["offset"])
        ulp, limit = float(r["ulp"]), float(r["limit"])
        expected.remove((key(r), transform, limit / ulp))
        if (ulp != transform[0] / 1048576 or not 0 <= float(r["bound"]) <= limit
                or (limit < ulp and int(r["edits"]) != 0)):
            raise ValueError(f"Unexpected control {r}")
    for r in costs:
        transform = float(r["scale"]), float(r["offset"])
        samples.remove((key(r), transform, int(r["round"])))
        if not all(0 < float(r[k]) < math.inf for k in ("prepare", "display", "report", "validate")):
            raise ValueError(f"Invalid timing {r}")
    if expected or samples or lines.count("FRAME_END,4") != 1:
        raise ValueError("Incomplete control")
    save(output, data)
    save(str(Path(output).with_suffix("")) + "_times.csv", costs)


def main(log, output):
    lines = Path(log).read_text().replace(" ... MODEL,", "\nMODEL,").splitlines()
    if (verify_models(lines, MODELS) != NAMES or not any("Adapter " in s and s.endswith(" Metal")
            for s in lines) or not any(s.startswith("test result: ok. 1 passed;") for s in lines)
            or any("FAILED" in s for s in lines)):
        raise ValueError(f"Missing fixtures or failed run {log}")
    if any(s.startswith("FRAME,") for s in lines):
        check_frames(lines, output)
        return
    for name, check in [("MIX", check_mixed), ("SHIP", check_mixed),
                        ("DRIFT", check_drift), ("TRIM", check_trim)]:
        data = records(lines, name + ",")
        if data:
            check(data, lines)
            save(output, data)
            return
    raise ValueError(f"No trial records {log}")


if __name__ == "__main__":
    main(*sys.argv[1:])
