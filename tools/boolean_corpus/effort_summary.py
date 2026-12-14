"""Print paired comparisons from the checked-in 3.7 evidence, without a GPU."""
import csv
from math import ceil
from statistics import median

from effort import BASE, DOC, LINKS, key


def read(name):
    with (DOC / ("boolean_" + name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def stats(values):
    v = sorted(values)
    return f"{median(v):.2f}/{v[ceil(.95 * len(v)) - 1]:.2f}"


def singletons(name):
    data = read(name)
    times = read(name + "_times")
    baseline = {key(x) for x in data if x["mode"] == "strict" and x["certified"] == "true"}
    control = {key(x): float(x["wall"]) for x in times
               if x["mode"] == "strict" and x["endpoint"] == "checked"}
    if set(control) != set(BASE):
        raise ValueError("Missing reference tasks")
    for m in dict.fromkeys(r["mode"] for r in data):
        live = {key(x): x for x in data if x["mode"] == m and x["candidate"] == "Indexed"}
        paired = baseline & live.keys()
        valid = sum(x["certified"] == "true" for x in live.values())
        passed = sum(x["solid_check"] == "true" for x in live.values())
        agree = sum(x["agrees"] == "true" for x in live.values())
        print(m, f"indexed {len(live)}, checked {valid}, passed {passed}, far {agree}, paired {len(paired)}")
        for ep in ("preview", "diagnostic" if m in LINKS else "checked"):
            sample = {key(r): r for r in times if r["mode"] == m and r["endpoint"] == ep}
            if sample.keys() != control.keys():
                raise ValueError(f"Missing readings {m} {ep}")
            wall = {k: float(x["wall"]) for k, x in sample.items()}
            ratio = [control[k] / wall[k] for k in paired]
            print(f"  {ep} ms {stats(wall[k] for k in paired)} "
                  f"verify {stats(float(sample[k]['verify']) for k in paired)} "
                  f"median ratio {median(ratio):.3f} wins {sum(v > 1 for v in ratio)} "
                  f"total s {sum(wall.values()) / 1000:.3f}")


def isolate():
    data = {(key(x), x["mode"]): x for x in read("isolate")}
    for row in read("effort"):
        control = data[key(row), row["mode"]]
        if row != control:
            raise ValueError(f"Drift since the finish guard {row}")
    strict = {k for (k, m), x in data.items() if m == "strict" and x["certified"] == "true"}
    for mode in dict.fromkeys(m for k, m in data):
        ok = {k for (k, m), x in data.items() if m == mode and x["solid_check"] == "true"}
        print(mode, "final checks", len(ok), "lost", len(strict - ok), "gained", len(ok - strict))


def mixed(name):
    rows = read(name)
    for mode, ep in dict.fromkeys((r["mode"], r["endpoint"]) for r in rows):
        group = [r for r in rows if (r["mode"], r["endpoint"]) == (mode, ep)]
        by_batch = [median(float(x["wall"]) for x in group if int(x["batch"]) == i)
                    for i in range(18)]
        jobs = [x for x in group if x["round"] == "0" and x["jobs"] != "32"]
        print(mode, ep, f"real ms {stats(by_batch[:-1])} total s {sum(by_batch[:-1])/1000:.3f}",
              f"32 boxes ms {by_batch[-1]:.2f}", "returned/checked",
              sum(int(x["returned"]) for x in jobs), sum(int(x["checked"]) for x in jobs))


def edits():
    rows = read("trim")
    for limit, kind in dict.fromkeys((r["limit"], r["kind"]) for r in rows):
        group = [r for r in rows if (r["limit"], r["kind"]) == (limit, kind)]
        passed = {key(x) for x in group if x["solid"] == "Valid"}
        base = {key(x) for x in group if x["control"] == "Valid"}
        print(limit, kind, "edited", sum(float(x["max_move"]) > 0 for x in group),
              "lost", len(base - passed), "gained", len(passed - base),
              "checked", len(passed), "far disagreements", sum(int(x["misses"]) for x in group),
              "ties", sum(int(x["ties"]) for x in group))


if __name__ == "__main__":
    singletons("effort")
    singletons("identity")
    isolate()
    mixed("mixed")
    mixed("shipped")
    edits()
