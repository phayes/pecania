"""Check an untimed corpus log before writing any CSV, including optional Bunny runs."""
import csv
import hashlib
import itertools
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
NAMES = "bunny teapot spot bob blub oloid cable holder roller gear grille spacer".split()


def verify_models(lines, directory):
    models = [line.split(",")[1:] for line in lines if line.startswith("MODEL,")]
    names = [name for name, _ in models]
    if names not in (NAMES, NAMES[1:]):
        raise ValueError("Expected one full set of model fingerprints")
    hashes = {file: sha for sha, file in
              (line.split() for line in (HERE / "prepared.sha256").read_text().splitlines())}
    for name, fingerprint in models:
        path = directory / f"{name}.off"
        data = path.read_bytes()
        value = 0xcbf29ce484222325
        for byte in data:
            value = ((value ^ byte) * 0x100000001b3) & 0xffffffffffffffff
        if hashlib.sha256(data).hexdigest() != hashes[path.name] or f"{value:016x}" != fingerprint:
            raise ValueError(f"Fixture mismatch for {name}")
    return names


def expected(names):
    yield ("control", "partial", "0", "-", "10")
    yield ("control", "collision", "0", "-", "10")
    for i, a in enumerate(names):
        for turn in ("0", "30"):
            yield (a, a, "3", "copy", turn)
        for b, size, turn, axis in itertools.product(names[i + 1:], ("3", "1.5"), ("0", "30"), "xyz"):
            yield (a, b, size, axis, turn)


def main(log, directory=HERE.parents[1] / "prior_art/boolean-corpus"):
    lines = Path(log).read_text().splitlines()
    names = verify_models(lines, Path(directory))
    keys = list(expected(names))
    if (lines.count(f"CORPUS_COMPLETE,{len(keys)}") != 1
            or not any(line.startswith("test result: ok.") for line in lines)
            or any("FAILED" in line for line in lines)):
        raise ValueError("Missing or failed test")
    records = csv.DictReader(line.removeprefix("CORPUS,") for line in lines if line.startswith("CORPUS,"))
    rows = list(records)
    for row, key in zip(rows, keys, strict=True):
        if None in row or None in row.values() or tuple(row[k] for k in ("a", "b", "extent", "axis", "turn")) != key:
            raise ValueError(f"Missing or malformed row for {key}")
        if row["output"] != "Valid" and row["faces"] != "0":
            raise ValueError(f"Refusal published geometry for {key}")
        if key[0] == "control":
            collision = key[1] == "collision"
            expected_route = "retry" if collision else "partial"
            if (row["route"] != expected_route or row["output"] != "Valid"
                    or (collision and row["first_fault"] != "Intersection")):
                raise ValueError(f"Unexpected control result for {key}")
        elif row["route"] == "cut" and row["contacts"] != row["observed"]:
            raise ValueError(f"Different CPU and GPU contact counts for {key}")
    writer = csv.DictWriter(sys.stdout, fieldnames=records.fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
