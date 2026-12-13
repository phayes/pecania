"""Extract the local AT-HYG v3.2 catalogue from the two original CSV gzip files."""
import csv
import gzip
from pathlib import Path
import sys

from projection import position
from target import SIZE

FIELD = Path(__file__).with_name("field.csv.gz")
COLUMNS = "id hip tyc ra dec mag ci".split()


def visible(p, margin=0):
    return -margin <= p.real < SIZE[0] + margin and -margin <= p.imag < SIZE[1] + margin


def extract(paths):
    # The second file continues the same table without a second header.
    with gzip.open(FIELD, "wt", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(COLUMNS)
        for part, filename in enumerate(paths):
            with gzip.open(filename, "rt", newline="") as stream:
                rows = csv.reader(stream)
                if part == 0:
                    header = next(rows)
                    indices = [header.index(k) for k in COLUMNS]
                for row in rows:
                    if not 15 < float(row[13]) < 89:
                        continue
                    r = dict(zip(COLUMNS, (row[k] for k in indices)))
                    if visible(position(r), 30):
                        writer.writerow(r.values())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 field.py athyg_v32-1.csv.gz athyg_v32-2.csv.gz")
    extract(sys.argv[1:])
