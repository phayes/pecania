"""Extract the entire circular footprint from the two AT-HYG v3.2 parts."""
import csv
import gzip
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
CHECKPOINTS = HERE.parents[1]/'checkpoints'
sys.path.insert(0, str(CHECKPOINTS/'C'))
from projection import position

MASTER = (CHECKPOINTS/'E/pecania-orbit.svg').read_text()
DISC = ET.fromstring(MASTER).find('.//*[@id="disc"]')
CENTER = complex(float(DISC.get('cx')),float(DISC.get('cy')))
RADIUS = float(DISC.get('r'))
FIELD = HERE/'disc.csv.gz'
FIELDS = 'id hip proper ra dec mag ci'.split()


def extract(paths):
    count = 0
    with gzip.open(FIELD, 'wt', newline='') as out:
        writer = csv.DictWriter(out, FIELDS, lineterminator='\n')
        writer.writeheader()
        for part, path in enumerate(paths):
            with gzip.open(path, 'rt', newline='') as stream:
                rows = csv.reader(stream)
                if not part:
                    header = next(rows)
                    columns = [header.index(k) for k in FIELDS]
                for row in rows:
                    r = dict(zip(FIELDS,(row[i] for i in columns)))
                    if abs(position(r)-CENTER) <= RADIUS:
                        writer.writerow(r)
                        count += 1
    print(f'{count:,} rows in the disc')


if __name__ == '__main__':
    if len(sys.argv)!=3:
        sys.exit('Pass the two AT-HYG gzip parts in order')
    extract(sys.argv[1:])
