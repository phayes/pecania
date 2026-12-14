"""Generate the pecania logo from the fisher artwork and star catalogue.

Without arguments, rebuild pecania.svg. Use -o to write a separate SVG or PNG.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path
import re
from subprocess import run

from catalog import FIELD, CENTER, RADIUS, MASTER, HERE, position

# The faintest star in the local catalogue has magnitude 17.82.
ALL = 18
DEFAULTS = dict(limit=6.5, style='four', accent=4.6, size=100, light=90,
                clear=True, throughMesh=False)
SURFACES = {'navy': '#070d1e', 'white': '#ffffff'}

# Documented Big Dipper core, keyed by Hipparcos number in drawing order.
# https://blog.ontarioparks.ca/indigenous-astronomy/
OJIIG_STARS = {
    67301: 'Alkaid',
    65378: 'Mizar',
    62956: 'Alioth',
    59774: 'Megrez',
    54061: 'Dubhe',
    53910: 'Merak',
    58001: 'Phecda',
}
# Estimated matches for the three unlabelled points in the Fisher chart.
# https://jeffersfoundation.org/wp-content/uploads/2022/02/Constellation-Match.pdf#page=5
EXTENSION_STARS = {
    45038: 'Sigma² Ursae Majoris (13 Ursae Majoris)',  # snout
    57399: 'Chi Ursae Majoris (Taiyangshou)',          # hind paw
    52136: 'HD 92095',                                # front paw
}


def slider(low, high, step=1, *, full=False):
    def parse(value):
        if full and value.lower() == 'all':
            return ALL
        number = float(value)
        if not low <= number <= high or abs(number - round(number / step) * step) > 1e-8:
            suffix = ' or all' if full else ''
            raise argparse.ArgumentTypeError(f'expected {low}–{high} in steps of {step}{suffix}')
        return int(number) if step == 1 else number
    return parse


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        argument_default=argparse.SUPPRESS,
        epilog='Use --limit all for the entire disc.')
    p.add_argument('-o', '--output', type=Path, help='Destination .svg or .png file')
    p.add_argument('--limit', '--magnitude-cutoff', type=slider(2, 13.5, .1, full=True), metavar='MAG',
                   help='Magnitude cutoff, 2.0–13.5 or all (default 6.5)')
    p.add_argument('--style', '--bright-stars', choices=('round','four','eight'), help='Bright-star shape')
    p.add_argument('--accent', '--stylize-through', type=slider(2.1, 6.5, .1), metavar='MAG',
                   help='Stylize stars through this magnitude, 2.1–6.5')
    p.add_argument('--size', '--star-size', type=slider(45, 180), metavar='PCT', help='Star size, 45–180 percent')
    p.add_argument('--brightness', '--light', dest='light', type=slider(15, 100), metavar='PCT',
                   help='Star brightness, 15–100 percent')
    p.add_argument('--clear-lettering', dest='clear', action=argparse.BooleanOptionalAction,
                   help='Keep a clear area around the wordmark (on by default)')
    p.add_argument('--through-mesh', dest='throughMesh', action=argparse.BooleanOptionalAction,
                   help='Show stars through the fisher (off by default)')
    p.add_argument('--background', choices=('transparent', *SURFACES),
                   help='Exterior only, transparent by default')
    args = vars(p.parse_args())
    if 'output' in args and args['output'].suffix.lower() not in ('.svg','.png'):
        p.error('--output must end in .svg or .png')
    return args


def data():
    with (HERE/'matches.csv').open() as f:
        matches = list(csv.DictReader(f))
    linked = {int(r['at_id']):complex(float(r['x']),float(r['y'])) for r in matches}
    assert set(linked)==set(map(int,re.findall('id="at-([0-9]+)"',MASTER)))
    names = {}
    for row in matches:
        if row['role'] not in ('core', 'snout', 'hind-paw', 'front-paw'):
            continue
        hip = int(row['hip'])
        group = OJIIG_STARS if row['role'] == 'core' else EXTENSION_STARS
        names[row['at_id']] = dict(name=group[hip], hip=hip, role=row['role'])
    assert {star['hip'] for star in names.values()} == OJIIG_STARS.keys() | EXTENSION_STARS.keys()
    stars, seen = [], set()
    with gzip.open(FIELD,'rt') as f:
        for r in csv.DictReader(f):
            key, p = int(r['id']), position(r)
            assert abs(p-CENTER)<=RADIUS and key not in seen
            seen.add(key)
            if key in linked:
                assert abs(p-linked[key]) < .0071
                continue
            stars.append([round(p.real,2),round(p.imag,2),float(r['mag']),
                          float(r['ci']) if r['ci'] else None,key])
    assert seen.intersection(linked)=={k for k,p in linked.items() if abs(p-CENTER)<=RADIUS}
    stars.sort(key=lambda s:s[2])
    return dict(base=MASTER,names=names,stars=stars,disc=[CENTER.real,CENTER.imag,RADIUS])


def render(payload, options, background='transparent'):
    """Render the starfield, including masking and colour mapping."""
    result = run(['node', str(HERE/'field.js'), json.dumps(options)],
                 input=payload, text=True, capture_output=True, check=True)
    svg = result.stdout
    if background != 'transparent':
        paper = f'<rect width="100%" height="100%" fill="{SURFACES[background]}"/>'
        svg = svg.replace('</metadata>', '</metadata>'+paper, 1)
    return svg


def write_logo(svg, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == '.png':
        run(['rsvg-convert','-w','1344','-o',str(path)],input=svg.encode(),check=True)
    else:
        path.write_text(svg, encoding='utf-8')


def main():
    args = arguments()
    path = args.pop('output', HERE / 'custom.svg' if args else HERE.parent / 'pecania.svg')
    background = args.pop('background', 'transparent')
    svg = render(json.dumps(data(), separators=(',', ':')), DEFAULTS | args, background)
    write_logo(svg, path)
    print(path)


if __name__ == '__main__':
    main()
