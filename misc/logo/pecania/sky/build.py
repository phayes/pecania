"""Generate pecania SVG or PNG files using the offline editor's star settings.

The starfield uses the same oblique Lambert cylindrical equal-area projection
as the fisher constellation. See FITS["equal-area"] in
misc/logo/checkpoints/C/projection.py for the fitted parameters.

The seven Big Dipper stars form the documented Ojiig core. The Fisher
chart shows a star at the snout and at each paw without naming them.
We estimated those three matches by choosing nearby catalogue stars for
the drawing. Only their association with Ojiig is uncertain.

With no arguments, rebuild the editor, four presets, previews and ZIP.
"""
import argparse
from base64 import b64encode
import csv
import gzip
import json
from pathlib import Path
import re
from subprocess import run
from zipfile import ZipFile, ZIP_DEFLATED

from catalog import CHECKPOINTS, FIELD, CENTER, RADIUS, MASTER, HERE, position

# Shared by the CLI, editor and comparison sheet. The full crop reaches 17.82.
ALL = 18
DEFAULT = 'B'
PRESETS = {
    'A': dict(name='Round', style='round', limit=7.0, accent=4.0, size=100, light=90),
    'B': dict(name='Four points', style='four', limit=7.0, accent=4.6, size=100, light=90),
    'C': dict(name='Bright only', style='four', limit=5.2, accent=3.5, size=122, light=100),
    'D': dict(name='Deep sky', style='eight', limit=ALL, accent=3.9, size=80, light=80),
}
SWITCHES = dict(clear=True, throughMesh=False, hide=False)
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
    56789: '60 Ursae Majoris',                        # hind paw
    52413: 'HD 92668',                                # front paw
}


def settings(preset=DEFAULT, **overrides):
    """Apply only supplied overrides to the selected editor preset."""
    return dict(id=preset, **PRESETS[preset], **SWITCHES) | overrides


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
        epilog='Custom runs write custom.svg beside this script unless you give -o. Use --limit all for the entire disc.')
    p.add_argument('-o', '--output', type=Path, help='Destination .svg or .png file')
    p.add_argument('--preset', choices=PRESETS, type=str.upper, help=f'Starting layout (default {DEFAULT})')
    p.add_argument('--limit', '--magnitude-cutoff', type=slider(2, 13.5, .1, full=True), metavar='MAG',
                   help='Magnitude cutoff, 2.0–13.5 or all')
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
    p.add_argument('--checkpoint-e', dest='hide', action='store_true', help='Hide the starfield for comparison')
    p.add_argument('--background', choices=('transparent', *SURFACES),
                   help='Exterior only, transparent by default as in the editor download')
    args = vars(p.parse_args())
    if 'output' in args and args['output'].suffix.lower() not in ('.svg','.png'):
        p.error('--output must end in .svg or .png')
    return args


def data():
    with (CHECKPOINTS/'C/matches.csv').open() as f:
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
    """Run the same renderer as the browser, including masking and colour mapping."""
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


def build():
    payload=json.dumps(data(),separators=(',',':'))
    html=(HERE/'template.html').read_text().replace('/*DRAW*/',(HERE/'field.js').read_text())
    presets=[settings(key) for key in PRESETS]
    html=html.replace('/*PRESETS*/',json.dumps(presets)).replace('/*DEFAULT*/',json.dumps(DEFAULT))
    (HERE/'studio.html').write_text(html.replace('/*DATA*/',payload))
    images=[]
    labels=[]
    for preset in presets:
        name=preset['id']+'-pecania'
        svg=render(payload,preset)
        write_logo(svg,HERE/(name+'.svg'))
        write_logo(svg,HERE/(name+'.png'))
        images.append(name+'.png')
        limit=preset['limit']
        labels.append(preset['name']+'  ·  '+('all magnitudes' if limit==ALL else f'≤ {limit:.1f}'))
    # Render four labelled cells in one sheet. Keep the exported marks free of labels.
    sheet=['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1600" height="1680"><rect width="100%" height="100%" fill="#070d1e"/>']
    for i,(file,label) in enumerate(zip(images,labels)):
        encoded=b64encode((HERE/file).read_bytes()).decode()
        sheet.append(f'<g transform="translate({800*(i%2)} {840*(i//2)})"><image width="780" height="780" x="10" y="-8" xlink:href="data:image/png;base64,{encoded}"/>'
                     f'<text x="400" y="788" font-family="Helvetica Neue,Arial,sans-serif" font-size="27" text-anchor="middle" fill="#edf4ff"><tspan font-weight="bold" fill="#ffc565">{file[0]}</tspan><tspan dx="15">{label}</tspan></text></g>')
    sheet.append('<path stroke="#243041" d="M800 0V1680M0 840H1600"/></svg>')
    run(['rsvg-convert','-o',str(HERE/'comparison.png')],input=''.join(sheet).encode(),check=True)
    with ZipFile(HERE/'pecania-sky.zip','w',ZIP_DEFLATED) as z:
        for name in ['studio.html','comparison.png','README.md',*images,*(f'{i}-pecania.svg' for i in PRESETS)]:
            z.write(HERE/name,name)


def main():
    args = arguments()
    if not args:
        build()
        print(f"Rebuilt the editor and all presets. Default SVG: {HERE / (DEFAULT+'-pecania.svg')}")
        return
    path = args.pop('output', HERE/'custom.svg')
    background = args.pop('background', 'transparent')
    opts = settings(**args)
    svg = render(json.dumps(data(),separators=(',',':')),opts,background)
    write_logo(svg,path)
    print(path)


if __name__ == '__main__':
    main()
