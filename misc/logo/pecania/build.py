"""Build outlined pecania wordmarks from the fixed Checkpoint C SVG."""
from pathlib import Path
import csv
import re
from subprocess import check_output
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
C = HERE.parent / "checkpoints" / "C"
INK, BLUE, AMBER, PAPER = "#091f36", "#126aa0", "#db620b", "#fff8ee"
CENTER, TOP = 1112, 716
W, H = 2240, 1120
# Display name, PostScript name, tracking in em, visible width at full size
FONTS = [
    ("Poppins Bold", "Poppins-Bold", -.035, 1230),
    ("Futura Bold", "Futura-Bold", -.012, 1210),
    ("Avenir Next Demi Bold", "AvenirNext-DemiBold", .008, 1190),
    ("Futura Medium", "Futura-Medium", .025, 1170),
    ("Arial Rounded MT Bold", "ArialRoundedMTBold", -.018, 1200),
    ("DIN Alternate Bold", "DINAlternate-Bold", .04, 1140),
    ("Space Mono Bold", "SpaceMono-Bold", -.035, 1200),
    ("Rockwell", "Rockwell-Regular", .012, 1190),
    ("Optima Bold", "Optima-Bold", .025, 1180),
    ("Alegreya Bold", "Alegreya-Bold", .014, 1160),
    ("Baskerville SemiBold", "Baskerville-SemiBold", .035, 1170),
    ("Didot", "Didot", .06, 1180),
]
SVG = '{http://www.w3.org/2000/svg}'
XLINK = '{http://www.w3.org/1999/xlink}href'


def fisher():
    source = ET.parse(C / 'fisher-mark.svg')
    with (C / 'matches.csv').open() as f:
        stars = list(csv.DictReader(f))
    assert len(stars) == 116
    parts = ['<g id="fisher" fill="none" stroke-linejoin="round">']
    for names, color, width in [
        (('contour', 'mesh'), BLUE, 3.65),
        (('ojiig', 'snout', 'hind-paw', 'front-paw'), INK, 13.5)
    ]:
        parts.append(f'<g stroke="{color}" stroke-width="{width}">')
        for name in names:
            d = source.find(f'.//*[@id="{name}"]').get('d')
            parts.append(f'<path id="{name}" d="{d}"/>')
        parts.append('</g>')
    parts.append(f'<g id="vertices" fill="{BLUE}">')
    # Draw minor stars first so the paw highlights cover nearby points.
    for i in reversed(range(len(stars))):
        row = stars[i]
        x, y, key = row['x'], row['y'], row['at_id']
        if i < 10:
            # The two warm highlights are Dubhe and the rear paw.
            color = AMBER if row['hip'] in ('54061', '56789') else INK
            parts.append(f'<g id="at-{key}" transform="translate({x} {y})" fill="{color}">'
                         '<path d="M0 -40 16 -16 40 0 16 16 0 40 -16 16 -40 0 -16 -16Z"/>'
                         f'<path fill="{PAPER}" d="M0 -17 7 -7 17 0 7 7 0 17 -7 7 -17 0 -7 -7Z"/></g>')
        elif i == 10:
            parts.append(f'<circle id="at-{key}" cx="{x}" cy="{y}" r="9" fill="{INK}" stroke="{PAPER}" stroke-width="3"/>')
        else:
            r = max(4.0, 7.9 - .32*float(row['mag']))
            parts.append(f'<circle id="at-{key}" cx="{x}" cy="{y}" r="{r:.2f}"/>')
    parts.append('</g></g>')
    return '\n'.join(parts)


def font_files():
    lines = check_output(['fc-list', '--format', r'%{postscriptname}|%{file}|%{index}\n'], text=True)
    return {name: (fn, index) for name,fn,index in (line.split('|') for line in lines.splitlines())}


def lettering(files, ps, tracking, width):
    # hb-view shapes the word with kerning. Resolve its SVG references to paths.
    fn, index = files[ps]
    raw = check_output(['hb-view', '--output-format=svg', '--font-size=300',
                        '--face-index='+index, fn, 'pecania'])
    doc = ET.fromstring(raw)
    letters = []
    xs, ys = [], []
    for k, use in enumerate(doc.iter(SVG+'use')):
        glyph_id = use.get(XLINK)[1:]
        outline = doc.find(f'.//*[@id="{glyph_id}"]//{SVG}path').get('d')
        assert set(re.findall('[A-Za-z]', outline)) <= set('MCLZ')
        x = float(use.get('x')) + k*tracking*300
        y = float(use.get('y'))
        coords = [float(v) for v in re.findall(r'-?\d+(?:\.\d+)?',outline)]
        xs.extend(x+v for v in coords[::2])
        ys.extend(y+v for v in coords[1::2])
        d = re.sub(r'-?\d+\.\d+', lambda m: str(round(float(m[0]), 3)), outline)
        letters.append(f'<path transform="translate({x:.3f} {y:.3f})" d="{d}"/>')
    assert len(letters) == 7
    scale = width/(max(xs)-min(xs))
    height = scale*(max(ys)-min(ys))
    print(f'{ps:25} {width} × {height:.0f}')
    assert TOP + height < H - 7
    pos = f'translate({CENTER-width/2:g} {TOP}) scale({scale:.7f}) translate({-min(xs):.3f} {-min(ys):.3f})'
    return f'<g transform="{pos}" fill="{INK}" aria-label="pecania">\n'+'\n'.join(letters)+'\n</g>'


def header(w,h,title):
    return (f'<svg xmlns="{SVG[1:-1]}" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">\n'
            f'<title>{title}</title>\n'
            '<metadata>Fisher geometry from Checkpoint C. AT-HYG v3.2 by David Nash, https://github.com/astronexus/ATHYG-Database, adapted under https://creativecommons.org/licenses/by-sa/4.0/</metadata>\n'
            f'<rect id="paper" width="100%" height="100%" fill="{PAPER}"/>\n')


def main():
    animal = fisher()
    files = font_files()
    out = HERE / 'svg'
    out.mkdir(exist_ok=True)
    board = [header(1920, 1536, 'pecania · type comparison'), '<defs>', animal, '</defs>']
    for n, (label, ps, tracking, width) in enumerate(FONTS):
        num = f'{n+1:02d}'
        filename = f'{num}-{label.lower().replace(" ", "-")}.svg'
        word = lettering(files, ps, tracking, width)
        logo = (header(W,H,'pecania · '+label)
                + '<desc>A fisher formed by Ojiig and a mesh of stars, above the name pecania.</desc>\n'
                + '<g transform="translate(40 -52)">\n'+animal+'\n'
                + f'<g id="wordmark" data-font="{label}">{word}</g>\n</g>\n</svg>\n')
        (out / filename).write_text(logo)
        col, row = n%3, n//3
        board.append(f'<a xlink:href="svg/{filename}"><g transform="translate({640*col} {384*row})">')
        board.append('<rect width="640" height="384" fill="transparent"/>')
        if col:
            board.append('<path stroke="#ded9cf" d="M0 0V384"/>')
        if row:
            board.append('<path stroke="#ded9cf" d="M0 0H640"/>')
        board.append(f'<g transform="translate(40 4) scale(.26)"><use xlink:href="#fisher"/>{word}</g>')
        board.append(f'<text x="320" y="339" font-family="Helvetica Neue,Arial,sans-serif" font-size="22" fill="{INK}" text-anchor="middle">'
                     f'<tspan fill="#b44e08" font-weight="bold">{num}</tspan><tspan dx="14">{label}</tspan></text></g></a>')
    (HERE/'comparison.svg').write_text('\n'.join(board+['</svg>','']))
    with ZipFile(HERE/'pecania-svg.zip', 'w', ZIP_DEFLATED) as archive:
        archive.write(HERE/'comparison.svg', 'comparison.svg')
        for path in sorted(out.glob('*.svg')):
            archive.write(path, 'svg/'+path.name)


if __name__ == '__main__':
    main()
