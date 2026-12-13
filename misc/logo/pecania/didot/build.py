"""Set dotless Didot between the visible edges of Checkpoint C's outer paws."""
import json
from pathlib import Path
import re
from subprocess import run
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
SOURCE = (HERE.parent / 'svg/12-didot.svg').read_text()
prefix, rest = SOURCE.split('<g id="wordmark"')
ANIMAL = prefix[prefix.index('<g id="fisher"'):].strip()
source = ET.fromstring(SOURCE)
word = source.find('.//*[@id="wordmark"]')
BASE_SCALE = float(re.search(r'scale\(([\d.]+)\)', word[0].get('transform'))[1])
# The columns trade size for letter spacing. Rows vary the gap under the paws.
STUDIES = [(chr(65 + row*3 + col), size, gap)
           for row, gap in enumerate((18, 44, 72, 104))
           for col, size in enumerate((80, 100, 112))]
DEFAULT = 'D'


def edge(star, sign):
    dot = source.find(f'.//*[@id="at-{star}"]')
    return round(float(dot.get('cx')) + sign*float(dot.get('r')), 3)


LEFT, RIGHT = edge(1273440, -1), edge(1019561, 1)
PAW_LINE = 696.66  # Lower tip of the rear paw star, 656.66 + 40.


def letters():
    # Outlined #12 contains a closed dot, then a separate closed stem.
    result = []
    for index, glyph in enumerate(word[0]):
        x, y = map(float, re.findall(r'-?[\d.]+', glyph.get('transform')))
        d = glyph.get('d')
        if index == 5:
            dot, stem, _ = d.split('Z')
            assert ' -214.5' in dot and ' -128.699' in stem
            d = stem.strip() + ' Z'
        # In these seven outlines the extrema fall on path endpoints.
        coords = list(map(float, re.findall(r'-?[\d.]+', d)))
        xs, ys = coords[::2], coords[1::2]
        result.append((x, y, d, x+min(xs), x+max(xs), y+min(ys)))
    assert len(result) == 7
    return result


GLYPHS = letters()
X0, X1 = GLYPHS[0][3], GLYPHS[-1][4]
# Right side of the final Didot a's long vertical segment, in outline units.
STEM = 116.699
assert f'{STEM} -91.199 L {STEM} -16.5' in GLYPHS[-1][2]
OVERHANG = X1 - (GLYPHS[-1][0] + STEM)
TOP = min(g[5] for g in GLYPHS)
METRICS = dict(left=LEFT, right=RIGHT, bottom=PAW_LINE, scale=BASE_SCALE,
               width=X1-X0, overhang=OVERHANG, origins=[(x-X0, y-TOP) for x,y,*_ in GLYPHS])


def wordmark(size, gap, *, align_stem=True):
    scale = size*BASE_SCALE/100
    width = X1-X0 - (OVERHANG if align_stem else 0)
    extra = ((RIGHT-LEFT)/scale - width)/6
    paths = []
    for k, (x, y, d, *_) in enumerate(GLYPHS):
        paths.append(f'<path transform="translate({x-X0+k*extra:.7f} {y-TOP:.4f})" d="{d}"/>')
    pos = f'translate({LEFT} {PAW_LINE+gap:.2f}) scale({scale:.9f})'
    return (f'<g id="wordmark" data-font="Didot" aria-label="pecania" fill="#091f36" transform="{pos}">\n'
            + '\n'.join(paths) + '\n</g>')


def build():
    out = HERE / 'svg'
    out.mkdir(exist_ok=True)
    board = [prefix.split('<desc>')[0].replace('2240','2160').replace('1120','1680')
             .replace('pecania · Didot', 'pecania · Didot variations'),
             '<defs>', ANIMAL, '</defs>']
    files = []
    for i, (key, size, gap) in enumerate(STUDIES):
        lettering = wordmark(size, gap)
        art = prefix + lettering + '\n</g>\n</svg>\n'
        path = out/f'{key}-pecania.svg'
        path.write_text(art)
        files.append(path)
        if key == DEFAULT:
            preview = art
            stem = HERE/'pecania-stem.svg'
            stem.write_text(art)
            files.append(stem)
        board.append(f'<a xlink:href="svg/{path.name}"><g transform="translate({i%3*720} {i//3*420})">')
        board.append('<rect width="720" height="420" fill="#fff8ee" stroke="#e3dace"/>')
        board.append('<g transform="translate(46.8 -1) scale(.29)"><use xlink:href="#fisher"/>')
        board.append(lettering.replace('id="wordmark"',f'id="wordmark-{key}"')+'</g>')
        board.append(f'<text x="360" y="377" text-anchor="middle" fill="#091f36" font-size="24" font-family="Helvetica Neue,Arial,sans-serif"><tspan font-weight="bold" fill="#b74a0a">{key}</tspan><tspan dx="15">{size}% · gap {gap}</tspan></text></g></a>')
    sheet = HERE/'comparison.svg'
    sheet.write_text('\n'.join(board+['</svg>','']))
    (HERE/'pecania.svg').write_text(preview)
    for name, width in [('comparison',2160), ('pecania',1344), ('pecania-stem',1344)]:
        run(['rsvg-convert',str(HERE/f'{name}.svg'),'-w',str(width),'-o',str(HERE/f'{name}.png')],check=True)
    page = (HERE/'template.html').read_text().replace('<!--LOGO-->', preview)
    settings = dict(studies=STUDIES, initial=DEFAULT, metrics=METRICS)
    (HERE/'studio.html').write_text(page.replace('/*SETTINGS*/', json.dumps(settings)))
    with ZipFile(HERE/'pecania-didot.zip', 'w', ZIP_DEFLATED) as archive:
        for f in [sheet, HERE/'studio.html', HERE/'pecania.svg', *files]:
            archive.write(f, f.relative_to(HERE))


if __name__ == '__main__':
    build()
