"""Rebuild the MopMesh Fisher from the local HYG v4.1 field using Python 3.10+."""
import argparse
import csv
from itertools import combinations, pairwise
from math import cos, degrees, radians, sin
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELD = HERE / "stars.csv"
WIDTH, HEIGHT = 1780, 810

# HIP numbers, in drawing order. The seven main stars run from tail to body.
OJIIG = [67301, 65378, 62956, 59774, 54061, 53910, 58001, 59774]
# Inferred for the mark. The chart does not give catalogue IDs for these.
SNOUT, REAR, FRONT = 46733, 57399, 50513
EYE = 49291
EXTENSIONS = [[54061, SNOUT], [58001, REAR], [53910, FRONT]]
OUTLINE = [
    # Tail crest, back and nape
    68536, 68560, 68290, 68087, 67686, 67020, 66084, 64208, 62008, 61013,
    59178, 56933, 54555, 53256,
    # Ear, forehead, snout and throat
    52877, 52410, 51517, 50933, 49517, 48531, SNOUT,
    49182, 50024, 51079, 51253,
    # Near foreleg and paw
    50689, 50125, 49708, 49150, 51051, 51910, 52755,
    # Far foreleg and tucked belly
    53748, 53393, 52876, 52495, 54384, 54518, 54501, 56526,
    # Near hind leg
    57156, 56885, 56477, 55682, 57329, 58269, 59024,
    # Far hind leg and haunch
    59381, 59268, 58805, 59917, 60481, 60125, 59538, 59183, 59514,
    # Tail underside
    62631, 64191, 65727, 67263, 67582, 68233,
]
INSIDE = [56944, 52749, 52072, 51391, 51952, EYE]


def project(ra, dec):
    """Stereographic sky view, east left, rotated clockwise as a whole."""
    a, d, c, angle = map(radians, (15 * ra - 179, dec, 55, 25))
    k = 2 / (1 + sin(d) * sin(c) + cos(d) * cos(c) * cos(a))
    x = -cos(d) * sin(a)
    y = sin(c) * cos(d) * cos(a) - cos(c) * sin(d)
    return (991.22528 + 411.21594j) + 35.7 * degrees(k) * complex(x, y) * complex(cos(angle), sin(angle))


def catalog(path):
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            p = project(float(row["ra"]), float(row["dec"]))
            if 0 <= p.real < WIDTH and 0 <= p.imag < HEIGHT:
                yield row, p


def extract(path):
    fields = "id hip proper ra dec mag ci".split()
    rows = [row for row, _ in catalog(path)]
    if not rows or path.resolve() == FIELD:
        raise ValueError("Pass the full HYG v4.1 catalogue for extraction")
    with FIELD.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def side(a, b, c):
    return ((b - a).conjugate() * (c - a)).imag


def triangulate(points):
    """Keep the outline and main lines fixed. Add short noncrossing chords."""
    boundary = list(pairwise(OUTLINE + OUTLINE[:1]))
    spine = [edge for chain in [OJIIG, *EXTENSIONS] for edge in pairwise(chain)]
    fixed = {tuple(sorted(e)) for e in boundary + spine}
    edges = fixed.copy()

    def inside(p):
        crossings = 0
        for i, j in boundary:
            a, b = points[i], points[j]
            if (a.imag > p.imag) != (b.imag > p.imag):
                crossings += (side(a, b, p) > 0) == (b.imag > a.imag)
        return crossings % 2

    def crosses(i, j, u, v):
        a, b, c, d = points[i], points[j], points[u], points[v]
        return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0

    for i in points.keys() - set(OUTLINE):
        if not inside(points[i]):
            raise ValueError(f"HIP {i} outside outline")
    if any(crosses(*e, *f) for e, f in combinations(fixed, 2)):
        raise ValueError("Crossing outline or major lines")
    if not all(inside((points[i] + points[j]) / 2) for i, j in spine):
        raise ValueError("Major line outside silhouette")

    # Euler's formula for a triangulated polygon with interior vertices.
    target = 3 * len(points) - 3 - len(boundary)
    candidates = combinations(sorted(points), 2)
    for i, j in sorted(candidates, key=lambda e: abs(points[e[0]] - points[e[1]])):
        if len(edges) == target:
            break
        if (i, j) not in edges and inside((points[i] + points[j]) / 2):
            if not any(crosses(i, j, u, v) for u, v in edges):
                edges.add((i, j))
    if len(edges) != target:
        raise ValueError("Incomplete mesh. Check for duplicate vertices")
    return sorted(edges - fixed)


def blend(a, b, t):
    t = min(1, max(0, t))
    return "#" + "".join(f"{round(int(a[i:i+2],16)*(1-t)+int(b[i:i+2],16)*t):02x}"
                         for i in (1,3,5))


def stellar_color(ci):
    # Display palette keyed to the Johnson B-V colour index.
    stops = [(-0.3, "#91baff"), (0.1, "#d4e6ff"), (0.55, "#fff9f1"),
             (1.1, "#ffc57b"), (1.7, "#ff8a56")]
    if not ci:
        return "#f2f5ff"
    bv = float(ci)
    for (x, a), (y, b) in pairwise(stops):
        if bv <= y:
            return blend(a, b, (bv - x) / (y - x))
    return stops[-1][1]


def xy(p):
    return f"{p.real:.2f},{p.imag:.2f}"


def render(mark):
    stars = list(catalog(FIELD))
    primary = set(OJIIG).union(*EXTENSIONS)
    selected = primary.union(OUTLINE, INSIDE)
    nodes = {int(s["hip"]): (s, p) for s, p in stars if s["hip"] and int(s["hip"]) in selected}
    points = {i: p for i, (_, p) in nodes.items()}
    if selected - points.keys():
        raise ValueError(f"Missing HIP stars {sorted(selected - points.keys())}")
    edges = triangulate(points)

    def path(ids):
        return "M" + " ".join(xy(points[i]) for i in ids)

    out = []
    add = out.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">')
    add('<title id="title">MopMesh · Ojiig</title>')
    add('<desc id="desc">A fisher in stride. Bright lines trace seven stars along the tail and body and extend to the snout and paws. Finer triangles link neighbouring stars.</desc>')
    add('<metadata>Stellar data adapted from HYG v4.1 by David Nash, https://github.com/astronexus/HYG-Database under https://creativecommons.org/licenses/by-sa/4.0/</metadata>')
    add('''<defs>
  <radialGradient id="sky" cx="54%" cy="45%" r="69%">
    <stop stop-color="#0c2138"/><stop offset="1" stop-color="#030813"/>
  </radialGradient>
  <radialGradient id="glow">
    <stop stop-color="#aeedff" stop-opacity=".8"/><stop offset=".35" stop-color="#46beff" stop-opacity=".26"/><stop offset="1" stop-color="#2b9cff" stop-opacity="0"/>
  </radialGradient>
</defs>''')

    def circle(p, r, color, attrs=""):
        add(f'<circle cx="{p.real:.2f}" cy="{p.imag:.2f}" r="{r:.2f}" fill="{color}"{attrs}/>')

    if not mark:
        add('<rect width="100%" height="100%" fill="url(#sky)"/>')
        add('<g id="starfield">')
        for s, p in stars:
            if s["hip"] and int(s["hip"]) in selected:
                continue
            m = float(s["mag"])
            r = 0.35 + 1.1 * 10**((6 - m) * 0.126)
            alpha = max(.19, min(.97, 1.39 - m * .112))
            if m < 5:
                circle(p, r * 4.8, "url(#glow)", ' opacity=".46"')
            circle(p, r, stellar_color(s["ci"]), f' opacity="{alpha:.2f}" id="hyg-{s["id"]}"')
        add('</g>')

    add('<g id="fisher">')
    lines = "".join(path(e) for e in edges)
    add('<g stroke="#a0d4e8" opacity=".78" stroke-width="2.25" fill="none">')
    add(f'<path id="mesh" d="{lines}"/>')
    add(f'<path id="contour" d="{path(OUTLINE)}Z"/>')
    add('</g>')
    add('<g stroke="#e7fcff" stroke-width="8" fill="none">')
    add(f'<path id="ojiig" d="{path(OJIIG)}"/>')
    for name, chain in zip(("snout", "hind-paw", "front-paw"), EXTENSIONS, strict=True):
        add(f'<path id="{name}" d="{path(chain)}"/>')
    add('</g>')
    add('<g id="vertices">')
    for i in sorted(selected):
        s, p = nodes[i]
        color = stellar_color(s["ci"])
        mag = float(s["mag"])
        if i in OJIIG or i in (SNOUT, REAR, FRONT):
            r = max(11.5, 20.5 - mag * 2.05)
            circle(p, r * 3.1, "url(#glow)")
            circle(p, r * 1.32, "#07172c", f' stroke="{color}" stroke-width="1.5"')
            add(f'<g id="hip-{i}" transform="translate({p.real:.2f},{p.imag:.2f}) scale({r:.3f})"><path fill="{color}" d="M0 -1.85 L.22 -.82 .43 -.52 .78 -.23 1.55 0 .78 .23 .43 .52 .22 .82 0 1.85 -.22 .82 -.43 .52 -.78 .23 -1.55 0 -.78 -.23 -.43 -.52 -.22 -.82Z"/><circle r=".31" fill="#fff"/></g>')
        elif i == EYE:
            circle(p, 11, "#07172c")
            circle(p, 6.5, color, f' id="hip-{i}"')
        else:
            circle(p, max(2.5, 7.4 - mag * .46), color, f' id="hip-{i}"')
    add('</g></g></svg>')
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, help="refresh stars.csv from the full hygdata_v41.csv")
    parser.add_argument("--mark", action="store_true", help="omit sky and unlinked stars")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    if args.catalog:
        extract(args.catalog)
    output = args.output or HERE / ("mopmesh-mark.svg" if args.mark else "mopmesh.svg")
    output.write_text(render(args.mark), encoding="utf-8")
