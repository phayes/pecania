"""Match a designed silhouette to AT-HYG stars and draw the resulting wireframe."""
from pathlib import Path
import csv
import gzip
from collections import defaultdict
import sys

import target as t
from field import FIELD, visible
from projection import position

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "A"))
import fisher as style


def load_stars():
    with gzip.open(FIELD, "rt") as f:
        return {int(r["id"]): (position(r), r) for r in csv.DictReader(f)}


def match(stars):
    # Anchor the seven known stars by HIP, then prefer bright stars near each
    # designed landmark. For small contour vertices, prioritise distance.
    hips = {int(r["hip"]): i for i, (_, r) in stars.items() if r["hip"]}
    selected = [hips[hip] for hip in t.HIP]
    goals = t.CORE + t.FEATURES + t.OUTLINE + t.INNER
    for k, goal in enumerate(goals[len(selected):]):
        x = complex(*goal)
        weight = 6 if k < 3 else (1.8 if k == 3 else .45)
        def score(i):
            p, row = stars[i]
            return abs(p - x)**2 + (weight * float(row["mag"]))**2
        options = [i for i,(p,r) in stars.items() if abs(p-x) < 36 and i not in selected]
        selected.append(min(options, key=score))
    points = {i: stars[i][0] for i in selected}
    return selected, points, goals


def mesh(ids, points):
    # Reuse the existing constrained triangulator with AT-HYG IDs in this process.
    style.OJIIG = ids[:7] + [ids[3]]
    style.EXTENSIONS = [[ids[4],ids[7]], [ids[6],ids[8]], [ids[5],ids[9]]]
    style.OUTLINE = ids[11:11+len(t.OUTLINE)]
    return style.triangulate(points)


def draw(stars, ids, pts, edges, transparent):
    def path(indices):
        return "M" + " ".join(style.xy(pts[i]) for i in indices)
    w, h = t.SIZE
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
           '<title>MopMesh · Fisher in stride</title>',
           '<desc>Seven stars of Ojiig form the tail and body of a walking fisher. Bright branches lead to its muzzle and paws.</desc>',
           '<metadata>AT-HYG v3.2 by David Nash, https://github.com/astronexus/ATHYG-Database, adapted under https://creativecommons.org/licenses/by-sa/4.0/</metadata>',
           """<defs>
<radialGradient id="sky"><stop stop-color="#0c2138"/><stop offset="1" stop-color="#030813"/></radialGradient>
<radialGradient id="glow"><stop stop-color="#aeedff" stop-opacity=".8"/><stop offset=".35" stop-color="#46beff" stop-opacity=".26"/><stop offset="1" stop-color="#2b9cff" stop-opacity="0"/></radialGradient>
</defs>"""]
    add = out.append

    def dot(p, r, fill, extra=""):
        add(f'<circle cx="{p.real:.2f}" cy="{p.imag:.2f}" r="{r:.2f}" fill="{fill}"{extra}/>')

    if not transparent:
        add('<rect width="100%" height="100%" fill="url(#sky)"/><g id="starfield">')
        # Batch faint stars by magnitude and colour to avoid tens of thousands of SVG nodes.
        faint = defaultdict(list)
        for i,(p,row) in stars.items():
            if i in pts or not visible(p):
                continue
            m = float(row["mag"])
            if m >= 7:
                color = round(float(row["ci"]) * 6) / 6 if row["ci"] else None
                faint[round(m * 4) / 4, color].append("M" + style.xy(p) + "h.001")
                continue
            r = .22 + 1.45 * 10**((6 - m) * .135)
            alpha = max(.07, min(.97, 1.76 - m*.146))
            if m < 5:
                dot(p, r*5, "url(#glow)", ' opacity=".46"')
            dot(p, r, style.stellar_color(row["ci"]), f' opacity="{alpha:.2f}" id="at-{i}"')
        add('<g stroke-linecap="round" fill="none" id="faint-stars">')
        for (m, ci), paths in faint.items():
            diameter = .44 + 2.9 * 10**((6 - m) * .135)
            alpha = max(.07, min(.97, 1.76 - m*.146))
            col = style.stellar_color(str(ci) if ci is not None else "")
            add(f'<path stroke="{col}" stroke-width="{diameter:.2f}" opacity="{alpha:.2f}" d="{"".join(paths)}"/>')
        add('</g></g>')

    add('<g id="fisher"><g stroke="#a0d4e8" opacity=".78" stroke-width="2.25" fill="none">')
    add(f'<path id="contour" d="{path(style.OUTLINE)}Z"/>')
    add('<path id="mesh" d="' + "".join(path(e) for e in edges) + '"/></g>')
    add('<g stroke="#e7fcff" stroke-width="8" fill="none">')
    add(f'<path id="ojiig" d="{path(style.OJIIG)}"/>')
    for name, branch in zip(["snout", "hind-paw", "front-paw"], style.EXTENSIONS):
        add(f'<path id="{name}" d="{path(branch)}"/>')
    add('</g><g id="vertices">')
    for k,i in enumerate(ids):
        p = pts[i]
        row = stars[i][1]
        m, col = float(row["mag"]), style.stellar_color(row["ci"])
        if k < 10:
            r = max(14, 24 - 2.15*m)
            dot(p, r*3.2, "url(#glow)")
            dot(p, r*1.25, "#07172c", f' stroke="{col}" stroke-width="1.5"')
            add(f'<g id="at-{i}" transform="translate({style.xy(p)}) scale({r:.3f})">'
                f'<path fill="{col}" d="M0 -1.85 L.22 -.82 .43 -.52 .78 -.23 1.55 0 .78 .23 .43 .52 .22 .82 0 1.85 -.22 .82 -.43 .52 -.78 .23 -1.55 0 -.78 -.23 -.43 -.52 -.22 -.82Z"/>'
                '<circle r=".31" fill="white"/></g>')
        elif k == 10:
            dot(p, 12, "#07172c")
            dot(p, 7, col, f' id="at-{i}"')
        else:
            dot(p, max(2.8, 7.5 - m*.38), col, f' id="at-{i}"')
    add('</g></g></svg>')
    return "\n".join(out) + "\n"


def main():
    stars = load_stars()
    ids, pts, goals = match(stars)
    edges = mesh(ids, pts)
    with (HERE / "matches.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("role at_id hip tyc mag target_x target_y x y error_px".split())
        roles = ["core"]*7 + ["snout","hind-paw","front-paw","eye"] + ["outline"]*len(t.OUTLINE) + ["inside"]*len(t.INNER)
        for i, goal, role in zip(ids, goals, roles, strict=True):
            p,r = stars[i]
            writer.writerow([role,i,r["hip"],r["tyc"],r["mag"],*goal,round(p.real,2),round(p.imag,2),round(abs(p-complex(*goal)),2)])
    for name,mark in [("fisher-mark.svg",True),("fisher.svg",False)]:
        (HERE / name).write_text(draw(stars, ids, pts, edges, mark), encoding="utf-8")
    print(len(ids), 'linked stars;',sum(visible(p) for p,r in stars.values()), 'in frame')


if __name__ == "__main__":
    main()
