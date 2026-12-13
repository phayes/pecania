"""Generate target and side-by-side projection diagnostics from saved fits."""
from math import dist, sqrt
from statistics import mean
from fit import HERE, load_stars, match
from projection import FITS, position
import target as t

NAMES = {"stereo": "Stereographic", "plate": "Plate carrée", "equal-area": "Lambert equal-area"}


def line(pts):
    return "M" + " ".join(f"{x:.2f},{y:.2f}" for x,y in pts)


def dipper(pts, color):
    path = line(pts + pts[3:4])
    s = f'<path d="{path}" stroke="{color}" stroke-width="7" fill="none"/>'
    return s + "".join(f'<circle cx="{x}" cy="{y}" r="12" fill="{color}"/>' for x,y in pts)


def save(name, w, h, content):
    (HERE / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">\n{content}\n</svg>\n')


def main():
    stars = load_stars()
    ids, pts, goals = match(stars)
    shape = line(t.OUTLINE) + "Z"
    ex, ey = t.FEATURES[-1]
    save("target.svg", *t.SIZE, f'<rect width="100%" height="100%" fill="#faf5eb"/>'
         f'<path d="{shape}" fill="#211f20"/><circle cx="{ex}" cy="{ey}" r="10" fill="#faf5eb"/>')
    errors = [abs(pts[i]-complex(*g)) for i,g in zip(ids,goals)][11:11+len(t.OUTLINE)]
    print(f"Outline, {len(errors)} stars. Mean {mean(errors):.2f} px, max {max(errors):.2f} px")
    out = ['<rect width="100%" height="100%" fill="#081422"/>',
           '<g font-family="Helvetica, Arial, sans-serif" fill="#e9f6fc">',
           '<text x="52" y="65" font-size="34" font-weight="bold">Fitting the seven stars of Ojiig</text>',
           '<text x="52" y="107" font-size="21">Each projection uses the same target positions and the same seven stars.</text>',
           '<circle cx="912" cy="58" r="8" fill="#ffbf70"/><text x="930" y="65" font-size="21">Target</text>',
           '<circle cx="1030" cy="58" r="8" fill="#8ce3ff"/><text x="1048" y="65" font-size="21">Projected</text>']
    for k,(mode, name) in enumerate(NAMES.items()):
        ps = [position(stars[i][1], mode) for i in ids[:7]]
        projection = [(p.real,p.imag) for p in ps]
        rms = sqrt(mean(dist(a,b)**2 for a,b in zip(projection,t.CORE)))
        print(name, round(rms,2))
        out += [f'<g transform="translate(0 {145+k*410})">',
                '<path stroke="#314456" d="M50 0 H1150"/>',
                f'<text x="52" y="42" font-size="26" font-weight="bold">{name}</text>',
                f'<text x="1148" y="42" text-anchor="end" font-size="22">{rms:.1f} px RMS error</text>',
                '<g transform="translate(60 14) scale(.50)">',
                f'<path d="{shape}" stroke="#67839a" stroke-width="3" fill="#142b41"/>',
                dipper(t.CORE,"#ffbf70"), dipper(projection,"#8ce3ff"), '</g></g>']
    out.append('</g>')
    save("projections.svg", 1200, 1385, "\n".join(out))


if __name__ == "__main__":
    main()
