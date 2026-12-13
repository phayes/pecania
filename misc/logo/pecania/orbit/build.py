"""Frame the approved pecania vector without reprojecting the star mesh."""
from math import asin, atan2, cos, pi, sin, sqrt, tau
from pathlib import Path
import re
from subprocess import run
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
SOURCE = (HERE.parent.parent / 'checkpoints/D/pecania.svg').read_text()
NAVY, GOLD, ICE, WHITE, IVORY = '#070d1e', '#ffc565', '#b8ddf0', '#f6fbff', '#fff8ec'
CENTER, R = complex(1130,492), 854
SIZE = 2240
RIM = 15
RING = 7.5
# Use the same local coordinates for the text, stars and frame.
MARK = SOURCE[SOURCE.index('<g id="fisher"'):].rsplit('\n</g>\n</svg>',1)[0]
CONTOUR = ET.fromstring(SOURCE).find('.//*[@id="contour"]').get('d')
POINTS = [complex(*map(float,p.split(','))) for p in CONTOUR[1:-1].split()]


def crossings():
    """Find the four points where the frame passes through the animal."""
    angles = []
    for a,b in zip(POINTS, POINTS[1:]+POINTS[:1]):
        u, v = a-CENTER, b-a
        k = (u.conjugate()*v).real
        disc = k*k - abs(v)**2*(abs(u)**2 - R*R)
        if disc < 0:
            continue
        for root in (-sqrt(disc),sqrt(disc)):
            t = (root-k)/abs(v)**2
            if 0 <= t < 1:
                pt = u + t*v
                angles.append(atan2(pt.imag,pt.real) % tau)
    assert len(angles)==4
    return sorted(angles)


def point(angle):
    p = CENTER + R*complex(cos(angle),sin(angle))
    return f'{p.real:.3f},{p.imag:.3f}'


def arc(start,end):
    return f'M{point(start)} A{R} {R} 0 {int(end-start>pi)} 1 {point(end)}'


def frame():
    left_low,left_high,right_high,right_low = crossings()
    pad = 27/R
    pole = 1.5*pi
    gap = asin(53/R)
    arcs = (arc(left_high+pad,pole-gap) + arc(pole+gap,right_high-pad)
            + arc(right_low+pad,left_low+tau-pad))
    return (f'<path id="ring" d="{arcs}" fill="none" stroke="{GOLD}" stroke-width="{RING}"/>\n'
            f'<path id="north" fill="{GOLD}" transform="translate({CENTER.real} {CENTER.imag-R})" '
            'd="M0 -43 10 -10 37 0 10 10 0 43 -10 10 -37 0 -10 -10Z"/>')


def badge():
    # Recolour only. No changes to the line paths or wordmark transforms.
    animal, word = MARK.split('<g id="wordmark"')
    for old,new in [('#091f36',WHITE),('#126aa0',ICE),('#db620b',GOLD),('#fff8ee',NAVY)]:
        animal = animal.replace(old,new)
    word = '<g id="wordmark"' + word.replace('#091f36', IVORY)
    # Back the projecting head and tail with the same ink as the disc.
    return '\n'.join([
        f'<g transform="translate({SIZE/2-1077} {SIZE/2-CENTER.imag})">',
        f'<circle id="disc" cx="{CENTER.real}" cy="{CENTER.imag}" r="{R}" fill="{NAVY}"/>',
        f'<path id="backing" d="{CONTOUR}" fill="{NAVY}" stroke="{NAVY}" stroke-width="{RIM*2}" stroke-linejoin="round"/>',
        frame(), animal, word, '</g>'])


def build():
    body = badge()
    credits = re.search(r'<metadata>.*?</metadata>',SOURCE)[0]
    for name, surface in [('pecania-orbit',None),('on-navy',NAVY),('on-white','#ffffff')]:
        paper = f'<rect width="100%" height="100%" fill="{surface}"/>' if surface else ''
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{SIZE}" height="{SIZE}" viewBox="0 0 {SIZE} {SIZE}" role="img">\n'
               '<title>pecania · Orbit</title>\n'
               '<desc>The Ojiig fisher crosses an open gold ring over a navy disc. The name pecania sits below its paws.</desc>\n'
               f'{credits}\n{paper}\n{body}\n</svg>\n')
        path = HERE/f'{name}.svg'
        path.write_text(svg)
        run(['rsvg-convert',str(path),'-w','1344','-o',str(path.with_suffix('.png'))],check=True)
    run(['magick',str(HERE/'on-navy.png'),str(HERE/'on-white.png'),'+append','-resize','1680x',str(HERE/'comparison.png')],check=True)


if __name__ == '__main__':
    build()
