#!/usr/bin/env python3
"""Generate 19 test meshes and expected results for intersection and orientation checks.

Run `python3 tools/check_fixture.py` from the repository root to rebuild
`tests/fixtures/checks.json`. A fixed seed makes the random cases repeatable.

Compute the answers independently of the shader using exact fractions.
Clip triangles to find where they meet. Count how many surfaces a ray
from each face crosses to tell whether the face points out of the solid.
"""

from fractions import Fraction
import json
import random
import struct

VERTICES = 408
FACES = 832
SELF_INTERSECTION = 8
ORIENTATION = 32
UNSUPPORTED = 4
PREREQUISITE = 16
EMPTY = 32
NONE = 0xFFFFFFFF


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def normal(t):
    return cross(sub(t[1], t[0]), sub(t[2], t[0]))


def clip(points, distance, keep_plane_only):
    """Clip a convex polygon to the plane where distance is zero.

    Also keep points with negative distance unless keep_plane_only is set.
    """
    d = [distance(p) for p in points]
    kept = []
    for i, p in enumerate(points):
        q, e = points[(i + 1) % len(points)], d[(i + 1) % len(points)]
        if d[i] == 0 or (d[i] < 0 and not keep_plane_only):
            kept.append(p)
        if d[i] * e < 0:
            s = Fraction(d[i], 1) / (d[i] - e)
            kept.append(tuple(a + s * (b - a) for a, b in zip(p, q)))
    return kept


def common_points(a, b):
    """Return the corners of the overlap, or an empty list for disjoint triangles."""
    n = normal(a)
    region = clip(list(b), lambda p: dot(n, sub(p, a[0])), True)
    for i in range(3):
        if region:
            outward = cross(sub(a[(i + 1) % 3], a[i]), n)
            region = clip(region, lambda p, o=outward, c=a[i]: dot(o, sub(p, c)), False)
    return region


def on_segment(p, a, b):
    d, e = sub(b, a), sub(p, a)
    return cross(d, e) == (0, 0, 0) and 0 <= dot(d, e) <= dot(d, d)


def collides(points, f, g):
    """Check for contact beyond a vertex or edge shared by index."""
    a, b = [points[v] for v in f], [points[v] for v in g]
    if any(max(p[k] for p in a) < min(p[k] for p in b) or max(p[k] for p in b) < min(p[k] for p in a) for k in range(3)):
        return False
    region = common_points(a, b)
    shared = [points[v] for v in set(f) & set(g)]
    if len(shared) == 1:
        return any(p != shared[0] for p in region)
    if len(shared) == 2:
        return any(not on_segment(p, *shared) for p in region)
    return bool(region)


def crosses(origin, direction, t):
    """Return whether the ray crosses the triangle.

    Return None for a direction parallel to the plane, a hit on an edge,
    or a hit at the ray origin. The caller can then try another direction.
    """
    n = normal(t)
    slope = dot(n, direction)
    if slope == 0:
        return None
    s = Fraction(dot(n, sub(t[0], origin)), 1) / slope
    if s < 0:
        return False
    p = tuple(o + s * d for o, d in zip(origin, direction))
    sides = [dot(cross(sub(t[(i + 1) % 3], t[i]), sub(p, t[i])), n) for i in range(3)]
    if min(sides) < 0:
        return False
    return None if min(sides) == 0 or s == 0 else True


def faces_out(rng, points, faces, f):
    t = [points[v] for v in faces[f]]
    center = tuple(Fraction(sum(p[k] for p in t), 3) for k in range(3))
    while True:
        direction = tuple(rng.randrange(-999, 1000) for _ in range(3))
        facing = dot(direction, normal(t))
        hits = [crosses(center, direction, [points[v] for v in g]) for i, g in enumerate(faces) if i != f]
        if facing != 0 and None not in hits:
            return (facing > 0) == (sum(hits) % 2 == 0)


CUBE = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4), (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]


def join(*parts):
    points, faces = [], []
    for p, f in parts:
        faces += [tuple(v + len(points) for v in t) for t in f]
        points += p
    return points, faces


def cube(low, size, inward=False):
    points = [tuple(low[k] + size * (i >> k & 1) for k in range(3)) for i in range(8)]
    return points, [t[::-1] for t in CUBE] if inward else list(CUBE)


def bumpy_sphere(rings, sides):
    import math

    points = [(0, 0, 4000)]
    for i in range(1, rings):
        for j in range(sides):
            a, b = math.pi * i / rings, 2 * math.pi * j / sides
            r = 4000 * (1 + 0.15 * math.sin(3 * a) * math.cos(4 * b))
            points.append(tuple(round(r * x) for x in (math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a))))
    points.append((0, 0, -4000))
    at = lambda i, j: 1 + i * sides + j % sides
    faces = []
    for j in range(sides):
        faces += [(0, at(0, j), at(0, j + 1)), (len(points) - 1, at(rings - 2, j + 1), at(rings - 2, j))]
        for i in range(rings - 2):
            faces += [(at(i, j), at(i + 1, j), at(i + 1, j + 1)), (at(i, j), at(i + 1, j + 1), at(i, j + 1))]
    return points, faces


def shuffled(rng, mesh):
    points, faces = mesh
    return points, rng.sample(faces, len(faces))


def soup(rng, count, span, size, pool=None):
    """Generate random triangles that can share vertex IDs only when pool is set."""
    if pool:
        points = [tuple(rng.randrange(span) for _ in range(3)) for _ in range(pool)]
        faces = []
        while len(faces) < count:
            near = rng.randrange(pool)
            close = sorted(range(pool), key=lambda v: dot(sub(points[v], points[near]), sub(points[v], points[near])))[:size]
            f = tuple(rng.sample(close, 3))
            if normal([points[v] for v in f]) != (0, 0, 0) and len({points[v] for v in f}) == 3:
                faces.append(f)
        return points, faces
    points, faces = [], []
    while len(faces) < count:
        low = [rng.randrange(span) for _ in range(3)]
        t = [tuple(c + rng.randrange(size) for c in low) for _ in range(3)]
        if normal(t) != (0, 0, 0):
            faces.append((len(points), len(points) + 1, len(points) + 2))
            points += t
    return points, faces


def meshes(rng):
    """Yield each mesh and a flag requesting orientation checks for closed surfaces."""
    outer = cube((0, 0, 0), 60)
    yield join(cube((0, 0, 0), 10), cube((20, 3, 5), 7)), True
    yield join(outer, cube((20, 20, 20), 9, inward=True)), True
    yield join(outer, cube((20, 20, 20), 9)), True
    # Check a solid inside a cavity and a separate inside-out cube.
    yield join(outer, cube((10, 10, 10), 40, True), cube((20, 20, 20), 9), cube((90, 0, 0), 9, True)), True
    yield join(cube((0, 0, 0), 10), cube((7, 6, 5), 10)), True
    # Test contact over part of a face, then contact at a single corner.
    yield join(cube((0, 0, 0), 10), cube((10, 4, 3), 5)), True
    yield join(cube((0, 0, 0), 10), cube((10, 10, 10), 5)), True
    # Meshes of up to 768 faces are checked without a search tree, unless the
    # shader runs on so few lanes that this one's 600 faces are too many.
    yield bumpy_sphere(16, 20), True
    # These are large enough to use the tree at any lane count.
    sphere = bumpy_sphere(16, 26)
    yield shuffled(rng, sphere), True
    points, faces = join(sphere, cube((-300, -200, -100), 700))
    yield shuffled(rng, (points, faces)), True
    yield soup(rng, 120, 60, 12), False
    yield soup(rng, 120, 400, 60), False
    yield soup(rng, 800, 120, 9, pool=400), False
    yield ([(0, 0, 0), (4, 0, 0), (0, 4, 0)], [(0, 1, 2)]), False
    yield ([], []), False


def answer(rng, mesh, closed):
    points, faces = mesh
    pairs = [(i, j) for i in range(len(faces)) for j in range(i + 1, len(faces)) if collides(points, faces[i], faces[j])]
    wanted = SELF_INTERSECTION | (ORIENTATION if closed else 0)
    failed, unresolved, wrong = 0, 0, []
    if pairs:
        failed |= SELF_INTERSECTION
        unresolved = ORIENTATION if closed else 0
    elif closed:
        wrong = [i for i in range(len(faces)) if not faces_out(rng, points, faces, i)]
        failed |= ORIENTATION if wrong else 0
    first = pairs[0] if pairs else (NONE, NONE)
    issues = (PREREQUISITE if unresolved else 0) | (0 if faces else EMPTY)
    return [wanted, failed, unresolved, issues, *first, len(pairs), wrong[0] if wrong else NONE, len(wrong)]


def main():
    rng = random.Random(11)
    cases = []
    for mesh, closed in meshes(rng):
        cases.append((mesh, answer(rng, mesh, closed)))

    # Keep the known collisions even when other faces cannot be checked.
    # Add out-of-range and NaN coordinates to the 800 random faces, and a
    # zero-area face to two cubes. The last two cases have no confirmed collision.
    (points, faces), known = cases[12]
    n = len(points)
    far = (points + [(2.0**31, 0, 0), (float("nan"), 1, 1), (3, 3, 3)], faces + [(n, 0, 1), (n + 1, 2, 3)])
    cases.append((far, known[:3] + [UNSUPPORTED] + known[4:]))
    base = join(cube((0, 0, 0), 10), cube((7, 6, 5), 10))
    known = answer(rng, base, False)
    flat = (base[0] + [(100, 0, 0), (101, 1, 1), (102, 2, 2)], base[1] + [(16, 17, 18)])
    cases.append((flat, known[:3] + [PREREQUISITE] + known[4:]))
    lone = ([(0, 0, 0), (4, 0, 0), (0, 4, 0), (float("nan"), 0, 0)], [(0, 1, 2), (0, 1, 3)])
    cases.append((lone, [SELF_INTERSECTION, 0, SELF_INTERSECTION, UNSUPPORTED, NONE, NONE, 0, NONE, 0]))
    unusable = ([(float("inf"), 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, float("-inf"))], [(0, 1, 2), (1, 2, 3)])
    cases.append((unusable, cases[-1][1]))

    sizes, points, corners, expected = [], [], [], []
    for (p, f), words in cases:
        assert len(p) <= VERTICES and len(f) <= FACES
        sizes += [len(p), len(f)]
        for xyz in p + [(0, 0, 0)] * (VERTICES - len(p)):
            points += struct.unpack("<4I", struct.pack("<4f", *xyz, 0))
        corners += [v for t in f for v in t] + [NONE] * (3 * (FACES - len(f)))
        expected += words
    with open("tests/fixtures/checks.json", "w") as out:
        json.dump({"sizes": sizes, "points": points, "corners": corners, "expected": expected}, out, separators=(",", ":"))
        out.write("\n")
    for k, ((p, f), words) in enumerate(cases):
        print(k, len(p), len(f), words)


if __name__ == "__main__":
    main()
