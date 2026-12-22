#!/usr/bin/env python3
"""Write tests/fixtures/turns.json, the exact answers for `projected_turn`.

Run it from the repository root. The output is the same on every run.
"""

import json
import random

COORDINATE_BITS = 126
DENOMINATOR_BITS = 95


def sign(value):
    return (value > 0) - (value < 0)


def turn(points, axis):
    """Sign of the determinant of the rows (x_i, x_j, denominator)."""
    i, j = (axis + 1) % 3, (axis + 2) % 3
    a, b, c = points
    return sign(
        a[i] * (b[j] * c[3] - c[j] * b[3])
        - a[j] * (b[i] * c[3] - c[i] * b[3])
        + a[3] * (b[i] * c[j] - c[i] * b[j])
    )


def random_point(rng, bits, denominator_bits):
    xyz = [rng.choice((-1, 1)) * rng.getrandbits(bits) for _ in range(3)]
    return xyz + [rng.getrandbits(denominator_bits) | 1]


def cases():
    rng = random.Random(7)

    # Random points of many sizes.
    sizes = [(4, 1), (31, 1), (32, 33), (63, 40), (64, 64), (96, 65), (125, 94), (126, 95), (126, 1)]
    for bits, denominator_bits in sizes:
        for _ in range(24):
            yield [random_point(rng, bits, denominator_bits) for _ in range(3)]

    # A weighted sum of two points lies on their line, so every turn is zero. Changing one
    # number by 1 then leaves the answer to the lowest bits.
    for bits, denominator_bits, weight_bits in [(3, 1, 2), (30, 20, 10), (60, 40, 30), (90, 60, 30), (62, 30, 62)]:
        for _ in range(12):
            a, b = (random_point(rng, bits, denominator_bits) for _ in range(2))
            u, v = (rng.getrandbits(weight_bits) | 1 for _ in range(2))
            c = [u * x + v * y for x, y in zip(a, b)]
            yield [a, b, c]
            for k in range(4):
                moved = list(c)
                moved[k] += rng.choice((-1, 1)) if k < 3 else 1
                points = [a, b, moved]
                rng.shuffle(points)
                yield points

    # The largest allowed numbers.
    top, d = (1 << COORDINATE_BITS) - 1, (1 << DENOMINATOR_BITS) - 1
    for bits in range(8):
        x, y, z = (top if bits >> k & 1 else -top for k in range(3))
        yield [[x, y, z, d], [y, -z, x, d], [-z, x, -y, d]]

    # Carries between the 128-bit parts of a term, which random points do not reach.
    big = 1 << 96
    yield [[big, 1, 0, 1], [1, big, 0, 1], [2 * big, 0, 0, (1 << 64) + 1]]
    d = 8 * ((1 << 64) + 1)
    yield [[big, 1, 0, d], [1, big, 0, d], [big, 1, 0, d]]
    # The second carry inside one multiplication.
    u, v = 1 << 64, (1 << 65) - 1
    yield [[1, 0, 0, 1], [0, -1, 0, 1], [u, -v, 0, u + v]]
    # Answers whose only nonzero bits are in the middle or the highest part.
    yield [[1 << 100, 0, 0, 1], [0, 1 << 40, 0, 1], [0, 0, 0, 1]]
    yield [[1 << 120, 0, 0, 1], [0, 1 << 120, 0, 1], [0, 0, 0, 1 << 20]]


def main():
    words = []
    for points in cases():
        for *xyz, denominator in points:
            assert all(abs(x) < 1 << COORDINATE_BITS for x in xyz)
            assert 0 < denominator < 1 << DENOMINATOR_BITS
            for number in (*xyz, denominator):
                words += [(number >> (32 * k)) & 0xFFFFFFFF for k in range(4)]
        words.append(sum((turn(points, axis) + 1) << (2 * axis) for axis in range(3)))
    with open("tests/fixtures/turns.json", "w") as file:
        json.dump({"triples": words}, file, separators=(",", ":"))
    print(f"Wrote {len(words) // 49} cases.")


if __name__ == "__main__":
    main()
