"""Spherical projections in a west-right, south-down frame centred on RA 179°, Dec 55°."""
from math import atan2, cos, sin, asin, radians, degrees
from cmath import rect


def project(ra, dec, mode, roll, latitude):
    a, b, c = map(radians, (15 * ra - 179, dec, 55))
    west = -cos(b) * sin(a)
    south = sin(c) * cos(b) * cos(a) - cos(c) * sin(b)
    center = sin(b) * sin(c) + cos(b) * cos(c) * cos(a)
    z = complex(west, south) * rect(1, radians(roll))
    if mode == "stereo":
        return z * degrees(2 / (1 + center))
    # Rotate to a new pole BEFORE applying the cylindrical projection.
    lat = radians(latitude)
    x = z.real
    y = cos(lat) * z.imag - sin(lat) * center
    depth = sin(lat) * z.imag + cos(lat) * center
    if mode == "plate":
        return complex(degrees(atan2(x, depth)), degrees(asin(y) + lat))
    if mode == "equal-area":
        return complex(degrees(atan2(x, depth)), degrees(y + sin(lat)))
    raise ValueError(mode)


# Oblique parameters followed by the similarity transform (rotation + uniform
# scale, then translation). The fit never moves an individual catalogue star.
FITS = {
    "stereo": (25, 0, 44.0905915-1.8258450j, 995.19431+438.26574j),
    "plate": (22.444, 43.171, 31.53658+3.0991244j, 998.85512+389.05503j),
    "equal-area": (23.391, 34.311, 36.27944531+2.94645840j, 997.51335+388.22254j),
}


def position(row, mode="equal-area"):
    roll, latitude, scale, offset = FITS[mode]
    return offset + scale * project(float(row["ra"]), float(row["dec"]), mode, roll, latitude)
