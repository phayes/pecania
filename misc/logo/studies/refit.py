"""Optional projection calibration using NumPy and SciPy. Prints constants for projection.FITS."""
import numpy as np
from scipy.optimize import least_squares

from fit import load_stars
from projection import FITS, project
from target import HIP, CORE


def optimize(mode, rows):
    goal = np.array([complex(*p) for p in CORE])

    def fit(angles):
        u = np.array([project(float(r['ra']), float(r['dec']), mode, *angles) for r in rows])
        centered = u - u.mean()
        scale = np.vdot(centered, goal - goal.mean()) / np.vdot(centered, centered)
        offset = goal.mean() - scale * u.mean()
        residual = (offset + scale * u - goal).view(float)
        return complex(scale), complex(offset), residual

    if mode == "stereo":
        candidates = [(25, 0)]  # Rotation about the centre is already in the scale factor.
    else:
        candidates = [least_squares(lambda a: fit(a)[2], [25, lat],
                      bounds=([-15, -55], [65, 55])).x for lat in (-36, 36)]
    angles = min(candidates, key=lambda a: np.linalg.norm(fit(a)[2]))
    scale, offset, errors = fit(angles)
    params = (*[round(float(a), 3) for a in angles], scale, offset)
    print(f'    "{mode}": {params},  # RMS {np.linalg.norm(errors)/np.sqrt(len(rows)):.2f} px')


if __name__ == "__main__":
    hips = {int(r["hip"]):r for _,r in load_stars().values() if r["hip"]}
    for mode in FITS:
        optimize(mode, [hips[i] for i in HIP])
