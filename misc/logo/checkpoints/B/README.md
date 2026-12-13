# Fisher study · fit the sky to a drawn silhouette

[Final SVG](fisher.svg) · [Transparent mark](fisher-mark.svg) · [Target](target.svg) · [Projection comparison](projections.svg) · [All matches](matches.csv)

The unprojected target is in `target.py`. All 85 perimeter points and 15 interior points are design coordinates. The seven main targets, three extra highlights and the eye have their own lists. The ankle on the planted front leg was widened so the line to the paw stays inside the leg.

## Rebuild

From the repository root with Python 3.10 or later, run

```sh
python3 -B misc/logo/checkpoints/B/fit.py
python3 -B misc/logo/checkpoints/B/compare.py
```

Both run offline using the standard library. The first reuses the triangulator and stellar palette in [Checkpoint A](../A/fisher.py). The second builds the silhouette and projection comparison. For another pose, edit `target.py` and rerun both. Index order in CORE is Alkaid, Mizar, Alioth, Megrez, Dubhe, Merak, Phecda. Keep the outline clockwise in screen coordinates.

## Projection

[projection.py](projection.py) applies one rotation of the celestial sphere, one projection and a uniform similarity transform to the entire field. The seven HIP identities stay fixed. The optional `python3 -B misc/logo/checkpoints/B/refit.py` command uses NumPy and SciPy to search for the map orientation that minimises the distance between these seven stars and their design targets. It prints replacement FITS values. An updated projection requires re-extracting the field before rendering.

| Projection | Seven-star RMS error at 2160 × 780 |
| --- | ---: |
| Stereographic, same centre as A, refitted framing | 44.67 px |
| Oblique plate carrée | 22.76 px |
| Oblique Lambert cylindrical equal-area | 18.67 px |

The RMS error measures fit to the drawing. It says nothing about astronomical measurement precision. [Lambert cylindrical equal-area](https://proj.org/en/stable/operations/projections/cea.html) preserves spherical area up to a global scale factor. It changes local angles and lengths. At the rotated field centre (+34.311° latitude) the parallel scale is about 1.21 and the meridian scale about 0.83. The [oblique transformation](https://proj.org/en/stable/operations/projections/ob_tran.html) orients this effect along the animal. Every plotted position comes from the catalogue through the same function.

## Matching and rendering

Each design point gets a distinct nearby star within 36 drawing units. The score is squared distance plus a magnitude penalty. Brightness matters most at the three highlighted features. The mean distance for the outline alone is 3.18 px and the maximum is 8.02 px. See [matches.csv](matches.csv) for target and actual positions, IDs, magnitudes and distances. No individual star is repositioned.

| Feature | HIP | Visual magnitude |
| --- | ---: | ---: |
| Inside muzzle | 45038 | 4.80 |
| Hind paw | 56789 | 6.09 |
| Front paw | 52413 | 7.33 |
| Eye | 46513 | 9.05 |

These are artistic assignments for the logo. The seven-star identification is described in the [original notes](../A/README.md). The full SVG has 111 linked vertices and 37,228 unlinked stars. The renderer groups faint stars (magnitude 7 and above) into quarter-magnitude and one-sixth B−V steps to keep the SVG small. Small round dots in those groups use short strokes. All mesh edges are straight with identical stroke treatment on the perimeter and inside.

## Catalogue

`field.csv.gz` is a cropped and column-reduced extract of David Nash’s [AT-HYG v3.2](https://github.com/astronexus/ATHYG-Database/tree/main/data), shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It includes 30 pixels of surrounding sky for fitting. The source combines data from ESA Hipparcos, Tycho-2, Gaia and other catalogues. See the [source acknowledgments](https://github.com/astronexus/ATHYG-Database/blob/main/ACKNOWLEDGMENTS.md) for full credits.

To recreate the crop from the original files, run

```sh
python3 -B misc/logo/checkpoints/B/field.py /path/to/athyg_v32-1.csv.gz /path/to/athyg_v32-2.csv.gz
```
