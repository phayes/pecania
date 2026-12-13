# MopMesh · Ojiig

Run these commands from the repository root with Python 3.10 or newer. Both builds work offline with the standard library.

```sh
python3 misc/logo/checkpoints/A/fisher.py
python3 misc/logo/checkpoints/A/fisher.py --mark
```

The first builds [the starfield](mopmesh.svg). The second builds [a transparent mark](mopmesh-mark.svg) for dark surfaces. Use `-o path.svg` for a separate iteration.

## Star choices

The [Ojibwe Sky Star Map detail published by Ontario Parks](https://blog.ontarioparks.ca/indigenous-astronomy/) identifies Ojiig with the Big Dipper. The [Fisher chart on page 5](https://jeffersfoundation.org/wp-content/uploads/2022/02/Constellation-Match.pdf#page=5) shows ten points. The bright point at the tip of the snout follows the chart. A smaller star, HIP 49291, marks the eye in this design.

The seven core stars, from tail around the body, are Alkaid, Mizar, Alioth, Megrez, Dubhe, Merak and Phecda. The three extensions below are design choices based on catalog stars near the desired features. The chart does not establish their identities.

| Feature | Star | HIP | V magnitude |
| --- | --- | ---: | ---: |
| Snout | 23 Ursae Majoris | 46733 | 3.65 |
| Hind paw | Chi Ursae Majoris (Taiyangshou) | 57399 | 3.69 |
| Front paw | HD 89251 | 50513 | 6.81 |

Edit the HIP numbers at the top of [fisher.py](fisher.py). Keep `OUTLINE` in perimeter order and use `INSIDE` for additional mesh vertices. The generator preserves the outline and major paths, then adds short noncrossing edges. All edges are straight. The perimeter and interior mesh share a 2.25-unit stroke at 78% opacity. The main constellation uses an 8-unit stroke. The SVG separates the seven-star path, three extensions, mesh, contour and starfield by ID.

## Stellar data

[stars.csv](stars.csv) is a cropped, column-reduced extract of [HYG v4.1 by David Nash](https://github.com/astronexus/HYG-Database/blob/main/hyg/README.md), shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It includes all 3,125 entries in the frame, with no magnitude cutoff. The SVG uses a single stereographic projection about RA 179° and Dec +55°, rotated 25° clockwise. The 77 linked stars have HIP IDs in the SVG. The 3,048 background stars use HYG IDs.

Star size and background opacity compress the range of apparent visual magnitudes. The ten highlighted stars have a minimum symbol radius so the fainter front paw remains legible. Colour approximates the B−V index using a blue-to-amber palette. The 60 entries with no colour index use neutral white.

After changing the projection or canvas size, refresh the crop from [hygdata_v41.csv](https://github.com/astronexus/HYG-Database/blob/main/hyg/CURRENT/hygdata_v41.csv) with the commands below.

```sh
python3 misc/logo/checkpoints/A/fisher.py --catalog /path/to/hygdata_v41.csv
python3 misc/logo/checkpoints/A/fisher.py --mark
```
