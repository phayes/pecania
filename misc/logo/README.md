# pecania logo

![pecania](pecania.svg)

Rebuild [pecania.svg](pecania.svg) from the repository root with Python 3.10+ and Node.js. The build runs offline.

```sh
python3 -B misc/logo/src/build.py
```

The [generator](src/build.py) adds a starfield to the [base artwork](src/base.svg), which contains the fisher mesh, frame and outlined lettering. The magnitude cutoff is **6.5** (262 background stars before masking). Stars through magnitude 4.6 have four rays. The navy disc is opaque and the exterior is transparent.

Use `--help` for rendering options. Custom settings write to `src/custom.svg` unless you specify a destination with `-o`, for example `--limit all -o pecania-full.svg`. PNG output also requires librsvg.

## Ojiig star matches

The [Ojibwe Sky Star Map detail published by Ontario Parks](https://blog.ontarioparks.ca/indigenous-astronomy/) identifies Ojiig with the Big Dipper. The seven documented core stars in `OJIIG_STARS` are Alkaid, Mizar, Alioth, Megrez, Dubhe, Merak and Phecda.

The [Fisher chart on page 5](https://jeffersfoundation.org/wp-content/uploads/2022/02/Constellation-Match.pdf#page=5) shows three more points without naming them. We chose nearby catalogue stars for these features. Their associations with Ojiig are estimates.

| Feature | Estimated match in `EXTENSION_STARS` | HIP |
| --- | --- | --- |
| Snout | Sigma² Ursae Majoris | 45038 |
| Hind paw | 60 Ursae Majoris | 56789 |
| Front paw | HD 92668 | 52413 |

Each highlighted star has an SVG title and `data-name`, `data-hip`, `data-role` and `data-ojiig-match` attributes. The last attribute distinguishes `documented` from `estimated` matches. The mesh and background stars have no name labels.

## Catalogue and projection

The [local catalogue](src/disc.csv.gz) contains 51,129 entries from David Nash’s [AT-HYG v3.2](https://github.com/astronexus/ATHYG-Database/tree/main/data) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [catalogue acknowledgments](https://github.com/astronexus/ATHYG-Database/blob/main/ACKNOWLEDGMENTS.md) for source credits.

The [projection](src/projection.py) uses an oblique Lambert cylindrical equal-area transform. Of the 116 [mesh stars](src/matches.csv), 99 fall inside the disc. The generator excludes those stars from the background to avoid duplicates. The [renderer](src/field.js) maps visual magnitudes and colour indices to illustrative sizes and colours.

To refresh the local catalogue from the two original AT-HYG files, run

```sh
python3 -B misc/logo/src/catalog.py athyg_v32-1.csv.gz athyg_v32-2.csv.gz
```
