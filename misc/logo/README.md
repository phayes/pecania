# pecania logo

[Final SVG](pecania.svg) · [Offline starfield editor](pecania/sky/studio.html) · [Generator options and data credits](pecania/sky/README.md)

![pecania](pecania.svg)

The final logo uses preset B with a magnitude cutoff of **6.5** (262 background stars before masking). It has an opaque navy disc, a transparent exterior, and outlined lettering. Rebuild it from the repository root with Python 3.10+ and Node.js.

```sh
python3 -B misc/logo/pecania/sky/build.py --preset B --limit 6.5 -o misc/logo/pecania.svg
```

To recreate the full starfield separately, use `--limit all -o pecania-full.svg` with the same preset.

The [Ojibwe Sky Star Map detail published by Ontario Parks](https://blog.ontarioparks.ca/indigenous-astronomy/) identifies Ojiig with the Big Dipper. The seven documented core stars in `OJIIG_STARS` are Alkaid, Mizar, Alioth, Megrez, Dubhe, Merak and Phecda.

The [Fisher chart on page 5](https://jeffersfoundation.org/wp-content/uploads/2022/02/Constellation-Match.pdf#page=5) shows three more points without naming them. We chose nearby catalogue stars for these features. Their associations with Ojiig are estimates.

| Feature | Estimated match in `EXTENSION_STARS` | HIP |
| --- | --- | --- |
| Snout | Sigma² Ursae Majoris | 45038 |
| Hind paw | 60 Ursae Majoris | 56789 |
| Front paw | HD 92668 | 52413 |

Each highlighted star has an SVG title and `data-name`, `data-hip`, `data-role` and `data-ojiig-match` attributes. The last attribute distinguishes `documented` from `estimated` matches. The mesh and background stars have no name labels.

Run the same script without options to regenerate the editor, all presets, previews and local ZIP bundle. This also requires librsvg. The editor runs locally and displays the Python command for its current settings.

## Design checkpoints

- [A](checkpoints/A/README.md) maps the Ojiig constellation to the initial fisher mesh.
- [B](checkpoints/B/README.md) fits the projected stars to the silhouette.
- [C](checkpoints/C/README.md) fixes the 116-star geometry used by the final artwork.
- [D](checkpoints/D/README.md) aligns the dotless Didot wordmark to the paws.
- [E](checkpoints/E/README.md) frames the fisher with the gold ring and navy disc.

The [starfield generator](pecania/sky/build.py) uses the projection and matches from C and the SVG from E. Keep the checkpoint inputs fixed when experimenting with the [geometry](studies/README.md), [lettering](pecania/didot/README.md), or [frame](pecania/orbit/README.md).
