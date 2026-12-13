# pecania logo

[Final SVG](pecania.svg) · [Offline starfield editor](pecania/sky/studio.html) · [Generator options and data credits](pecania/sky/README.md)

![pecania](pecania.svg)

The final logo uses preset B with the magnitude cutoff set to **All**. It has an opaque navy disc, a transparent exterior, and outlined lettering. Rebuild it from the repository root with Python 3.10+ and Node.js.

```sh
python3 -B misc/logo/pecania/sky/build.py --preset B --limit all -o misc/logo/pecania.svg
```

The seven Ojiig stars and the three snout and paw endpoints have SVG titles, `data-name` and `data-hip` attributes. The generator lists them in `OJIIG_STARS` and `EXTENSION_STARS`. The mesh and background stars have no name labels.

Run the same script without options to regenerate the editor, all presets, previews and local ZIP bundle. This also requires librsvg. The editor runs locally and displays the Python command for its current settings.

## Design checkpoints

- [A](checkpoints/A/README.md) maps the Ojiig constellation to the initial fisher mesh.
- [B](checkpoints/B/README.md) fits the projected stars to the silhouette.
- [C](checkpoints/C/README.md) fixes the 116-star geometry used by the final artwork.
- [D](checkpoints/D/README.md) aligns the dotless Didot wordmark to the paws.
- [E](checkpoints/E/README.md) frames the fisher with the gold ring and navy disc.

The [starfield generator](pecania/sky/build.py) uses the projection and matches from C and the SVG from E. Keep the checkpoint inputs fixed when experimenting with the [geometry](studies/README.md), [lettering](pecania/didot/README.md), or [frame](pecania/orbit/README.md).
