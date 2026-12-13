# pecania wordmarks

Open [the comparison](comparison.svg) in a browser and select a logo to view its SVG. Each logo has separate `paper`, `fisher` and `wordmark` groups or elements. The letters are outlines so the logos render without installed fonts.

The [Checkpoint C vector](../checkpoints/C/fisher-mark.svg) supplies all six line paths and its [catalogue matches](../checkpoints/C/matches.csv) supply the 116 vertex positions. The two orange highlights mark Dubhe and the rear paw. See [the checkpoint notes](../checkpoints/C/README.md) for the AT-HYG data credits.

## Rebuild

Run from the repository root with Python 3, Fontconfig, HarfBuzz's hb-view with Cairo SVG output, and the fonts listed in `FONTS` installed. The PNG preview also uses librsvg.

```sh
python3 -B misc/logo/pecania/build.py
rsvg-convert -w 1920 misc/logo/pecania/comparison.svg -o misc/logo/pecania/comparison.png
```

Adjust `CENTER` and `TOP` for shared placement. Each font entry specifies a label, PostScript name, letter spacing in em and target width in drawing units. The scale is uniform to preserve the letter shapes.
