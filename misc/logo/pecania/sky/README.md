# pecania · Starfield

[Open the offline editor](studio.html) · [Compare the four designs](comparison.png)

Choose a style and adjust the limiting magnitude. A lower cutoff keeps only brighter stars. The separate style threshold controls which stars get points. Navy and white change the preview surface. SVG downloads keep the opaque navy disc and transparent exterior.

| Preset | Maximum visual magnitude | Background entries before masking | Bright-star treatment |
| --- | ---: | ---: | --- |
| [A · Round](A-pecania.svg) | 7.0 | 440 | Round points throughout |
| [B · Four points](B-pecania.svg) | 7.0 | 440 | Four rays through 4.6 |
| [C · Bright only](C-pecania.svg) | 5.2 | 63 | Four rays through 3.5 |
| [D · Deep sky](D-pecania.svg) | All | 51,030 | Eight rays through 3.9 |

With **Keep lettering clear** enabled, faint stars show between and inside letters up to a narrow margin along each stroke. Stars of magnitude 6.5 or brighter stay clear of the whole word. The presets keep the fisher’s dark backing over the field. To draw every background entry, choose D, turn off **Keep lettering clear**, and turn on **Show stars through the mesh**. The frame, mesh lines and letters remain in front. **Compare with Checkpoint E** displays the original logo.

## Generate a single logo

Run from the repository root with Python 3.10+ and Node.js. For PNG output, install librsvg as well. Open **Python command** in the editor to get the command for your current settings.

```sh
python3 -B misc/logo/pecania/sky/build.py -o pecania.svg
python3 -B misc/logo/pecania/sky/build.py --preset C --style round --background white -o bright.png
python3 -B misc/logo/pecania/sky/build.py --limit all --no-clear-lettering --through-mesh -o full.svg
python3 -B misc/logo/pecania/sky/build.py --help
```

The first command matches the default editor download. Use `--preset A`, `B`, `C` or `D` as a starting point. Individual flags override the preset. With options but no `-o`, the result goes to `misc/logo/pecania/sky/custom.svg`.

| Editor control | Option | Default B |
| --- | --- | --- |
| Magnitude cutoff | `--limit` from 2.0 to 13.5, or `all` | 7.0 |
| Bright stars | `--style round`, `four` or `eight` | four |
| Stylize through | `--accent` from 2.1 to 6.5 | 4.6 |
| Star size | `--size` from 45 to 180 | 100% |
| Star brightness | `--brightness` from 15 to 100 | 90% |
| Keep lettering clear | `--clear-lettering` or `--no-clear-lettering` | on |
| Show stars through the mesh | `--through-mesh` or `--no-through-mesh` | off |
| Compare with Checkpoint E | `--checkpoint-e` | off |
| Exterior | `--background transparent`, `navy` or `white` | transparent |

The editor's navy and white buttons affect the preview only. The Python background option embeds a solid exterior when requested.

## Catalogue and rendering

The local disc.csv.gz contains 51,129 entries from David Nash’s [AT-HYG v3.2](https://github.com/astronexus/ATHYG-Database/tree/main/data) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It retains coordinates, visual magnitude, colour index and identifiers. See [catalogue acknowledgments](https://github.com/astronexus/ATHYG-Database/blob/main/ACKNOWLEDGMENTS.md) for source credits.

Both original catalogue parts are projected using the oblique Lambert cylindrical equal-area transform from Checkpoint C. The circle in Checkpoint E contains 99 of the 116 linked stars. These are excluded from the background to avoid duplicates. All 116 linked stars keep their original positions and styling, including the stars outside the disc. The gold star crowning the frame is decorative.

The renderer rounds positions to 0.01 drawing units. Colours approximate B−V via a blue-to-amber palette with a neutral fallback for 69 missing values. Apparent magnitude controls radius and opacity on a compressed scale. Fainter stars above magnitude 7 share paths by colour and quarter-magnitude for compact SVGs. The cutoff always uses the original magnitude. Star size, colour and rays are illustrative.

## Rebuild in the repository

Run `python3 -B misc/logo/pecania/sky/build.py` without options to check star positions and rebuild the editor, SVGs, previews and ZIP offline. Both the editor and command line use the presets in build.py and renderer in field.js. To refresh the catalogue crop from the original files, run `python3 -B misc/logo/pecania/sky/catalog.py athyg_v32-1.csv.gz athyg_v32-2.csv.gz` first.
