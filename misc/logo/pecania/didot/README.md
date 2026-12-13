# pecania in Didot

[Primary SVG](pecania.svg) · [Comparison](comparison.svg) · [Studio](studio.html)

Layout D uses 80% of the type size of [#12](../svg/12-didot.svg) with a 44-unit gap. The dot is removed from the outline of the i. The name in SVG metadata remains pecania.

Every layout aligns the left serif of the p to the outside of the rear paw star and the right edge of the final a’s stem to the outside of the raised front paw star. In Checkpoint C coordinates these edges are at 541.35 and 1763.42. The gap runs from the lowest star tip to the top of the lowercase letters. The six spaces share the remaining width equally after scaling the original kerned outlines.

The studio works offline. Changing size automatically adjusts spacing. Turn on the alignment guides to see the two edges. Guides are omitted from SVG downloads. Reset returns to D.

To regenerate the set, run `python3 -B misc/logo/pecania/didot/build.py` with librsvg installed. The script reads the original outlined #12, so no installed fonts are needed.

The [approved version](../../checkpoints/D/pecania.svg) lets the last serif extend past the alignment line. Uncheck **Align the final “a” by its stem** in the studio to compare with the earlier alignment.
