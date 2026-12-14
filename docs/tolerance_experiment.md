# Bounded changes to direct mesh cuts

This is the [3.6d experiment](roadmap_mopmesh_sdf.md#tolerance-aware-direct-booleans).
The exact cut was the control here. See [3.8 working precision](boolean_precision.md)
for the current decision. The [trial code](../tests/support/tolerance.rs)
constructs a few specific fixtures from supplied dimensions. It does
not infer a tolerance from arbitrary input triangles.

The question is whether a local proof can let us skip work before
corefinement and still deliver a valid mesh. Count a win only if the
same cases finish, all outputs pass independent geometry checks and
the median **and** p95 cost improve with both fresh and reused operands.
Compare like with like. Repeat the run to check the direction of a win.
Do not promote this to a general setting on the strength of one family.

## Controls

Both controls are lengths. Zero deviation selects the original. A
positive deviation limits changed membership and bounds surface distance
in both directions outside approved topology changes. A second control
permits a particular change up to a full feature width. Both thresholds
are inclusive. The [WESL test](../tests/shaders/flat_tolerance.wesl)
checks the same decisions as Rust given a previously proved bound.

* A gap of width g between identical aligned rectangular end faces can
  close if the feature budget reaches g and the deviation reaches g/2.
  Every added point is within g/2 of the nearer face. Nothing outside
  that gap changes. The two faces disappear, so the bound applies to
  changed membership there. Use one end plane as the temporary common
  seam to avoid rounding a midpoint. Only the final boundary matters.
* A straight square through-hole of width g in a slab can be plugged
  under the same inequalities. Each point in the plug is within g/2 of
  a side. The operation replaces the requested difference by subtraction
  of the empty set, with the same final validation.
* For a convex polygonal bore passing right through a square slab,
  replace consecutive runs on both rims and the wall between them.
  Preserve the eight sector anchors and any protected columns. Work in
  ticks of 1/128, with the square extending 1024 ticks from its center.
  Require strict containment, positive clearance, consistent winding
  and strict convexity. Reject a proposal if any omitted vertex projects
  outside its chord, if the cap fan center would cease to be strictly
  interior or if the rounded-up bound reaches the clearance.

For chord AB the squared distance of a projected vertex V is
det(B−A,V−A)² / |B−A|². All integer coordinates have magnitude below
1024, so even the squared determinant fits i64. Round up to a whole
tick for authorization. The distance to a segment is convex along
each original edge and the continuous projection covers the chord.
This bounds both directions. The changed cross-section lies between
the arc and chord, in the same strip. Extruding that argument bounds
the wall and changed cap strips at every height. The bore stays open
and the slab keeps genus one. These arguments depend on the through
cut and separation. They do not transfer to tangencies.

Try the largest permitted dyadic run in each sector, splitting on
uncertainty down to an original edge. Optionally save all envelopes
on the original profile. Build a separate cutter for the retained
profile and perform the regular direct difference. As a control, pay
for the original Boolean first and then simplify its actual rim columns
and retriangulate the annuli. Certify the resulting mesh again.

## Fixtures and checks

The test sweeps one f32 step below, at and above each threshold in
both controls, independently. Gaps are 0.01 (as f32), 0.125, 1 and 4.
For a unit gap 0.4 of allowed deviation keeps two components even with
permission to close a full unit. At 0.5 and 1 the output has one
component. The 0.01 gap closes with both controls at 0.1. The 0.125
and unit through-holes change from genus one to zero only when both
controls allow it. Check the component count, genus and volume after
the ordinary GPU publication checks. A retained exact classification
of the unit-gap pair must still give volume 8 and minimum x of 1 for
B minus A after the modified union. The extended B gives 12 and 0.

The curved fixture is a 16 by 16 by 8 slab and a 64-sided, radius 4
vertical cutter. Round the outline to the nearest tick **before**
choosing the reference. Its area follows from the integer shoelace
sum. Check both the planes of the actual output triangles and the
volume to 0.000001 cubic units. All runs use strict Metal arithmetic.
The following values compare with the exact polygonal cut, with no
permission to change topology. The worst outline displacement is the
maximum perpendicular distance at an omitted vertex. For each convex
replacement chord the rest of the reduced polygon lies across its
support line, so this distance is attained.

| Allowed | Protected indices | Sides | Worst | Certified bound | Volume added | Contact segments | Direct triangles | Selected pair bytes |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | 64 | 0 | 0 | 0 | 256 | 544 | 1,011,648 |
| 0.03125 | — | 32 | 0.0233212 | 0.0234375 | 2.1875 | 128 | 288 | 562,112 |
| 0.125 | — | 16 | 0.0769152 | 0.078125 | 9.81640625 | 64 | 160 | 337,344 |
| 0.5 | — | 8 | 0.3046869 | 0.3046875 | 39.6640625 | 32 | 96 | 224,960 |
| 0.5 | 1 and 31 | 14 | 0.3046869 | 0.3046875 | 31.1083984375 | 56 | 144 | 309,248 |

This table uses allocations sized for each profile. The byte column sums candidate IDs, exact cuts, split faces, links,
region labels, sides and the final three preselection reports in a
single-job batch. It excludes temporary buffers, operands, output,
validation and readback. Peak accounting belongs to the repeated-cut
benchmark. Splitting every source slab triangle into four independently
gave 624, 368 and 176 result triangles for 64, 32 and 8 sides. A
one-tick clearance forces the original profile. An off-center cutter
forces a local split to keep the cap fan center inside.

This experiment uses local [polyline simplification](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SoCG.2019.18)
and [simplification envelopes](https://www.cs.umd.edu/~varshney/papers/simp_env.pdf).
The restriction to extrusions lets us prove a bound on the resulting
solid without first constructing the entire cut. See also the
[other approaches considered for 3.6d](roadmap_mopmesh_sdf.md#tolerance-aware-direct-booleans).

The reverse distances sampled independently on the emitted rim edges
were 0.02314, 0.07666, 0.30434 and 0.30434 or less, to five decimal
places across the two methods. Each segment contributes both endpoints
and seven equally spaced interior locations. In the forward direction
the original rim vertices attain the predicted maximum. These samples
check the implementation. The strip proof above supplies the bound.

## Timing method

Run the [test](../tests/support/tolerance.rs) in release mode on an Apple
M1 Max. Use one untimed warmup per combination, then 21 observations
with interleaved and reversed order. Report median and nearest-rank p95
(the second slowest of 21). Pipeline compilation and device startup
are excluded. The timer includes host planning, upload if needed,
GPU work through final validation, readback, adoption and volume checks.
The separate geometry regression above is outside the timer.

```sh
MOPMESH_BENCH=1 cargo test --locked --release --test flat_cuts tolerance::time_bores -- --ignored --nocapture --test-threads=1
```

Repeat with `MOPMESH_DENSE=1` to split every slab face into four.
Reserve the same candidate count, combined split slots and output
capacity at all tolerances within a run, respectively 576, 288 and 544
for the original slab and 704, 384 and 624 for the subdivided one.
The input topology and source preparation still scale with the number
of cutter faces. All uploads use the same runtime and its cached
pipelines, including the triangle builder.

* Fresh rebuilds both operands. The early shortcut calculates only
  the envelopes it needs. The levels variant prepares all 56 possible
  shortcut envelopes and uploads only the chosen cutter and slab.
* Reuse assumes the caller has prepared **both** operands for the same
  job and tolerance. It repeats selection of the profile from the cached
  bounds and uses the matching separate GPU captures. Every mode
  recomputes intersections, splits and classification. Reusing one
  operand while changing the other is measured [in 3.6h](boolean_benchmarks.md#two-successive-bores).
* Post pays for the exact difference, reads it back, rebuilds a smaller
  mesh on the CPU, uploads it and runs a second solid check. Time the
  extra certification separately. That implementation illustrates the
  cost of simplifying after a direct cut. A fused implementation could
  have different overhead. With a subdivided slab the post pass also
  removes redundant outer vertices. Its output therefore has fewer
  triangles to validate for the same geometric boundary.

## Results

![Time by maximum displacement on the two slab triangulations](bore_timings.svg)

Each entry is median / p95 in ms. See [all measurements](bore_timings.csv)
for minima, maxima, fresh level construction and postprocessing costs.

| Slab faces | Sides | Fresh | Both prepared | Exact then simplify, fresh | Median extra certification |
|---:|---:|---:|---:|---:|---:|
| 32 | 64 | 1281 / 1294 | 1251 / 1256 | — | — |
| 32 | 32 | 439 / 447 | 428 / 439 | 1292 / 1305 | 13.4 |
| 32 | 16 | 170 / 174 | 167 / 171 | 1289 / 1298 | 9.3 |
| 32 | 8 | 53 / 54 | 50 / 51 | 1285 / 1295 | 6.8 |
| 128 | 64 | 949 / 973 | 920 / 943 | — | — |
| 128 | 32 | 347 / 355 | 335 / 343 | 963 / 977 | 11.3 |
| 128 | 16 | 158 / 165 | 151 / 156 | 954 / 974 | 7.0 |
| 128 | 8 | 102 / 104 | 94 / 95 | 951 / 970 | 4.6 |

All 714 timed jobs completed and passed validation. A separate
profile-sized pilot on the original slab gave fresh medians of 1276,
439, 169 and 53 ms. The speedup persisted at equal output and
intermediate capacities. At a budget of 0.03125 the early shortcut
took about one third of the exact time and added 2.1875 cubic units
to a 1646.3359375-unit result. It paid on the first use. Preparing
every envelope up front made little measurable difference to the
first cut. The extra validation in the post pass is small compared
with constructing the exact cut.

The denser slab actually gave a faster exact cut, despite more
candidate pairs (704 versus 576). Distribution of work across
source triangles warrants separate profiling. These results support
**early, certified shortcuts for this family**. They leave open
the cost of finding eligible patches in arbitrary meshes, tracking
attributes, and checking cumulative drift over successive operations.
The [3.6h decision](boolean_benchmarks.md) keeps both controls
experimental. Bound each shortcut and continue checking every publication.
