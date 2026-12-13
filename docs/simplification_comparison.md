# How many collapses should one workgroup accept?

**Apple M1 Max, Metal, 12 December 2026.** Compare [fixed-endpoint
simplification](surface_simplification.md) at the same final face count
with one workgroup per mesh. Each method reached every target. At 1,024
meshes per submission, accepting all compatible winners cut median
GPU time by 12–41% in five cases. For the lightest terrain reduction,
it took 3% longer and increased the worst sampled surface distance by
42%. A cap of two took longer than greedy on all six large batches.

Start the consumer tests with a direct greedy minimum as the default.
Offer concurrent selection explicitly for users who value throughput
and can evaluate the resulting shape. Neither method gives an error
bound. Repeat this comparison on larger individual meshes and a
second backend before generalizing.

## Timing

Each row shows the median GPU time in milliseconds for **1,024 identical
meshes**. The last column counts paired trials in which all winners
finished sooner than greedy. Times include initialization, scoring,
selection, topology edits, attribute transfers and the remaining
dispatches after completion. The [1,152 samples](simplification_comparison.csv)
also include one and 64 meshes per submission.

| Surface | Faces per mesh | Greedy | Sorted, cap 1 | Sorted, cap 2 | All winners | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|
| Hills | 160 → 144 | 32.47 | 86.35 | 44.14 | 33.54 | 2/16 |
| Hills | 160 → 136 | 49.54 | 134.99 | 65.33 | 33.45 | 16/16 |
| Hills | 160 → 96 | 122.32 | 333.95 | 173.52 | 108.07 | 16/16 |
| Ring | 192 → 176 | 36.28 | 78.45 | 40.55 | 21.49 | 16/16 |
| Ring | 192 → 160 | 72.14 | 154.01 | 89.03 | 59.42 | 16/16 |
| Ring | 192 → 96 | 196.86 | 398.92 | 217.24 | 169.23 | 16/16 |

The cap-one run uses the same [claim, sort and compaction
machinery](surface_simplification.md#concurrent-edits-in-one-workgroup)
as the other parallel runs. It takes exactly the greedy sequence and
costs 2.03–2.73 times as much as a direct minimum at 1,024 meshes.
On the 144-face terrain, even cutting eight rounds to three failed
to recover the extra cost at that batch size.

The last three columns show greedy and all winners, in that order.
The rate uses 1,024 divided by median GPU seconds. It describes that
specific batch size. The smaller batches show why measuring one
workgroup alone can be misleading. For the 96-face ring, 64 meshes
take little longer than one. We have no saturation measurement or
timings for uneven workloads.

| Surface | Target | Edits | Rounds at cap 2 | Rounds with all winners | Widest round | 1 mesh (ms) | 64 meshes (ms) | 1,024 meshes (meshes/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hills | 144 | 8 | 4 | 3 | 4 | 3.67 / 3.47 | 3.77 / 3.53 | 31,540 / 30,532 |
| Hills | 136 | 12 | 6 | 3 | 5 | 5.67 / 3.50 | 5.85 / 3.63 | 20,671 / 30,612 |
| Hills | 96 | 32 | 16 | 10 | 5 | 14.00 / 10.74 | 14.80 / 11.49 | 8,371 / 9,475 |
| Ring | 176 | 8 | 4 | 2 | 5 | 4.22 / 2.28 | 4.39 / 2.36 | 28,223 / 47,659 |
| Ring | 160 | 16 | 9 | 6 | 5 | 8.36 / 6.16 | 8.95 / 6.63 | 14,195 / 17,234 |
| Ring | 96 | 48 | 25 | 19 | 5 | 22.54 / 17.54 | 23.85 / 18.27 | 5,202 / 6,051 |

**Repeat run.** The recorded samples used zeroed workspace guards.
The current driver resets those guards to a nonzero sentinel so an
accidental zero write is also detectable. A second full run with that
change passed all guards, reproduced the same edit counts, round widths
and quality measurements, and gave the same faster method for all six
1,024-mesh comparisons between greedy and all winners. Individual
timing medians moved by up to 6% across the 72 configurations.

## Geometry and scalar error

The final triangles sometimes match greedy exactly even when the
rounds differ. At both 176 and 96 faces on the ring, all four paths
produced identical faces. At 160 faces, both cap two and all winners
diverged from greedy and produced the same triangles as one another.
The [quality measurements](simplification_quality.csv) include the
greedy result and each method whose faces differ from it.

| Surface | Target | Cap 1 vs greedy | Cap 2 vs greedy | All vs greedy |
|---|---:|---|---|---|
| Hills | 144 | same | same | different |
| Hills | 136 | same | different | different |
| Hills | 96 | same | same | different |
| Ring | 176 | same | same | same |
| Ring | 160 | same | different | different |
| Ring | 96 | same | same | same |

Forward means sampling the original surface and looking up the closest
point on the simplified one. Reverse swaps the two surfaces. The larger
of the sampled maxima estimates the worst error. A narrow feature
between samples could have a larger error. The scalar column measures
the difference at the forward samples only. Distances use model units.

| Surface | Target | Method | Forward RMS | Forward max | Reverse RMS | Reverse max | Scalar RMS |
|---|---:|---|---:|---:|---:|---:|---:|
| Hills | 144 | Greedy | 0.0099 | 0.0815 | 0.0099 | 0.0800 | 0.0817 |
| Hills | 144 | All | 0.0121 | 0.1159 | 0.0121 | 0.1126 | 0.0771 |
| Hills | 136 | Greedy | 0.0133 | 0.0967 | 0.0134 | 0.0971 | 0.0912 |
| Hills | 136 | Cap 2 | 0.0138 | 0.0967 | 0.0137 | 0.0971 | 0.0940 |
| Hills | 136 | All | 0.0149 | 0.1159 | 0.0149 | 0.1126 | 0.0855 |
| Hills | 96 | Greedy | 0.0366 | 0.1803 | 0.0364 | 0.1735 | 0.1390 |
| Hills | 96 | All | 0.0353 | 0.1803 | 0.0352 | 0.1735 | 0.1335 |
| Ring | 176 | Greedy | 0.0192 | 0.1726 | 0.0224 | 0.2046 | 0.0910 |
| Ring | 160 | Greedy | 0.0330 | 0.2029 | 0.0371 | 0.2389 | 0.1437 |
| Ring | 160 | Cap 2 | 0.0343 | 0.2029 | 0.0407 | 0.2621 | 0.1339 |
| Ring | 160 | All | 0.0343 | 0.2029 | 0.0407 | 0.2621 | 0.1339 |
| Ring | 96 | Greedy | 0.1117 | 0.3818 | 0.1113 | 0.4213 | 0.3374 |

At 144 faces on the hills, taking all winners increased the worst
sampled distance by 42% while decreasing scalar RMS by 6%. At 96
faces the peak was unchanged and both RMS measures improved.
On the ring at 160 faces both parallel choices raised the worst
sampled distance by about 10%. A costly local winner can proceed
while a cheaper neighboring offer waits.

**Sampling sensitivity.** The table uses three subdivision levels,
640 sample evaluations per source face. We also measured each
surface at zero and two levels. The coarse rule missed important
detail. For example, reverse RMS on the 96-face ring rose from 0.0942
to 0.1113. Across all comparisons, the two-level estimates differed
from the three-level ones by less than 0.3% for RMS and less than 4.6%
for sampled maxima, relative to the three-level values. Several sampled
maxima kept increasing. On the 96-face terrain the reverse maximum rose
from 0.1489 to 0.1656 to 0.1735. Treat those maxima as sampled lower
bounds, with no guarantee that they have converged.

## What a distance limit would need

[CGAL's distance functions](https://doc.cgal.org/latest/Polygon_mesh_processing/group__PMP__distance__grp.html)
distinguish sample maxima from distances computed to a specified
accuracy. Use the sampled results here as a regression measure. A future hard tolerance could reject placements whose changed
triangles exceed a conservative [envelope around the input surface](https://doc.cgal.org/latest/Surface_mesh_simplification/index.html).
That would test one direction only. A bound on loss of input detail
would also need a check from the original surface to the result.

## Reproduce

For the exact driver and shaders used for the tables, use commit
`6ff8979`. The [public WESL version](surface_simplification.md#use-the-wesl-simplifier)
separates pins from positions (20 bytes per vertex instead of 32)
and checks binding sizes each round. The same command exercises that
version on newer checkouts. A rerun reproduced the decisions, counts
and quality measurements for every row. The light terrain case switched
to a small speedup. CPU verification ran during part of the rerun, so
we retain the original timing table. Remeasure near ties on the target
hardware.

```sh
MOPMESH_BENCH=1 cargo test --locked --release --test flat_decimate \
  greedy::comparison::simplification_benchmark -- --ignored --exact --nocapture
```

Save lines beginning with `sample,` and `quality,` in separate CSV
files, removing each prefix. The first line of each is its header.
`dispatches` counts scheduled edit dispatches, `rounds` counts successful
ones, and `widths` gives their edit counts in order. Counts describe
one mesh. GPU time covers the full batch of `copies` meshes.
`same_as_greedy` compares surviving face IDs, triangles by original
vertex ID, materials and corner UVs. For matching rows use greedy's
quality measurements.

- The [driver](../tests/support/comparison.rs) uses 64 lanes, one scalar
  with weight 0.125 and three targets per input. The 11 × 9 open terrain
  has a fixed rim and a nine-vertex road. The 12 × 8 closed ring has
  a varying tube radius, a pinned landmark, two material boundaries and
  a corner UV seam. We added the two middle targets after checking
  where the selected edits diverged. These are deliberate stress cases.
- Restore inputs, clear claims, history and temporary storage, validate,
  run the measured compute pass, validate again and read back.
  One timestamp pair covers initialization and
  the same upper bound on edit dispatches for all methods, one per
  required contraction. Completed meshes skip further work. Upload,
  pipeline creation, validation, readback and CPU checks are outside
  the timed interval. The variants share compute buffers and reuse their bindings.
  Each run allocates a fresh readback buffer outside the measured pass.
- Warm each method four times, then rotate a balanced order for
  16 trials. Verify each mesh on every run against an independent
  [f64 reference](../tests/support/decimate.rs). Check the edits,
  costs, revisions, surviving vertex IDs, cluster counts, pins,
  positions, scalars, triangles, materials and corner UVs. Compare
  the number of bids and winners for every parallel run. Check a guard
  word before, between and after the workspaces. Nearly tied
  costs and decisions at the scale, altitude or orientation thresholds
  can differ with f32 arithmetic. This test requires agreement on this
  particular hardware and dataset.
- Compute [errors](../tests/support/deviation.rs) on the verified
  original-ID triangles. At each subdivision level split each face into
  four triangles at edge midpoints. Only the sampled side is subdivided.
  Sample each resulting triangle at the three permutations
  of barycentric coordinates (2/3, 1/6, 1/6). Each sample represents
  a third of that triangle's area for RMS. Add corners, edge midpoints and
  centroids for sampled maxima. Project onto every target triangle,
  using the nearest point on its sides when the projection lies outside.
  Break exact ties by lowest original face ID. Interpolate the scalar
  at both sample and projection.
