# Which smoothing rule should I use?

**Apple M1 Max, Metal, 12 December 2026.** These three rules solve
different problems. The [Rust and WESL tests](../tests/flat_relax.rs)
cover the motion and stopping contracts. This comparison measures
the resulting geometry and GPU time on the same inputs.

| Goal | First choice on these inputs | What to watch |
|---|---|---|
| Remove small normal ripples from a curved surface | [Taubin pairs](../README.md#reduce-shrinkage-with-complete-taubin-pairs) | Slight volume growth. A pin in a noisy spot preserves that error. |
| Redistribute samples on a smooth surface | [Tangential steps](../README.md#smooth-a-surface-and-refresh-vertex-normals) | Recheck the worst triangles around pins. Movement can drift off a curved surface. |
| Even out a flat region with a fixed rim | [Laplacian steps](../README.md#smooth-a-surface-and-refresh-vertex-normals) | On the torus, watch for shrinkage and thin triangles near pins. |

## Remove a ripple

The torus has major radius 2.5 and minor radius 0.75. Offset the
vertices by ±0.025 along the smooth normal in a checkerboard pattern.
Pin one displaced vertex. Measure the distance of each result vertex
to the **clean analytic torus**. Also check each triangle normal against
the smooth normal at the closest point to its centroid.

| Rule | Steps | RMS distance | RMS face angle error | Volume change | GPU µs, median (middle 50%) |
|---|---:|---:|---:|---:|---:|
| Input | 0 | 0.02500 | 19.81° | — | — |
| Laplacian | 2 | 0.02684 | 4.14° | −4.95% | 578 (570–581) |
| Taubin | 2 | 0.01426 | 11.74° | +0.15% | 579 (573–584) |
| Tangential | 2 | 0.02504 | 19.87° | +0.05% | 804 (796–808) |
| Laplacian | 8 | 0.10123 | 9.05° | −18.39% | 1,482 (1,471–1,494) |
| Taubin | 8 | 0.00389 | 3.21° | +0.53% | 1,478 (1,471–1,489) |
| Tangential | 8 | 0.02516 | 20.33° | +0.18% | 2,421 (2,412–2,428) |

The clean input torus has 2.38° of face angle error from triangulation
alone. Two Laplacian steps make the noisy faces point in better directions while
moving the vertices farther from the target surface on average.
Four Taubin pairs cut RMS distance by **84%**. The maximum error
remains 0.02500 because the pinned vertex cannot move. Tangential
motion leaves most of this normal displacement intact.

The [evaluation of mesh denoising by adaptive patches](https://link.springer.com/article/10.1007/s00366-026-02304-6)
motivated checking normal errors alongside distances, area and volume.
The individual measures can lead to different choices even on this
simple example.

## Keep a clean shape and protect the worst triangle

Start on the smooth torus. Repeat the same experiment with and without
one pin. For each triangle, quality is 4√3 times its area divided by
the sum of squared edge lengths. An equilateral triangle scores one.
A nearly collapsed triangle scores close to zero.

| Rule after 8 steps | RMS distance, pinned | Volume change, pinned | 5th percentile quality, pinned | Worst quality, pinned | Worst quality, free |
|---|---:|---:|---:|---:|---:|
| Input | 0.000001 | — | 0.380 | 0.380 | 0.380 |
| Laplacian | 0.101249 | −18.44% | 0.388 | 0.175 | 0.388 |
| Taubin | 0.002766 | +0.49% | 0.380 | 0.380 | 0.380 |
| Tangential | 0.001018 | +0.18% | 0.456 | 0.102 | 0.456 |

After eight tangential steps the farthest vertex has moved 0.13326
from its start, yet every vertex is within 0.00264 of the analytic
torus. The fifth percentile improves. A single pin still drops the
minimum from 0.456 to **0.102** relative to the unpinned control.
The worst triangle touches the pinned vertex. The minimum with that
pin after just two steps was 0.365. Laplacian steps show the same
sensitivity, with the minimum dropping from 0.388 to 0.175.

For remeshing, check the worst incident quality and face orientation
after a proposed move. Try a shorter step or reject it if a local
triangle becomes unacceptable. Projection onto the source surface
addresses a separate error. The current rules leave these choices to
the application.

## Redistribute on a folded sheet

The open grid follows z = |x|. It has two planar sides meeting at a
90° crease. Shift alternating free rows and columns within the planes
to produce uneven spacing. Keep all 128 boundary vertices, the 31
additional interior crease vertices and one caller pin fixed. All
three rules kept these vertices exactly fixed on every run.

| Rule after 8 steps | Worst quality | 5th percentile quality | GPU µs, median (middle 50%) |
|---|---:|---:|---:|
| Input | 0.470 | 0.470 | — |
| Laplacian | 0.732 | 0.814 | 1,485 (1,478–1,491) |
| Taubin | 0.710 | 0.773 | 1,489 (1,480–1,496) |
| Tangential | 0.732 | 0.814 | 2,424 (2,410–2,430) |

The neighbors of each free vertex lie on its plane. The Laplacian
displacement is already tangential up to rounding. Computing the
projection here adds cost without improving the measured quality.

## Reproduce the comparison

Run the [benchmark](../src/workgroup/harness/smoothing/comparison.rs)
on an idle GPU supporting timestamp queries. Each invocation prints
a CSV header and 216 sample rows interleaved with the test runner's
output. To reproduce the [recorded format](smoothing_comparison.csv),
run the command three times. Keep the header once, add a first column
named `trial`, and prefix the data rows with 1, 2 or 3 for that run.

```sh
MOPMESH_BENCH=1 cargo test --locked --release --lib \
  workgroup::harness::smoothing::comparison::motion_comparison_benchmark \
  -- --ignored --exact --nocapture
```

The [648 recorded samples](smoothing_comparison.csv) come from three
separate invocations. Each process shuffles all 24 combinations per
round with the same deterministic seed, warms each three times and
records the next nine. This varies the order across rounds and
repeats that order across processes. We pool 27 observations per cell, retaining
every outlier. The interval uses the inclusive 25th and 75th percentiles.

- Each submission processes 16 copies, one 64-lane group per mesh.
  Each copy contains 2,048 faces. A torus has 32 × 32 vertices. The
  open sheet has 33 × 33. Input torus coordinates are rounded to
  multiples of 2⁻¹⁸ before classification. The free control differs
  from the clean torus only in its caller lock.
- All methods reuse a frozen classification with a 65° crease threshold.
  Laplacian and tangential updates use factor 0.5. Each Taubin pair
  uses 0.5 then −0.53 and counts as two steps. Compare equal numbers
  of updates. The methods can reach different errors at equal cost.
- GPU span runs from the initial copy through all steps, the final
  gather and publication, and one normal refresh. It includes gaps
  between those compute passes. The CSV also gives the sum of pass
  times. Upload, analysis, preparation, clearing test outputs, readback
  and CPU checks are outside the interval.
- Every submission checks the source, topology, fixed rows, fourth
  components, position generations, completed steps, and refreshed
  normals against an independent f64 reference. It checks all copies
  and reports one copy's geometry after verifying identical xyz.
  The largest measured position and unit-normal vector errors were
  6.12 × 10⁻⁷ and 2.33 × 10⁻⁶ respectively.
- A separate correctness test compares prefixes through eight steps.
  Taubin only publishes complete pairs. The test checks odd snapshots
  by applying a single positive step to the preceding completed result.
  It reconstructs neighbors directly from triangles and scatters area
  vectors from faces for the reference.
- Distances and angles use unweighted root mean squares over vertices
  and faces respectively. Area and signed volume use the triangles
  of the actual input and output. Volume is omitted for the open
  sheet. The fifth percentile is the element at zero-based index
  floor(face count / 20) after sorting. No final triangle's area
  vector had a nonpositive dot product with its original area vector.
  This check cannot rule out self-intersection.

These are synthetic surfaces on one physical backend. Vertex sampling
can miss errors between vertices. A strict surface bound, a general
inversion guard and performance on a second backend remain open.
