# Choosing a validation workgroup size

**The default runtime now sizes self-contact and orientation checks to
the job.** On an Apple M1 Max this saved 41% on a dense pocket cut and
24% on a 64-sided bore. Forcing 256 lanes everywhere made a batch of
64 tiny cuts 34–35% slower. The new policy kept that batch within 2%
of its previous time. All checks still run with one workgroup per mesh per
stage, including final certification.

## How the runtime chooses

- Each [capture](../src/workgroup/gpu/prepared.rs) tracks the largest
  indexed face capacity of any one mesh in the batch, capped by the
  preparation limit. One pipeline serves the whole batch. Count every
  mesh slot, including empty or failed jobs and both outputs of each XOR.
- Cap the face capacity at 256 for up to six meshes or 128 for **seven or
  more meshes**. Then round up to 64, 128 or 256 lanes. For example,
  a 512-face reservation selects 256 lanes for one mesh and 128 lanes
  for eight. A batch of 12-face reservations uses 64. For a Boolean
  or field output, the capacity is already known before launch. No GPU
  readback or estimate of the live count is needed.
- Respect the device limits on group size in X, invocations and
  workgroup memory. Fall back to a smaller width as needed. Setup fails
  if even 64 cannot run. Cache each stage and width separately on the
  runtime.
- [Fragment verification](boolean_verification.md) already used the
  widest supported group up to 256 lanes per pair. It keeps that policy.
  Classification still uses 64. No shader, predicate or tolerance changed.

Budgets still apply **per lane**. Changing the width redistributes whole
faces and can change which meshes finish under a tight limit. Exhaustion
still refuses the mesh and discards partial counts. A successful check
covers every live face. See [contact limits](triangle_contact.md#check-a-whole-capture)
and [orientation limits](solid_queries.md).

## Results

Median wall time in milliseconds, first run / second run. The fixed
columns pin both input and output validation. Fixed 64 reproduces the
previous policy. The [full data](boolean_validation_timings.csv) include
per-stage times, p95, work counts and buffer estimates.

| Workload | Fixed 64 | Fixed 128 | Fixed 256 | Default |
|---|---:|---:|---:|---:|
| One block cut | 13.16 / 13.49 | 13.14 / 13.73 | 13.12 / 13.60 | 13.14 / 13.68 |
| 64 independent block cuts | 24.79 / 26.22 | 25.21 / 27.00 | 33.51 / 35.10 | 25.09 / 25.86 |
| 8-sided bore | 23.15 / 23.85 | 22.27 / 22.77 | 22.31 / 22.89 | 22.34 / 24.53 |
| 64-sided bore | 240.30 / 243.34 | 202.03 / 203.54 | 183.21 / 185.63 | 183.08 / 183.93 |
| Dense pocket | 1,206.83 / 1,218.29 | 868.63 / 880.28 | 706.62 / 712.46 | 707.16 / 715.67 |
| Local cut | 128.94 / 129.90 | 94.18 / 95.55 | 77.41 / 77.82 | 77.30 / 77.81 |
| Disjoint | 91.68 / 92.92 | 66.29 / 67.39 | 52.11 / 53.19 | 52.14 / 52.64 |
| Eight cuts sharing inputs | 34.30 / 35.08 | 33.18 / 33.57 | 37.12 / 37.46 | 33.15 / 33.67 |
| Mixed batch | 112.74 / 113.93 | 98.01 / 98.56 | 96.56 / 97.06 | 98.14 / 99.33 |
| Reuse certified inputs | 43.49 / 44.04 | 39.14 / 39.11 | 37.59 / 38.03 | 37.54 / 38.08 |
| Select again | 15.06 / 15.13 | 10.36 / 10.65 | 8.87 / 9.00 | 8.99 / 9.01 |

The dense pocket uses two 2,816-face operands, direct exact cutting,
6,400 fragments, **128,206 directed checks** and 3,584 output triangles.
Input preparation fell from 130–131 to 48–49 ms. Final checks fell from
630–636 to 213 ms. Fragment verification held at 352–356 ms, half the
new wall time. The [earlier mixed-loop experiment](boolean_rounds.md#where-the-time-went-on-dual-dense)
also saved 41% with wider groups. Its 107,164 comparisons belong to
a different workload with partial seam matching.

Both block workloads stayed within 2% of their original times. The
8-sided bore was 3.5% faster in one run and 2.9% slower in the other.
On the mixed batch, fixed 256 beat the default by about 2 ms. The
default still saved 13% over the previous policy in both runs.

## Why the ceiling changes at seven meshes

The [field extractor](field_extraction.md) also certifies its output.
It lets us vary how many meshes are checked together while holding each
mesh and the output reservation constant. For the 344-face and 1,832-face
surfaces, 256 lanes won at six meshes and 128 won at seven. For 72 faces,
the two widths were close at six meshes and 128 won at seven. This is an
empirical choice for this M1 Max. Recheck on other GPUs.

The table below contains all field medians. The CSV covers Booleans only.
Each row measures a complete batch of identical marching cubes jobs in
milliseconds, with the same two-run protocol as above. The 8, 72, 344
and 1,832 triangle outputs used 3³, 5³, 9³ and 17³ samples respectively.
The first three reserved 512 faces per mesh and the last reserved 2,048.

| Faces per mesh | Meshes | Fixed 64 | Fixed 128 | Fixed 256 | Default |
|---:|---:|---:|---:|---:|---:|
| 8 | 64 | 2.98 / 2.91 | 3.78 / 3.39 | 3.69 / 3.56 | 2.94 / 3.24 |
| 72 | 6 | 5.02 / 4.98 | 4.68 / 4.69 | 4.66 / 4.69 | 4.64 / 4.75 |
| 72 | 7 | 4.99 / 5.20 | 4.60 / 4.90 | 7.48 / 7.69 | 4.64 / 4.84 |
| 72 | 64 | 6.82 / 6.37 | 6.78 / 6.26 | 12.50 / 11.82 | 6.60 / 6.28 |
| 344 | 1 | 15.87 / 15.56 | 10.26 / 10.01 | 7.97 / 7.76 | 8.02 / 7.79 |
| 344 | 6 | 16.43 / 16.23 | 10.66 / 10.47 | 8.45 / 8.19 | 8.37 / 8.24 |
| 344 | 7 | 16.56 / 16.80 | 11.22 / 12.06 | 13.26 / 13.58 | 11.20 / 11.47 |
| 344 | 64 | 20.17 / 20.36 | 15.18 / 15.33 | 21.10 / 21.37 | 15.12 / 15.42 |
| 1,832 | 1 | 85.56 / 86.54 | 50.11 / 50.19 | 32.54 / 33.29 | 32.45 / 33.29 |
| 1,832 | 6 | 90.37 / 89.50 | 53.16 / 52.97 | 35.75 / 35.46 | 35.77 / 35.52 |
| 1,832 | 7 | 91.63 / 92.56 | 58.97 / 59.42 | 60.74 / 61.00 | 58.99 / 59.62 |
| 1,832 | 64 | 114.49 / 114.55 | 81.49 / 82.31 | 100.97 / 100.95 | 81.71 / 82.34 |

A loose capacity can overestimate work. On the eight-triangle surface
even the two equivalent 128-lane settings differed by 0.84 ms in the
first run. The timings are too noisy to rank widths for that case.
Reserving at most 64 faces for a known small mesh selects 64 lanes.
The [field benchmark](../tests/flat_field.rs) checks every
report, vertex and index across all modes, including timed rounds.

## What to measure next

First isolate the time spent visiting boxes from the time spent
checking actual triangle pairs, following the breakdown in
[gProximity](https://gamma-web.iacs.umd.edu/GPUCOL/gProximity.pdf).
The [indexed experiment](boolean_seams.md#separate-verification-from-alignment)
already demonstrated a saving on unmodified operands. Compare the
candidate set against the exhaustive scan. Reuse a source BVH only
when its boxes provably contain the current fragments. For snapped
seams, compare [incremental updates to the bounds](https://fileadmin.cs.lth.se/graphics/research/papers/dbvh2005/dbvh_cg06.pdf)
with indexing moved rows separately.

Then try [ordering queries by leaf and eliminating duplicate work](https://developer.nvidia.com/blog/thinking-parallel-part-ii-tree-traversal-gpu/).
Only share a symmetric geometric decision after testing both argument
orders, including unresolved cases. Each fragment still needs directed
links, seam flags, winding checks and deterministic failure reporting.
Include scratch, synchronization and retries in the comparison.

## Reproduce

Two runs on one M1 Max with eight measured rounds per mode per run,
rotating modes and reversing their initial timed order in the second
run. One warmup per workload and mode in each run excludes cold pipeline
creation. Wall time includes submission, readback and decoding. Reuse
starts after input certification. Selection alone starts after classification.
Both include building and certifying the output. Results on other GPUs
and cold pipeline costs remain unmeasured.

The [benchmark](../tests/support/verification.rs) requires Metal with
timestamps and [strict math](numerical_contract.md) with fast math off.
Boolean warmups compare live split data, links, region labels, membership,
reports, triangle indices and position bits and run an independent
geometry check. Timed samples check validity, topology and volume.
The [solid tests](../tests/flat_solid.rs) separately check defect
witnesses above face 255, complete reports and budget exhaustion.
The historical [rounds benchmark](boolean_rounds.md) pins validation
at 64 for all five matching modes. Other benchmarks using the normal
runtime inherit the new policy. Use the original revision to reproduce
historical results.

```sh
export MOPMESH_BENCH=1 MOPMESH_REPEATS=8
export MOPMESH_MODES=validation64,validation128,validation256,default
export MOPMESH_CASES=blocks1,blocks64,Pocket,bore8_32,bore64_32,Local,Disjoint,Batch,Mixed,Reuse,Select
unset MOPMESH_REVERSE
cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1 > forward.log 2>&1
MOPMESH_REVERSE=1 cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1 > reverse.log 2>&1
python3 -B tools/boolean_verification.py forward.log reverse.log > docs/boolean_validation_timings.csv
```

For field timings use the median of rounds 1 through 8 per grid, batch
size and width in each log. The `FIELD_WIDTH` columns are grid side,
mesh count, round, pinned width (0 for default), live faces per mesh and
wall milliseconds.

```sh
unset MOPMESH_REVERSE
MOPMESH_WIDTHS=8 cargo test --locked --release --features workgroup-bench --test flat_field validation_widths -- --ignored --nocapture --test-threads=1 > field.log 2>&1
MOPMESH_WIDTHS=8 MOPMESH_REVERSE=1 cargo test --locked --release --features workgroup-bench --test flat_field validation_widths -- --ignored --nocapture --test-threads=1 > field-reverse.log 2>&1
```
