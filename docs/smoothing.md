# Where smoothing waits

For the later comparison of Laplacian, Taubin and tangential updates
under matching constraints, see [Which smoothing rule should I use?](smoothing_comparison.md).
The timings below cover the original Laplacian step and normal queries.

**Apple M1 Max, Metal, 12 December 2026.** Two half steps followed by
fresh normals took **175.5 µs** on 64 equal meshes and
**5.64 ms** on 64 uneven meshes. That is a
32.2× difference with identical counts of vertices, edges,
faces and neighbor visits. A second experiment isolates the cost of one
long walk within a mesh.

The [benchmark](../src/workgroup/harness/smoothing.rs) uses the public
[prepared passes](../README.md#smooth-a-surface-and-refresh-vertex-normals)
without topology edits or feature classification. It keeps the input
and two destinations distinct and uses one 64-lane group per mesh.
These are workload probes on one device. They do not predict frame time.

## Across meshes

Each torus has a periodic square grid of triangles. Every vertex has
six neighbors. The equal, uneven and single-mesh rows each have
16,384 vertices, 49,152 edges and 32,768 triangles. Both smoothing and
normal calculation visit 98,304 incident edges per pass, counting an
edge once from each endpoint.

- The equal case has 64 grids of 16 × 16 vertices.
- The uneven case has 60 grids of 6 × 6, three of 10 × 10 and one
  of 118 × 118. One group owns 85% of the faces.
- The next two rows run that last group and the other 63 separately.
- The final case uses a single grid of 128 × 128 vertices.

The next two timing tables show median GPU microseconds with the middle 50%
in parentheses. Each cell uses 27 observations. We time the full
sequence directly.

| Workload | Faces | Most faces in one group | Step | Normals | Two steps + normals |
|---|---:|---:|---:|---:|---:|
| 64 equal | 32,768 | 512 | 41.4 (40.8–45.4) | 68.8 (66.2–71.2) | 175.5 (172.1–178.2) |
| 64 uneven | 32,768 | 27,848 | 1,514.0 (1,402.0–1,543.8) | 2,727.8 (2,634.6–2,767.6) | 5,643.4 (5,513.0–5,823.6) |
| Largest alone | 27,848 | 27,848 | 1,518.5 (1,384.3–1,538.6) | 2,723.8 (2,619.3–2,750.4) | 5,626.4 (5,481.1–5,803.4) |
| Other 63 | 4,920 | 200 | 25.9 (25.6–28.3) | 39.5 (37.8–40.2) | 114.3 (110.5–116.3) |
| One mesh | 32,768 | 32,768 | 1,718.8 (1,661.5–1,729.7) | 3,159.0 (3,045.3–3,188.8) | 6,424.5 (6,291.0–6,609.5) |

The largest mesh alone takes about as long as the uneven batch.
The other 63 together finish in 114.3 µs. The largest group
accounts for much of the difference. The meshes also differ in sampling
density, geometry and memory access patterns. Small differences within
the spread do not establish an ordering. A few samples fell well outside
these intervals. The slowest equal batch took 453.0 µs.
All observations are included.

## Within a mesh

Each disc has a raised center, an interior ring and a boundary ring.
The center has one neighbor per ring segment. All other vertices have
at most five. Each pair uses the same triangles and initial coordinates.
Only the caller lock at each center changes. Both disc sizes give
12,288 triangles across the batch. The 256-spoke case runs 16 groups,
the 4,096-spoke case only one. Compare **within** each pair.

| Meshes | Spokes | Center | Visits per step | Step µs | Normals µs | Two steps + normals µs |
|---:|---:|---|---:|---:|---:|---:|
| 16 | 256 | Free | 24,576 | 232.9 (218.2–234.2) | 510.4 (506.5–522.4) | 1,000.6 (992.8–1,010.6) |
| 16 | 256 | Fixed | 20,480 | 43.6 (43.2–48.5) | 517.0 (507.0–520.7) | 623.5 (618.9–629.7) |
| 1 | 4,096 | Free | 24,576 | 4,142.2 (3,930.2–4,415.0) | 8,882.3 (8,290.3–9,179.9) | 17,134.4 (16,228.3–17,689.3) |
| 1 | 4,096 | Fixed | 20,480 | 515.4 (494.0–532.3) | 8,843.4 (8,555.2–9,345.8) | 9,697.8 (9,319.1–10,644.1) |

Pinning the center of the large disc removes one sixth of the neighbor
visits but cuts the median step time by a factor of
8.0. The other lanes cannot divide that walk.
Normals still need all 40,960 visits, including the center. They remain
expensive. Pinning changes the shape, so it serves as a diagnostic only.

## Accuracy

The CPU builds sorted neighbor lists directly from the triangles, detects
boundary vertices by comparing incident face and neighbor counts, applies
two simultaneous half steps in f64, then scatters area vectors to triangle
corners. Motion is the maximum vertex displacement per step in model
units. Drift compares the final positions to the original positions.
Errors are maximum Euclidean distances from the reference across both
position steps and across the final normals respectively.

| CSV case | First motion | Second motion | Drift | Position error | Normal error |
|---|---:|---:|---:|---:|---:|
| even | 0.10077 | 0.09685 | 0.19762 | 3.06e-07 | 4.33e-07 |
| skew | 0.63542 | 0.49045 | 1.12587 | 4.35e-07 | 6.05e-06 |
| largest | 0.00189 | 0.00189 | 0.00378 | 4.35e-07 | 6.05e-06 |
| rest | 0.63542 | 0.49045 | 1.12587 | 3.75e-07 | 4.10e-07 |
| one | 0.00161 | 0.00161 | 0.00321 | 4.13e-07 | 6.47e-06 |
| pole256 | 0.12500 | 0.07017 | 0.17500 | 1.14e-07 | 1.20e-07 |
| pinned256 | 0.10308 | 0.07215 | 0.17523 | 1.14e-07 | 3.93e-07 |
| pole4096 | 0.12500 | 0.07018 | 0.17500 | 5.11e-07 | 1.63e-06 |
| pinned4096 | 0.10308 | 0.07215 | 0.17523 | 1.73e-07 | 5.50e-06 |

The coarse tori lose much more shape in two steps than the dense torus.
Check the shape change separately when deciding whether to use this
rule for a particular surface.

## Splitting read-only normal queries

**With both dispatches in one compute pass, 64 rows per group cut the
uneven batch from 2,761.6 to 53.4 µs.** The equal batch also improved,
from 71.9 to 52.9 µs. With a separate compute pass for publication the
equal batch took 78.0 µs and the middle 50% overlapped the direct query.

These measurements use the same M1 Max, inputs and second-step positions
as above, with a fresh direct control. Every output normal was bitwise
identical to the direct query in this experiment. The
[test shader](../tests/shaders/flat_normal_jobs.wesl) leaves the public
scheduler and ownership of topology edits unchanged.

The direct query uses one group per mesh. Each alternative assigns
disjoint contiguous vertex ranges to groups and records a failed-walk
count per group. A second dispatch combines the counts and publishes
a versioned report per mesh. The unsplit control pays for that machinery
while keeping one range per mesh. All groups have 64 lanes. Each row
still walks its entire fan on one lane.

### Both dispatches in one compute pass

Each cell is the median GPU time in microseconds across 27 samples.

| Case | Direct | Unsplit | 1,024 rows | 256 rows | 64 rows |
|---|---:|---:|---:|---:|---:|
| 64 equal | 71.9 | 84.0 | 84.3 | 84.5 | 52.9 |
| 64 uneven | 2,761.6 | 2,789.0 | 236.6 | 84.8 | 53.4 |
| Other 63 | 40.7 | 53.8 | 53.4 | 53.2 | 40.5 |
| One mesh | 3,191.6 | 3,200.2 | 236.4 | 85.1 | 55.5 |
| 16 discs, degree 256 | 520.0 | 532.0 | 533.8 | 495.2 | 509.2 |
| One disc, degree 4,096 | 9,085.3 | 8,593.0 | 7,447.8 | 7,355.6 | 7,775.0 |

### Separate compute passes

The direct column repeats the single-dispatch control. The alternatives
include the gap between passes. In the equal case at 64 rows, the two
pass durations sum to only 55.3 µs at the median. The gap between passes
ranged from 8.9 to 29.9 µs in those 27 samples. Each pass has its own
timestamp pair, so this comparison includes any timing overhead at
the boundary. The direct and combined queries each use just one pair.

| Case | Direct | Unsplit | 1,024 rows | 256 rows | 64 rows |
|---|---:|---:|---:|---:|---:|
| 64 equal | 71.9 | 112.8 | 115.3 | 114.2 | 78.0 |
| 64 uneven | 2,761.6 | 2,811.8 | 263.3 | 113.4 | 83.7 |
| Other 63 | 40.7 | 83.7 | 83.4 | 78.7 | 57.8 |
| One mesh | 3,191.6 | 3,225.6 | 263.8 | 114.5 | 85.5 |
| 16 discs, degree 256 | 520.0 | 560.8 | 559.9 | 521.4 | 534.2 |
| One disc, degree 4,096 | 9,085.3 | 8,909.7 | 7,546.2 | 7,383.3 | 7,752.7 |

Splitting can expose more parallelism even when all meshes are the
same size. For the equal batch the middle 50% were 68.0–72.4 µs direct,
52.0–54.3 µs with 64 rows in one pass and 67.9–82.0 µs in two passes.
For the uneven batch these intervals were 2,743.7–2,771.0, 52.2–56.1
and 79.2–85.7 µs. The slowest 64-row one-pass sample for that batch
took 176.8 µs. On the 63 smaller meshes the direct and 64-row one-pass
intervals overlapped. Keep a direct option and time sparse allocations
and other adapters before choosing an automatic threshold.

The host builds the ranges from capacity when preparing a pass. Each
query reads live counts. A reuse test varies the live prefix in a
256-row allocation through 81, 256, zero and 144 vertices and checks
that spare rows stay untouched. Rebuild the plan after relocation.
The split adds 12 bytes of schedule and 4 bytes of failures per job
plus 8 bytes per mesh. At 64 rows, the uneven batch needs 284 jobs and
5,056 extra bytes. A runtime policy must bound job count, storage and
dispatch size even when most rows are spare.

### Reproduce the split comparison

```sh
for seed in 17041 29573 41039
do
  MOPMESH_SEED=$seed MOPMESH_BENCH=1 cargo test --locked --release --lib workgroup::harness::smoothing::normal_jobs::split_normal_benchmark -- --include-ignored --exact --test-threads=1 --nocapture
done
```

The [harness](../src/workgroup/harness/smoothing/normal_jobs.rs) on
`7fd9185` plus these tests produced [1,458 samples](normal_jobs.csv)
across three runs. The CSV adds a run number in seed order.
Each run shuffled all case and schedule pairs for
three warmup and nine measured rounds with its own seed. Each submission
times one query. Setup, uploads, initial smoothing, output poisoning,
validation copies and CPU waits are outside the GPU interval. Every
sample checks all rows against the direct result and the independent
f64 reconstruction, and verifies the report stamps. Separate tests
force walk failures, insufficient workgroup scratch and stale input.

## Sharing a long walk

Splitting rows left most of the cost of the degree-4,096 disc intact.
The same one-pass test pipeline took 8,593.0 µs unsplit and 7,355.6 µs
at 256 rows. Changing the schedule lets other groups take over most of
the short walks. The long walk still runs on one lane. The measurements
do not isolate its share of the total or explain the entire difference.
[Merrill and Garland](https://mgarland.org/papers/2016/spmv/) balance
work within sparse matrix rows using indexed storage. For a mesh we
can [index the busiest vertex's incident triangles](fan_cache.md)
and share its reduction across a group. That experiment includes
construction, storage, numerical error and selective rebuilding. [Adaptive sparse matrix kernels](https://www.computermachines.org/joe/publications/pdfs/hipc2015_spmv.pdf#page=4)
also suggest keeping short rows on one lane.

## Reproduction

```sh
MOPMESH_BENCH=1 cargo test --locked --release --lib workgroup::harness::smoothing::flat_smoothing_benchmark -- --include-ignored --exact --test-threads=1 --nocapture
```

[Raw samples](smoothing.csv) cover three executions of this command,
each with three warmups and nine recorded rounds per case and operation.
The first setup run is untimed. Each round uses a seeded shuffle of
cases and rotates the operation order per case. Before each submission,
we write NaNs to the value buffers it will overwrite and wait for the
upload to finish. The GPU timestamps exclude setup, uploads, initial
publication, validation copies and host waits.

Each timed submission runs the operation once, one pass for each isolated
measurement or three for the full sequence. The elapsed span runs from
the first GPU pass start to the last finish, including the two gaps
in the combined case. Summed individual pass durations give medians of
152.7 µs for the equal batch and
5,590.5 µs for the uneven batch, a
36.6× difference. The runtime was at
`f62d724` with this test harness, rustc 1.100.0 and macOS 26.7.3.

The harness checks the final outputs of every submission, including
warmups. It verifies successful reports, expected write
generations, normal stamps, fixed centers, fourth components and all
position and normal rows. Position error must stay below 2e−5 and
normal error below 5e−4. Visit counts come from the CPU reconstruction.
