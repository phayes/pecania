# When to share read-only face work

Independent rows can be distributed over more workgroups without
changing mesh IDs, copying topology or changing who owns an edit. The
experiment here measures one example. It does not predict performance
for fan walks, reductions or writes to connectivity. The
[cross-tier comparison](#compare-the-two-runtimes) below tests the
current public schedule on the same inputs as the legacy patch queries.

## Experiment

```sh
MOPMESH_BENCH=1 cargo test --locked --release --lib flat_face_rows_benchmark -- --ignored --nocapture
cargo test --locked --release --lib face_schedules_match_cpu -- --ignored
```

The [harness](../src/workgroup/harness/face_rows.rs) times a [face query](../shaders/kernels/faces.wesl)
on the Apple M1 Max using Metal. Each lane gathers corners and three
positions and computes the centroid, area and unit normal using Nibe.
It writes two vec4s per live face. Each mesh gets a fresh status, revision
and face count. Both entry points do the same descriptor and range checks.

- **Mesh** uses one workgroup for each mesh and no schedule buffer.
- **16** uses one group per block of L faces of capacity up to 16 groups
  per mesh, where L is the lane count. The host prepares a list of
  `(mesh, part, parts)` triples once. Empty meshes get one group.
- **Full** lifts that cap. The two scheduled variants coincide when all
  capacities fit in 16 blocks. The harness checks device limits before
  dispatching. A large enough batch can exceed a 1D dispatch limit.

Lane t of part j processes faces `j * L + t` with stride `parts * L`,
up to the current face count. These residue classes cover exactly the
live prefix. With at most one group per block, the last increment fits
in u32 because each face of capacity needs three FE words. All groups
read the same fixed inputs. Only lane zero of part zero writes the
report. Consume it after the dispatch. It cannot synchronize the groups.

Checks cover 1, 3, 64, 128 and 256 lanes, partial blocks, empty meshes,
a refused descriptor surrounded by successful ones and capacities
immediately below, at and above the 16-group threshold. The harness
compares every live row against an independent f64 calculation with
absolute/relative tolerance 2e-5 and checks spare rows for a sentinel.

## GPU times

Native GPU pass timestamps exclude allocation, schedule preparation,
pipeline creation, uploads and readback. Three pilots set a common
dispatch count for a row of three variants, targeting 4 ms for the
fastest with at most 256 dispatches. Two warmups precede nine timed
samples in rotating order. The harness prints min, median and max
microseconds per dispatch. Below are the medians of three run medians.

Each of the first seven batches has 32,768 faces. The inputs are
sheared grids with slight differences between copies. The skewed case
has 112 meshes of 128 faces and one of 18,432. Slack repeats the
64-mesh case with eight times as many face slots as live faces.

| Batch | Mesh 128 | 16 at 128 | Full 128 | Mesh 256 | 16 at 256 | Full 256 |
|---|---:|---:|---:|---:|---:|---:|
| 256 × 128 | 25.5 | 26.3 | 26.1 | 33.6 | 35.8 | 31.9 |
| 64 × 512 | 31.5 | 25.5 | 23.2 | 26.1 | 29.4 | 32.9 |
| 16 × 2,048 | 51.0 | 19.6 | 19.4 | 29.8 | 19.9 | 21.1 |
| 4 × 8,192 | 117.3 | 20.2 | 17.0 | 67.5 | 17.8 | 19.5 |
| 1 × 32,768 | 462.3 | 41.2 | 17.4 | 239.1 | 28.5 | 19.7 |
| Skewed | 269.0 | 29.2 | 17.0 | 144.9 | 24.1 | 19.5 |
| Slack | 19.3 | 27.6 | 38.1 | 16.9 | 38.3 | 38.0 |
| 1 × 128 | 13.0 | 13.2 | 12.1 | 12.0 | 12.9 | 12.6 |
| 64 × 8,192 | 136.2 | 83.9 | 108.2 | 90.1 | 88.1 | 108.1 |

The strongest difference is consistent. On the single large mesh at
128 lanes, run medians ranged from 460.7 to 462.8 µs for one group
and 17.4 to 17.6 µs for full striping. Small differences in light loads
are inconclusive. Even identical schedules sometimes vary by a few µs.
On the largest batch 4,096 scheduled groups at 128 lanes were slower
than 1,024 groups. Excess idle groups also made slack expensive.

## Decision

Keep the ownership rule for editing. Use more than one group for large
independent face queries on the same layout. Bound the extra groups
across a batch, keep direct dispatch available for sparse or heavily
overallocated layouts, and keep the schedule reusable when live counts
change on the GPU. Do not promise a universal cutoff from one adapter.
The device-tier comparison and second physical backend remain open.

The [prepared query](../src/workgroup/gpu/faces.rs) budgets 256 extra groups
by default, subject to dispatch and storage limits. The target work per
group is the larger of the lane count and total face capacity divided
by the budget, rounded up. Round each individual capacity up to a
multiple of that target to count its groups. Use at least one group
even if the capacity is zero. The sum of extra groups fits the budget.
If every mesh gets one group, dispatch directly. The table above
compares three fixed strategies. It does not time this adaptive default.


## Compare the two runtimes

The [cross-tier benchmark](../src/gpu/spike_bench/faces.rs) computes the
centroid, area and oriented unit normal of every input face. This is a
warm read-only query. Both runtimes start with resident topology and
positions. The legacy runtime receives the same meshes joined as
disconnected components. Packing, partitioning, uploads, compilation
and host verification are outside the timed region.

```sh
cargo test --locked --release --all-features --lib gpu::spike_bench::faces:: -- --include-ignored --skip _benchmark
MOPMESH_BENCH=1 cargo test --locked --release --all-features --lib gpu::spike_bench::faces::cross_tier_face_benchmark -- --exact --ignored --nocapture
```

All paths use 64 lanes. The first four use the same Nibe triangle
functions and write two vec4s per face in one pass.

- **Mesh** uses `FaceQuery::with_extra_groups(0)`.
- **Default** uses the public budget of 256 extra groups.
- **Budget** sets the extra group budget to the legacy patch count as
  a control. The actual group count depends on the capacity rounding
  described above. Planning a real query needs no patch construction.
- **Fused** uses a [test shader](../tests/shaders/flat_patch_faces.wesl)
  with one group per static legacy patch. It reads active and ownership
  masks and translates local slots to global IDs. Only the owner writes.
  The workgroup paths also write per-mesh reports.
- **Legacy** calls the three public patch queries. Each gathers face
  vertices, allocates output and runs its own geometry function. The six
  passes produce three arrays. All paths agree with the independent f64
  calculation on the measured inputs within the tolerance above. This
  check covers ordinary triangles. Near-degenerate inputs can have
  different normal thresholds.

### Elapsed GPU time

Apple M1 Max, Metal, 12 December 2026. Values are microseconds from the
earliest pass start to the latest end, including gaps. The
[timer](../src/workgroup/harness/timing.rs) also reports the sum of
individual pass times and instrumented wall time. Overlapping passes
can contribute twice to the sum. Wall time includes command recording,
timestamp resolution and copy, submission and a wait. The public legacy
path allocates and binds during recording. The four other paths reuse
prepared bindings and output buffers. The legacy span may include first
use of fresh storage. The CSV derives its group count for this path from
three patch grids and three dispatches of one group per 64 faces.

Five warmups precede 20 samples per method, one query per submission.
Each method visits every position four times and follows each other
method five times. The table uses the median of three process medians.
Each process checks all final output rows against the original triangles
in input order and checks every workgroup report.

| Input | Budget groups / patches | Mesh | Default | Budget | Fused | Legacy |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 2,048 | 4 / 4 | 69.2 | 11.8 | 25.0 | 33.1 | 160.3 |
| 64 × 512 | 64 / 64 | 24.9 | 17.4 | 25.3 | 31.1 | 177.1 |
| 1 × 32,768 | 104 / 104 | 933.5 | 17.2 | 21.8 | 36.5 | 184.5 |
| Shuffled 32,768 | 147 / 147 | 1,093.4 | 23.9 | 25.6 | 45.1 | 213.8 |
| Sphere 32,760 | 94 / 94 | 948.1 | 17.0 | 23.4 | 39.0 | 186.8 |
| 1 × 131,072 | 426 / 426 | 3,695.1 | 32.6 | 32.1 | 52.6 | 247.6 |
| 64 × 8,192 | 2,368 / 2,368 | 259.1 | 101.6 | 91.5 | 185.7 | 741.4 |
| 1 × 524,288 | 1,575 / 1,579 | 16,908.6 | 107.6 | 98.8 | 189.0 | 745.8 |
| 1 × 2,097,152 | 5,699 / 5,710 | 67,691.9 | 407.1 | 379.7 | 593.0 | 2,222.5 |

The inputs are sheared grids except for the twisted sphere. The shuffled
row permutes the grid. The default launched 32 groups on the smallest
case and 256 elsewhere. On the largest case, the three median GPU times
ranged from 406.8 to 407.6 µs for the default, 379.5 to 381.7 for the
larger budget and 592.4 to 593.7 for fused patches. Median instrumented
wall times were 771, 754 and 938 µs respectively.

### What to keep

Keep the default and the caller's budget control. A larger budget helped
on the biggest grids, while the 32,768-face grid benefited from more
groups than the patch count suggested. The default beats the fused patch
control on all nine cases here. This evidence supports sharing read-only
work on the existing packed layout.

Small inputs tell us little about cost per face. Each submission runs
one query, and Legacy pays for six passes. Between the two largest grids,
the extra time per additional face was about 0.19 ns for Default, 0.26 ns
for Fused and 0.94 ns for Legacy. These slopes include changes in patch
count. The experiment cannot separate fixed pass overhead from repeated
corner gathers and intermediate traffic. [Kernel fusion](https://developer.nvidia.com/blog/kernel-fusion-in-nvidia-cuda-optimizing-memory-traffic-and-launch-overhead/)
can reduce both transfers and launches.

Budget also finished ahead of Fused on all nine inputs with comparable
group counts. Fused reads the static arena directly with different
addressing and mask checks. Its pipeline disables workgroup memory
initialization. Neither face kernel needs shared arrays.
[RXMesh](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/RXMesh_authorversion.pdf#page=1)
also exploits reuse in shared memory. Test that idea separately with
neighborhood queries that reuse rows across lanes. These timings say
little about edits or about choosing a tier on other hardware.
