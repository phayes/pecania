# Sharing one long vertex fan

**Apple M1 Max, Metal, 12 December 2026.** For a disc with 4,096
triangles at its center, [splitting vertex rows](smoothing.md#splitting-read-only-normal-queries)
took 7,759.9 µs to compute all vertex normals. Giving 64 lanes an
ordered index of the center's triangles took **207.3 µs** for a reused
index and **1,106.0 µs** including detection and construction. On the
regular tori the split query was faster than either indexed option.

This [test shader](../tests/shaders/flat_fan_cache.wesl) handles one
selected vertex per mesh. It leaves the public API and topology edit
schedule unchanged. The result justifies testing a reusable incident
face index for applications that know they have long fans. It does
not establish an automatic threshold.

## What helps

Each cell below is the median GPU time in microseconds for an entire
batch over 27 samples. All dispatches for a query share one compute
pass, including publication. Only the first two columns avoid the index.
The others start with a valid index. All columns except **Omit** compute
every normal and publish a position stamp per mesh.

| Case | Direct | Split | Omit | Walk | One lane | 8 lanes | 64 lanes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 tori, degree 6 | 72.1 | 55.2 | 69.5 | 84.5 | 80.9 | 75.3 | 73.2 |
| 64 discs, degree 64 | 135.1 | 150.6 | 64.4 | 176.1 | 147.5 | 78.8 | 66.9 |
| 16 discs, degree 256 | 519.7 | 510.9 | 61.6 | 537.3 | 413.0 | 122.2 | 70.0 |
| 4 discs, degree 1,024 | 2,148.7 | 1,854.1 | 63.5 | 2,037.6 | 1,517.9 | 325.5 | 99.0 |
| 1 disc, degree 4,096 | 8,574.5 | 7,759.9 | 61.9 | 8,038.7 | 5,918.1 | 1,154.8 | 207.3 |
| Same disc, shuffled faces | 8,641.2 | 7,170.8 | 67.6 | 7,979.2 | 6,101.2 | 1,154.9 | 226.1 |

- **Direct** runs the public one-group-per-mesh query. **Split** uses
  [64 rows per job](../tests/shaders/flat_normal_jobs.wesl).
- For the remaining columns, ordinary jobs skip the selected vertex.
  A dedicated group runs per mesh. **Omit** deliberately skips the
  selected normal, verifies the untouched row and returns an incomplete
  report. This diagnostic gives a sense of the rest of the work.
- **Walk** moves the original linked walk into the dedicated group.
  On the degree-4,096 disc, switching to one lane reading the index
  reduces 8,038.7 µs to 5,918.1 µs. The index changes memory access and
  can change summation order. Sharing that same list across all lanes then gives
  a further 28.5× speedup. The indexed variants use the same pipeline
  and reduction with the active lane count supplied at runtime.

For that disc the middle 50% were 7,658.0–7,946.4 µs split,
5,888.3–5,980.3 µs with one indexed lane and 204.6–217.4 µs with
64 lanes. Shuffling face IDs also changes the packed traversal order.
The speedup persists but individual measurements vary. The slowest
shared query on the shuffled disc took 493.3 µs.

## What the index costs

One group per mesh clears and counts incident triangles per vertex,
then Nibe's `reduce_argmax_u32` selects the highest count with ties
going to the lowest local vertex ID. Each lane counts matching triangles
in a contiguous face range. One `inclusive_scan_sum_total` gives each
lane its output range. A final sweep writes mesh-local face IDs in
ascending order. The index depends only on topology. Each
query reads current positions, sums oriented area vectors with
`reduce_sum_vec3f` and normalizes once.

| Case | Build only | Build + query | Check + query | Rebuild first + query |
|---|---:|---:|---:|---:|
| 64 tori, degree 6 | 59.1 | 133.6 | 82.0 | 131.5 |
| 64 discs, degree 64 | 36.8 | 106.1 | 77.7 | 103.8 |
| 16 discs, degree 256 | 75.2 | 146.9 | 81.2 | 149.1 |
| 4 discs, degree 1,024 | 232.5 | 332.0 | 109.3 | 338.3 |
| 1 disc, degree 4,096 | 895.5 | 1,106.0 | 220.3 | 1,111.0 |
| Same disc, shuffled faces | 890.5 | 1,122.4 | 232.6 | 1,129.4 |

**Build only** includes the whole GPU search and index construction.
**Build + query** measures a single pass that constructs every index
and runs the 64-lane query. All four disc sizes recovered the build
cost in the first query compared with both Direct and Split. On
degree-six tori even warm reuse cost more than Split. Each disc row
has 12,288 triangles across the batch. Varying the degree also changes
how many meshes and groups run concurrently, so the table cannot
predict a crossover from degree alone.

**Check + query** includes a dispatch that inspects all headers with
no changes. **Rebuild first** invalidates only the first header before
that dispatch. With one mesh this repeats the full rebuild. In every
multi-mesh case, rebuilding one index took about as long as rebuilding
all of them. Skipping work on other groups gave no clear reduction in
elapsed time here. A separate
test changes the face numbering and revision of one mesh. Until its
index is rebuilt, the query uses linked walks for that mesh. A second
mesh retains its index through the edit and republishing of positions.
The timing excludes the topology edit itself. Discard indices on
relocation or revision reuse.

For capacities V vertices, F faces and M meshes, the index reserves
4F + 24M bytes and the build uses 4V temporary bytes for counts.
The degree-4,096 disc uses 49,176 and 32,772 bytes respectively.
The query also uses the split schedule, one extra failure word and
three parameter words per mesh. The test adds a trace word per mesh.
A 64-lane group needs 128 ordinary scratch words for the build and
256 for the shared sum. The CSV lists index and count storage for
each fixture even for controls that do not read these buffers.

## Accuracy and scope

The [harness](../src/workgroup/harness/smoothing/normal_jobs/fan.rs)
uses the [same two-step geometry and f64 reconstruction](smoothing.md)
for every schedule. Each full query must produce finite live rows
within 5e−4 of the CPU normals and matching position stamps. Walk and
Split must also agree bitwise with Direct. The indexed order can
change rounding. The maximum Euclidean error at any selected vertex
was below 4.5e−7. These fixtures avoid near-cancelling normals. Test
cancellation and the zero-normal threshold before relying on a new
summation order.

The GPU checks include tied counts, a tilted disc with its center at
vertex 143, an open fan, failed rebuilds, short walks, short scratch and
invalid or unrelated incident face IDs. This study
uses trusted validated topology with enough space for all live rows.
It leaves other long fans in a mesh on the ordinary path. A mesh
with several such vertices needs another experiment.
[Zayer and colleagues](https://hpdgp.mpi-inf.mpg.de/pappe/GPUmeshMatrix.pdf#page=5)
describe assembling vertex normals by gathering incident faces.
An index covering several long rows could let smoothing, curvature
and normal queries share construction costs. Compare selected lists
against a full vertex-to-face index before adopting either.

## Reproduce

```sh
for seed in 17041 29573 41039
do
  MOPMESH_SEED=$seed MOPMESH_BENCH=1 cargo test --locked --release --lib workgroup::harness::smoothing::normal_jobs::fan::indexed_fan_benchmark -- --include-ignored --exact --test-threads=1 --nocapture
done
```

[All 1,782 measurements](fan_cache.csv) come from three runs of
`63222e0` with this test harness. The CSV adds a run number in seed
order. Each run shuffled six fixtures and eleven modes per round,
with three warmups and nine recorded rounds. Each sample uses a
single timestamp pair. Host preparation, pipeline creation, uploads,
output poisoning, initial smoothing and readbacks are outside that
interval. Index construction is included only where indicated.
The recorded error is for selected vertices. Build-only and deliberately
incomplete queries have no such error.
