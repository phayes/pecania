# When to share read-only face work

Independent rows can be distributed over more workgroups without
changing mesh IDs, copying topology or changing who owns an edit. The
experiment here measures one example. It does not predict performance
for fan walks, reductions or writes to connectivity.

## Experiment

```sh
MOPMESH_BENCH=1 cargo test --locked --release --features patch-gpu --lib flat_face_rows_benchmark -- --ignored --nocapture
cargo test --locked --release --features patch-gpu --lib face_schedules_match_cpu -- --ignored
```

The [harness](../src/gpu/flat/face_rows.rs) times a [face query](../shaders/kernels/faces.wesl)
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
