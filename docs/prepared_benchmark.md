# Prepared geometry on Metal

**Use the expanded snapshot. Choose the index by workload.** On the
tested Apple M1 Max, indexing paid for itself on the first query of
a 512-face grid. Scanning eight faces cost less than building a tree.
The biggest win on a badly ordered mesh came from sorting the faces
once. Sorting each new set of points was expensive with one 64-lane
workgroup for the sort. Keep face order
as the default and consider an optional spatial build for repeated
cuts on poorly ordered input.

## Reproduce

```sh
MOPMESH_BENCH=1 cargo test --locked --release --lib prepared_benchmark -- --ignored --nocapture --test-threads=1
```

The [harness](../src/workgroup/harness/prepared.rs) requires GPU
timestamps. These are microseconds from first compute pass start to last
pass end with [strict Metal math](numerical_contract.md), 64 lanes,
three warmups and the median of eleven submissions per variant. The
log includes first submission, minimum, maximum, median sum of pass
times and pass count. Variants run sequentially in one session. First
use here means the first timed submission of that variant. Pipelines
may be cached. Compilation, CPU work, uploads and readback are outside
the interval. Expect jitter, especially for small differences.

Each batch contains one square heightfield with two triangles per unit
cell. Height is `((5*x + 3*y) % 17) / 32`. Grid order runs along x
first. The shuffled fixture permutes faces by `(1301*i + 67) % n`.
There is one query 0.5 above an interior point of each triangle in
order `(853*i + 139) % n` in the original grid. For smaller query
counts use a prefix of this sequence. This is a controlled experiment
on a sheet. Closed-solid diagnosis and actual cutting are outside
these timings. No result here establishes a crossover for a different
device, geometry or batch occupancy.

## Public surface API

All captures include descriptor publication. Refit includes recapture
of unchanged positions and the check for a reusable branch plan. The
first submission of that variant builds its initial tree. The warm
median measures reuse. Rows below use the grid order.

| Preparation | 512 faces µs | Bytes | 2,048 faces µs | Bytes |
|---|---:|---:|---:|---:|
| Scan | 76 | 33,016 | 168 | 131,320 |
| Scan and features | 88 | 49,368 | 211 | 196,824 |
| Index | 414 | 90,184 | 1,200 | 360,520 |
| Refit | 328 | 90,184 | 728 | 360,520 |
| Index and features | 429 | 106,536 | 1,246 | 426,024 |

Bytes sum `Preparation::storage` including unused dummy rows and build
scratch. The handle retains that storage for recapture. Items and
branches account for 98,288 bytes at 2,048 faces. Add a four-byte capture
limit and four bytes per fit level (11 levels here). Each query pass
uses eight bytes of parameters, 32 bytes per input and 48 per hit.
These are logical buffer sizes. They exclude the live batch, device
allocation overhead, timestamp machinery and workgroup memory. Capture
and gather each use 256 bytes of shared reduction scratch at 64 lanes.

The scan and tree read the same expanded capture. Each variant must
return the same local face ID and bit-identical squared distance.
Compare with [independent closest point tests](../tests/flat_prepared.rs)
for the projection itself.

| Faces | One point, scan / tree µs | Full batch scan, first / warm | Full batch tree, first / warm | Warm batches to repay index, one point / full |
|---|---:|---:|---:|---:|
| 8 | 33 / 32 | 48 / 44 | 50 / 50 | 46 / never |
| 32 | 74 / 24 | 118 / 117 | 106 / 102 | 3 / 10 |
| 128 | 212 / 26 | 328 / 323 | 217 / 127 | 2 / 2 |
| 512 | 748 / 53 | 1,096 / 1,095 | 152 / 149 | 1 / 1 |
| 2,048 | 2,764 / 60 | 4,567 / 4,202 | 176 / 169 | 1 / 1 |
| 2,048 shuffled | 2,829 / 644 | 4,415 / 4,430 | 2,116 / 2,117 | 1 / 1 |

For each measured count, divide the extra preparation time by the
warm savings per batch and round up using unrounded medians. No
positive savings means no payback in that run. A 1.5 µs difference
on eight faces is too small to rely on. The harness also samples
8, 32, 64, 128, 256, 512 and 1,024 jobs up to the face count. This
estimate adds GPU spans from separate submissions. It does not assume
linear scaling with query count.

## Isolate the representation

The [experimental kernels](../tests/shaders/flat_prepared_bench.wesl)
time the raw copy and triangle checks alone, then use the same tree
and traversal for both layouts. Expanded rows contain three positions
and projection data. Indexed rows hold three IDs and a flag with a
separate copy of every position. They reconstruct projection data on
each test. Both layouts stay bound in this comparison. A runtime flag
selects one. The size columns count just the data of each alternative.

| Grid | Layout | Snapshot bytes | Capture µs | Closest µs | Column µs |
|---|---|---:|---:|---:|---:|
| 512 | Expanded | 32,768 | 33 | 145 | 22 |
| 512 | Indexed | 12,816 | 29 | 188 | 23 |
| 2,048 | Expanded | 131,072 | 106 | 166 | 23 |
| 2,048 | Indexed | 50,192 | 91 | 215 | 26 |

These are face-order trees with full input-order batches. Each column
must find both expected triangle boxes, one exact expected face ID and
a ray parameter within 0.00001 of the known height difference. Results
must also match across layouts and orderings bit for bit. Closest
answers must match the public scan. Indexing positions saved 62% of
snapshot bytes on the larger grid. Its extra gathers and projection
work cost about 29% on the closest queries. Keep the smaller layout
experimental.

## Separate tree construction from job order

The comparison starts at captured expanded rows. The balanced trees
use equal keys in original or Morton-sorted order. The radix tree uses
the sorted Morton keys for both ordering and branching. Keys use the
top 20 bits of Nibe's Morton code plus a 12-bit local ID for sorting.
The fixture supplies scene bounds and at most 4,096 faces. Sorting
uses two extra four-byte rows per face. Each sort and build stage uses
one workgroup. Build includes key generation
and sorting where applicable, gathering, branch planning and all fits.
The balanced trees need 11 fit passes at 2,048 faces. The radix path
runs the conservative 64 passes. This is one choice of schedule.

| 2,048 faces | Build µs | Closest µs | Visits | Triangle tests | Column µs |
|---|---:|---:|---:|---:|---:|
| Grid, face order | 1,058 | 166 | 87,503 | 9,601 | 23 |
| Grid, sorted balanced | 2,557 | 170 | 78,726 | 9,616 | 24 |
| Grid, radix | 4,225 | 169 | 78,726 | 9,616 | 24 |
| Shuffled, face order | 1,066 | 2,073 | 3,956,395 | 21,047 | 1,207 |
| Shuffled, sorted balanced | 2,636 | 169 | 78,726 | 9,616 | 24 |
| Shuffled, radix | 4,165 | 169 | 78,726 | 9,616 | 23 |

Visits include returns to parents. With shuffled faces the sum of
build and one nearest batch fell from 3,139 to 2,805 µs after sorting.
The original grid already grouped nearby faces well. The radix and
sorted balanced variants give identical traversal counts on these
power-of-two grids. They show the cost of extra passes here and tell
us little about relative tree quality on other inputs.

On the shuffled, sorted balanced tree, input, precomputed Morton and
precomputed leaf job orders cost 169, 166 and 167 µs including scatter
to original job IDs. Treat these three timings as indistinguishable.
Fresh ordering plus traversal cost 1,705 µs for
Morton and 201 µs for leaf order. Leaf order assumes a caller-supplied
inverse map from face to job, possible here because each face generated
one job. It includes looking up those IDs. Generating the inverse is
outside the measurement. See [NVIDIA's traversal experiments](https://developer.nvidia.com/blog/thinking-parallel-part-ii-tree-traversal-gpu/).

For moving points, shift x by 0.25 and recheck the previous winner
on the same capture to set an inclusive initial radius. The cost
includes loading the ID from the job and projecting that triangle.
Each face ID and squared distance must match a new full scan bit for
bit. These motion fixtures do not require any ties. Of the
2,048 shuffled jobs, 617 changed winners. On the unsorted tree the
hint reduced tests from 19,382 to 10,281 including the rechecks,
and time from 2,019 to 1,736 µs. On the sorted balanced tree time
was 160 µs without the hint and 171 µs with it. That difference is
small enough to warrant more trials. Keep the hint experimental.
