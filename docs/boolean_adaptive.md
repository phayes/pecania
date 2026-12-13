# Choosing a fragment verifier

Use `Runtime::new(&device)` for mixed workloads. Use
`Runtime::with_adaptive_verification(&device)` to try the prepared
source trees on spatially ordered meshes. Both run one workgroup
per pair, share exact contact tests, and keep both directed topology
checks. No extra dispatch, CPU decision, geometry buffer or Nibe change
is required. The optional pipeline adds two read bindings for the
existing source nodes and triangles.

## Why probe the tree?

Large, lightly cut meshes can have very different search costs. On the
same tiled pair, permuting faces with stride 101 increased traversal
from 457,082 to 7,489,362 node visits with the unguarded tree. The
guarded verifier chose traversal for the original order and a scan for
the permutation. The trace test compares each stream against the scan
for **that** order, including neighbor links and interrupted walks.
[Aila, Karras and Laine](https://research.nvidia.com/publication/2013-09_quality-metrics-bounding-volume-hierarchies)
also found that BVH performance can be hard to predict from a single
cost metric in ray tracing. Our thresholds come from these Boolean
experiments.

1. Bind the extra inputs only if both the per-job face reservation and
   the total prepared triangle storage could hold 1,024 rows.
2. On the GPU require at least 1,024 live rows, at most two pieces per
   row on average, usable trees and a conservative expansion of the
   source boxes. Keep the [exhaustive work limit](fragment_verification.md).
3. Sample one source row per lane at evenly spaced offsets. Walk both
   trees with its expanded box for at most `clamp(rows / 8, 128, 256)`
   steps in total. Scan if at least a quarter of the lanes hit the
   cap. Reserve 256 steps from each lane's 262,144 step allowance.
4. Start verification from scratch. Probes neither admit nor eliminate
   contacts. If traversal runs out of steps, scan from the first
   outstanding row. Recapture invalidates the work on either path.

This assumes immutable internal boxes built by the prepared fit pass
and Nibe's left-first, ascending leaf order for the equal-key tree.
The radius check covers leaf geometry. It cannot authenticate modified
internal nodes. An out-of-range node or an out-of-order leaf encountered
while verifying refuses the job. Keep the ordered candidate test when
changing tree construction or traversal.

## Strict Metal measurements

Apple M1 Max on AC power, strict math with fast math disabled. Each
policy alternated with its own scan control for four timed repetitions
after warmup. Values are medians of the paired changes in median wall
time. Negative means faster. Each job computes A minus B on already
prepared solids, through output validation and report readback.

| Workload | Count gate only | With traversal probe |
|---|---:|---:|
| 51 valid placements | +30.39% | +1.67% |
| 83 refusals | 0.00% | −0.01% |
| 17 batches of up to eight pairs | +23.74% | +0.85% |
| 32 small box pairs together | +0.45% | −0.85% |

[Placement medians](boolean_adaptive.csv) and [batch medians](boolean_adaptive_batches.csv)
include the controls. The worst guarded wall regression on a valid
placement was 3.16%. Warmups checked reports and output geometry,
including independent contact tests on valid outputs. Timed runs
checked the final report. The corpus gives no reason to enable this
by default.

The separate full pipeline profiler includes preparation. Median
milliseconds across four rounds after warmup are shown below. These
are tuning workloads on one GPU.

| Workload | Scan wall | Adaptive wall | Scan verify | Adaptive verify |
|---|---:|---:|---:|---:|
| 64 box pairs | 21.34 | 21.74 | 10.65 | 10.78 |
| Many bores | 213.13 | 215.23 | 92.25 | 93.84 |
| Tiled 4, 3 | 87.34 | 88.11 | 35.74 | 36.39 |
| Tiled 8, 11 | 272.89 | 218.28 | 126.79 | 72.58 |
| Large disjoint | 207.32 | 199.61 | 66.84 | 59.81 |
| Pocket | 608.34 | 489.07 | 269.23 | 147.87 |

## Reproduce

Use the [corpus instructions](boolean_corpus.md) and set the corpus
environment variables there. The policy labels in the logs are checked
by the summarizer. For the original runs we supplied those labels from
the two invocations before adding automatic logging.

```sh
run_verifiers() {
  MOPMESH_DIAGONALS=4 cargo test --locked --release --features workgroup-bench --test flat_cuts -- --ignored --nocapture --test-threads=1 corpus::diagonals::compare_hybrid corpus::diagonals::batched_hybrid
}
unset MOPMESH_COUNTS
MOPMESH_COUNTS=1 run_verifiers >counts.log 2>&1
run_verifiers >guarded.log 2>&1
python3 -B tools/boolean_corpus/hybrid.py counts.log guarded.log batches.csv >placements.csv
MOPMESH_BENCH=1 MOPMESH_CASES=blocks64,Padded,tile4_3,tile8_11,ManyBores,Pocket,LargeDisjoint MOPMESH_MODES=default,guarded MOPMESH_REPEATS=4 cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1
cargo test --locked --release --features workgroup-bench --test flat_cuts fragment::check:: -- --ignored --nocapture --test-threads=1
```
