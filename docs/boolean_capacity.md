# How often would wider Boolean splits help?

**The 32-vertex experiment recovered five more differences, including
the third Bunny minus Teapot placement.** All 51 compact successes
kept identical triangle indices and position bits. This page records
the original singleton experiment. [Production layouts and batches](boolean_width.md)
now support both widths with the same [local repair](boolean_diagonals.md).

## Capacity

We ran both direct splitters on the same 134 intersecting placements
from the [real mesh study](boolean_corpus.md), at extent 3. Each
placement ran on its own, one workgroup per stage, strict Metal math
on and fast math off. All valid outputs passed the integer CPU contact
test. A refusal emitted zero faces.

| Result | 24 vertices | 32 vertices |
|---|---:|---:|
| Valid | 51 | 56 |
| Precision | 59 | 68 |
| Too many vertices | 24 | 10 |

All 14 changes started as vertex-limit refusals. Nine reached a
precision refusal on another face or in the newly available subdivision.
Only five produced a mesh. The [placement details](boolean_capacity.csv)
record each job's first reported fault. Nineteen placements still have
at least one face needing over 32 vertices, even where precision fails
earlier. The largest face needs 107.

| Newly accepted A minus B | Offset axis | Maximum face vertices | Result triangles |
|---|---|---:|---:|
| Bunny minus Teapot | x | 31 | 1,562 |
| Bunny minus Spacer | y | 32 | 1,104 |
| Spot minus Cable | x | 26 | 1,256 |
| Spot minus Roller | x | 28 | 914 |
| Holder minus Spacer | z | 27 | 1,142 |

### Layout and cost

Each adjacency set fits a 32-bit mask. A 32-vertex triangle can
contain 59 pieces, within a six-bit piece ID. The [test](../tests/support/seam/batch/corpus/diagonals.rs)
builds matched split, verify, classify, select and index kernels with
`bench_wide_split`. The public layout stays fixed. For a single job
the first row is always zero, so the test reserves enough bytes with
the compact allocator by multiplying the source face count by 59/43
and rounding up. This works only for a single pair. Never use this
runtime for a batch, seam matching, cleanup or attribute transfer.
The runtime rejects match, zip and cleanup at setup. The comparison
reads only aggregate reports within the normal decoder limits. It
stops on a work limit, uncertain classification or a failed Boolean
after a verified split. None occurred here.

| Bytes per reserved face | Compact | Wide |
|---|---:|---:|
| Corners, pieces and header | 1,472 | 1,984 |
| Neighbor links | 688 | 944 |
| Three classification arrays | 516 | 708 |
| Total | 2,676 | 3,636 |

This is 35.9% more space for those arrays before allocation padding.
Candidate, intersection and output storage are separate.

Timed before the [candidate index](boolean_lookup.md) and separately
from the [diagonal comparison](boolean_diagonals.md),
on AC power on the same M1 Max, with the same four alternating runs
per placement and median of per-placement medians, in milliseconds.
Wall time includes the direct Boolean and report readback from prepared
operands. The split and classify columns are GPU timestamps.

| Result group | Wall 24 | Wall 32 | Split 24 | Split 32 | Classify 24 | Classify 32 |
|---|---:|---:|---:|---:|---:|---:|
| Valid in both (51) | 173.1 | 178.4 | 34.8 | 39.8 | 17.2 | 22.1 |
| Newly valid (5) | 43.4 | 200.9 | 39.3 | 79.8 | 0.01 | 14.2 |
| Still refused (78) | 67.1 | 80.4 | 61.3 | 72.7 | 0.01 | 0.01 |

The five recoveries justify testing selective wider retries. They
cost 200.9 ms when run wide immediately. An automatic retry would
also pay for the compact failure unless it can reuse the work.
Making every job wide cost 3.1% on the median previously successful
placement group and 19.7% on the refused group, using unrounded
medians. Keep the compact
default. For still denser faces, [EMBER](https://www.graphics.rwth-aachen.de/media/papers/339/ember_exact_mesh_booleans_via_efficient_and_robust_local_arrangements.pdf#page=7)
suggests a different direction, partitioning the local problem. That
requires a design for agreement across partitions.

## Early matching

The [proposal trace](../shaders/kernels/prepared_match.wesl)
records where a rejected proposal stopped. Only the benchmark reads this
extra word. A pending proposal keeps its residual count. The unmodified
zip pass discards the diagnostic word on rejected plans. The complete
818-row result CSV, including two synthetic controls, matched the
uninstrumented run byte for byte.

| First stop in the matcher | Extent 3 | Extent 1.5 |
|---|---:|---:|
| Boundary selection found a missing, duplicate or identical neighbor | 79 | 84 |
| Fewer than three reciprocal pairs with no projection error | 44 | 41 |
| Projection stopped on a travel, protection or work limit | 10 | 6 |
| Could not complete the intervals between anchors | 1 | 3 |
| Reached zip validation with a proposal | 0 | 0 |

All other gates had zero stops. These are the same 134 main
placements at each scale. At each scale
the counts were the same at 0° and 30°. Halving the coordinate frame
doubles the relative 0.1 snap radius and 1/64 short-edge threshold
together. The change affects which proposals fail where. It yielded
no complete or partial weld. A ring failure on one contact region
can reject the job. A pair-count refusal can also mean that no ring
was elected. The measurements do not say that every region of a
rejected job was unusable. Interval failures include insertion
failures. The trace reports zero pairs before the pairing stage.

**Keep partial welding experimental.** The immediate issue is how to
select closed boundaries on irregular meshes. [Schmidt and Brochu](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=3)
adapt the two boundary meshes before joining them. A bounded variant
would need to keep the existing travel and validation rules. The
data give no estimate of the rejection rate once real partial welds
reach combined verification.

## Reproduction

Follow the [fixture preparation](boolean_corpus.md), including the
opt-in Bunny for these counts. Use AC power for timing. The wide test
checks correctness without timing if `MOPMESH_DIAGONALS` is unset.

```sh
MOPMESH_DIAGONALS=4 cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 corpus::diagonals::compare_capacity > width.log 2>&1
MOPMESH_MATCH_TRACE=1 cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 corpus::real_meshes > matching.log 2>&1
python3 tools/boolean_corpus/report.py matching.log > matching.csv
python3 tools/boolean_corpus/capacity.py width.log matching.log > capacity.csv
```

Compare the outcome columns with [the original results](boolean_capacity.csv).
Timings vary across runs.
