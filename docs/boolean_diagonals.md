# Recovering thin Boolean fragments

**51 of 134 intersecting placements returned a validated difference,
up from 20.** The original 20 retained identical triangle indices and
position bits. Two of three Bunny minus Teapot placements now work.
The third needs 31 vertices on one source face. The [data](boolean_diagonals.csv)
cover the same [real meshes](boolean_corpus.md) and translations.
The operation is A minus B, on an M1 Max with strict Metal math and
fast math disabled. Each stage still uses one workgroup per pair or
output.

## What failed

The [trace](../tests/support/seam/batch/corpus/trace.rs) visits all
source faces even after a failure on the same lane. It records the first
failure per source face and counts every unusable child on that face.
It also counts distinct cut keys on each face from the GPU cut records,
excluding original corners before adding three. No diagnostic fragment
feeds a Boolean.

All 102 original `Precision` reports first failed the child triangle
frame. On these inputs all distinct rounded corners have a supported
span. The shortest altitude must exceed 1/4096 of the longest side.
In 94 placements the child still had the correct projected sign.
In eight the sign had reversed. None first failed point rounding,
duplicate detection or source orientation.

| Main set | Original | Repair |
|---|---:|---:|
| Validated difference | 20 | 51 |
| First reported fault was precision | 102 | 59 |
| First reported fault was the vertex limit | 12 | 24 |
| Placements with an overfull face anywhere | 41 | 41 |
| Unusable children on faces that could be triangulated | 1,078 | 315 |

There were 105 overfull source faces. Twelve original precision
refusals now reach an overfull face first. Another 17 of the 59
remaining precision refusals also have overfull faces. Across the
41 affected placements, 22 need at most 32 vertices on any one face.
The largest needs 107. Seven of those 22 have no other detected
failure on faces that fit. Wider storage alone could recover at most
those seven with the same algorithm. The [32-vertex experiment](boolean_capacity.md)
recovered five.

## Which diagonals can change

Every failing child had at least one edge outside the cut constraints
and source boundary. Such an edge may still be blocked by a nonconvex
quadrilateral or a nearby constraint. [CGAL's triangulation manual](https://doc.cgal.org/latest/Triangulation_2/index.html)
describes the convexity requirement. [Lévy's mesh CSG work](https://arxiv.org/abs/2405.12949)
uses unique constrained Delaunay triangulations to keep copies
consistent. Here every face with coplanar area overlap retains the
original triangulation. We keep the exact construction, shared feature
keys, positions and weights. No snapping or metric threshold change
is involved.

A [shortest-first](https://digitalcommons.dartmouth.edu/cs_tr/92/)
retry got 34 placements through splitting in an exploratory run.
Flipping only to reduce the number of failed children reached 50.
Improving the worse of the two shape scores reached 51. We kept
that last rule. The [splitter](corefinement.md) reuses its exact
orientation table for up to four sweeps, then tests all children
again. Success still requires fragment verification, classification,
topology, solid checks and publication. Each valid difference also
passed the independent CPU integer contact test.

The direct and experimental partial paths still agree in all 816
real-model runs. No real weld reached combined verification. The two
synthetic controls still cover acceptance and recovery after a collision.
Among ten eligible translated copies, two now passed, seven reported
precision and one hit a work limit. Copies, input refusals, the single
noncontact placement and repeated scales and turn limits are excluded
from the main comparison.

## Timings

The [benchmark](../tests/support/seam/batch/corpus/diagonals.rs)
runs each intersecting placement on its own, reusing the prepared
operands. It compares the current splitter with the retry compiled out
against the current production splitter. This isolates the change
inside the new implementation. Each cell is a median over placements
of four per-placement samples in alternating order. Wall time covers
fresh intersection through output and report readback. GPU stage
timestamps exclude the CPU geometry audit.

| Placements | Original wall, ms | Repair wall, ms | Original split, ms | Repair split, ms |
|---|---:|---:|---:|---:|
| 20 valid in both | 130.5 | 136.1 | 18.0 | 23.7 |
| 31 newly valid | 40.4 | 185.4 | 33.8 | 42.7 |
| 83 still refused | 56.4 | 66.7 | 49.9 | 61.5 |

For the 31 recovered jobs the original time buys a refusal. Producing
the checked output costs more, including 75.6 ms median fragment
verification. The 20 unaffected successes also cost more, even though
no face needed repair. The 4.3% increase in their median wall time
motivates measuring separate specialization of the uncommon work.
These are single-pair latency measurements, with no throughput claim.
These timings predate the [candidate index](boolean_lookup.md),
which recovers part of the cost on the same successful differences.

## Reproduction

Prepare the fixtures and set the environment as in the [corpus
instructions](boolean_corpus.md). Include the opt-in Bunny for the
counts above. Use a Metal adapter and AC power for timing.

```sh
corpus_test() {
  cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
    --ignored --nocapture --test-threads=1 "seam::batch::corpus::$1"
}
MOPMESH_LEX=1 corpus_test trace::split_faults > original.log 2>&1
corpus_test trace::split_faults > repair.log 2>&1
corpus_test real_meshes > corpus.log 2>&1
python3 tools/boolean_corpus/report.py corpus.log > corpus.csv
MOPMESH_DIAGONALS=4 corpus_test diagonals::compare_diagonals > timings.log 2>&1
python3 tools/boolean_corpus/diagonals.py original.log repair.log corpus.csv timings.log
corpus_test diagonals::bent_cut
```

The generated bent cutter checks both operand orders, cyclic face
permutations, repeated selections and analytic volumes for union,
intersection and both differences. [Repeated cuts](repeated_booleans.md#precision-refusals)
exercise the repaired output as the next input.
