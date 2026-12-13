# Retriangulating a failed Boolean face

**A more complete search repaired seven source faces. Every affected
placement still had a second failure.** Keep the [four local flip
sweeps](boolean_diagonals.md) in the default splitter.

## Experiment

The old [split trace](boolean_diagonals.md) counts children with an
elective edge. That only says a diagonal is free to change. It
doesn't say a better diagonal exists. We checked the remaining
failures using the actual floating-point materialization and
triangle acceptance rules.

The [search](../shaders/workgroup/retile.wesl) is enabled with
`bench_retile`. A lane retries a single source face only after
ordinary splitting and the eligible greedy repair failed. A shared
coplanar cell stays excluded. Keep all corners, the input perimeter
and every required cut segment. Drop every other diagonal.

1. For each directed required edge with points on its left, enumerate
   potential third corners. Reject segments that cross a constraint
   or pass through a vertex. Require an empty triangle in the exact
   projection. Check the stored positions in the same cyclic order
   and winding used for emission.
2. An edge with no acceptable third corner rules out a solution
   **on those points with those constraints, rounding and emission
   order**. Otherwise start with the edge with the fewest choices.
3. Grow the triangulation one triangle at a time. Track occupied sides
   and undo newly added edges when backtracking. Stop at 256 search
   steps. Exhaustion and hitting the budget have distinct diagnostics.
4. Re-emit the graph and run the ordinary checks on all children.
   The usual whole-pair verifier, classification, selection and output
   checks still decide whether a result is valid.

This tests changing several diagonals together, as in work on
[local cavity remeshing](https://people.eecs.berkeley.edu/~jrs/stellar/KlingnerPhD_small.pdf#page=21).
Our search operates on a planar arrangement inside one source face.
It cannot change the constrained angles or add vertices, two important
limits discussed in [Delaunay refinement](https://people.eecs.berkeley.edu/~jrs/papers/2dj.pdf).

## Findings

On the [134 real placements](boolean_retile.csv), 212 source faces
failed child checks after ordinary repair. Seven were successfully
retriangulated. The remaining 205 had an unsupported required edge.
Zero searches exhausted all choices and zero hit the step budget.
No face was excluded and none failed the post-search recheck.
All 59 jobs whose first refusal was
precision had an unsupported face, including all 42 where every source
face fit in the compact layout. Twelve of the 24 jobs that hit the
vertex cap first also had at least one such face.

The [all-face trace](../tests/support/seam/batch/corpus/trace.rs)
continues past failures to count them. The timed splitter keeps the
normal early exit on each lane. These are separate runs. A source face
can have several bad children, so these counts differ from child counts.

The final result stayed at 51 valid A minus B meshes, 59 precision
refusals and 24 width refusals. Every valid output matched the default
triangle indices and position bits and passed the independent integer
contact audit. Failed outputs stayed empty.

| Original outcome | Jobs | Split ms, default → search | Wall ms, default → search | Paired wall change |
|---|---:|---:|---:|---:|
| Valid | 51 | 29.97 → 30.28 | 167.68 → 168.63 | +0.3% |
| Precision | 59 | 54.06 → 56.33 | 60.64 → 61.18 | +2.2% |
| Vertex limit | 24 | 62.22 → 62.45 | 67.46 → 68.09 | +1.1% |

M1 Max, AC power, strict Metal math, fast math off, one workgroup per
pair per stage. Four alternating timed runs per variant and placement
after the untimed audit. The table takes the median within a placement
and then across placements. The last column takes each placement's
ratio before the final median. Wall time includes the full Boolean
from prepared inputs to the output report. Small timing shifts could
be noise.

## Positive and refusal controls

The bent-cut fixture forces the search to replace greedy repair. It
checks all four operations, both operand orders and three cyclic index
orders against analytic volume and independent contact tests. A second
control deliberately backs out of the first choice, checks the entire
adjacency and coverage masks against their starting state, and tries
again. Both passed. A one-step budget refused that same job and left
empty geometry. The trace treats a failed recheck after a successful
search as an invariant violation (code 6).

## Reproduction

Prepare the [fixtures](boolean_corpus.md#reproduce) including the
optional research Bunny. Export the same two environment variables.
Use AC power and run the timed trials without other GPU benchmarks.

```sh
MOPMESH_RETILE=1 cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 corpus::trace::split_faults > trace.log 2>&1
MOPMESH_DIAGONALS=4 cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 corpus::diagonals::compare_retile \
  corpus::diagonals::retile_bent_cut corpus::diagonals::rollback_bent_cut > search.log 2>&1
python3 tools/boolean_corpus/retile.py trace.log search.log > retile.csv
```
