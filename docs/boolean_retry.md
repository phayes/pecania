# Selective wider Boolean splitting

**Try a wide split only if the compact failure looks recoverable.**
The GPU hint cut 24 retries to eight and kept all five additional
valid differences. Across the full corpus it took 6.0% less time than
always using wide faces and 9.0% less than retrying every vertex-limit
failure. This historical experiment required host routing and a
singleton-only wide layout. See [GPU routing and batches](boolean_width.md)
for the production implementation and measurements.

| Policy | Valid / 134 | Wide attempts | Wall sum | Final buffers, MiB | Split allocations, MiB |
|---|---:|---:|---:|---:|---:|
| Compact | 51 | 0 | 14.38 s | 564.37 | 528.45 |
| Wide | 56 | 134 | 16.94 s | 748.49 | 725.23 |
| Retry | 56 | 24 | 17.49 s | 593.71 | 644.01 |
| Hint | 56 | 8 | 15.92 s | 574.33 | 567.68 |

The time and buffer columns are sums over separate jobs. See
[measurement details](#how-to-read-the-results) for exactly what they
include. Compact finished first overall and refused five more jobs.
On the original 51 successes the hint added a paired median 0.21%
to compact wall time. On all 134 jobs it beat wide in 126, with a
paired median saving of 5.21%. It spent 21.7% fewer bytes on split
allocations than wide.

### Where the extra work went

Of 24 compact width failures the hint skipped 16. Five had another
kind of failure, six had a face too large even for the wide layout
and five exhibited both. A complete, untimed scan of every face
shows 17 had at least one of these blockers. The hint missed one in
Bunny minus Cable on Y. Holder minus Grille and Holder minus Spacer
on X had no known blocker at 24. Both failed precision when widened.
The other five retries reproduced the [five recoveries](boolean_capacity.md#capacity).

A successful retry still pays for the initial compact attempt. On
those five jobs the hint took a median 237.27 ms versus 196.45 ms
starting wide. In an application that already knows a pair needs
wide faces and fits the larger limit, start wide. For an unknown
mix of pairs, the measured savings came from avoiding work on the
other 126 placements. This does not establish a speedup for a batch
or for the original compact production path.

## Does each recovered pair support all four operations?

Yes on all five. In a separate untimed control we classified one
wide subdivision per recovered pair and selected four outputs from
it. This is also the reuse pattern in the
[CGAL Boolean operations manual](https://doc.cgal.org/latest/PMP_Boolean_operations/).
All 20 results passed the ordinary publication checks and the independent
integer contact audit. Triangle counts are shown below.

| Placement | Union | Intersection | A minus B | B minus A |
|---|---:|---:|---:|---:|
| Bunny, Teapot, X | 2,372 | 670 | 1,562 | 1,480 |
| Bunny, Spacer, Y | 1,172 | 240 | 1,104 | 308 |
| Spot, Cable, X | 1,460 | 420 | 1,256 | 624 |
| Spot, Roller, X | 1,314 | 982 | 914 | 1,382 |
| Holder, Spacer, Z | 1,290 | 128 | 1,142 | 276 |

The largest absolute volume residual was 2.53 × 10⁻⁷ cubic units.
We checked union plus intersection against the two input volumes
added together, and each difference plus intersection against its
minuend. Recapturing the input made the old cuts stale and produced
empty output on every pair. The current regression combines all
recoveries in one batch at nonzero offsets. It also checks that
compact-only benchmark verifiers reject wide storage.

This control exercises the exact split and classification path. The
[operation-specific weld study](boolean_boundary.md) measured a
different question, whether deleting the contact strip could make
the remaining boundaries fit within a fixed motion budget.

## Question and scope

The [capacity study](boolean_capacity.md) widened every source triangle
from 24 to 32 vertices and recovered five more differences. This
experiment asks when we can avoid paying the wider cost. It combines
the current [candidate index](boolean_lookup.md) with the same two
split layouts. One pair runs at a time, with a single workgroup per
stage, on the 134 real placements at extent 3. The timed operation
is A minus B.

The prior-art ideas here are to keep the arrangement local to the
input triangle, as in [EMBER](https://www.graphics.rwth-aachen.de/publication/03339/),
and to revisit only exceptional work, as in
[gDel3D](https://www.comp.nus.edu.sg/~tants/gdel3d_files/gDel3D.pdf#page=5).
The retry unit here is the pair. A wide retry resplits both operands
because all downstream consumers use one common face stride.

## Four policies

1. **Compact** uses production with 24 corners and 43 pieces per face.
2. **Wide** starts with 32 corners and 59 pieces for every face.
3. **Retry** runs compact. If the first failed face exceeded 24
   vertices, retry once in the wide layout.
4. **Hint** adds two observations to that retry policy. Each lane
   that stops on a split error reports whether its first error had
   another cause, or its failed row needs more than 32 vertices.
   Either observation vetoes the wider attempt for the whole pair.

The [hint](../shaders/workgroup/corefine.wesl) counts three original
corners plus distinct non-corner cut keys. It stops at the 30th
additional key. On a lane that hits the compact limit, the hint can
cost one additional scan of the candidate list. This is separate
from the ordinary split budget. For at most `p` original faces per
lane and `n` candidates, a lane can visit up to `(p + 1) × n`
candidate rows during face scans and the hint. Building the ordinary
candidate index separately reads up to `ceil(n / 64)` candidate IDs
per lane. The ordinary admission bound is `p × n ≤ 262144`.
Only candidates on the failed face need key tests. Each has at most
six keys, compared against at most 29 stored keys. The hint leaves
later failures on a stopped lane unseen.
It can miss a reason to skip work. It cannot approve geometry.

The benchmark encodes these two bits in the otherwise zero check
count **only on a pre-verification vertex-limit failure**. Production
reports keep their original meaning. The first bit covers any other
kind of split error. On this corpus those errors were all child
failures, which the report script checks against the [independent
all-face trace](boolean_retile.md).

## What is reused

Both conditional paths read a 64-byte split report alongside the
normal Boolean report. On a retry the CPU submits more GPU work.
The [retry](../tests/support/trials.rs) drops the compact subdivision
and classification handles and retains the original ordered pairs,
exact cut records and source snapshots. It does not encode candidate
search or exact intersection again. The second submission uses the
matched wide splitter, verifier, classifier, selector and indexer.
Verification and publication checks run in full. No CPU geometry
is part of the decision.

The original benchmark used the same [singleton padding](boolean_capacity.md#layout-and-cost)
as the earlier wide control. It required a separate test runtime.
The [current reference](../tests/support/seam/batch/corpus/retry.rs)
submits `SplitPolicy::Wide` on the original cuts and shares the
[production buffers and kernels](boolean_width.md) with the batch
benchmark. Keeping the host decision here allows the two routing
methods to be compared. Applications can use the adaptive policy
without any intermediate report readback.

## How to read the results

The [test](../tests/support/seam/batch/corpus/retry.rs) audits every
policy once before timing. It requires the compact successes to
match the wide output down to position bits and indices, and both
retry policies to return exactly the same meshes as always-wide.
It checks empty refusals and applies the integer CPU contact audit
to each valid result.

Timings use strict Metal math, fast math off, M1 Max on AC. Four
timed cyclic rotations place each policy in each position once. Each run
checks the final report against its audited result. GPU split time
includes both attempts on a retry. Wall time starts with prepared
operands and covers encoding, allocation, GPU execution, the host
decision, the second submission if needed and final report readback.
It excludes preparation, full geometry readback and the CPU audit.

[Per-placement data](boolean_retry.csv) use the median of four
measurements. A cumulative time adds the 134 per-placement medians
with equal weight. A paired change takes the ratio within each
placement before the median. The model poses are a stress test.
Their frequencies do not estimate a production workload.

The memory comparison separates two quantities.

- The sum of the retained buffer sizes of the final attempts counts
  candidate IDs, exact cuts, three final reports, face rows, links,
  regions and membership. It excludes the intermediate split report,
  classification scratch and output.
- The sum of requested bytes for the affected arrays includes
  subdivision, links and all three classification arrays, including
  scratch and the compact attempt on every retry. The original run
  used 2,676 bytes per physical slot, with wide allocations padded
  up to 59/43 times the number of source faces. The current reference
  uses 2,676 compact or 3,636 wide bytes per source slot. The script
  recognizes the old logs by their allocation sizes and only emits
  the historical `padded` column for those runs.

Both sums cover sequential singleton jobs. Peak physical memory and
the timing of allocation reclamation are unmeasured.

## Reproduction

Prepare the [corpus](boolean_corpus.md#reproduce), export both
environment variables including the optional research Bunny, and
run on AC with no competing GPU jobs. The script requires exactly
four rotations.

```sh
MOPMESH_RETRIES=4 cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 corpus::retry::compare_retries > retries.log 2>&1
python3 tools/boolean_corpus/retry.py retries.log > retry.csv
cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 corpus::width::wide_operations corpus::width::reject_compact corpus::width::retry_gate
```
