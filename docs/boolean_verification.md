# Measuring single-workgroup mesh Booleans

These measurements predate [adaptive validation widths](boolean_validation.md).
The original validation passes used 64 lanes. Current verifier comparisons
use the same adaptive validation policy on both sides.

**The exact verifier now takes about 105 ms on the 64-sided bore,
down from 1,134 ms.** A complete cut dropped from 1.27 s to 0.24 s on
an Apple M1 Max. Every workload that ran verification improved its
median and p95 in both runs. Selecting again on an already classified
pair still takes about 15 ms.

The [verifier](../shaders/workgroup/verify_split.wesl) keeps one workgroup
per pair. Lanes take turns owning individual fragments in source order.
Each lane advances its own cursor over the source rows to its next piece
before entering the inner loop. This lets lanes work on different rows
at the same time. All fragments still participate. A closed source box
can now rule out an entire row before loading any child geometry. A
second box test can rule out an individual piece before loading keys.
The [containment guard and failure rules](corefinement.md) apply before
publication. [Classification](classification.md) schedules only region
representatives that need rays. No new tolerance, approximation or
public configuration is required.

## Two comparisons with the original shaders

Each entry is the median wall time in milliseconds over 21 warmed
rounds. Within a column pair, the first number uses the original
shaders and the second uses the new default. The [full results](boolean_verification_timings.csv)
include p95, GPU times per stage and buffer estimates. The second
run reversed the starting order. Release Rust, strict Metal math,
fast math disabled. Results on other adapters remain open.

| Workload | Run 1, original → default | Run 2, original → default | Speedup in run 2 |
|---|---:|---:|---:|
| 8-sided bore | 52.6 → 23.6 | 52.4 → 23.4 | 2.24× |
| 16-sided bore | 169.5 → 48.0 | 168.3 → 48.1 | 3.50× |
| 32-sided bore | 441.1 → 102.7 | 436.1 → 101.7 | 4.29× |
| 64-sided bore | 1,272.1 → 244.3 | 1,274.3 → 243.9 | 5.22× |
| 64-sided bore, denser slab | 946.4 → 244.8 | 938.0 → 244.3 | 3.84× |
| Local cut | 223.6 → 130.1 | 223.7 → 130.1 | 1.72× |
| Disjoint | 132.5 → 93.0 | 132.8 → 92.3 | 1.44× |
| Eight small jobs | 55.1 → 34.6 | 54.8 → 34.6 | 1.58× |
| One larger job and seven small | 441.1 → 114.0 | 441.6 → 114.0 | 3.87× |
| Existing prepared solids | 164.2 → 43.9 | 164.3 → 43.8 | 3.75× |
| Existing classified pair | 15.3 → 15.1 | 15.1 → 15.1 | 1.00× |
| Nine holes | 2,887.4 → 1,689.9 | 2,883.2 → 1,687.6 | 1.71× |
| Nine carving steps | 2,202.5 → 1,391.5 | 2,194.4 → 1,386.0 | 1.58× |

At the second run's median, eight small jobs went from 146 to 231
jobs/s and the mixed batch from 18 to 70 jobs/s. Each pair still
gets one group per pair pass. The selection control bypasses both
changed passes. Its p95 varied, improving in the first run and
rising from 16.1 to 18.3 ms in the second.

For the 64-sided bore, both schedules charged 1,720,032 directed
visits. All 75,692 overlapping boxes reached the same exact contact
test. The busiest lane went from 48,507 to 7,866 visits and the
maximum comparisons per lane from 3,432 to 619. These maxima can be
on different lanes. Widening alone raised the available aggregate
budget. A first attempt at fragment assignment stalled on sparse
cuts because all lanes waited on the same row. Moving each lane's
cursor independently fixed that regression.

The [three-round controls](boolean_verification_controls.csv) isolate
the changes with the same new classifier and containment check.
For the 64-sided bore, distributing fragments at **the same 64 lanes**
cut the median from 1,195 to 445 ms. Widening to 256 lanes reduced
that to 260 ms. Early boxes brought it to 243 ms. Widening alone took
1,121 ms and slowed the eight-small-job batch from 55 to 94 ms.
On that small batch 128 lanes with both optimizations took 34 ms
against 35 ms at 256. The mixed batch and larger cuts favored 256.
Keep one default until a smaller specialization shows a consistent
end-to-end benefit across both full runs.

The [work counts](boolean_verification_work.csv) come from the warmup
splits. The CPU reconstructs every directed box overlap and counts
directed contact opportunities, excluding exact twins. Those were
full calls for the original control. The [one-sided verifier](fragment_verification.md)
makes half as many calls on successful splits. The two maxima for each
metric model the original and shipped schedules on those same pieces.
`Select` describes the cached work, with zero visits during the timed
selection. All timed operations succeeded on the first attempt. There
were no repairs or refusals in the timed fixtures. The separate
[refusal regressions](repeated_booleans.md#precision-refusals) still
stop on the same five steps without publishing the failed results.
The schedule does not add a storage buffer. The reservation model
estimates 1,497,420 bytes for the 64-sided bore and 8,588,744 for
the mixed batch. The chain estimates in the work table come from
subsequent warmups. Holes reserved 4,967,940 bytes and carving
reserved 7,359,772.
`workload_reserved_bytes` repeats the whole batch or chain peak on
each row. Count it only once per workload.
These estimates include capacity and readback, with driver allocations
and timing instrumentation excluded.

## Reproduction

Use this benchmark to reproduce the [3.6i comparison](boolean_verification_plan.md)
on a Metal adapter with timestamp queries. The opt-in `workgroup-bench`
feature enables pass timestamps and dispatch assertions in integration
tests. The regular runtime has no instrumentation dependency. Keep
[`metal_strict_math` enabled and fast math off](numerical_contract.md).

```sh
MOPMESH_BENCH=1 cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1
```

[The driver](../tests/support/verification.rs) uses a separate cached
runtime per setting on one device. It asserts one workgroup per pair
in verification and classification. The classifier uses 64 lanes.
Set `MOPMESH_MODES` to a comma-separated list. Each setting uses a
schedule name followed by a verification width. For example,
`face64,face256,boxes256,piece256,early256` separates widening from
assignment and culling. The default comparison uses `face64,early256`.
To reproduce the short control run use the following settings.

```sh
export MOPMESH_MODES=face64,boxes64,piece64,early64,early128,face256,boxes256,piece256,early256
export MOPMESH_CASES=bore8_32,bore64_32,Local,Batch,Mixed MOPMESH_REPEATS=3
```

| Schedule | Assignment | Early source and child boxes |
|---|---|---|
| `face` | Source faces and all their fragments | Off |
| `boxes` | Source faces and all their fragments | On |
| `piece` | Live fragments | Off |
| `early` | Live fragments | On |

All controls use the same exact predicates. The single-workgroup
[kernel](../shaders/kernels/prepared_verify.wesl) uses override IDs
1002 and 1003 for fragment assignment and early boxes respectively.

Use `original` to load the previous verification **and** classification
shaders. Use `default` to run the ordinary Rust pipeline. This comparison
keeps the rest of the build and the benchmark harness identical.

```sh
unset MOPMESH_CASES MOPMESH_REPEATS MOPMESH_REVERSE
base=$(mktemp -d)
git archive 1f90bac shaders | tar -xf - -C "$base"
export MOPMESH_BASELINE="$base/shaders" MOPMESH_MODES=original,default
```

Rotate variants between rounds and reverse fixtures every two timed
rounds. Repeat with `MOPMESH_REVERSE=1` to reverse the starting order
of the measured variants across the two 21-round runs. Round zero
warms the pipelines and checks every variant against the first. Read
back the split, links, labels, sides, reports, output indices and position
bits. Run the [independent contact test](../tests/support/sat.rs). Test
topology and volume in every round. The default is 21 measured rounds.
Set `MOPMESH_REPEATS=0` for the warmup comparison alone.

Set `MOPMESH_CASES` to a comma-separated subset or omit it for all cases.

| Case | Timed workload |
|---|---|
| `bore8_32`, `bore16_32`, `bore32_32`, `bore64_32`, `bore64_128` | Fresh cut, named for cutter sides and slab triangles |
| `Local`, `Disjoint` | A small through cut or a miss on 512 triangles |
| `Batch`, `Mixed` | Eight independent jobs on shared inputs, all small or one larger cut |
| `Reuse`, `Select` | One 16-sided cut using existing captures or just selecting again on a classified pair |
| `Chains` | All steps of both [nine-cut tests](repeated_booleans.md), recapturing the previous published result |

The log has a `FIELDS` header for `TIMING` rows. Times are milliseconds.
Wall time includes host setup from the specified reuse point, submission,
readback, topology adoption and volume integration. It excludes fixture
generation, independent checks and timestamp resolution. Chain timings also
include reading origins, indices and split faces and decoding attribute
weights. Discard round zero before computing statistics. GPU columns
report compute passes. Preparation includes recapture on later steps.
Rebase excludes buffer copies. Check includes final solid checks and
publication. Copy costs and host overhead contribute to the wall clock.
Passes can overlap. Sum the nine wall times **within a round** before
taking a chain median or p95. `ALLOCATION` rows estimate reserved bytes
for standalone cuts and the peak over the steps in each chain using
the [3.6h accounting](boolean_benchmarks.md), excluding timer and
audit buffers.

## What prepared geometry can save

The [test kernel](../tests/shaders/verify_reuse.wesl) checks for a
current solid certificate on each original slot. It runs on the very
same immutable snapshot as its split producer, including for packed
operands. An epoch alone cannot identify an allocation.

1. Under the test feature the producer stamps the reserved word of a
   split row only when its one triangle retains the three original
   positions bit for bit, their source vertex IDs and order, no opposite
   key and no barrier. The stamp records the epoch for that side.
2. The verifier requires two distinct original rows on the **same
   operand**. It rechecks the stamps against that operand, the one-piece
   layout, absence of cut flags and opposite keys. Matching the original
   keys preserves the shared-vertex relation used by the [input contact
   predicate](../shaders/workgroup/self_contact.wesl). A certified input
   excludes unresolved pairs, extra contact and duplicate triangles.
3. Keep the visits, comparison budgets, key and position checks, barrier
   matching, edge direction, unique neighbors, twins and crossing order.
   Only the final geometric test can be skipped. Cross-operand and
   changed or uncertain rows still take the ordinary path. A stale
   pair is still rejected. A missing certificate or an ineligible stamp
   disables the shortcut. Publication always rechecks the indexed result.

`count` identifies eligible comparisons and executes every predicate.
`skip` omits those predicates. Both keep the directed `checks` counter.
In warmups the CPU independently enumerates overlapping boxes, matches
the number eligible from the split rows to the GPU count and checks
every stamp before masking that reserved word for comparisons. This
audits counts. Identity with the actual input depends on the matched
producer and the immutable snapshot. All other split words, links,
labels, sides, reports and published positions and indices must agree.

[Energy-based self-collision culling](https://www.cs.cornell.edu/projects/escc/escc.pdf)
uses certificates to rule out collisions under bounded deformation.
The experiment here uses the narrower case of identical coordinates
and incidence. A moved or simplified corner needs a new proof.

The [two 21-round comparisons](boolean_verification_reuse.csv)
include the cost of proof and the counter. Times below are median
wall milliseconds. `default` is the shipped path in this experiment.
Compare it with `skip` for the net benefit. The count columns show
the cost of measuring eligibility while still checking every contact.

| Case | Eligible / contacts | Default 1 | Count 1 | Skip 1 | Default 2 | Count 2 | Skip 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Disjoint | 8,716 / 8,716 | 93.0 | 93.5 | 75.6 | 92.7 | 93.7 | 75.5 |
| Local | 8,280 / 11,302 | 131.0 | 131.1 | 115.4 | 130.3 | 131.5 | 116.0 |
| 64-sided bore | 8,144 / 75,692 | 243.5 | 244.4 | 233.1 | 244.1 | 245.0 | 233.3 |
| 8-sided bore | 192 / 5,312 | 23.6 | 23.6 | 23.6 | 23.6 | 23.6 | 23.4 |

**Keep reuse experimental.** Sparse inputs benefited most. On the
local cut verification fell from 29 to 15 ms. Skipping these predicates
makes correctness depend on both a complete input BVH traversal and a
stamp written by the original split producer. The production verifier
still provides an independent exhaustive check. Before enabling the
shortcut, compare directly against the immutable source rows and test
the input traversal against exhaustive contacts, including failed and
adversarial inputs. Benchmark both chains with that proof in place.

The test verifier binds two additional buffers, the existing solid
reports and one four-byte counter per job. It uses the existing split
stride. `prefix256` instead builds cumulative row offsets in 4 KiB of
workgroup memory and searches for each fragment ordinal, a form of
[load-balancing search](https://moderngpu.github.io/loadbalance.html).
All measured jobs fit the table. Above 1,024 source rows this experiment
still runs four scans and then uses the cursor. The table reduced median
wall time by less than 2% in the measured cases. Keep the cursor to
avoid the extra storage. The reservation estimates exclude
both the counter and workgroup memory. These choices are benchmark-only.

To repeat the original experiment, use commit `9c3c84c` and the
benchmark command above with the following environment. On current
master compare `directed,count,skip` together and separately compare
`default,prefix256` for one-sided contact. Run once without
`MOPMESH_REVERSE` and again with
`MOPMESH_REVERSE=1`. Capture both stdout and stderr in each log.

```sh
unset MOPMESH_REPEATS MOPMESH_REVERSE
export MOPMESH_MODES=default,count,skip,prefix256
export MOPMESH_CASES=bore8_32,bore16_32,bore64_32,Local,Disjoint,Batch,Mixed,Reuse
```

Use the [summary script](../tools/boolean_verification.py) with either
pair of logs. The nearest-rank p95 is item 20 of 21. It checks complete
rounds and stable counts per case, including batch totals, before
aggregating chains. For the full work table include a warmup on every
fixture by unsetting `MOPMESH_CASES` and setting `MOPMESH_REPEATS=0`.

```sh
python3 tools/boolean_verification.py run1.log run2.log
python3 tools/boolean_verification.py --work warmup.log
```

## What to do next

- **Repeated cuts.** In the second run, the nine holes used 515 ms
  for preparation including recapture, 343 ms for verification and
  699 ms for output checks. Carving used 435, 302 and 510 ms.
  At Checkpoint B, first measure retaining the already checked output
  as the next immutable capture. Require identical indexed positions,
  topology, storage ownership and a valid certificate. Keep full
  recapture on any doubt. Inheriting contact checks from selected
  fragments also needs a one-to-one map and preserved incidence
  through indexing. Keep all output checks until that is proved.
- **Traversal.** Verification remains quadratic in the worst case.
  Early boxes skip loads but still charge every visit. Even the
  1,392-piece fixture charged at most 8,346 visits per lane against
  262,144. Defer rebinding two input BVHs until larger sparse jobs
  approach the visit limit or cursor traversal dominates. Check the
  complete candidate set before changing the limit.
- **Arithmetic.** The 64-sided bore spent about 0.82 ms constructing
  exact intersections. The new exact path also beats the [unguarded
  sign pilot](boolean_verification_plan.md#pilot-evidence) in total
  time. That comparison includes different schedules. It does not
  isolate predicate cost. Defer a floating-point sign filter until it
  has a bound for the actual operations and an exact fallback.
- **Repair and drift.** The timed jobs required no repairs. A private
  repair experiment should target the five known precision refusals
  and prove original cut coverage, contact with untouched geometry
  and preserved crossing order. Until then refuse those cases.
  Keep movement and topology permissions in the [tolerance
  experiment](tolerance_experiment.md). Neither a global weld nor
  a simplification pass by itself proves Boolean correctness.
