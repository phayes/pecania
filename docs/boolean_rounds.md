# 3.6l. Partial seam matches in one workgroup

**For seam matching, try longer intervals first.** Where the existing matcher had to retry
an entire pair, directly inserting missing samples reduced end-to-end
time by 35–36% on three-sample intervals and 23–24% on the larger
seven-sample fixture. Bounded rounds reached the same cases. Allowing
an independent closed loop to survive an exact cut elsewhere saved
about 11–13% on two pocket pairs. Keep the experiments separate from the
public path until tested on more meshes.

**Wider validation groups are now in the [default runtime](boolean_validation.md).** A separate
[width experiment](#is-reducing-that-count-the-first-priority) saved
41% on one dense mixed job with the same number of fragment checks.

## Measurements

Median end-to-end milliseconds in two opposite-order runs. Lower is
better. Percentages compare wall medians against `single` in the same
run. Each cell includes any automatic retry.

| Case | Exact | Single | Direct | Rounds | Loops |
|---|---:|---:|---:|---:|---:|
| Regular | 421 / 422 | 269 / 268 | 269 / 273 | 269 / 269 | 272 / 274 |
| Dense | 1,208 / 1,223 | 798 / 819 | 791 / 807 | 793 / 812 | 792 / 811 |
| One | 477 / 479 | 302 / 305 | 298 / 301 | 299 / 301 | 302 / 304 |
| Three | 485 / 489 | 488 / 495 | 316 / 319 | 315 / 317 | 488 / 492 |
| Bent | 486 / 485 | 489 / 485 | 316 / 317 | 316 / 315 | 489 / 488 |
| Seven | 1,495 / 1,514 | 1,494 / 1,500 | 1,145 / 1,144 | 1,146 / 1,153 | 1,502 / 1,496 |
| Limit | 532 / 529 | 534 / 531 | 533 / 533 | 535 / 536 | 536 / 533 |
| Dual | 420 / 418 | 422 / 419 | 421 / 420 | 423 / 420 | 367 / 366 |
| Dual dense | 1,271 / 1,268 | 1,280 / 1,274 | 1,279 / 1,282 | 1,274 / 1,281 | 1,133 / 1,139 |
| Curved | 386 / 381 | 244 / 241 | 244 / 241 | 245 / 243 | 245 / 242 |

- **Direct and rounds** fully matched seven of ten cases. Single fully
  matched four. All ten produced valid results with fallback enabled.
  On Three, Bent and Seven the median paired difference between
  rounds and direct ranged from −1.6 to +3.6 ms. The bent positions
  differ but neither method avoided more exact work. On Seven, direct
  added 112 counterparts. Classification saw 6,080 pieces instead of
  7,072 and the final mesh had 3,424 triangles instead of 3,808.
  The weld stage took 242 ms in both runs, including 22,376 seam
  checks. Checking the final output took a further 667 / 663 ms.
- **Loops** completed four full matches and two combinations of welding
  and cutting. On Dual dense, residual cutting took 64 of 712 candidate
  pairs. It reduced the combined fragment count from 6,524 to 5,756.
  The cost of verification remained substantial.
- **Limit** exceeded the seven-sample bound. Every proposal fell back
  and took roughly the time of an ordinary exact cut. Large tolerance
  alone does not guarantee a weld.

### Where the time went on Dual dense

The mixed path spent 336 / 339 ms verifying the combined embedding and
589 / 594 ms checking the final mesh. The public matcher with full
fallback spent 379 / 378 ms and 663 / 657 ms respectively. Constructing
the remaining cuts took about 0.21 ms and splitting took 12 ms.
Individual stage medians do not necessarily add to the wall median.

The **107,164** figure counts directed fragment comparisons after the
box filters. It represents 53,582 unordered pairs on this successful
run. Both directions need adjacency and seam information. The
[verifier](../shaders/workgroup/verify_split.wesl) scans 5,644 source
rows for each of 5,756 fragments, or 32,486,864 row visits. It charges
33,125,780 possible directed child visits against lane budgets even when
a source box eliminates a whole row. These counts follow from the loop
bounds. They do not separate traversal time from predicate cost.

### Is reducing that count the first priority?

**First test wider workgroups for input and output validation.** On this
pair we saved about 470 ms end to end while keeping all 107,164
comparisons. The two validation kernels used 64 lanes. Fragment
verification already used 256. This [separate trial](boolean_validation_widths.csv)
varied the widths of self-contact detection and solid orientation
independently. Both are also used when certifying the inputs.

Each cell below is a pair of median times in milliseconds. The lanes
column lists self-contact followed by orientation. Both runs used the
mixed strategy on Dual dense and changed no predicates. Each stage
still used a single workgroup per mesh or pair.

| Lanes | Input preparation | Combined verification | Output self-contact | Output orientation | All output checks | End to end |
|---|---:|---:|---:|---:|---:|---:|
| 64, 64 | 132 / 131 | 335 / 336 | 446 / 440 | 146 / 146 | 595 / 589 | 1,137 / 1,134 |
| 256, 64 | 58 / 58 | 338 / 340 | 154 / 152 | 148 / 146 | 304 / 302 | 783 / 777 |
| 64, 256 | 124 / 122 | 341 / 336 | 446 / 440 | 45 / 46 | 494 / 489 | 1,041 / 1,026 |
| 256, 256 | 49 / 49 | 337 / 336 | 152 / 152 | 45 / 46 | 200 / 201 | 667 / 665 |

The four schedules produced identical reports, positions and triangles.
Every warmup also compared split rows, links, labels, sides and origins.
Each run excluded one warmup per schedule and rotated through four timed
rounds. The second run reversed the order. The additional breakdown
comes from the existing timestamps. Total output checks include topology
inspection, capture, index construction for the spatial queries and
publication. Those remaining stages together cost about 3 ms.

Widening both reduced wall time by **41%** in each run. It left
verification at roughly half the new wall time. The original trial
covered just one pair on one device. Work and scratch limits matter. The
budgets are per lane, so a different width can change which difficult
jobs complete. This historical comparison pins the widths. The
[follow-up](boolean_validation.md) tested a size-aware policy on eleven
workloads and promoted it on the strength of those results.

For a subsequent verification experiment, first measure the cost of
visiting boxes separately from the cost of exact comparisons. The
[previous indexed schedule](boolean_seams.md#separate-verification-from-alignment)
pruned work on unmodified inputs. For a mixed seam, use bounds that
include every moved triangle and compare the complete candidate set
to exhaustive verification. Retain both directions of the link and
barrier checks even if sharing a symmetric predicate becomes possible.

```sh
MOPMESH_WIDTHS=4 cargo test --locked --release --features workgroup-bench   --test flat_cuts rounds::validation_widths -- --include-ignored   --nocapture --test-threads=1 > widths.log 2>&1
MOPMESH_WIDTHS=4 MOPMESH_REVERSE=1 cargo test --locked --release   --features workgroup-bench --test flat_cuts rounds::validation_widths --   --include-ignored --nocapture --test-threads=1 > widths-reverse.log 2>&1
python3 tools/boolean_rounds.py --widths widths.log widths-reverse.log > docs/boolean_validation_widths.csv
```

## What changed

The public [early matcher](boolean_matching.md) still takes the snap
distance once, before cutting. Set it to zero to skip the attempt.
[Selected-boundary cleanup](boolean_cleanup.md) still supports short-edge
removal and planar simplification. Its late snap control and the two
snap counters were removed. The new matching strategies below are
available only in the benchmark.

| Mode | Work attempted before full exact fallback |
|---|---|
| `exact` | Use original direct intersections, subdivision and verification. |
| `single` | Try the public matcher. Require the entire seam. Allow one surplus sample per interval. |
| `direct` | Also walk up to seven surplus samples on one side. Transfer them to the other edge in one pass. |
| `rounds` | Discover the same chain. Split the interval at a middle sample, then reproject each remaining interval against its new endpoint donors. Allow three rounds. |
| `loops` | Start with the public single-sample rule. Keep a closed loop separated from the remaining contacts. Cut those contacts exactly. Verify the combined subdivision. |

Each pair stage uses one workgroup. The exact fragment
verifier uses 256 lanes on this device. The new stages each use 64.
Every successful refinement goes through the same classification, selection,
construction-key weld, build and solid certification. The position
of a vertex alone never authorizes welding two corners.

### A longer interval

Suppose the two meshes already agree at A and B. One mesh has
three intermediate samples. The other has just one edge.

```text
                       A --- p --- q --- r --- B
                       A --------------------- B

Direct                 A --- p' -- q' -- r' -- B

First round            A --------- q' -------- B
Second round           A --- p' -- q' -- r' -- B
```

In [the planning kernel](../shaders/kernels/prepared_match.wesl) a lane
owns the side with a single edge. It looks for one forward
path on the other mesh. Each hop must advance along the original chord
and have a direction cosine of at least 0.98 with that chord. Ambiguity
disqualifies the walk. The original single-sample rule still applies.
Conflicting claims, two edges needing splits on one triangle and resource
limits can all force a retry.

Direct transfer projects every donor onto AB. Rounds project p onto Aq
and r onto qB and map those local fractions back to the paired edge.
Seven samples can take three rounds. The split positions in each round
are provisional. Only the next round uses them, and actual triangles
are emitted once. Both approaches measure total displacement from the
original sample and the interpolated donor on the other side.
Both share positions and complementary weights across neighboring
triangles. The [weld checks](../shaders/kernels/prepared_zip.wesl) use
packed child rows and the actual moved boxes. They run once after the
last round, before any exact cutting can be skipped.

Both variants discover the same bounded paths. The bent case makes
their projected coordinates differ. This experiment measures whether
revisiting those brackets helps. It cannot measure the benefit of
finding new paths through repeated movement of both boundaries.

### One matched loop and one exact cut

The matched loop must have two seam edges per vertex, consistent
incident faces and transverse crossings. The mixed attempt excludes
collapses, inserted samples and any original contact joining a claimed
face to an unclaimed face. An open chain cannot take this shortcut.

1. [Filter](../tests/shaders/seam_filter.wesl) the original candidates
   into a separate allocation. Keep a pair only if both faces are
   outside the stars of the matched vertices.
2. Cut the remaining candidates on the original surfaces. [Merge](../tests/shaders/seam_merge.wesl)
   the proposed rows only where residual subdivision has left an
   ordinary, uncut source triangle with no cross-operand keys.
3. Verify **all** combined fragments together using the ordinary
   exhaustive verifier with current row bounds. This step covers
   contacts created by moving the matched loop. The original BVH
   cannot establish their absence.
4. [Commit](../tests/shaders/seam_commit.wesl) only verified pieces
   and neighbors. Otherwise recompute on the original candidates.
   Classification and final output validation can still refuse the
   result, as on the public path.

This prototype runs one pair. Its transient status 9 means the matched
rows still need combined verification. Only the benchmark's residual
passes may consume it. A second intersection and refinement allocation
holds the speculative work. The masked dispatches and that extra storage
are part of the cost of this implementation.

## Checks and reproduction

The [Metal tests](../tests/support/seam/rounds.rs) run on an Apple M1 Max
with `metal_strict_math` enabled and fast math disabled. Each comparison
runs A minus B from fresh uploads and captures. The public matcher and
the three experimental modes allow 0.1 input units of total travel and
zero degrees of face turn. Both contraction lengths are zero to isolate
vertex insertion and matching. All modes reserve 4,096 candidate slots
per intersection plan and the sum of source face counts plus 1,400
output faces. The tests assert strict math on the pipeline options.
The log parser checks the Metal adapter and successful completion.

The fixtures use a column crossing a slab to make a blind pocket.
The two meshes have 1,152 to 3,040 triangles each.

- Regular and dense have equally sampled rings. The One case has an extra sample
  in every interval on the slab. Three and seven add that many samples
  in every fourth interval. Bent moves the middle of each triple by
  1/256 in the plane of the slab. Limit uses eight extras.
- Dual adds a second, independent pocket without nearby vertex pairs.
  Dual dense uses a finer primary loop. Curved maps the square rings
  to polygonal approximations of circles.
- Separate tests reverse operands, permute face order, protect attributes
  and check union, intersection, both differences and XOR. A tie between
  two equally near rings can change the chosen tessellation when vertex
  IDs change. Reversing IDs in the small reversed fixture changed the
  number of insertions from twelve to zero and preserved the volume.
- Forcing too few rounds checks the original exact refinement, links,
  labels, provenance and geometry. Another test moves a matched wall into
  a cavity while making a separate exact cut. Combined verification
  must refuse the collision and the retry must reproduce the exact mesh.

Every warmup runs an independent [integer contact test](../tests/support/sat.rs).
Full matches also check corner weights, displacement, reverse links and
edge flags. The harness checks closure, connectivity, genus and solid
publication. For every timed sample it compares reports, triangles and
positions with the corresponding warmup. A fallback must agree with
the exact control. The planar pocket volumes are checked analytically.
For the curved fixture the reference is the ordinary direct Boolean.

```sh
cargo test --locked --release --features workgroup-bench --test flat_cuts \
  rounds:: -- --include-ignored --nocapture --test-threads=1
MOPMESH_ROUNDS=5 cargo test --locked --release --features workgroup-bench \
  --test flat_cuts rounds::profile -- --include-ignored --nocapture \
  --test-threads=1 > forward.log 2>&1
MOPMESH_ROUNDS=5 MOPMESH_REVERSE=1 cargo test --locked --release \
  --features workgroup-bench --test flat_cuts rounds::profile -- \
  --include-ignored --nocapture --test-threads=1 > reverse.log 2>&1
python3 tools/boolean_rounds.py forward.log reverse.log > docs/boolean_rounds_timings.csv
```

Each case starts with one excluded warmup per mode. The first timed
mode rotates each round. The second run reverses the schedule. The
[summary script](../tools/boolean_rounds.py) checks the sequence,
adapter, work counts, statuses and geometry statistics across both runs.
The [CSV](boolean_rounds_timings.csv) reports five timed samples per row,
stage medians and paired wall differences within each round. A negative
difference favors the named mode over the column's reference. These are
measurements on ten controlled pairs on one device. They cannot predict
the frequency of a successful match on general models.

Wall time includes allocations, upload, input certification, search,
matching, exact work, classification, selection, construction, final
checks, readback, CPU adoption and volume. It excludes timestamp
resolution and independent warmup audits. The producer column sums
match, zip, cuts, split, verify and resolve within each sample before
taking the median. For loops, cuts, split and verify include the
residual and ordinary dispatches, including masked passes. Resolve
also includes filter, merge and commit. `Resource` in the residual
cut column signals a masked attempt on these fixtures. Counters for
seam, combined and ordinary exact verification are disjoint.

## What to test next

The [3.6m follow-up](../ROADMAP.md#phase-36-prepared-geometry-direct-mesh-booleans-and-sdfs)
will test two different ways to find correspondences beyond these
known brackets.

- [Biermann, Kristjansson and Zorin](https://cims.nyu.edu/gcl/papers/biermann2001abo.pdf#page=6)
  use the intersection curve to relate points on two boundaries. Refine
  either side where it lacks a counterpart. Measure the cost of obtaining
  that curve, including any exact work it requires.
- [Schmidt and Brochu, §3.2](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=3)
  repeatedly move both boundaries toward their current nearest neighbors
  and remesh near the loops. This can change the candidate set. Recompute
  bounds after motion and charge the total drift to original donors.
