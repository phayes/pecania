# What does each Boolean choice cost?

**Keep contact verification on by default.** Skipping it gave an
earlier first mesh on these cuts. When callers need the checks every
time, doing them up front was cheaper. Topology alone added little on
the real cut. A well-formed mesh can still enclose the wrong region.

The [follow-up profile](boolean_corefinement_study.md) breaks down
the bunny and teapot timing and motivates the
[Phase 3.8 plan](roadmap_boolean_corefinement.md).

## Choose work

Use [`corefine_with_options`](mesh_booleans.md#choose-construction-work)
before classification. Omit [`validate`](mesh_validation.md) for a
construction-only path. The table gives median wall milliseconds from
prepared operands to a terminal report for A minus B. All columns
after Fast include independent fragment checks. Parentheses give the
minimum and maximum of the five runs throughout.

| Inputs | Fast | Verified | + manifold and closed | + those two and self-intersection | + solid preparation only |
|---|---:|---:|---:|---:|---:|
| Box pair | 2.94 (2.87–3.09) | 5.33 (5.20–7.86) | 5.40 (5.27–5.52) | 6.37 (6.29–6.58) | 7.82 (7.71–7.91) |
| Sliver | 5.48 (5.45–5.70) | 8.47 (8.36–8.76) | 8.59 (8.53–8.82) | 10.35 (10.18–10.48) | 9.55 (9.43–10.05) |
| Bunny and teapot | 190.11 (188.39–195.73) | 250.32 (249.76–252.85) | 252.28 (250.66–254.50) | 286.36 (285.61–289.04) | 308.67 (307.76–310.44) |

Both boxes have 8 vertices and 12 faces. In the sliver case one is a
tiny cutter. Its difference passed the three requested flags but failed
quality. Solid preparation refused during capture, so its time measures
an early exit. The other two differences passed all seven checks and
solid preparation. The three-flag request includes the full scan even
on the sliver. It can cost more than the early exit.

The [bunny and teapot](boolean_corpus.md) have 452 and 625 vertices
and 900 and 1,250 faces. The compact split refused with `TooManyVertices`.
The [caller retry](../tests/support/seam/batch/corpus/design.rs) reused
cuts and set effort to 1. The result had 781 vertices and 1,562 faces.
The comparison fixes fast and verified construction to wide storage so only the contact
decision changes. The compact attempt is outside the timer.

The wall times for verified construction and topology overlap.
For this result, topology alone spent 0.62 ms on the GPU. Adding
self-intersection brought the validation pass to 35.53 ms. Explicit
solid preparation spent 56.80 ms on output work, including connectivity
and capture. Each flag request uses one dispatch. Both topology masks
reserve 96 KiB of [incidence scratch](mesh_validation.md#cost-and-limits)
for a 4,096-face output slot, plus the report. Skipping validation allocates neither. Use the existing
[solid path](solid_queries.md) directly when the next operation requires it.

## Check a retained split

The [benchmark-only hook](../src/workgroup/gpu/prepared/pair.rs) consumes
the original refinement, retaining the split rows and their original
reports without copying them.
It retains descriptor identity and checks the original capture epochs.
The diagnostic replays the verifier in fresh neighbor storage. It never
modifies the first mesh or grants it a certificate.

| Bunny and teapot | Immediate | Skip entirely | Retain, first mesh | Retain, through check | Skip, then rebuild |
|---|---:|---:|---:|---:|---:|
| One selection | 250.32 (249.76–252.85) | 190.11 (188.39–195.73) | 190.30 (188.92–196.05) | 300.52 (286.82–308.45) | 439.40 (437.76–453.61) |
| Four selections | 256.84 (255.69–257.06) | 196.04 (193.94–196.35) | 195.68 (193.90–201.10) | 298.09 (292.65–302.14) | 456.25 (452.05–462.75) |

Times are wall milliseconds. Following the [shared corefinement approach
used by CGAL](https://doc.cgal.org/latest/PMP_Boolean_operations/),
four selections share one subdivision
for difference, intersection, union and reverse difference. A rebuild
runs the full verified pipeline from the same prepared operands. Times
through a check or rebuild are medians of paired sums. Terminal report
readback happens at both decision points.

Holding the 2,150 wide rows costs 4,265,664 bytes beyond the prepared
inputs and ordinary mesh, even if nobody ever asks. A later check
needs 2,029,600 bytes of neighbor scratch and a report. Releasing the
split immediately avoids that retention. Keep replay experimental.
It saves a reconstruction when the caller changes their mind, but
always retaining this much memory is a poor default for batches.

The independent contact predicate can veto a subdivision. It does
not change live links on success. The controls compared live split
corners, transfer weights, pieces, links, labels, sides, positions,
triangle indices and provenance. Immediate, skipped and reconstructed
paths agreed bit for bit. An injected crossing between two unsubdivided
shells produced a mesh on the fast path. Both immediate and late checks
caught it. The diagnostic left the first result intact. A different
allocation or a recapture invalidated the request. At 12,288 faces all
three paths hit the same work limit. Skipping the predicates still
requires the neighbor search.

## Allow seam motion

The following measurements used the 3.7 control without automatic
repair. [Phase 3.8](boolean_precision.md) allows precision-scale
changes even with no additional seam cleanup.

On the bunny and cable cut (452 and 140 vertices), zero motion returned
1,340 faces and failed only quality. Allowing `1/4096` in model units
at extent 3 collapsed one edge. The result had 1,338 faces and passed
all seven flags and explicit preparation. Travel was about 0.00013958.
The [independent check](../tests/support/seam/batch/corpus/effort.rs)
maps original vertices through surviving donors and checks every
remaining face and collapsed edge. For this contraction the linear
map on triangles bounds the two-way displacement by the longest donor
move. This argument depends on the checked correspondence.

The seam edit and repack cost 1.09 ms of GPU time. Wall time through
solid preparation went from 233.55 (232.68–244.86) ms for refusal to 281.71 (280.26–284.63) ms for
success. Most of the increase was the newly reachable solid checks.
Use this control to get a more usable triangle frame when movement is
acceptable. It happens after classification and saves no fragment tests.
A [spacing diagnostic](boolean_cleanup.md) reports when even the nearest
distinct f32 position exceeds the local limit. Scaling and reflecting a
box fixture checked the behavior at exact powers of two.

## Check the intended region

Subtract a unit cube inside a cube of volume 64. All three candidate
surfaces passed every mesh check. A [GPU volume sum](../tests/shaders/volume_identity.wesl)
compares `V(A)` with `V(A − B) + V(A ∩ B)`. Separate [integer-grid
probes](../tests/support/audit.rs) sample each input and the output.

| Difference | Volume | Absolute residual | Far misses | Near misses | Unresolved probes |
|---|---:|---:|---:|---:|---:|
| Correct cavity | 63 | 0 | 0 / 96 | 0 / 96 | 0 |
| Missing cavity | 64 | 1 | 12 / 72 | 12 / 72 | 0 |
| Misplaced cavity | 63 | 0 | 24 / 96 | 24 / 96 | 0 |

The additional intersection selection took 0.064 ms of GPU time on
this tiny fixture, excluding volume and probe work. The reduction
subtracts a common reference point per mesh and sums signed determinants
on a balanced tree, using [signed tetrahedral volumes](https://link.springer.com/content/pdf/10.1007/s12021-014-9242-5.pdf#page=4).
We checked against f64 and allowed 64 f32 epsilons
times the outer volume (0.00048828125 here). This is a fixture-specific
diagnostic. Cancellation or correlated classification errors can defeat
the identity. Probes can miss thin features. Neither test certifies a region.

## Reproduce

Apple M1 Max, Metal with strict math and fast math disabled. One
workgroup per pair or output per stage. Five warm samples per choice,
rotating run order after an untimed audit. Wall time includes dispatch
setup, allocations, submission and blocking report readback. GPU times
sum pass timestamps. Preparation, timestamp resolution and independent
geometry audits stay outside the timer. The `DESIGN` rows give medians
followed by first and total wall-time ranges. The `SPACE` rows give
retained split bytes and the optional corner-list or replay
scratch. It excludes ordinary construction and preparation allocations.
These comparisons cover only the named fixtures.

Follow the [corpus setup](boolean_corpus.md) for the research bunny,
teapot and cable. With those environment variables set, run

```sh
cargo test --locked --release --features workgroup-bench --test flat_cuts \
  -- --ignored --nocapture --test-threads=1 corpus::design::
```

Without the corpus and research opt-in the timing test uses boxes.
The real placements are `bunny,teapot,3,x` and `bunny,cable,3,y`.
See the [timing harness](../tests/support/seam/batch/corpus/design.rs)
and [stage accounting](../tests/support/verification.rs).
