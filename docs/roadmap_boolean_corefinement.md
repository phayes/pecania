# Phase 3.8. Faster direct mesh Booleans

**14 December 2026 · In progress on Metal.** [Ranked Fast](mesh_booleans.md#construct-one-result)
now builds one selected boundary in a single dispatch on supported devices.
The library default remains compact Verified. A [retained pair](mesh_booleans.md#record-the-passes)
shares the subdivision and classification across selections.

The [3.7 Fast baseline](boolean_corefinement_study.md#cost-of-one-difference)
was 190.41 ms. The 10 ms milestone is complete. **A warm Fast subtraction
with fresh storage takes 5.44 ms against a 3.5 ms target.**
Start with the [next measurements](#order-of-work).
Check [rejected experiments](#what-we-tried-and-rejected) before changing
how lanes cooperate or moving private data into shared memory.

[Roadmap](../ROADMAP.md#phase-38-faster-direct-mesh-booleans) ·
[Public API](mesh_booleans.md) · [Caller-owned shaders](boolean_dispatch.md) ·
[Direct boundary results](boolean_boundary_selection.md) ·
[Earlier experiments and controls](boolean_performance.md)

## Beating CGAL

The primary comparison is one warm `bunny,teapot,3,x` difference from
prepared operands at zero extra cleanup. Include fresh planning, recording,
submission, indexed output with attribute donors and a blocking report read.
Geometry stays on the GPU. Measure capture, validation and host export
separately. Count any retries needed to produce the result.

| Wide Fast, M1 Max | Fresh with donors | Workspace with donors | Fresh geometry | Workspace geometry |
|---|---:|---:|---:|---:|
| Portable, 256 lanes | 5.540 ms | 5.321 ms | 5.371 ms | 5.107 ms |
| 32-lane subgroups, 256 lanes | **5.440 ms** | 5.208 ms | 5.274 ms | 5.004 ms |

[Three runs of 24 warm calls per method](boolean_boundary_selection.md#prepared-subtraction-with-a-reusable-workspace)
gave these pooled medians. Reusing storage reduced the additional live
buffer count from 15 to eight with donors or seven for geometry. Each call
still finds the intersections. The fastest geometry figure answers a
different question from the fresh subtraction with donors.

| Earlier prepared controls, M1 Max | One subtraction | Four materialized results |
|---|---:|---:|
| CGAL 6.1.1, double constructions | 3.77 ms | 4.69 ms |
| CGAL 6.1.1, exact constructions | 3.88 ms | 5.38 ms |
| Manifold 4.0.0, TBB and unique face IDs | 1.28 ms | 5.10 ms |
| Trueform 0.10.11, one thread | 1.96 ms | 2.10 ms |
| MopMesh staged Fast, wide | 8.15 ms | 9.51 ms |
| MopMesh staged Verified, wide | 13.43 ms | 14.84 ms |

The [CPU controls](boolean_performance.md#cpu-controls) and [staged results](boolean_performance.md#prepared-boolean-results)
predate the latest one-shot run. The fresh result is 1.67 ms above that
CGAL median and 1.94 ms above the target. An [earlier CGAL run](boolean_corefinement_study.md#what-cgal-actually-did)
reached 3.66 ms. Rerun the controls together before declaring a win.

- Use identical placements and matched warmups. Reverse timing order in a
  second block. Run both CGAL revisions and construction kernels, Manifold
  with IDs, Trueform with one and ten threads, and wide Fast and Verified.
- Preserve the [timing boundaries](boolean_corefinement_study.md#cost-of-one-difference).
  CPU time includes working copies and indexed host results. Also compare
  from resident indexed arrays and report transfers to a common format.
  Time four independent calls and four selections from one pair separately.
- Check the region and mesh properties outside timing. A refusal or wrong
  solid cannot win. Require a repeatable lead over the fastest correct
  CGAL configuration. Treat differences within run-to-run noise as ties.

Use [CGAL](boolean_corefinement_study.md) for local topology and predicate
ideas and [Trueform](boolean_trueform_study.md) for sparse arrangements.
Keep both as design and timing references only. [Manifold](boolean_manifold_study.md)
motivated selecting before triangulation. Source adaptations require its
[Apache notices](boolean_manifold_study.md#porting-source). The
[BoolMesh study](boolean_boolmesh_study.md) covers the `f32` comparison.

## What we tried and rejected

These decisions apply to the measured schedule and hardware. A faster
isolated stage can still lose time in the full operation. Compare
variants within each experiment. The [performance log](boolean_performance.md)
records the controls and the order in which the algorithms changed.

### One-shot changes

| Experiment | Observed result | Decision |
|---|---|---|
| Cache all exact grid coordinates during candidate validation | Less than 0.5% change across the donor cohort, inconsistent benefit on the subtraction and more handling for short buffers. | Remove the eager cache. Keep conversion reuse during later ray tests. |
| Keep a winner per eight ear tips and update dirty groups | Maintaining group winners cost about as much as rescanning the ranks. | Remove the extra state. Scan eight vectors of four ranks and preserve the first tied tip. |
| Leave uncut geometry rows entirely implicit | Repeatedly fetching original corners during stitching slowed the geometry subtraction from 4.542 to 4.608 ms GPU time in a separate development run. | Keep positions in the row. Skip unused identity weights and keys on geometry calls. |
| Inline two complete one-shot calls in a caller shader | Metal exceeded its shader stack limit on the M1 Max. | Use [one call site in a uniform loop](../examples/shaders/workgroup_fused.wesl) and a storage barrier between uses of the same bindings. |

**Kept for speed.** In the [controlled shader comparison](boolean_boundary_selection.md#one-shot-storage-and-ear-selection)
the vector scan and geometry write changes took the subtraction from
4.684 to 4.586 ms with donors and 4.527 to 4.428 ms for geometry.
These are GPU timestamps. Reports, live positions, indices and origins
matched the scalar implementation on the subtraction and 452 operations.

**Kept for memory.** [Sharing the atomic arena](#reuse-workgroup-scratch-across-phases)
cut one-shot workgroup storage from 13,696 to 5,536 bytes with subgroups.
The smaller allocation leaves room for caller scratch. No latency gain is
attributed to that change.

### Earlier experiments

| Approach | Why it stayed out of production |
|---|---|
| [Pending-sibling stack](boolean_performance.md#keep-pending-siblings-during-candidate-search) | Sixteen slots avoided cursor recovery on the target. Fused calls slowed down and the staged gain failed to repeat. |
| [Converting endpoints once per segment](boolean_performance.md#reuse-endpoint-conversions-across-both-source-faces) | Rounding and projecting for both source faces gave overlapping timings with the control. |
| [Separate lists for each source edge](boolean_performance.md#order-points-on-individual-source-edges) | Extra branching and cached rounding did not reliably beat a single boundary sort. |
| [Shared strict edge tests](boolean_performance.md#share-strict-edge-tests-between-the-two-directions) | A small cut-stage saving did not reliably improve Verified wall time. |
| [Grouping faces by estimated work](boolean_performance.md#group-cut-faces-by-work-within-one-workgroup) | Scheduling by count or range failed to beat the ordinary full split consistently. |
| [Seam seeds instead of some rays](boolean_performance.md#classifying-from-verified-seam-crossings) | Small savings on the target and a risk of changing which inputs are refused. |
| [Two incident heads per atomic word](boolean_performance.md#keep-two-incident-heads-per-atomic-word) | The smaller unpacked table saved the same memory and packing had no consistent advantage across modes. |
| [Subgroup reservations](boolean_performance.md#reserve-crossing-checks-by-subgroup) | Ballots reduced atomic traffic but slowed both Fast and Verified. Keep individual reservations. |
| [Reduced precision previews](#certified-reduced-precision) and [repair table compression](#compress-the-repair-index) | Fewer exact tests or fewer logical bytes did not reliably reduce total time. |
| [Subgroups on ordinary dense rings](#schedule-dense-faces-dynamically) | Dynamic scheduling lost all 34 complete-pair batch comparisons. The production oversized-face path has different costs. |
| [Shared repair indices](#share-one-repair-table-across-32-lanes) and [device storage](#reduce-triangulation-spills) | Private state won the index replays. Moving the full table to device storage gave no overall win. |

The [bounded table pool](#reduce-triangulation-spills) and
[higher precision study](#how-to-evaluate-f48-and-higher-precision) remain
open ideas. Neither has a measured production result.

## What callers keep

Choose input validation, construction effort and output checks independently.
[Compact Verified](roadmap_boolean_effort.md) is the default. It checks
contacts between fragments. Fast skips that check and can select the wrong
region even when the stored mesh passes solid checks. A `Linked` or
`Verified` report describes pair processing. Validate the final mesh
separately for the properties the next operation needs.

Keep public positions at `f32`. Zero tolerance skips the optional short-edge
cleanup. Alternate triangulations can rescue a rounded cut. The proposed
[automatic repair at working resolution](boolean_precision.md#what-zero-means)
still needs tests. A positive tolerance permits additional cleanup, and
early seam matching has a separate travel limit. Numerical uncertainty
alone never authorizes moving a protected feature.

### Two execution paths

1. **One known operation.** [`encode_one`](mesh_booleans.md#construct-one-result)
   returns an indexed mesh with attribute donors. `encode_geometry` returns
   only the mesh. Ranked Fast at zero tolerance uses one-shot construction
   for union, intersection and both differences on supported devices.
   WESL callers can run `fusion::mesh_boolean_one` or choose weights with
   `fusion::mesh_boolean_boundary` and consume the result in the same shader.
2. **Several selections.** [`encode_pair`](mesh_booleans.md#record-the-passes)
   builds the complete subdivision and classification for two unchanged
   capture epochs. Select later or encode several outputs together. A
   failed selection must leave the pair usable. WESL callers can
   [retain only changed rows](boolean_dispatch.md#retain-only-changed-rows).

For changing inputs, [`BooleanWorkspace`](mesh_booleans.md#reuse-temporary-storage)
reuses temporary storage. Submit uses in order on the same queue and
keep output storage independent. Never reuse cuts across changed epochs.

### Choosing the one-shot schedule

The Rust [one-shot kernel](boolean_dispatch.md#when-a-single-operation-is-known)
requires exactly 16 job bytes per pair, at least 20 storage bindings per
compute stage and per group, and a supported width of 256, 128 or 64 lanes.
The runtime uses the largest supported width. Nibe supplies subgroup
collectives when enabled. Keep the portable path available.

Verified, XOR, positive tolerance, lexicographic order and incompatible
limits use staged Rust passes. `is_single_dispatch()` reports the schedule.
One writer workgroup owns each job within a stage. Independent pairs
can run concurrently. All lanes enter collective functions together.

## Order of work

1. [Profile the production dispatch](#reduce-one-shot-recovery-latency).
   Separate direct success, early routing and late retries. Measure the
   slowest rows, GPU work, fresh planning, submission and report readback
   on the same trials. Record [first use](boolean_boundary_selection.md#first-use)
   separately. Initial pipeline creation took seconds in the promotion run.
2. [Rerun the mixed batches](#measure-mixed-batch-latency-and-sustained-throughput)
   on fresh plans and the public workspace. Include peak storage and
   recovery. Compare four selections from a retained pair separately.
3. [Test working resolution and recapture](#38a-baseline-and-low-risk-changes)
   against the current result. Preserve protected features, provenance,
   region samples and input epochs. Keep independent contact checks.
4. [Rerun one and four results](#beating-cgal) with the CPU controls.
   Use the measured limits of a single writer and independent batches to
   inform [Checkpoint B](../ROADMAP.md#checkpoint-b).

Keep a control that changes only one decision at a time. Test links on
identical children, predicates on identical sign requests and new
triangulations against independent checks. Time uninstrumented builds
separately from traces and counters.

### Who handles a fallback

| Trigger | Responsibility |
|---|---|
| Uncertain filtered sign | The lane resolves the sign with exact arithmetic. |
| Large transverse face | The direct path can use spare rows for [up to 128 corners](mesh_booleans.md#select-the-boundary-directly) per source triangle. |
| Unsupported events, exhausted direct budgets, bad turns, seams or fans | The workgroup retries complete Fast once from the same immutable cuts. Only the last attempt publishes counts and a report. |
| Final capacity failure | The caller checks the report and can resubmit with a larger layout. Measure any [adaptive retry](boolean_width.md) separately. |
| Failed requested validation | Stop using that result for work requiring the failed property. A different effort setting cannot supply the missing certificate. |

Bound every queue, traversal and retry. Include reserved recovery storage
even when unused. A failed slot must expose no live output. Test poisoned
padding and a mix of successful and failed slots when changing reuse.

### 3.8a Baseline and low-risk changes

**Delivered.** [Live-slot labeling and smaller partner loads](boolean_performance.md#38a-label-only-live-pieces)
reduced work on the original split. [Short candidate walks](boolean_performance.md#keep-short-candidate-walks)
and lazy construction of staged resources reduce avoidable traversal and
setup. Use the [current Metal drivers](boolean_boundary_selection.md#reproduce-on-metal)
for the next baseline. The [original driver](../tests/support/seam/batch/corpus/design.rs)
isolates older stage costs.

**Open.** Run the [working-resolution tests](boolean_precision.md#acceptance)
before changing automatic repair. Compare the current path, automatic repair
and explicit cleanup on one-step gaps and overlaps, with and without
protection. Record effective resolution, moved donors, changed connectivity
or membership, rejected edits, unresolved conflicts and retry cost.
Recheck thin faces after translation, scaling and chained operations.

#### Measure and reduce preparation

##### Explicit geometry validation

**Implemented.** [`gpu.prepare_geometry`](solid_queries.md) captures geometry
and builds reusable spatial data. Encode capture before intersections.
To check a source, request `geometry.validate_solid()`, encode validation
after capture and use the checked handle. A work budget belongs to
validation. Reuse evidence only for its current successful capture.
Consumers that require a solid certificate still need that check.

Unchecked inputs must be closed manifold solids without self-intersections,
with consistent winding, outward outer shells and inward cavities.
Construction can succeed on invalid inputs. For indexed output,
[`mesh.validate(checks)`](mesh_validation.md) selects diagnostics.
[`mesh.prepare_geometry()`](mesh_validation.md#prepare-indexed-geometry-for-another-operation)
builds a new capture for the next operation. Check the reports before use.

Keep tests for open meshes, self-intersections and reversed cavities,
recapture invalidation and equivalence on valid checked and unchecked
inputs. Test two chained operations with and without explicit validation
of the intermediate mesh.

##### Preparation benchmarks

The [staged preparation study](boolean_performance.md#capture-validation-and-selection)
measured about 1.76 ms saved by keeping a fixed bunny across changing
cutters and 26.6 ms when reusing its validation. Repeat on the current
one-shot path. Include `pack_with` when combining independent captures.

| Starting point | Measure inside the timer |
|---|---|
| Resident indexed arrays | Capture both operands and produce the results. Repeat with solid validation and break out spatial indexing and checks. |
| Prepared operands | Use fresh planning for the headline latency. Also measure workspace reuse, with and without donors. |
| Fixed A, changing B | Alternate the original and separated cutter. Reuse A, then rebuild both. Verify stale data cannot be reused after changing A. |
| Retained pair | Measure construction once and each additional selection with fresh output and report readback. Record retained bytes. |

### 3.8b Prepared adjacency and cut paths

**Delivered.** [Direct boundary construction](boolean_boundary_selection.md#from-cuts-to-output)
classifies original vertices and assigns crossing IDs before triangulation.
It orients cut segments for the selected operation, walks hits in source
edge order and retains the surviving intervals. Exact equality checks
protect shared endpoints. Both operand directions, multiple cuts per edge
and cycles without original corners matter.

**Open if profiling points to traversal or ordering.**

- Compare a captured opposite-face and local-edge table against deriving
  adjacency from [prepared feature IDs](prepared_geometry.md). Check
  orientation and reciprocity once. Charge storage and preparation to both
  the single-use and changing-cutter tests. Key reuse by allocation,
  capture epoch, placement and any relevant policy or protection changes.
- Test a whole-solid bounds shortcut only for a strict gap after expanding
  by every allowed motion, including the early weld radius. Preserve
  ownership, donors and capacity rules for empty and unchanged results.
  Absence of boundary crossings still permits nesting.
- Compare constructing each unique edge–triangle hit once with the
  [current intersection records](intersection_curves.md). Confirm
  matching feature keys, incidence masks and exact rational positions.
  Reverse ordered intervals on opposite faces and round shared positions
  once. Interpolate per corner. Test permutations, operand swaps and
  every retained directed edge against the same-precision control.
- Keep [early matching](boolean_matching.md) separate. Bind seam
  protections before moving shared geometry or defer the edit. Rebuild
  from immutable inputs after a rejected proposal.

### 3.8c Local links and sparse storage

**Delivered.** The [incident corner index](boolean_performance.md#38c-link-by-shared-corner)
narrows the search for reverse sides on a complete split. Keep the
[exhaustive scan](../shaders/workgroup/verify_split.wesl) for overflow
and as the audit control. Compare every live link, coincident twin,
barrier, winding and fault on identical children, including broken inputs.
Matching an edge cannot rule out an unrelated collision.

The optional WESL [sparse snapshot](boolean_dispatch.md#retain-only-changed-rows)
stores replacements for 187 of 2,150 source rows in the [measured example](boolean_performance.md#smaller-retained-pair).
Including the necessary source triangles and features, retention fell
from 4,773,272 to 264,424 bytes excluding descriptors. Packing still
needs the dense pair during handoff. [Dense selection](boolean_performance.md#index-one-representative-per-vertex)
remained competitive. Use the sparse form when freeing the dense storage
matters.

**Open.** If peak memory dominates, test building the directory directly.
Count live ranges within each job. Distinguish unchanged, empty and failed
rows. Test 1,079 children and 1,963 implicit originals on the unedited
control. Compare links inherited from intact source edges, local diagonals
and reversed split intervals against the scan. Keep cross-operand seam
keys and coincident twins distinct. Measure first construction, peak
storage and all four selections including bounded growth and retries.

### 3.8d Triangulate cut faces

**Delivered.** [Cut paths](boolean_cut_paths.md) handle multiple open
paths on a source face. The 31-corner face 571 has two. The reusable
schedule keeps all cells and can fall back to the [general arrangement](corefinement.md#construction).
One-shot keeps only selected cycles, including [islands, holes and
oversized rows](boolean_boundary_selection.md#holes-and-large-faces).
Triangles get a turn check. Quads rank both diagonals by their weaker
child. Larger regular rings use ranked ears, preserving the first tied
tip. [Oversized rings](boolean_boundary_selection.md#parallel-clipping)
can use a full 32-lane subgroup.

Check exact and stored orientation even in Fast. Preserve constrained
edges, collinear vertices, winding and corner donors. Try alternate
diagonals before complete recovery. Never emit an inverted child.
Exercise the [failed union](boolean_manifold_study.md#reconstructing-the-answer-first),
an exact ear that inverts on rounding, coplanar cells and ambiguous
orders. Check edge coverage, holes, crossings, area, attributes and
quality independently. Different legal diagonals can represent the
same region.

**Deferred.** If dense rows still dominate, compare local constrained
insertion with ranked clipping. Insert ordered boundary nodes, interior
points and required segments before considering quality flips. Delaunay
flips require a bounded exact in-circle test for projected rational
points, an independent oracle and a deterministic tie rule. Keep the
experiment local to a cut face.

### 3.8e Filtered predicates and Nibe

**Delivered.** When exact support masks exclude a common source corner,
the three original points lie on the opposite edge. Otherwise the
[15-bit integer preview](boolean_turn_filter.md) can certify a nonzero
turn if its determinant exceeds the error bound in magnitude. Uncertain
turns go directly to the [exact homogeneous predicate](../shaders/workgroup/rational.wesl)
in the same lane. Check rounded children independently.

The [first replay](boolean_corefinement_study.md#two-independent-replays)
had 614 exact zeros among 682 uncertain turns. Later paths requested a
different set of signs. Count the cases on the current schedule before
estimating the value of another filter.

#### Choose exact arithmetic by local span

**Shipped for wide Verified contacts.** The [20-bit guard](triangle_contact.md#choose-the-accumulator-width)
chooses the accumulator width on the [full grid](cut_constructions.md#contract).
It leaves inputs, rational constructions and output precision unchanged.
Compute the maximum axis span L by unsigned maximum minus minimum. For
L < 2²⁰, each signed difference fits in `i32`. Widen on the first multiply.
The absolute sum of six triple products is below 6 × 2⁶⁰ < 2⁶³, so
signed `I64` is exact. Otherwise use `I128`.

[Tests at 19 and 20 bits](boolean_performance.md#choose-exact-3d-signs-by-local-grid-span)
covered both cutoffs, zeros, translations near the signed limits and a
shared six-point guard. The 20-bit guard admitted more narrow signs.
[Wide Verified subtraction](boolean_performance.md#use-the-local-span-guard-for-wide-contact-verification)
fell from 14.29 to 13.44 ms against all-`I128` contacts. Use
`local_contact_signs` to match this in WESL. Fast, candidate intersections
and compact contacts retain their existing policies.

#### Certified reduced precision

**Keep the 15-bit filter with direct exact fallback.**

| Trial | Finding |
|---|---|
| [Packed cells and coarse integer or `f16` boxes](boolean_performance.md#packed-previews-and-coarse-boxes) | The coarse test rejected 1,013 of 2,556 visited edges. Other tests already removed some. Packing saved 128 logical bytes per wide face and required recomputation. Neither gave a repeatable overall win. |
| [Finer integer previews](boolean_performance.md#finer-integer-previews) | Wide evaluations fell from 173 to 169. Face 571 and Verified took longer. |
| [Scaled 192-bit determinants](boolean_performance.md#scaled-integer-determinants) | The extra arithmetic slowed compact and wide jobs across 134 placements despite resolving most uncertain signs. |

If revisiting, compare storage and arithmetic separately. Gate native
`u16` and `f16` features independently and retain portable `u32`. Keep
global IDs at full width. Audit every early rejection against the
[proved box bound](boolean_turn_filter.md#packed-cells-and-coarse-rejection).
Test gaps of one and two coarse cells, ties, subnormals, large translations
and packing limits. Require identical live results and refusals.

#### Compress the repair index

**Keep the existing private word per directed edge.** A wide patch has
at most 32 vertices and 59 children. These are [logical private sizes](boolean_performance.md#private-repair-index-experiments)
for the incidence index alone.

| Layout | Bytes per wide face | Result |
|---|---:|---|
| One `u32` per directed edge | 4,096 | Reuses the full-width sign table. |
| Packed records, native `u16` or `f16` | 2,048 | Similar total time. The largest encoded record, 1,919, fits exactly in binary16. |
| Four byte IDs per `u32` | 1,024 | Slower lookups to recover the opposite vertex. |
| Two masks per vertex | 256 | More expensive intersection and update work. |

The general arrangement still needs all of `Graph.left` for sign masks.
The trials added separate storage. They did not establish a reduction
in registers, spills or workgroup memory. Before revisiting, show how to
remove that allocation on the compiled path. Keep the [flip audit](boolean_cut_paths.md#repair-index-experiments)
for directed incidence, boundaries, triangle IDs 31, 32 and 58, repeated
flips and forced recovery. Never truncate excess matches.

#### How to evaluate f48 and higher precision

**Deferred.** Revisit only if the current profile shows costly unresolved
nonzero signs. Here `f48` means roughly 48 significant binary digits.
Two `f32` components occupy 64 bits. They do not automatically provide
48 reliable bits, a wider exponent range or IEEE double semantics.
Keep vertex storage, output rounding and the public options unchanged.

| Candidate | What to establish | When to stop |
|---|---|---|
| Two-component expansion, high and low `f32` | Bound the residual through normalized addition, subtraction, products and determinant signs | Drop it if the compiler contract cannot support the proof or if exact integers win |
| Three-component expansion or explicitly scaled integer significand | Measure a stronger filter above 48 bits on remaining hard nonzero cases | Skip if the two-component trial leaves mostly exact zeros or too little work to amortize the extra state |
| Exact multiword integer path | Preserve exact zero, orientation and rational ordering in the current supported domain | Always retain a sound terminal decision or explicit refusal |

Use the original grid data, either through the defining edge and
plane as in [Attene's indirect predicates](https://arxiv.org/abs/2105.09772)
or through bounded approximations of the homogeneous rows. Widening a
rounded cut point cannot recover lost information.

Apply the same range guard to both floating tiers. The existing bound
for each exact turn term is 347 bits. Before converting, use integer bit
lengths to scale each projected row `(x, y, d)` by a factor of `2^k`
so its largest magnitude lies in `[½, 1)`. This preserves the determinant
sign without division. Bound discarded bits. Allow up to one ULP for
[WGSL integer conversion](https://www.w3.org/TR/WGSL/#floating-point-conversion).
If any intermediate or residual may exceed the normal range or lose
information to flushing outside the bound, return unresolved. Exercise
both sides of the guard with scaled and translated inputs.

The [pinned Nibe](https://github.com/phayes/nibe/tree/97f8c6628b0f6b6367c1d046fcf8274b3f86257a)
already supplies [wide integers](https://github.com/phayes/nibe/blob/97f8c6628b0f6b6367c1d046fcf8274b3f86257a/src/shaders/math/integer/wide.wesl.j2)
and [grid predicates and floating estimates](https://github.com/phayes/nibe/blob/97f8c6628b0f6b6367c1d046fcf8274b3f86257a/src/shaders/geom/predicates.wesl.j2).
Prototype reusable scalar arithmetic and error bounds in Nibe under
`src/shaders/math/float/`. Keep feature masks, rational cut provenance,
projection and fallback scheduling in MopMesh. Specify the domain,
normalization, error, exceptional cases and cost before publishing a
helper. Test generated WESL and a pinned MopMesh consumer. Defer a
general floating-point type until another operation justifies it.

[Double-word error bounds](https://doi.org/10.1145/3121432) and their
[formal analysis](https://doi.org/10.1145/3484514) depend on the
arithmetic model. [WGSL permits reassociation and fusion](https://www.w3.org/TR/WGSL/#reassociation-and-fusion).
Do not assume that `fma` recovers an exact product residual. Account
for contraction, rounding, flush-to-zero, overflow, cancellation and
scaling in the generated shader. Guard the range before unsafe operations.
Keep a forced exact-only pipeline as the control. Enable a new filter
only for compiler and backend configurations covered by the proof.
Compare active records with the forced exact-only variant on each.
Strict Metal math is required for these trials and does not by itself
prove an error bound. See the [numerical contract](numerical_contract.md).

Require independent exact tests for adjacent floats, exact zeros,
near cancellation, halfway rounding, large translations, small scales,
nearly coplanar and cocircular inputs and sign changes under permutation.
A single wrong certified sign disqualifies the filter. Passing samples
alone cannot certify it. Promote a Nibe helper only with a defensible
bound and a repeatable end-to-end win over `f32` plus exact fallback.
A documented decision to skip a wider tier completes this experiment.

### 3.8f Classification and selection

**Delivered.** One-shot classifies source vertices against the opposite
solid. The complete schedule joins live fragments across non-barrier
edges, uses [symbolic membership](classification.md#how-it-works) on the
rounded split and retains labels and coincident twins. Each selection
constructs its own winding, indices and corner donors.

**Rejected for complete pairs.** [Seeding membership at verified crossings](boolean_performance.md#classifying-from-verified-seam-crossings)
saved exact ray tests across the corpus. The motivating pair needed
only eight rays. The small gain did not justify a change that could
hide an unresolved ray. Keep nested shells, tangent contacts, cut-only
patches, empty outputs and reversed orientation in the controls. Any
new propagation rule must agree on the partition, every active side
and refusal behavior.

### 3.8g Independent contact verification

**Delivered.** The [Verified sweep](boolean_performance.md#verified-contact-sweep)
checks stored children, including faces moved by rounding. In the
original scan comparison the verification stage dropped from 98.93 to
14.06 ms. [Exact contact predicates](boolean_performance.md#exact-triangle-contact-without-six-segment-tests)
and the [span guard](#choose-exact-arithmetic-by-local-span) reduced it
further in later runs.

Keep the exhaustive control for [adaptive traversal](boolean_adaptive.md)
and [source evidence reuse](boolean_effort.md#can-we-inherit-unchanged-contacts).
Only inherit a verdict for unchanged geometry and incidence from the
same certified capture. Test changed against changed, changed against
unchanged, opposite operands and contacts away from the seam. Include
proof costs and check witnesses and refusals. A missed contact blocks
promotion. One selected surface cannot establish a pair-wide verdict.

### 3.8h Integration and promotion

**One-shot ranked Fast is in production.** [Promotion](boolean_boundary_selection.md#promotion-decision)
rested on repeatable gains across matched requests and preservation of
validation and recapture successes. The subtraction with donors was
effectively tied with the previous cell path in that comparison.

The [coverage test](boolean_boundary_selection.md#direct-coverage)
ran four operations on 134 real placements with sufficient overflow
space. All 536 results passed `Checks::SOLID` in both layouts and both
donor modes. [319 passed all seven checks](boolean_boundary_selection.md#output-checks).
The other 217 lacked usable projection frames. The wide donor replay
recaptured all 319 as valid solid inputs.

The [prepared subtraction](boolean_boundary_selection.md#prepared-subtraction-with-a-reusable-workspace)
returned 781 vertices and 1,562 triangles. Its region probes disagreed
at zero of 194 distant samples and three of 194 near-surface samples.
Keep quality and region checks separate from successful construction.

Use [strict Metal settings](numerical_contract.md#compile-a-custom-pipeline)
with fast math off for correctness and timing. Compare matched workloads
after warmup in rotating order. Repeat promising comparisons with order
reversed. Report sample counts, medians, ranges, GPU stage times,
wall time, peak bytes and all failed attempts. Separate preparation,
one selection, four selections, optional validation, recapture and
repeated cuts. Use focused cases to choose the design.

| Question | Controls |
|---|---|
| Is the common path faster? | Bunny minus teapot with fixed wide rows, Fast and Verified. Small boxes, separated operands, sparse and dense cuts. Compare compact refusal plus caller retry separately. |
| Does it handle hard topology? | Nested shells, identical inputs, tangencies, coplanar overlap, coincident opposite winding, branches, slivers and the [precision refusals](repeated_booleans.md#precision-refusals). |
| Does it scale within the workgroup? | One dense face, many small jobs, a mixed batch with a slow or failed slot, bounds just below and above each capacity and scratch limit. |
| Does it preserve caller choices? | Zero and positive tolerance, permitted and declined early welds, explicit checks, stale epochs and reuse of a failed slot. Change seam protections on the same pair. Test proposed automatic repairs separately. |
| Does sharing pay? | One and four outputs against CGAL, Manifold with face IDs and Trueform. Compare fresh and prepared inputs, retained bytes and incremental extraction cost. |
| Is the solid the one requested? | Independent membership probes, contacts, components, winding and volume, including the [misplaced cavity](boolean_design.md#check-the-intended-region). Repeat both nine-cut chains. |

For unchanged algorithms compare active records exactly. For alternate
triangulations compare geometry and region semantics with independent
references at output precision. Check the requested properties and
[all seven flags](mesh_validation.md) outside the construction timer.
Record quality failures separately from topology, embedding and
set errors. Measure changes inside the working resolution separately
from lost resolved features. Preserve the agreed success cases at matched policy.
Investigate any new refusal or disagreement before promotion.

Promote a speed change only for a repeatable gain on the complete
workload. A measured memory reduction also qualifies when latency and
throughput stay within noise. Check Verified, batching, fidelity and
resource limits in either case. Update Rust planning, WESL bindings,
reports, scratch sizing, examples and independent consumers together.
Document any tolerance change when it ships. Keep a benchmark control
and record negative results, the remaining latency gap and the next
bottleneck for [Checkpoint B](refactor_plan.md#checkpoint-b-choose-the-first-device-workload).

#### Measure mixed batch latency and sustained throughput

The [earlier one-shot cell benchmark](boolean_performance.md#mixed-batch-latency-and-sustained-throughput)
repeated the same prepared subtraction in independent workgroups.
A batch of 512 took **322.47 ms**, or **0.63 ms per mesh amortized**.
Throughput leveled off around 1,550–1,600 meshes/s with reused bindings.
The mixed stream peaked at 813 successful meshes/s with 128 requests.
Forcing late retries on half the repeated subtractions made that schedule
slower than complete Fast. These results predate the production boundary
kernel and include no CPU batch control.

**Next experiment.** Repeat with public one-shot calls, a reused
workspace and complete Fast on the same inputs.

1. Run 8, 32, 128 and 512 prepared jobs. Force late retries on zero, one,
   one eighth, half and all jobs. Rotate their positions. Separately replay
   real direct successes, natural recoveries and refusals. Count each route.
2. Measure through the last report. Then run two sets of output buffers
   with two batches in flight, including fill and drain. Split dispatches
   at device limits. Record jobs per dispatch, peak bytes, allocation,
   GPU time, readback and the number of batches in flight.
3. Report median and p95 batch latency and successful meshes per second.
   Charge refusals to the time. Check every live result, report and
   failure against its isolated run, including poisoned and reused buffers.
   Report a plateau only where supported by the measured loads.

### Follow-up on subgroup parallelism

Keep the Nibe [subgroup baseline](boolean_performance.md#subgroup-baseline)
and a portable workgroup control. Gate specialized algorithms on full
32-lane subgroups and the lane layout they require. Use the [subgroup
built-ins](https://www.w3.org/TR/WGSL/#subgroup-builtin-functions).
Mask idle lanes, keep collectives uniform and shuffle only from active
lanes. Check identical live results, witnesses and refusals across paths.

The [original split](boolean_performance.md#dense-face-collection-and-launch-width)
had 136 affected faces with 5–6 corners, 45 with 7–12, three with
13–16 and three with 17–32. Face 571 had 31 corners and 53 children.
Remeasure which rows dominate the current selected boundary before
tuning any thresholds.

- [Diagonal visibility replay](boolean_performance.md#test-a-diagonal-across-one-subgroup)
  took 1.026 ms with inline subgroup tests and 1.421 ms with an exact
  queue across 596 requests. The replay omits concurrent face work,
  emission and repair. Keep uncertain decisions inline.
- [Ballot reservations](boolean_performance.md#reserve-crossing-checks-by-subgroup)
  slowed the complete job despite fewer atomics. Keep individual
  reservations until profiling shows a different contention pattern.

#### Schedule dense faces dynamically

**Rejected for ordinary full-split rings.** The [32-lane trial](boolean_performance.md#assign-dense-cut-rings-to-32-lane-subgroups)
compared fixed assignments, synchronized rounds and dynamic claims.
The dense row still needed serial replay. On complete wide Fast batches
dynamic claims lost 17 of 17 comparisons in each operand order and cost
15.4% and 14.7% more in aggregate. Strict Tint also rejected the
experimental clipping loop because it could not prove subgroup
uniformity. Keep small faces lane-owned.

**Shipped for oversized one-shot faces.** A [specialized subgroup walk](boolean_boundary_selection.md#parallel-clipping)
completed 268 of 420 compact and 94 of 160 wide oversized rows. Other
widths, bridges, exhausted budgets and difficult rows use the portable
search. These are coverage counts. Revisit scheduling only with the
current face distribution, measured queue costs and actual fallback rates.

#### Reduce one-shot recovery latency

**Next profile.** Point and coplanar events already route to complete
Fast. Interior cycles can represent islands or holes supported by the
direct path. A blanket early exit would lose that coverage.

Compare the [production dispatch](../shaders/workgroup/fusion.wesl)
against complete Fast on the same inputs. Measure direct success, early
routing, natural failure and a forced retry after indexing. Include
[repeated cuts](boolean_performance.md#propagate-indexed-corners-through-repeated-direct-calls)
and the overhead of routing on successful calls.

Separate discarded work from rebuilding both sides, linking, checking,
classification and indexing. Reuse immutable cuts and publish only the
final result. Try cooperation on the slowest measured stage with portable
workgroups and full 32-lane subgroups. Check recovered meshes, attributes
and refusals against complete Fast and repeat the [mixed batches](#measure-mixed-batch-latency-and-sustained-throughput).

#### Share one repair table across 32 lanes

**Rejected in replay.** [One, three and eight shared slots](boolean_performance.md#one-repair-index-per-subgroup)
were compared with private tables and incidence masks accessed through
shuffles or scratch. The private word table led both revised runs on
face 571 and on all 12 repairs. These replays included transcript writes
and omitted geometric decisions. No complete-job speedup follows.

One shared index would reduce logical storage across 32 lanes from
128 KiB to 4 KiB for full records, or 8 KiB to 256 bytes for masks.
[Private bytes](#compress-the-repair-index) and workgroup bytes have
different limits. Reconsider sharing only if measured pressure justifies
serializing faces and synchronizing index updates.

#### Reduce triangulation spills

**Tested placement.** The wide [`Graph.left`](../shaders/workgroup/arrangement.wesl)
table occupies 4 KiB per lane in source. A [device table per lane](boolean_performance.md#place-the-full-sign-and-repair-table-in-device-storage)
added 1 MiB per pair at 256 lanes without a clear overall benefit.
Borrowing unused neighbor storage gave mixed results. Keep the private
table. Source size alone cannot establish how much the compiler spills.

**Deferred pending evidence of spills.** Measure compiled registers,
spilled bytes, traffic and occupancy where available. If the table is
the constraint, isolate two alternatives while holding records and
decision order fixed.

- Queue exceptional faces and lend each one a full device table. Try
  one, four and eight slots per pair, costing 4, 16 and 32 KiB wide.
  Drain excess work in bounded rounds with uniform handoffs. Count
  queue costs, peak demand and waits.
- Move the table out of the common ranked walk. Rebuild exceptional rows
  cooperatively from intact cuts in the same dispatch. Compare a shared
  table with staging hot device rows in workgroup memory. Test portable
  workgroups before specializing for full 32-lane subgroups.

Compare no, occasional and forced recovery. Include poisoned and short
scratch, concurrent pairs and repeated calls. Charge extra bindings,
barriers, reserved bytes, traffic and any workgroup storage increase.
Require a measurable improvement under [3.8h](#38h-integration-and-promotion).

#### Reuse workgroup scratch across phases

**Delivered.** [Shared scratch](boolean_dispatch.md#share-workgroup-memory-with-the-caller)
and `compact_link_heads` bring both fused paths below 5.5 KiB at
256 lanes. Rust one-shot enables both. Caller-owned shaders opt in.
These are linked workgroup allocations, excluding caller reservations,
private stack space and device buffers.

| Shader at 256 lanes | Separate arrays with subgroups | Shared, portable | Shared with subgroups |
|---|---:|---:|---:|
| Reusable fused pair | 13,664 B | 5,456 B | 5,504 B |
| One-shot Fast | 13,696 B | 5,488 B | 5,536 B |

Configure `workgroup` with one ordinary scratch word per lane and
1,024 atomic words. Add caller allocations held across the call.
Routing, splitting and verification take turns using the atomic arena.
Release and reinitialize it collectively before each handoff. One-shot
adds 32 bytes for routing. Complete recovery still reserves its device
buffers.

The 4 KiB verifier uses one counter and 1,023 full-width incident heads.
It keeps both key comparisons, bounded work and exhaustive recovery.
[Two packed heads per word](boolean_performance.md#keep-two-incident-heads-per-atomic-word)
saved no additional workgroup space. The sweep also fits at 64, 128
and 256 lanes. Keep the [linked size checks](../tests/wesl_package.rs),
caller prefixes, dirty reuse, a one-word shortfall and repeated calls
at a single uniform call site in the regression suite.
