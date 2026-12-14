# Phase 3.8. Faster direct mesh Booleans

**The goal is to beat CGAL on a single Boolean.** Start with the
[bunny minus teapot comparison](#beating-cgal). Reaching 10 ms is an
intermediate milestone.

**Carry connectivity through the cut.** Split a shared source edge once,
triangulate only the affected faces and keep their neighbors as we go.
Use the resulting seam to classify ordinary crossings. Reserve expensive
arithmetic for decisions whose signs are still unknown.

This is the next [workgroup milestone](../ROADMAP.md#phase-38-faster-direct-mesh-booleans).
The [CGAL comparison and MopMesh replays](boolean_corefinement_study.md)
motivate the design. They cover one real difference. The steps below
are proposed work. CGAL and [Trueform](boolean_trueform_study.md)
are references for design and comparison only. Do not copy, translate
or depend on their code in MopMesh or Nibe.

The [Manifold study](boolean_manifold_study.md) adds an alternative
for ordinary transverse crossings. Test it early. Manifold routines
can be adapted with their [Apache notices](boolean_manifold_study.md#porting-source).
Both schedules use the [3.8 precision decision](boolean_precision.md).

**Choose when to triangulate by measuring one result and all four.**
Manifold led on one prepared difference. Trueform led on all four
with one sparse arrangement. MopMesh [already shares the split](boolean_design.md#check-a-retained-split).
Make it cheaper to construct and keep. A single output might avoid
building much of it. A repeated selection should reuse compatible work.

## Beating CGAL

Measure median wall time for one warm `bunny,teapot,3,x` difference
with zero **extra** cleanup. Report automatic precision repairs.
Run the old no-repair path as a separate control. The
[best CGAL median](boolean_corefinement_study.md#what-cgal-actually-did)
was 3.66 ms with exact predicates and double constructions. Exact
constructions took 3.83 ms in the same release. Closing the gap from
190.41 ms in Fast requires roughly a 52× speedup.

- Rerun both kernels on both recorded CGAL revisions alongside MopMesh
  Fast and Verified with wide rows. Use the same machine and identical
  placed inputs. Repeat with timing order reversed. A win
  requires a reproducibly lower median than the fastest correct CGAL
  configuration. Report close results within run-to-run noise as ties.
- Also [repeat the three-library comparison](boolean_trueform_study.md#one-difference-or-four-results).
  Include Manifold with unique face IDs and Trueform with one and ten
  threads. Report one and four **materialized** outputs and a separate
  run from raw arrays. The CPU rerun gave 1.26 ms for one with Manifold,
  2.11 ms for four with Trueform and 3.83 ms for one with CGAL using
  double constructions. The 52× gap above uses the earlier 3.66 ms
  result. Use matched warmups in the next comparison.
- Keep the [study's timing boundaries](boolean_corefinement_study.md#cost-of-one-difference).
  Start with resident operands. Include CGAL's working copies and
  indexed host result, and MopMesh's fresh planning, submission, indexed
  GPU result and blocking report readback. Include required retries.
  Report preparation and any transfer to a common host format separately.
- Check the intended region and mesh properties independently outside
  timing. A refusal or incorrect solid cannot win. State which policy
  won and on which fixture. Track Verified latency and batch throughput
  separately from Fast single-pair latency.

## What callers keep

- Direct mesh union, intersection, A minus B and B minus A with reusable
  pair data. Keep the existing [XOR convention](mesh_booleans.md).
  No sampled field or device mesh is involved.
- The [3.7 contract](roadmap_boolean_effort.md). Effort chooses work
  and capacity. Independent fragment contacts remain enabled by
  default. Omitting them can produce a wrong region. Report `Linked`
  and `Verified` distinctly. Neither status certifies the final mesh.
- Zero selects [automatic `f32` precision](boolean_precision.md#what-zero-means).
  Resolve near contacts and repair sub-resolution features consistently.
  Positive tolerance requests extra cleanup. Larger early matches still
  need separate permission. Filter uncertainty alone cannot justify motion.
- Ordinary indexed output with source faces, winding, interpolation
  weights and protected attribute seams. The caller chooses
  [validation flags](mesh_validation.md) and whether to prepare a solid.
  Report repairs and the working resolution. Construction never runs
  a final validator.

Keep one workgroup per pair or output per stage. Different pairs may run
concurrently. Record stages into one submission without CPU decisions
between them. One lane can own a small face. Lanes can cooperate on a
dense face inside the same workgroup. Bound every queue, traversal,
scratch range and retry. A failed slot exposes no live output.

### Two execution paths

1. **Single dispatch.** A caller's WESL entry point should be able
   to call a workgroup function on resident prepared operands, then
   consume its indexed output in the same shader. All lanes enter the
   function together. Include candidate traversal through indexing,
   synchronize every storage handoff and publish a uniform outcome.
   Report the required device limits, scratch, binding layout and
   failure behavior. An indirect dispatch or a sequence of passes in
   one submission would still require a separate entry point.
2. **Reusable prepared pair.** Prepare one immutable arrangement and
   classification for a pair of epochs. Select any of the four
   operations later or use several outputs in the same submission.
   Measure retained memory, first construction and incremental
   selection separately. A failed selection must leave the pair usable.

Experiment with fusion during workgroup optimization. There is no
latency prerequisite. Compare one dispatch with independent stage
widths, including compilation cost, occupancy constraints, refusals,
output parity, small batches and the densest supported case. Keep a
portable staged path on devices below the fused binding limits.

## Order of work

The [first measurements](boolean_performance.md) isolate live labels,
partner loads and a sign filter. Splitting still took 122 ms after
the first changes, so we tested 3.8e on the original full arrangement
before changing triangulation. This gives an exact control for the
same requests. A corner index now accelerates Fast links on the
same triangles. Scheduling affected faces together exposed a single
dense split as the next bottleneck. The working resolution policy
and selection experiments remain open.

**Compare two schedules before committing to a layout.** Keep the
full split as a control. In 3.8b prototype selection from directed
crossings and original vertex components. In 3.8c–d assemble and
triangulate just the surviving loops. Test one selection and all four.
Reuse cut events and component evidence wherever the tie rule agrees.
Key any operation-dependent decisions by the operation. Never reuse
an incompatible result across union and difference. If a larger job
needs all sides, compare caching the four region boundaries against
building the complete subdivision once.

Use the operations known at planning time for the first comparison.
When the caller intends to reuse a pair without naming the outputs,
measure one shared sparse subdivision. Keep the one-shot experiment
separate until its total cost justifies a dispatch decision. No new
public tuning knob is needed for this comparison.

Initially restrict this shortcut to Fast and ordinary crossings. Keep
the existing verified path until 3.8g shows how to cover omitted
fragments or prove they cannot change the result. A selected surface
alone cannot establish the independent pair-wide contact verdict.

Establish controls first. Test new links with the old triangles and new
triangulation with the old verifier. This separates an incorrect cut
from an incorrect neighbor. Integrate only after both pass independently.

| Step | Change one thing | Keep as control |
|---|---|---|
| 3.8a | Visit only live fragments | Stock 3.7, forced compact and wide |
| 3.8b | Record adjacency and directed crossings, try early classification | Existing exact feature keys and cuts |
| 3.8c | Construct local links, then try sparse storage | Exhaustive link builder on identical splits |
| 3.8d | Triangulate retained polygons using robust signs | Current arrangement and full contact checks |
| 3.8e | Count remaining signs, then test filters | Exact rational predicates on identical requests |
| 3.8f | Seed patch membership at crossings | Symbolic rays against the rounded split |
| 3.8g | Check geometric contacts independently | Exhaustive verified result |
| 3.8h | Choose the production schedule | Matched complete Rust and WESL runs |

### Who handles a fallback

| Trigger | Recovery in the proposed schedule |
|---|---|
| Declined early weld | The existing masked GPU stages cut the original pair in the same submission. |
| Unsupported path or no admissible triangulation | Mark the face. A later stage in the submission runs the reference arrangement at the same working precision. Recover the whole dependent patch if shared decisions change. |
| Unsupported local link pattern | Route that pair to the exhaustive link builder in a later stage of the same submission. Use the same children. |
| Uncertain predicate | Resolve in the lane using exact arithmetic. Only batch independent requests as an experiment. |
| Missing membership seed | Run a containment query for the component. Route ambiguous or unsupported event graphs to full subdivision in the same submission. |
| Capacity exhausted | Report failure. A larger fixed layout needs a new caller submission. Measure any explicitly scheduled [adaptive retry](boolean_width.md) separately. |

All production recovery uses the same resolution, protections and
contact policy as the original attempt. Rebuild affected dependencies
from immutable inputs. The old no-repair route is a test control only.
Pre-encode the recovery stages. Mask inactive jobs on the GPU. Bound
each automatic retry to one attempt and record the reason. Count the
reserved fallback scratch even when unused. Test reuse of a bounded
per-pair workspace for successive failed faces before claiming any
sparse storage savings. Time a single fallback in a mixed batch and
forced recovery on every face. Compare active data against the same
reference route. Never publish a partially recovered pair.

### 3.8a Baseline and low-risk changes

Start from [the focused driver](../tests/support/seam/batch/corpus/design.rs).
Add reproducible, benchmark-only phase timestamps and counters for
active rows, maximum corners and work per lane, comparisons, fallbacks,
contact tests, retries and live versus reserved bytes. Time ordinary
builds separately from counter instrumentation.

Set the [working-resolution tests](boolean_precision.md#acceptance)
before tuning predicates. Compare automatic repair, the original
no-repair reference and explicit cleanup. Capture the actual change in
membership or connectivity. Include the one-step gap and overlap, both
with and without source protection. Record the effective resolution,
moved donors, rejected edits, unresolved conflicts and retry cost.

First restrict label initialization, clearing, joining and compression to
live slots. Keep the existing offsets and representative IDs. Separately
test loading only positions and keys for a link partner when independent
contacts are disabled. Retain the owner's validity check, seam order,
winding, duplicate detection and failure witnesses. Compare all active
records bit for bit, including after buffer reuse with poisoned padding.

Measure the entire operation against CGAL from the first baseline.
Candidate search and cuts took 3.11 ms. Selection and indexing took 1.92 ms.
Those two stage medians alone sum to more than CGAL's whole difference.
Profile candidate traversal, cut construction, output compaction and
host overhead alongside the three most expensive stages. The 1.55 ms
gap between wall and GPU medians warrants a separate measurement.
Pair those timings per trial and measure a minimal dispatch with the
same planning and readback before treating any cost as fixed.

Reproduce the known-triangle diagnostic only as a cost control. Its
11.77 ms includes collecting, rounding, checking and storing the split.

### 3.8b Prepared adjacency and cut paths

1. Capture the opposite face and local edge for each directed source
   edge alongside [prepared features](prepared_geometry.md). Compare
   a compact optional table against deriving it from the captured
   edge IDs. Validate opposite orientation and reciprocity once.
   Use mesh-local IDs, allocation identity, capture epochs and placement.
   Recapture invalidates every dependent row even if counts match.
   Include preparation cost and storage for one use and repeated cutters.
   [3.7 receives attributes at selection](../src/workgroup/gpu/prepared/boolean.rs)
   and ignores them at zero tolerance. Before any earlier repair, bind
   the required seam protections to the pair or conservatively preserve
   possible discontinuities and defer that edit. Key affected caches by
   protection identity and epoch, precision policy and operation where
   relevant. Never reuse a rejected or incompatible repair.
2. Test conservative whole-solid bounds in the first GPU stage. Expand
   each by the automatic resolution and all additional permitted travel,
   including any early weld radius.
   Only a strict gap after expansion can mask subsequent cutting.
   For disjoint solids return A for A minus B, B for B minus A, both
   boundaries for union and an empty intersection. Honor ordinary
   output ownership, attribute and capacity rules. Test touching boxes
   and sub-tolerance gaps with matching enabled and disabled. Zero
   boundary crossings alone cannot exclude nesting.
3. Retain the [exact intersection stage](intersection_curves.md) as a
   reference. Test unique edge against triangle in both directions.
   Store crossing direction, the source edge, opposing face, incidence
   and a stable event key. Keep every hit on a multiply cut edge.
   Group occurrences by the pair of source feature IDs. Confirm masks
   and rational positions agree before sharing a node. Keep the exact
   construction or a reproducible handle to it. Sort each original
   edge's nodes once, with opposite faces consuming reversed intervals.
   Resolve any precision tie consistently across incident faces, update
   affected intervals and round shared positions once. Interpolation
   remains per face corner.
4. Record the ordered segments on each affected face. Distinguish
   transverse paths with distinct boundary endpoints from interior
   loops, branches, tangencies, shared edges and coplanar overlap.
   A closed spatial seam can still be an open path on each face.
   Preserve the current treatment of point and area contacts.
5. Connect original vertices across uncut edges. Compare one winding
   query per component with signed crossing seeds and propagation.
   Walk ordered intervals and orient seam segments from incident faces.
   Handle regions containing no original vertex. Count surviving sides,
   prefix-sum, emit reverse links in pairs and compare **every** selected
   directed boundary with the reference at matched precision. Route
   unsupported contacts to full subdivision before publishing anything.

Compare captured incidence, path coverage, endpoints, orientation,
precision refusals and attribute origins with the current splitter.
Prove the grouping under face permutation and swapped operands.
Keep [complete early welds](boolean_matching.md) separate from exact
cuts. A rejected proposal restarts from the immutable inputs. Reuse
adjacency after motion only where its validity is established.

### 3.8c Local links and sparse storage

Use the current child triangles first. Resolve each directed side using
its endpoint keys and the smallest applicable neighborhood.

| Side | Source of the reverse link |
|---|---|
| Intact source edge | Original opposite face and its incident child |
| New diagonal inside a source face | Local triangle adjacency |
| Part of a divided source edge | Reversed interval on the opposite source face |

Across operands, pair marked seam segments by canonical endpoint keys.
Keep coincident triangle twins and relative orientation separate from
same-surface neighbors. Check cracks, missing or duplicate reverses,
barrier agreement and crossing order after rounding. An edge match
does not rule out a collision elsewhere.

First compare every live link, twin, barrier and fault with the
[scan](../shaders/workgroup/verify_split.wesl). Exercise deliberately
broken inputs. Fall back to the original builder for unsupported
configurations. A contradicted invariant is a failure, never permission
to skip a check.

Then compare dense rows with a [source-face directory](boolean_trueform_study.md#what-to-take-from-the-design).
Reproduce the 187 changed rows, 1,079 children and 1,963 implicit
originals on the unedited control. Distinguish an unchanged row from
an empty or failed replacement explicitly. An unchanged
face can reference its prepared row. A changed face names a range of
corners, children and links. Count and prefix-sum the live ranges within
the group. Test the cost of extra indirection against the bytes saved
through classification, selection, cleanup and recapture. Keep compact
and wide controls, bounded growth, per-job isolation and unambiguous
source IDs. A dense face must never force partial publication.

### 3.8d Triangulate cut faces

Use the [current arrangement](corefinement.md#construction) both as
an unedited test control and, on the chosen geometry, a fallback at
matched precision. Compare two candidates.
Measure predicate counts and time with exact signs on all three paths.
Keep the earlier filtered prototype separate until 3.8e.

- **Cut paths and ear clipping.** Walk the original boundary and one
  transverse path into two simple polygons. Remove one admissible ear
  at a time, evaluating only necessary signs. Preserve every required
  edge, collinear split vertex and winding. Extend to multiple
  noncrossing paths only after the single-path case agrees. The
  31-corner face in the study has two paths. A single-path shortcut
  misses that face and 29 others.
- **Incremental constrained triangulation.** Insert ordered boundary
  nodes, then interior points and required segments. Recover constraints
  locally. Compare optional legal diagonal flips for triangle quality
  with the existing repair pass. Start without Delaunay flips.
  Adding them requires a bounded exact in-circle predicate for
  projected rational points, an independent oracle and a consistent
  tie rule. Nibe's integer-grid predicate alone does not establish it.

See [Manifold's triangulation discussion](https://github.com/elalish/manifold/wiki/Manifold-Library)
and [CGAL's constrained Delaunay description](https://doc.cgal.org/latest/Triangulation_2/classCGAL_1_1Constrained__Delaunay__triangulation__2.html)
for background. Keep coplanar cells on the shared deterministic
reference path so both operands agree on diagonals. Initially route
closed interior loops, holes, branches, mixed contacts and ambiguous
order to that path too. Retry from intact cut data with a bounded
budget. On exhaustion report a refusal with no live partial geometry.

Add direct three-edge output and a four-edge diagonal choice before
general clipping. For larger loops compare stable order, short
diagonals and triangle quality. Reuse neighboring ear decisions only
where still valid. Include [the failed union](boolean_manifold_study.md#reconstructing-the-answer-first).
The missing ear case needs bounded repair or recovery.

Both candidates decide admissibility on the chosen working geometry.
During construction, **even in Fast**, check each child's orientation
again on the rounded positions. Preserve the existing local diagonal
repair and the selected quality policy. Test an exact ear that inverts
after rounding with no extra cleanup. Try a legal alternative or a
consistent precision repair. Rebuild affected incidence and repeat
required checks. If repair fails, give the reference arrangement one
attempt, then refuse. Never emit an inverted child. Final mesh
validation remains optional.

Start with one lane per small face. For a dense polygon of `n` corners,
compare a single lane against the whole group testing candidate ears
in parallel. Reduce to one admissible ear by stable key, update its
neighbors and repeat for at most `n − 3` removals. Check the last
triangle. If no ear qualifies, flag recovery. Process these polygons
one at a time. Use the layout's fixed round limit and mask finished
work so every lane reaches every barrier. Keep incremental insertion
serial within a face initially. Record the busiest lane, private and shared
storage, predicate counts and time including retries. Independently
check edge coverage, no crossings, no holes, quality, area and attributes.
Allow different legal diagonals when the intended region and seams agree.

### 3.8e Filtered predicates and Nibe

**First remove avoidable decisions.** Of 682 fallbacks in the trial
filter, [614 were exact zeros](boolean_corefinement_study.md#two-independent-replays).
More precision alone cannot prove collinearity from a small determinant.
At most 68 of those calls could have been resolved by proving a nonzero
sign. Repeat the count on the decisions actually requested in 3.8d.

Separately test a bounded integer representation in the shared pair
frame. [Wider integer coordinates](boolean_trueform_study.md#what-to-take-from-the-design)
did not eliminate differences at stored precision. Measure input
conversion, overflow, sign cost, construction and output rounding
separately. Compare displacements with the rational reference. Reject
any conversion that cannot meet the working resolution. A change in
geometry is a different test from a faster sign on identical geometry.

1. For three corners on one original triangle, prove zero if their
   exact barycentric support masks omit a common source vertex. This
   catches the shared-edge case. Require valid masks from the same
   exact construction. A failed mask test proves nothing. Include all
   eight other exact zeros in the fallback tests. Do not infer the
   orientation of a stored child or a moved seam this way.
2. Test [adaptive signs](https://www.cs.cmu.edu/~quake/robust.html)
   with a conservative `f32` error interval. Cover input conversion,
   rational construction, projection, subtraction, products and addition.
   A positive lower bound or negative upper bound decides the sign.
   If zero remains possible, escalate. Keep an explicit unresolved
   state distinct from exact zero.
3. Send unresolved requests directly to the existing
   [exact homogeneous turn](../shaders/workgroup/rational.wesl)
   in the same lane. Count remaining nonzero cases and the time they
   cost on the slowest lanes. If removing that work would barely affect
   latency or throughput, stop here before adding float helpers to Nibe.
4. Otherwise compare an intermediate wide filter with direct integer
   fallback on identical requests. Include conversion, divergence,
   registers and spills. Test a compact queue only for independent
   signs within one cooperative ear round, with a single bounded drain
   before choosing the ear. Include barriers and queue cost. Resolve
   dependent requests inline. Compare all paths with an independent CPU
   rational oracle. Keep exact fallback at every effort and explicitly
   refuse unsupported exact ranges.

#### How to evaluate f48 and higher precision

Here `f48` is a research target of roughly 48 significant binary digits.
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
Select exact-only WESL at pipeline creation by default. Enable a filter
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

For the shared schedule classify once, keep side labels and source
orientation, then compact each requested output with its own winding,
indices and corner donors. Compare the first result, next three and
total against four independent runs and the early selection experiment.
Invalidate dependent labels on motion or incompatible tie rules.
Check direct and shared results at the same policy, including cut-only
patches with no surviving source vertex.

Join live fragments across non-barrier edges. At a transverse seam
test each third vertex against both opposite incident triangles with
exact signs on the stored positions. Seed patch membership only where
both tests agree strictly. Check consistency around the seam. In Fast
these seeds can still select the wrong region if an unexpected contact
went undetected. Test nearly tangent crossings against the ray control.
Use [symbolic membership](classification.md#how-it-works) on the
opposite rounded split for unseeded patches and nested shells. Retain
coincident twins for aligned and opposed patches. Route ambiguous
or non-transverse seeds to rays and refuse contradictory evidence.
A traversal of the original BVH must conservatively
cover the rounded split, including motion, before it can prune queries.

Compare the partition and side of every active piece against the ray
control on identical splits. Check all four selections, orientation
reversal, attribute origins and empty outputs. The baseline cast only
eight rays on the motivating case. Retain this optimization only if
the benefit covers discovery and propagation.

### 3.8g Independent contact verification

With local links available, isolate the remaining cost of detecting
unintended contacts on the stored geometry. Keep the verified default
as a first-class workload. On the wide fixture the old combined
link and contact stage alone took 97.86 ms.

Compare the exhaustive scan, [adaptive BVH](boolean_adaptive.md) and
[proved source reuse](boolean_effort.md#can-we-inherit-unchanged-contacts)
on the same splits. Reuse a prior contact verdict only for unchanged
geometry and incidence from the same immutable certified source.
Test changed against changed, changed against unchanged, and across
operands. Include distant faces that become candidates after motion
or rounding. A seam neighborhood alone is insufficient. Preserve
the checks needed for cracks and shared vertices even in Fast.

Match the exhaustive reference on adversarial contacts, refusals and
witnesses. Include proof and traversal costs. A missed contact blocks
promotion. Do not charge final validation to either construction path.

### 3.8h Integration and promotion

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
| Does it preserve caller choices? | Automatic precision at zero, larger cleanup, permitted and declined early welds, explicit checks, stale epochs and reuse of a failed slot. Change seam protections on the same pair, including at zero. |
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

Ship a change only where the complete workload improves reproducibly
without hiding a regression in verified work, memory, batching or
fidelity. Keep the cheaper schedule elsewhere. Update Rust planning,
WESL functions and bindings, report decoders, scratch sizing, examples
and independent consumers together. Update the Rust tolerance docs
when the runtime behavior changes. Keep a benchmark reference without
a second compatibility API. Record negative results, the chosen
schedule and remaining bottleneck for [Checkpoint B](refactor_plan.md#checkpoint-b-choose-the-first-device-workload).
Repeat the [single-pair comparison](#beating-cgal) on the production
path. If CGAL remains faster, report the gap and the next measured
bottleneck. A throughput win counts separately.
