# Phase 3.7. Boolean effort, geometric tolerance and optional validation

**A Boolean returns an ordinary indexed triangle mesh.** The caller
chooses how much effort to spend building it and how much additional
cleanup to request. Construction ends once the indexed result is complete.
The caller alone decides whether, when and what to validate.

[Phase 3.7 is complete on Metal](../ROADMAP.md#phase-37-boolean-effort-and-optional-validation).
Steps a–e produced the [initial measurements](boolean_effort.md).
Step f replaced the first implementation with [indexed mesh
construction](mesh_booleans.md). It removed preview mode and automatic
final validation in Rust and WESL without compatibility wrappers.
Step g added [composable mesh checks](mesh_validation.md). Steps h–j
produced the [design measurements](boolean_design.md). The sections
below record the design and acceptance criteria.

The [3.8 precision decision](boolean_precision.md) supersedes the
zero-motion rule in this historical plan. Automatic `f32` repair is
permitted at every effort level, including at zero extra tolerance.

## Caller experience

From an intersection plan and immutable prepared operands, record
[these passes](mesh_booleans.md) in order.

```rust,ignore
let split = cuts.corefine_with_options(source_capacity, BooleanOptions {
    effort: 0.5,
    tolerance: 0.0,
    ..Default::default()
})?;
let pair = split.classify()?;
cuts.encode(&mut encoder);
split.encode(&mut encoder);
pair.encode(&mut encoder);
let mesh = pair.construct(BooleanOp::Difference, output_capacity)?.encode(&mut encoder);

// Optional. These checks gate each slot on its construction report.
let pass = mesh.validate(
    Checks::MANIFOLD | Checks::CLOSED | Checks::SELF_INTERSECTION
)?;
pass.encode(&mut encoder);

// Only a consumer requiring a certified solid needs this separate call.
let solid = mesh.prepare_geometry()?.validate_solid()?.encode(&mut encoder);
```

Here `?` handles setup errors. GPU work returns per-slot reports.
Check construction status before reading any mesh. A refusal has no
live data. A failed property is a diagnostic on the returned mesh.
A renderer can consume positions, triangle indices and provenance
on success. A tool can inspect a seam, request more checks later,
or retry with more effort if a particular check fails. The caller
decides whether to keep the original mesh. Validating it never repairs
it, spends a motion budget or starts a retry.

Use direct mesh Booleans on two prepared, immutable input solids in the
same frame. Use one policy per dispatch. Share one workgroup per
pair per subdivision stage across operations. Use one per output
mesh per validation stage, including each XOR slot, and one per pair
for the joint XOR decision. Use
[`metal_strict_math`](numerical_contract.md) with fast math disabled.
GPU consumers must be able to request and read the same checks as
Rust consumers without an intervening host readback.

## What should a good f32 Boolean deliver?

Even if the input positions are exactly representable in `f32`, the
intersection of an edge and a triangle may fall between representable
points. Exact predicates can tell us which edges cross. Storing the
result still requires a rounding decision. If two distinct intersections
round to the same point, additional digits in the intermediate calculation
alone cannot keep them distinct in the output.

Evaluate the stored mesh on four separate questions.

| Property | What to check |
|---|---|
| Topology | Boundaries, manifold edges and vertex fans, consistent winding, component count and genus |
| Geometric validity | Nonzero area, orientation, no unintended contact or self-intersection, correct solid nesting |
| Fidelity | Does the mesh enclose the intended Boolean region within the requested error? Which thin features, gaps or components changed? |
| Numerical quality | Shortest edge, shortest altitude relative to longest edge, bad triangle count and suitability for the next operation |

A watertight mesh can enclose the wrong region. A skinny triangle can
belong to a perfectly embedded surface. A mesh that looks fine on screen
can still be a poor operand for a second cut. Report these separately.

## 3.7f. Construction

### Choose effort before splitting

Use one effort control with optional overrides for split storage and
contact verification. The normalized range from 0 to 1 selects three
discrete construction policies. A setting of 0.5 selects a work
budget. It promises neither half the runtime nor a 50% chance of success.
Inspect `policy()` for effective settings, refinement reports for
refusals and `SplitLayout` for storage strides. Callers track retries.

Use compact rows below 0.75 and wide rows from 0.75 upward unless
the caller explicitly specifies a layout. Below 0.25 the caller opts
into skipping independent fragment contact tests. At 0.25 and above,
including the 0.5 default, verify contacts. Keep diagonal repair,
positive stored orientation and one round of short-edge cleanup at
positive tolerance in all three policies. Reject nonfinite settings,
effort outside [0, 1] and negative tolerance. Higher effort increases
the allowed work. It may find defects that prevent returning a mesh.
For strict intermediate quality use the lower-level `corefine` API.
Override layout and contact policy on `BooleanOptions`. Keep the
construction report alongside the mesh. A refinement reports `Linked`
when independent contacts were skipped and `Verified` on a checked split.
Require deterministic live geometry for identical inputs and settings.

**Fast construction can return the wrong Boolean region even if every
mesh check passes.** Make skipped contact tests an explicit choice.
Retain verified construction by default. Only the caller can decide
whether that risk is appropriate.

The design experiments considered these alternatives. The public
controls are [documented separately](mesh_booleans.md#choose-construction-work).

| Control | Less work | Additional work considered |
|---|---|---|
| Triangulation | First usable split as an experimental control | Local diagonal repair, then bounded alternative triangulations |
| Fragment contacts | Build required links and skip independent contact tests | Check changed and cross-operand pairs, reuse proved contacts or scan exhaustively |
| Intermediate triangle quality | Accept thin children with supported coordinates and positive stored orientation | Spend more work improving their shape before selection |
| Split capacity | Compact rows | Selective wider splitting within the caller's memory budget |
| Seam cleanup | Leave the selected seam alone | Collapse short edges or simplify under explicit motion and feature constraints |
| Recovery | One attempt | Retry specific construction failures from immutable inputs within a stated budget |

Keep diagonal repair in the first fast policy. Omitting it lost
[11 of 51 original meshes](boolean_effort.md#reliability-at-each-shortcut)
even before final checks. Test proved contact reuse against exhaustive
scans at the same assurance level. A proof that saves a repeated
test costs no correctness. Spending extra time rejecting skinny
intermediate triangles can reduce the number of usable results.

Pass effort and tolerance to the planner **before** choosing the
splitter and verifier. Reuse a subdivision and classification for
union, intersection and both differences where possible. If an edit
depends on the selection, keep it local to that output and account
for any lost reuse. Respect explicit [storage limits](boolean_width.md)
and report any [traversal choice](boolean_adaptive.md). A retry inside
construction can respond to a failed split. Only a caller can retry
in response to a final validation report.

### Required construction work

The [fragment verifier](../shaders/workgroup/verify_split.wesl)
constructs directed neighbors and coincident twins as well as testing
for unwanted contacts. The [classifier](classification.md) needs
those links and consistent cut barriers at every effort setting.

| Work | Fast trial | Verified with reuse | Exhaustive reference |
|---|---|---|---|
| Discover intersections and construct cuts | Keep | Keep | Keep |
| Keys, edge directions, links, twins, crossing order and classification | Keep | Keep | Keep |
| Independent post-split tests on unchanged faces of one certified input | Skip | Reuse if proved, otherwise check | Check |
| Independent post-split tests involving a changed face or opposite operands | Skip | Check | Check |
| Final output validation | Caller only | Caller only | Caller only |

Retain finite-coordinate and arithmetic-range guards, buffer bounds,
index and count checks, epochs, complete writes and work limits. Refuse
collapsed or reversed children, ambiguous classification and unresolved
required links. A collapsed child loses its side and a reversal swaps
inside and outside for the classifier. Never silently drop a triangle.

A successful construction exposes a complete indexed mesh and its
attribute donors. An empty Boolean is a success distinct from a refusal.
Expose no partial or stale rows. For XOR, establish completeness of
both slots together, including an empty second slot. Defer building
output connectivity until a consumer or requested check needs it.
A complete mesh may still have holes, self-intersections or poor triangles.

### Tolerance and representability

In 3.7, zero skipped all optional motion passes. At positive tolerance
the caller could request an extra seam edit in mesh units. Track donor
travel and the edits that actually ran. In [3.8](boolean_precision.md)
the baseline itself permits numerical repair, including a topology
change at the working resolution.

Compare the unedited 3.7 control and one explicit short-edge limit on a known seam.
Use a scaled or translated copy to check behavior below the local
`f32` spacing. [`CleanupReport::below_spacing`](boolean_cleanup.md)
counts vertices that cannot move within a positive short-edge limit.

`BooleanOptions::tolerance` applies to one round of selected seam cleanup.
[Early matching](boolean_matching.md) requires a separate, explicit
motion permission. The two limits cannot be treated as one global bound.
Preserve protected creases, material groups,
UV seams, normal discontinuities, corner donors and cavity winding.
Charge cumulative motion against immutable originals, even across
rounds. This 3.7 experiment excluded deliberate gap bridging and
feature removal. A distance budget alone cannot tell a
decorative groove from a functional through-hole.

Check displacement at donors and reuse the existing two-way distance
test for the cleanup fixture.
A vertex travel cap alone does not generally bound a new triangle's
interior or the surface removed by a collapse. Label estimates as such.
Only advertise a surface error guarantee when the entire affected
surface has a conservative bound. Report fidelity separately from a
solid certificate.

## 3.7g. Mesh validation

Use [`mesh.validate(checks)`](mesh_validation.md) on Boolean results or
on indexed buffers supplied through `Runtime::indexed_mesh`, including
indexed exports from extraction and remeshing. The flags
combine with bitwise OR. Omit all final validation passes and scratch
unless requested. An empty mask requests no checks. A subsequent
request can inspect the same unchanged buffers.

| Flag | Pass condition |
|---|---|
| `Checks::MANIFOLD` | Distinct simplicial faces, one or two faces per edge and a single nonempty fan per vertex. Boundary fans are allowed. |
| `Checks::CLOSED` | Every edge has exactly two incident faces. A pinched vertex can still fail `MANIFOLD`. |
| `Checks::NONDEGENERATE` | Every stored triangle has nonzero area. |
| `Checks::SELF_INTERSECTION` | No pair contacts beyond its shared topological feature. Include coplanar overlaps between adjacent faces. |
| `Checks::WINDING` | The two incident faces at each interior edge traverse it in opposite directions. Open boundaries are allowed. |
| `Checks::ORIENTATION` | All shells face the correct way for the enclosed volume, including cavities. Requires contact and topology work. |
| `Checks::QUALITY` | Triangles meet the library triangle frame thresholds. Report minimum edge length and altitude relative to longest edge. |

Use index identity throughout. Coincident vertices with different IDs
remain distinct. Duplicate faces violate the simplicial manifold rule
and overlap. Repeated indices fail the manifold and area checks.
For `NONDEGENERATE` use exact collinearity on the stored coordinates
where supported. Use the [default triangle frame](../shaders/workgroup/triangle.wesl)
for `QUALITY`, including the 1/4096 relative altitude cutoff. The flag
API uses documented default work budgets.

Define the same flag bits and per-mesh report layout in Rust and WESL.
Each property has four outcomes. A completed test can **pass** or
**fail**. An inconclusive test is **unresolved**. Everything the caller
left out is **unrequested**. Record the first witness and relevant face,
edge or vertex IDs where available. Preserve counts, reasons and the
mesh generation. A failed check leaves the mesh available for inspection.

Keep local winding useful on open surfaces. A consistently wound disk
passes `MANIFOLD` and `WINDING`, fails `CLOSED` and leaves `ORIENTATION`
unresolved. The latter requires a [closed, consistently wound, embedded
manifold](solid_queries.md#which-way-should-each-face-point). One open
component blocks that verdict for the whole mesh. A reversed cavity
can pass `WINDING` and fail `ORIENTATION`. Compare [Open3D's boundary
options](https://www.open3d.org/docs/latest/tutorial/geometry/mesh.html)
and [CGAL's orientation of closed shells](https://doc.cgal.org/latest/PMP_Mesh_repair/).

For a complete empty result with zero vertices and faces, report
`Empty` separately. Requested structural, winding, nondegeneracy and
self-intersection checks pass with zero elements. Orientation and
quality are unresolved for lack of a surface. Return no invented minima.
An explicit preparation can certify emptiness for [operations that
accept empty operands](../shaders/workgroup/pair.wesl).

Plan only the requested checks and their prerequisites. Share incidence,
capture and BVH work where useful. Distinguish prerequisite work from
the requested verdicts. A topology-only request must avoid geometric
contact and orientation passes. Check buffer and index safety before
dereferencing imported data. Unsupported predicate ranges, unavailable
prerequisites, skipped faces and exhausted budgets cannot count as a
pass. Run independent checks even when another property fails.

Test each flag alone, selected combinations, the empty mask and repeated
calls. Two shells sharing just one vertex ID fail `MANIFOLD` even with
every edge closed. Adjacent overlap fails `SELF_INTERSECTION`. A bad
index blocks dependent checks before any unsafe read. A skinny embedded
triangle can pass `NONDEGENERATE` and fail `QUALITY`. Compare with
the [independent audit](boolean_slivers.md#what-we-can-conclude).
In particular, a quality failure must not masquerade as a collision.
If a [contact predicate](triangle_contact.md) cannot handle a triangle,
report that limitation.

### Explicit solid certification

`mesh.prepare_geometry()?.validate_solid()` borrows the mesh and requires all seven properties,
including quality, plus successful [capture](solid_queries.md) for
nonempty inputs. A subsequent cut needs a usable triangle frame for
each operand face, so a sliver can prevent preparation even on a
geometrically valid surface. On failure only the diagnostic is usable. Start with
fresh checks. Any later reuse needs explicit evidence from the caller
for the same buffers, generation, coverage and policy. Run missing checks.
Require positive evidence for every required property before granting
a solid handle. An edit, replacement or recapture invalidates stale
evidence. A partial mask or a construction success cannot grant a
certificate. Preserve the empty-result rules for solid consumers.

A solid certificate describes the stored mesh. Keep a separate record
of the construction checks that actually ran. Even full validation of
the output cannot retroactively establish that every fragment was
classified correctly.

## 3.7h. Deferred fragment checks

[The retained split experiment](boolean_design.md#check-a-retained-split)
supports a later request for skipped **construction** checks on unchanged
data. Rebuilding remains the public way to request stronger evidence.
The ordinary mesh stays usable without retaining the entire subdivision.
Keep retention in the benchmark until equivalence and cost are known.
Its report informs the caller's decision to accept or reconstruct.

1. Compare immediate verification, retaining the split and checking it
   later, and reconstructing from the same prepared operands.
2. Establish whether the omitted contact tests only veto a result.
   Compare links, labels, selection, positions, provenance and weights
   against immediate verification. Invalidate deferred evidence on an
   epoch or allocation mismatch. Test known collisions and work limits.
3. On late failure, report the operation failure to the caller. Preserve
   the original mesh for diagnosis. Never upgrade the operation based on
   output checks alone. Require reconstruction if equivalence fails.
4. Measure latency to first mesh, time through every requested check,
   retained bytes and cost when the caller never asks for verification.
   Include one selection and four selections sharing one split.

For [repeated cuts](repeated_booleans.md), require explicit preparation
or reuse of a current certificate. Leave chains on unchecked operands
experimental until the next cut's preconditions,
restart from a certified state and error accumulation are understood.
A final check cannot recover geometry lost earlier in the chain.

## 3.7i. Boolean fidelity

The [cavity controls](boolean_design.md#check-the-intended-region)
subtract a small enclosed solid from a larger one. Returning the larger
solid unchanged could pass every mesh check while losing the cavity.
This test needs the operands and operation. A generic mesh validator
cannot answer it.

Try a GPU volume identity such as `V(A) = V(A − B) + V(A ∩ B)`
and a few independent inside/outside probes on the cavity fixture.
Include a misplaced component with the correct volume. Account for
obtaining extra selections, rounding and reduction error. Report
near-surface disagreements and unresolved probes separately. Shared
classification errors can survive a volume identity. Label sampled
evidence explicitly and keep it separate from solid certification.

## 3.7j. Integration and focused benchmarks

See [timings and reproduction](boolean_design.md) and the [Rust and WESL
examples](mesh_validation.md). Show construction alone,
the three-flag example above, explicit solid preparation and a
caller-controlled retry. Test the reported policy, mesh lifetime,
attribute transfer, failure isolation in a batch and all selections.
For XOR require both slots to finish. An empty second slot is valid.
A failed or unresolved required check on either nonempty slot prevents
the pair from satisfying the caller's request.

Check exports and consumers for leftover `preview`, `preview_ready`,
`select` with automatic checks, their cleanup variants and the
Boolean-specific candidate and validation types. Replace the preview
shader example. Keep the historical CSV mode names only for interpreting
experiments. The original reproduction commands apply to `3a31568`.

Use short paired benchmarks as each design decision arises. Reuse
a simple box pair, a representative real cut and a known sliver.
Run the same prepared inputs on each side of a comparison.

| Design question | Focused comparison |
|---|---|
| What should the fast setting do? | Keep repair, toggle independent fragment contacts and compare time to mesh and actual output. |
| Does selecting checks save work? | Compare construction alone, topology only, the three-flag mask and explicit solid preparation. Inspect dispatches and scratch allocations. |
| Is retaining a split worthwhile? | On one shared pair, compare time and retained bytes with immediate verification and a fresh reconstruction. |
| When does tolerance help? | Use the seam fixture to compare one permitted cleanup with the original unedited control at the same effort. |

Record the timing, storage, individual check outcomes and any
refusal or retry that affects the choice. Keep the independent audit
outside the timer. Reuse the existing corpus results below for context.
Finish when the controls work end to end and the examples show the
cost of the choices a caller can make.

## Evidence from 3.7a–e

These are measurements of the first implementation. They inform the
next experiments. Its public API is scheduled for replacement.

### Construction and checking costs

On the same **91** compact A minus B results from 134 placements,
the fast experiment kept diagonal repair and deferred triangle quality.
It skipped independent fragment contact tests. All four timings below
include construction from prepared operands on an M1 Max.

| Fragment contacts | Stop after indexing | Also run output checks |
|---|---:|---:|
| Full | 132.0 ms | 172.2 ms |
| Omitted | 81.4 ms | 119.7 ms |

To reproduce, join [results](boolean_effort.csv) and
[timings](boolean_effort_times.csv) on models, extent, axis and mode.
Take median wall time over the common `Indexed` placements of `thin`
and `lean`, using `preview` and respectively `checked` or `diagnostic`.
The [published 51-job comparison](boolean_effort.md#where-the-time-goes)
uses a different population. These are separate end-to-end runs.
The diagnostic route withheld certification. The two constructions
matched on link and mesh digests and on all 66 output check successes.
This does not establish equivalence for other inputs.

### What to carry forward

- **3.7a.** [Isolated trials](boolean_effort.md#reliability-at-each-shortcut)
  measured skipping contact tests, retaining thin children, removing
  greedy repair and widening storage. Keep the compact exhaustive run
  as a benchmark control.
- **3.7b.** The [independent audit](boolean_slivers.md) distinguished
  geometric validity from numerical quality across four selections.
  All 91 compact differences passed its embedding tests on the supported
  grid. Near-surface probes sometimes disagreed even for the reference.
- **3.7c.** [Proved contact reuse](boolean_effort.md#can-we-inherit-unchanged-contacts)
  saved 8.3% across 17 mixed batches. Require proof of source identity
  and unchanged geometry. Fall back to the ordinary test if proof fails.
- **3.7d.** [Seam cleanup](boolean_effort.md#what-does-a-distance-budget-buy)
  raised the count passing solid checks from 74 to 92 of 112 wide meshes
  at a short-edge limit of 1/256 for extent 3. That value was tuned on
  this corpus. No early matching proposal qualified in 3,216 real trials.
  Keep [partial welding](boolean_shared.md), [boundary growth](boolean_boundary.md),
  [zippering](boolean_whole.md) and [retriangulation](boolean_retile.md)
  experimental until they improve the measured tradeoff.
- **3.7e.** The [first implementation](boolean_effort.md#production-combinations)
  demonstrated that indexed geometry can be consumed before solid checks
  and that later validation can reuse the buffers. Use those fixtures
  to check the new Rust and WESL paths.
