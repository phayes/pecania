# Precision for direct mesh Booleans

**Decision, 13 December 2026.** MopMesh constructs GPU meshes at
`f32` precision. Starting with [Phase 3.8](roadmap_boolean_corefinement.md),
ordinary construction may resolve near contacts and repair features
at that precision even when `BooleanOptions::tolerance` is zero.
We retire the zero-motion guarantee. We will keep an exact reference
for comparison, with no separate public exact-output mode.

This is the design decision. [The shipped 3.7 path](mesh_booleans.md#choose-construction-work)
still skips its optional short-edge pass at zero and can refuse a cut
that rounds badly. The automatic repair described here is planned work.
Historical zero-motion measurements describe those earlier implementations.

## What zero means

| Setting | What the caller can expect in 3.8 |
|---|---|
| `tolerance = 0` (default) | Automatic repair at the working precision. A nearly coincident pair of points can share one position, a tiny seam can collapse, and a gap or sliver indistinguishable at that scale can disappear. |
| Positive `tolerance` | Also request the specified cleanup in mesh units. A value below the working resolution cannot force finer geometry. Larger edits use the caller's limit and their existing attribute checks. |
| `match_seams` | The separately requested early matching strategy retains its own travel limit. An automatic numerical repair does not turn on the whole-boundary matcher. |
| `effort` and contact policy | Choose work, storage and independent fragment contact tests. Changing effort gives no extra geometric allowance. |
| `mesh.validate(checks)` | Check the stored result on request. A valid solid can differ from the intended region. The validator never edits it. |

The allowance covers local ambiguity in representing a cut. It can
change connectivity. Preserve material boundaries, protected creases,
UV seams, distinct corner data and cavity orientation. Keep prepared
inputs immutable. Avoid modifying unrelated features. A well-resolved
gap, bore or wall still matters. Neither a cleanup length nor the
working resolution bounds the error of the whole solid or a chain
of operations.

An early repair needs the seam protections **before** it edits either
operand. In [3.7](../src/workgroup/gpu/prepared/boolean.rs), attribute
data first arrives at selection, and only positive tolerance uses it.
For 3.8 either bind protection data with the pair, or preserve all
potential discontinuities and defer the edit until the data arrives.
This applies at zero too. If the constraints conflict, keep the feature
or refuse. Do not let a cached repair bypass a new protection set.

For example, [two boxes separated by one representable step](boolean_manifold_study.md#one-step-between-boxes)
can produce one connected solid or two. Both results pass the same
manifold and self-intersection checks. If a feature must survive, give
it room above the working resolution, use a suitable coordinate frame
and test its membership or clearance directly.

## How to choose the working resolution

The decision to allow repair is settled. The numerical formula and
where to apply it need measurements. Do not publish a magic epsilon.

1. Establish one deterministic rule for the pair in its shared frame.
   Account for local `f32` spacing of inputs and stored outputs, the
   scale of the affected geometry and any grid conversion. Compare a
   scale-relative threshold with a local spacing rule. Include small
   objects next to large ones, translations, powers of two and tiny
   features near the origin. A distant vertex should not authorize
   arbitrary edits to a small cutter.
2. Classify each contact consistently across its incident faces.
   Distinguish a numerical tie from an unresolved predicate. Resolve
   ties once using stable feature identities. Bound motion from the
   original donors through all retries. Record the effective resolution,
   repairs and observed travel separately from the caller's settings.
   Compare the same event under operand reversal and input permutations.
3. Keep robust ordering, incidence, orientation and range checks.
   Exact predicates can decide a sign on the chosen geometry. They do
   not require preserving every exact construction in the output.
   Use a bounded filter or exact fallback for an uncertain sign. Do
   not turn an unproved estimate into a tie. Rebuild affected bounds,
   links and labels after motion. Invalidate any contact verdict that
   depended on the old positions or incidence.
4. Try legal diagonals, consistent snapping and local retriangulation
   within that resolution. Check the actual stored children and the
   selected contact policy. If construction cannot finish safely under
   that policy, retry from intact data under **the same** resolution,
   protection and contact rules or refuse the slot. The original
   no-repair run is a test control only. Keep the
   reported `Linked` and `Verified` distinction. Independent contact
   checks stay enabled by default. Final validation stays caller-owned.

## Why this choice

- [Manifold](boolean_manifold_study.md) uses a scale-dependent tolerance,
  operation-dependent tie breaking and local cleanup. Protecting source
  face IDs cost little on the measured difference.
- [Trueform](boolean_trueform_study.md) separates integer decisions,
  optional input alignment and graph repair. On our pair its default
  differed from nearest rounding at 16 of 223 new points. No coordinate
  differed by more than one representable step. It preserved both
  one-step box gaps by default.
- [CGAL](boolean_corefinement_study.md) separates exact predicates
  from constructions. Its exact construction variant gives us a
  reference before conversion to the output format.

These choices differ. What transfers is the separation between finite
geometric resolution and consistent decisions. MopMesh does not inherit
a shared tolerance constant or identical tie behavior from these systems.

## Acceptance

Use strict Metal math with fast math off. Test separated, touching,
coincident and slightly overlapping boxes on both sides of the chosen
threshold, plus a thin bore, protected seam and repeated cuts. Require
consistent outcomes across scheduling and reproducible diagnostics.
Compare region probes, component changes, displaced donors, topology
and contacts independently. Include the [misplaced cavity](boolean_design.md#check-the-intended-region)
and the [union with crossing triangles](boolean_manifold_study.md#reconstructing-the-answer-first).
A self-intersection, crack or wrong region outside the allowed change
is a failed benchmark. Count refusals and recovery costs. Keep the
no-repair reference available in tests to measure what the policy buys.

This policy applies to direct mesh Boolean construction. It leaves
standalone intersection and validation queries, remeshing constraints,
SDF blend widths and morphological closing radii unchanged.
