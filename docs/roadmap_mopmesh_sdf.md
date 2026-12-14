# Phase 3.6. Prepared geometry, direct mesh Booleans and signed distance fields

**BLUF.** Phase 3.6 delivers [direct mesh Booleans](mesh_booleans.md). Prepare each
solid once, cut the original triangles along shared intersections and
select the surfaces to keep. Preserve untouched geometry and source
attributes. Use that baseline to [test how much work controlled geometric
drift can save](#tolerance-aware-direct-booleans). Test that the published
mesh survives another cut. SDF extraction, blending and optional
closing have separate controls.
[Delivery and acceptance](#phase-36-delivery-and-acceptance)
follow 3.5c and precede [Checkpoint B](refactor_plan.md#checkpoint-b-choose-the-first-device-workload).

This page records Phase 3.6. For current caller choices see
[Phase 3.7](roadmap_boolean_effort.md). The next direct Boolean work
is [Phase 3.8](roadmap_boolean_corefinement.md). The
[automatic precision policy](boolean_precision.md) supersedes the
exact-output goal for Booleans. The redesign leaves
the field extraction and blending path independent.

## Scope and rationale

The [roadmap](../ROADMAP.md#phase-36-prepared-geometry-direct-mesh-booleans-and-sdfs)
tracks delivery. This design uses the workgroup tier. Each input can stay
immutable and each output has one topology writer. The two paths share
indexed mesh construction and validation. The field path accepts analytic
functions, caller-supplied grids or pointwise signed distance from a
[prepared solid](prepared_geometry.md#on-demand-signed-distance).
Only the last input needs mesh preparation. Persistent mesh-to-SDF
baking remains unscheduled.

```mermaid
flowchart TD
    P[3.5c reference surface] --> Q[3.6a prepared geometry]
    Q --> I[3.6b classify and construct intersections]
    I --> D[3.6c shared curves and corefinement]
    D --> R[3.6d classify regions and select fragments]
    R --> M[Build and validate output mesh]
    I --> T[3.6d experiment with adaptive cuts]
    T --> M
    Q -. optional signed distance queries .-> B[3.6f field composition]
    A[Analytic shapes or caller grids] --> E[3.6e surface extraction]
    A --> B
    B --> E
    B --> C[3.6g optional closing]
    A --> C
    C --> E
    E --> M
    M --> H[3.6h validate and benchmark]
    H -. next cut .-> Q
    H --> V[3.6i optimize Boolean verification in one workgroup]
```

## Sampled field interoperability contract

For analytic and prepared inputs, request values at the points the
extractor needs. For caller-owned 3D samples, specify
dimensions, origin, sampling convention, spacing, units, sign (negative
inside), valid domain, padding, offset, stride and source generation.
Check finite values, clipping and resource limits before publication.
Dense f32 input costs four bytes per sample before scratch and output.
Nibe supplies scalar field operators. MOPMesh owns extraction and
validation. Keep analytic and supplied-grid extraction usable on their own.

## Phase 3.6 delivery and acceptance

Exercise the same direct cut from a Rust application and a downstream
WESL shader with caller-owned buffers. Prepare a fixed mesh, try several
cutters and transfer corner UVs with a custom policy. Separately, blend
two analytic spheres and change the resolution. Keep data on the GPU
with optional diagnostic readback. Before implementation, fix
the supported coordinate range, numerical tolerances and error metrics
for each fixture. Report sampling error separately from arithmetic error.

### 3.6a. Prepare once and query repeatedly

Follow the [prepared geometry plan](prepared_geometry.md). Start from a
captured surface and request only the data each operation uses. Projection
and ray queries can operate on open meshes. Solid diagnostics support
containment and signed distance. Mesh Booleans reuse the spatial queries
and containment rules. They retain their own intersection and coplanar
classification logic.

**Pass when** the [3.6a acceptance checks](prepared_geometry.md#acceptance-checks)
pass for both Rust and application-owned WESL, including stale data,
failure isolation and a measured comparison with the scan.

### 3.6b. Robust intersection predicates and constructions

[The WESL implementation](cut_constructions.md) defines the numerical
contract before building curves. A predicate decides
whether features cross or touch. A construction identifies the shared
point and lets us order it along an edge. Both must stay consistent
across the two operands. [CGAL's kernel guidance](https://doc.cgal.org/6.2/PMP_Boolean_operations/index.html)
explains how rounding alone can introduce self-intersections even with
correct connectivity.

1. Define the coordinate range, common frame, supported transformations
   and error bounds under the [32-bit policy](../ROADMAP.md#initial-release-numeric-representation).
   Compare WESL decisions with an independent CPU reference using exact
   arithmetic on small fixtures. Test permutations, reversed edges,
   shared vertices, tangencies, coplanar intervals and near-parallel planes.
2. Keep the defining features of a cut, such as a source edge and
   opposing face, until identity and order are settled. Handle original
   vertices and coplanar crossings explicitly. Compare indirect predicates
   from [Cherchi et al.](https://arxiv.org/abs/2205.14151) with bounded
   integer constructions inspired by [EMBER](https://www.graphics.rwth-aachen.de/publication/03339/).
   Nibe's `triangle_segment_crossing_grid` distinguishes crossings,
   touches and misses for supported grid inputs. It does not construct
   the point. Never silently quantize arbitrary floating-point inputs.
3. Check arithmetic assumptions on the target GPU, including [WGSL
   reassociation and fusion](https://www.w3.org/TR/WGSL/#reassociation-and-fusion).
   Document how uncertain cases are resolved or refused. Keep any
   operation-specific tie policy out of the shared geometry.

**Regression.** Intersect the segment from (1, 0, 0) to (2, 0, 0) with
two triangles having corners (1, −1, −1), (1, −1, 1) and (2, y, 0).
Use y = 3 and y = 3 + 2⁻²². The exact x coordinates are 5/4 and
20971521/16777217. Both round to 1.25 in `f32`. Retain their distinct
order internally. If output precision cannot preserve the intended
geometry, fail explicitly before publication.

**Pass when** the supported cases match the reference across operand
and vertex permutations. Record the chosen representation, storage,
limits and refusal cases. A rounded coordinate alone cannot identify a cut.

### 3.6c. Intersection curves and corefinement

[Intersect two prepared solids](intersection_curves.md) in a common
coordinate frame. Query B's tree for each triangle box in A. Keep pairs even if
both mesh-local face IDs are identical. The self-query duplicate filter
would drop valid pairs here. Count, scan and emit bounded pair ranges.
Evaluate [Nibe's prefix sums](https://github.com/phayes/nibe/blob/97f8c66/docs/tutorial/scan.md)
with checked totals. Test each candidate using 3.6b. Expose the
intersection curves independently of the Boolean operator.
Handle crossing segments, shared edges, vertices and coplanar areas.
For coplanar faces, overlay both sets of edges in a common projection
and partition the overlap once, even if the two triangulations differ.

Use the same deferred intersection records for both meshes and all
adjacent faces. Order cuts along source edges before rounding positions.
[Retriangulate affected faces](corefinement.md) with the cut segments
as constraints. This is corefinement. Retain operand and face IDs and corner interpolation
weights. Never weld unrelated nearby sheets by proximity.

At output precision check for collapsed edges, inverted triangles,
changed order and new self-intersections. Report the failing pair and
leave both inputs and the previous output intact on failure.

**Pass when** the index misses no intersections found by an independent
all-pairs reference on small cases. Check matching subdivisions on both
sides, closed transverse loops, no cracks or T-junctions, and coverage
of each original face. Include multiple loops, partial coplanar overlap,
different diagonals on the same face and nearly coincident cuts.

### 3.6d. Region classification and direct mesh Booleans

Use the [face-region query](../README.md#label-face-regions) alongside [connected components](../README.md#label-connected-components).
Traverse adjacent faces only across edges the caller allows. Test no
barriers, a closed cut loop, open cuts, material boundaries and UV seams.
Faces sharing only a vertex must not connect across a barrier.

Mark cut edges and coplanar boundaries as barriers. [Classify](classification.md) one
unambiguous interior sample per uniform region and propagate its label.
Handle coincident regions separately. Retry ambiguous samples with a
bounded policy or report uncertainty. Include disconnected and nested
shells even without crossings. Check labels against an independent
per-fragment reference and count classification queries saved. See
[three-bvh-csg's connected traversal](https://github.com/gkjohnson/three-bvh-csg/blob/main/IMPLEMENTATION.md).

Cache the split surfaces and region labels for the ordered pair of
snapshots and relative transform. Changing either operand or its placement
relative to the other invalidates the pair. Changing only the operation
reuses it. Apply any operation-specific coincidence rules during selection.
Compare [Manifold's tie handling](https://github.com/elalish/manifold/wiki/Manifold-Library)
with the shared subdivision required by our pair API.

[For each fragment](mesh_booleans.md), evaluate the requested solid on both sides. Keep a
boundary only where membership changes and orient it toward the exterior.
Apply this rule once per coincident region to cancel internal sheets and
avoid duplicates. For ordinary noncoincident fragments the rule gives
the following selections.

| Result | Faces from A | Faces from B |
|---|---|---|
| Union | Outside B | Outside A |
| Intersection | Inside B | Inside A |
| A minus B | Outside B | Inside A, reversed |
| B minus A | Inside B, reversed | Outside A |
| XOR | Outside B plus reversed inside B | Outside A plus reversed inside A |

Stitch by shared cut IDs and build fresh indexed triangles. For XOR,
return the two differences as separate meshes when joining them would
create a four-face edge. Define regularized solid results so contact
alone contributes no intersection volume. Report unrepresentable
non-manifold results explicitly. A valid empty result is a success.
Never route a direct operation through an SDF, including on failure.

**Pass when** Rust and WESL produce closed, consistently oriented
nonempty results or the expected empty result on the required fixtures.
Check volumes and point membership against independent references.

- Subtract a through-hole from a detailed block. Verify cut winding and
  preserve the coordinates, triangulation, materials and per-corner UVs
  of untouched retained triangles, allowing index renumbering. Check
  interpolation on split faces and material selection on the cavity.
- Require correct results for overlapping boxes, disjoint solids, a
  nested cutter, identical meshes, shared faces and partial coplanar
  overlap. Check a repeated operation on the same prepared pair.
- Exercise edge-only and point-only contact, invalid solids, exhausted
  capacity and unresolved precision. Verify explicit diagnostics,
  isolation of other pairs and successful retry after growth.

#### Tolerance-aware direct Booleans

See the [bounded extrusion experiment and measurements](tolerance_experiment.md)
for the first results. The exact target below was the 3.6 reference.
Its experimental controls are distinct from 3.8's [working resolution](boolean_precision.md).

**Research question.** Can we avoid constructing thousands of tiny
fragments along a cut and still verify a valid solid within the caller's
error budget for less than the cost of exact corefinement? Include the
experiment in 3.6d and the decision in 3.6h. Retain the exact reference
for testing.

Try two independent controls in common-frame length units in Rust and
WESL. Both default to zero. These are proposed semantics to test.

| Control | Zero | Positive |
|---|---|---|
| `max_deviation` | Exact Boolean target under the 3.6b representation rules | Limit drift in retained surfaces and changes in solid membership to this distance |
| `feature_tolerance` | Preserve the reference solid's topology | Allow specified topology changes to features up to this full width, subject to the drift budget |

With zero deviation, ignore any permission to remove features.
Start with closing a gap in a union. Then try removing a thin wall or
filling a narrow hole. Define how to measure each width and identify
the affected patch before enabling that edit. Report the feature, its
width and the change made. Permission to merge never obliges a merge.
Keep robust contact predicates at all settings. Neither control is a
floating-point epsilon, blend width, closing radius or grid spacing.

**Unit gap.** Union two aligned boxes one unit apart. With 0.4 movement
per facing surface, at least 0.2 of clearance remains. At 0.5 the faces
could meet. With feature tolerance below 1, keep the solids separate.
With both budgets sufficient, accept a clean join that removes the
interior faces. Never leave coincident sheets or a non-manifold contact.
Sweep just below, at and above both thresholds. Repeat at other scales,
including a 0.01 gap with both controls set to 0.1.

**How to bound drift.** Compare to the exact Boolean of the original
operands. Near tangency, a tiny operand shift can move a cut a long way.
An input simplification bound alone cannot certify the result.

- For topology-preserving cuts, bound surface distance in both directions
  and verify topology separately. Protect seams and unchanged faces.
- For an allowed merge, the old facing surfaces can disappear deep
  inside the joined solid. Test a bound on **changed solid membership**.
  Every point added or removed must lie within `max_deviation` of the
  reference boundary. Retain the two-way surface bound outside declared
  edits. An empty reference must stay empty. A narrow gap cannot justify
  unrelated changes elsewhere.
- Use independent exact reference cases offline. Test conservative local
  bounds in production so verification can avoid a second full Boolean.
  Label sampled distances as measurements. Require a proven bound before
  advertising a maximum error guarantee.

**Compare implementations.**

1. Time exact corefinement alone and with subsequent simplification.
   The latter measures savings on later cuts after paying for the first.
2. Try coarser shared cut curves and local retriangulation before emitting
   fragments. Refine ambiguous regions down to the original triangles.
   Compare with [Adaptive Mesh Booleans](https://damassets.autodesk.net/content/dam/autodesk/www/autodesk-reasearch/Publications/pdf/adaptive-mesh-booleans.pdf)
   and test near-coincident features like those in [Open CASCADE's fuzzy
   operations](https://github.com/Open-Cascade-SAS/OCCT/wiki/boolean_operations#fuzzy-boolean-operation).
3. Repeat with [optional prepared levels](prepared_geometry.md#optional-preparation-for-tolerant-cuts).
   Test [simplification envelopes](https://www.cs.umd.edu/~varshney/papers/simp_env.pdf)
   for bounding coarser patches and [feature separation before rounding](https://www.cs.purdue.edu/cgvlab/www/resources/papers/Milenkovic-CAD-2019-Geometric_rounding_feature_separation_meshes.pdf)
   for nearby cuts that would otherwise collapse in `f32`.

**Publication rule.** Check the actual stored triangles for closure,
consistent orientation, manifold edges and vertex fans, degeneracies
and self-intersections, including overlaps beyond shared edges or
vertices. Verify the requested error and topology policy. On uncertainty
refine locally, retry the exact path or refuse with a diagnostic. Keep
the last valid output intact. Never publish a failed trial or use a field
fallback.

### 3.6e. Compare surface extractors

See the [GPU sample contract, cell proofs and measurements](field_extraction.md).

Agree on the [grid descriptor](#sampled-field-interoperability-contract)
first. This step can proceed independently of 3.6a. Use local distance
units for cell size and a default isovalue of zero. A smaller cell gives
finer sampling. A finer output grid cannot restore detail missing from
the input samples.

Compare Surface Nets with [Topologically Correct Marching Cubes](https://doc.cgal.org/latest/Isosurfacing_3/index.html)
on identical samples. Test where a single vertex per active cell cannot
represent distinct surface sheets. Include interior tunnels, ambiguous
shared faces, samples exactly on the isovalue and clipped surfaces.
Compare connectivity with the trilinear interpolant separately from
distance to the original analytic shape. Specify exact-zero and diagonal
tie rules. Refuse unresolved cases before publication.
Use the [indexed triangle builder](../README.md#build-small-meshes-from-gpu-triangle-buffers)
and inspect the result. Measure optional 3.5c remeshing separately.

**Pass when** a sphere produces one closed genus-zero surface and its
measured surface error decreases under grid refinement. Check a torus,
two components, empty output and deliberate clipping. Compare shifts of
half a cell and record triangles, distance in both directions and peak
storage. Test coarse grids that lose a thin feature. Select a default
only after comparing manifoldness, component count, genus, refusal rate,
surface error, GPU time and memory at matched resolutions.

### 3.6f. Field composition and smooth blending

[Implementation and measurements](field_composition.md)

Evaluate both operands at the same points in a common frame and units.
Align sample spacing and padding when using grids. For negative-inside fields use `min(a,b)` for union,
`max(a,b)` for intersection and `max(a,-b)` for A minus B. Swap the
inputs for B minus A. Union the differences for XOR. Define coincident
boundaries and empty results explicitly. Flag non-manifold contacts or
unresolved samples. A composed field can have the right zero surface
while its magnitude differs from true distance.

Use Nibe's smooth union, intersection and subtraction for positive blend
widths. Route width zero to the hard operation. Blend width changes
the intended shape independently of cell size. Report the resolution
and any loss of thin features, sharp edges or source attributes.

**Pass when** disjoint, nested, overlapping, identical and tangent pairs
give the documented result or refusal. Compare volumes, component counts
and surface distances against independent references. Reuse one pair for
all operations and include an analytic shape combined with a supplied grid.
Also blend a prepared solid with an analytic sphere using
[on-demand queries](prepared_geometry.md#on-demand-signed-distance).
Measure query count, scratch and surface error. Propagate unresolved
signs before extraction and verify that no separate mesh distance volume
is allocated.

**Two-sphere regression.** For equal spheres with gap `g`, Nibe 0.2's
smooth union at the midpoint is `g/2 - width/4`. With radius 1 and gap
0.2, test width 0, 0.2, 0.4, 0.5 and 1.9 at several cell sizes including
0.2. Expect two pieces below 0.4 and a bridge above it on sufficiently
fine grids. Treat 0.4 as a singular contact. Record the resolution and
grid alignment needed to capture the bridge, especially at 0.5.

### 3.6g. Draped envelopes and morphological closing (optional)

[Implementation and measurements](closing.md)

Smooth union needs two input values at each sample. For a single combined
solid, test morphological closing with a separate radius in local units.
Use a grid-space dilation followed by erosion with the same spherical
structuring element. Validate against an independent binary grid
reference. Adding and subtracting the radius from the same distance
samples would cancel. Pad the domain for the full dilation.

**Pass when** radius zero preserves the input, an isolated sphere stays
within the measured sampling tolerance, and the separated spheres bridge
at a sufficiently large radius. Compare neck thickness, outer-surface
drift and filled recesses against smooth union at fixed resolution.

### 3.6h. Repeated operations and end-to-end benchmarks

[Chaining results and keeping cutters prepared](repeated_booleans.md)
and [benchmarks with the tolerance decision](boolean_benchmarks.md)

**Required before Checkpoint B.** Compare repeated selections on a
fixed prepared pair with a chain where each published result becomes
the next operand. Recapture the actual output coordinates and indices.
The chain must work without hidden higher-precision state. Keep unchanged
cutters prepared. The optional 3.6g experiment does not block this gate.

- Check self-union, self-intersection, self-subtraction and subtracting
  the same cutter twice. Verify empty results and idempotence by geometry
  and membership, allowing harmless index or triangulation changes.
- Run successive cuts with distinct tools. Include a nine-subtraction
  case modeled on the [iterated CSG benchmark](https://solidean.com/blog/2026/first-benchmark-results-iterated-csg/).
  Add thin walls, coplanar faces, cuts through existing vertices and
  edges, translations, rotations and uniform scale changes.
- After **each** operation, check closure, orientation, self-intersections,
  components, volume, point membership and surviving attributes against
  independent references. Track triangle growth, cumulative surface
  error and the first failed step. Required valid cases must finish.
  Score deliberate precision and capacity refusals separately.

Bound all passes and budget samples, scratch and output before writes.
Use independent per-mesh reports. Test short capacity, growth and retry
with intact sources, no partial publication and unaffected neighbors.
Compare one connected output against batches at similar total work.
Require the direct operation tests to pass independently of the field
tests. Report candidate counts, split faces and pair reuse savings.
Report cold and repeated cost, peak bytes, accuracy and the largest
successful workgroup build. Distinguish grid memory limits from topology
construction time. Large distributed construction remains Phase 4.2.

#### Tolerance benchmark and decision

Run the [3.6d experiment](#tolerance-aware-direct-booleans) on identical
fixtures across settings, including zero, drift alone and permitted
feature changes. Add dense curved cuts, near tangencies, almost coplanar
slivers and the unit gap. Vary source tessellation independently. Compare
each step to an exact cut on its current inputs and the entire chain to
an exact chain from the original inputs. A per-cut budget does not bound
cumulative error.

Plot median and p95 end-to-end time against measured error for cold
and reused operands. Include preparation, refinement, validation and
retries. Record cut vertices, emitted triangles, peak bytes, changes in
components and genus, volume of changed material, worst drift, exact
fallbacks and refusals. Publish fixtures, settings, hardware and repeat
counts. Keep failed cases visible alongside timings.

**Decision.** Require zero invalid publications. Recommend a tolerance
mode only for workloads where it meets its bounds and shows a repeatable
end-to-end gain over the exact baseline at comparable completion rates.
Record the break-even reuse count. If verification consumes the savings,
document that result and retain the exact implementation alone.

### 3.6i. Faster direct mesh Booleans in one workgroup

The [implementation and measurements](boolean_verification.md) complete
the [plan](boolean_verification_plan.md) on Metal. One workgroup per pair
distributes live fragments across lanes, rejects distant boxes early and
checks the remaining contacts exactly. Classification distributes region
representatives separately. See the [decisions for Checkpoint B](boolean_verification.md#what-to-do-next)
on prepared contacts, traversal, repeated validation and arithmetic.

## Deferred work

Defer sparse grids, sharp-feature extraction and attribute reconstruction
from fields until measurements or consumer needs justify them.

[Prepared geometry](prepared_geometry.md) is available in Rust and WESL.
See the [3.6a measurements](prepared_benchmark.md) and the
[roadmap](../ROADMAP.md#phase-36-prepared-geometry-direct-mesh-booleans-and-sdfs)
for current progress on the remaining acceptance tests.
