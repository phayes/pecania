# Manifold and the order of a mesh Boolean

**Test selecting the result before triangulating it.** On bunny minus
teapot, prepared Manifold 4.0.0 took 1.29 ms with TBB and 1.59 ms
serially with a distinct ID on every source triangle. With those IDs
it retained all 781 vertex positions in MopMesh's result. The default
returned 718. Its main advantage to investigate is how little
geometry it has to build before it knows what survives.

This is a focused CPU study from 13 December 2026 and a proposal for
[3.8](roadmap_boolean_corefinement.md). The [working precision
decision](boolean_precision.md) is adopted. The choice of implementation
remains open. These are direct mesh operations.

## What we measured

Use the same two placed `f32` inputs as the [CGAL study](boolean_corefinement_study.md#cost-of-one-difference).
There are 452 and 625 vertices, 900 and 1,250 triangles. Build the
[Manifold v4.0.0 tag](https://github.com/elalish/manifold/tree/2800e3b453e4c16b4c28530d8cdaa6451d423369)
in release mode on the M1 Max with Apple Clang, `-O3 -DNDEBUG
-fno-fast-math -ffp-contract=off`, first in serial and then with TBB.
Construct the operands once. Start timing before the Boolean call,
force evaluation with `Status()` and finish after extracting indexed
`MeshGL` arrays. Exclude file I/O, initial preparation and independent
checks. Two sets of 21 measured iterations after four warmups each,
rotating operations and reversing build order. Times are pooled wall
medians in milliseconds. The TBB column enables the parallel backend.
It does not imply every loop ran in parallel.

| Prepared workload | Serial | TBB |
|---|---:|---:|
| A minus B | 1.588 | 1.295 |
| A minus B with unique source face IDs | 1.586 | 1.285 |
| Intersection | 1.237 | 0.864 |
| Union | 1.975 | 1.678 |
| B minus A | 1.584 | 1.276 |
| Intersection and A minus B, independently | 2.848 | 2.163 |
| Same two via `Split` | 2.193 | 1.813 |
| All four independently | 6.399 | 5.114 |
| All four using one `Split` and two other calls | 5.746 | 4.802 |
| A minus B with B translated by four units | 0.368 | 0.401 |

The two TBB difference medians were 1.304 and 1.293 ms. With IDs they
were 1.300 and 1.271 ms. The small difference is within the variation
between runs. An earlier Python binding run gave 1.33 ms. For context,
[CGAL 6.1.1](boolean_corefinement_study.md#what-cgal-actually-did)
took 3.66 ms with double constructions and 3.83 ms with exact
constructions. MopMesh 3.7 Fast took 190.41 ms including planning,
submission and blocking report readback with the mesh left on the GPU.
Those were separate measurements with different output locations and
numerical contracts. None of these ratios predicts Metal speedup.

In the [three-library rerun](boolean_trueform_study.md#one-difference-or-four-results)
warm preparation of both Manifold inputs with TBB cost 0.85 ms by
default and 0.87 ms with unique face IDs. The rerun also measures
how much reuse across all four selections matters.

### Where the serial time went

A separate instrumented serial build took 1.590 ms for the difference.
The phase medians below are in microseconds. Totals can differ from wall
time due to uninstrumented work, extraction and independent medians.

| Stage | µs | Observed work |
|---|---:|---|
| Prepare directions for ties | 54 | Both operands |
| Traverse and compute edge against triangle hits, including sorting | 476 | 775 and 912 candidate tests, 82 and 141 events |
| Label original vertices | 104 | 6 and 4 components, 68 candidate face tests for their winding queries |
| Select vertices, count and assemble boundaries | 74 | 447 original vertices from A, 111 from B, 223 new ones, 4,008 directed sides |
| Triangulate and reorder halfedges | 308 | 1,048 triangle rows, 75 quad rows and 72 general rows |
| Attribute and reference updates | 2 | No custom vertex attributes in this test |
| Cleanup and unreferenced vertices | 388 | 63 collinear collapses, no initial short collapses or swaps |
| Sort geometry and update mesh IDs | 166 | 718 vertices, 1,436 triangles |

The candidate counts refer to edges against triangles. The earlier
989 MopMesh candidates were triangle pairs. Comparing those numbers as
if they counted the same test would be misleading.

## What to port

1. **Directed crossings.** [Boolean3](https://github.com/elalish/manifold/blob/v4.0.0/src/boolean3.cpp)
   queries the opposing triangle hierarchy for each unique edge in both
   directions. It uses lower-dimensional projections to decide crossings
   consistently, records the sign and location and groups hits by edge.
   For MopMesh compare this with deriving the same records from current
   triangle pairs. Preserve shared event keys and donor information.
2. **Classify before the full split.** Join the endpoints of every
   uncut source edge. A representative winding query labels each
   component. In this case 191 original edges contained 223 crossings.
   One edge had four. An edge whose endpoints have equal labels can
   still have two or four crossings. The ordered events must survive.
3. **Count, allocate, emit.** [Result assembly](https://github.com/elalish/manifold/blob/v4.0.0/src/boolean_result.cpp)
   converts winding and crossing signs to signed inclusion counts for
   a particular operation. Prefix sums allocate output slots. Pair
   partial original edges, new seam edges and whole edges directly.
   Opposite halfedges are available as they are written. Test bounded
   GPU scans and local sorting in one workgroup. Some upstream loops
   are serial, so their costs need fresh measurements on Metal.
4. **Specialize by surviving boundary.** [Face assembly](https://github.com/elalish/manifold/blob/v4.0.0/src/face_op.cpp)
   emits a triangle directly, tries diagonals for a quad and sends
   larger rows to the [polygon triangulator](https://github.com/elalish/manifold/blob/v4.0.0/src/polygon.cpp).
   The general rows in the difference contained 100 loops. Ear clipping
   updates the candidate's neighbors. Keep the bounded fallback for a
   stuck loop. Do not assume a topologically possible ear is safe after
   rounding.
5. **Protect significant features during cleanup.** Before
   [cleanup](https://github.com/elalish/manifold/blob/v4.0.0/src/edge_op.cpp)
   the default and unique-ID runs both produced 781 vertices and
   1,562 triangles. By default
   Manifold removed 63 seam vertices and retained every selected source
   vertex. Per-triangle face IDs prevented all 63 collapses here. The
   protected result shared all 781 positions and 1,272 unordered
   triangles with MopMesh at stored precision. The unprotected result
   shared 718 positions and 1,142 triangles. Test protected material and
   corner seams separately. Face IDs alone do not prove UV continuity.

**Reuse has a limit.** Manifold's [Split](https://github.com/elalish/manifold/blob/v4.0.0/src/manifold.cpp)
shares intersection work for intersection and subtraction. In the
presence of numerical ties, union and subtraction can choose different
sides for the same near contact. Reuse invariant events, qualify cached
decisions by operation and compare that design against full subdivision
when the caller needs all four outputs. Keep containment queries for
nested or disconnected components without crossings.

## Reconstructing the answer first

We tested the ordering independently on the same placed inputs.
Recompute transverse edge hits with integer and rational arithmetic.
Seed interval membership from the sign of each crossing and propagate
along uncut edges. All ten components had seeds on this pair. Orient
each new segment using the two incident face normals. Assemble surviving
loops without reading any MopMesh triangles or classifications.

Only after all four predictions, open the stored 3.7 split and side
tables. For each selection cancel internal diagonals within each source
face, keeping its orientation before reversing the subtracted surface.
All 2,150 source rows per selection matched, including empty rows.

| Selection | Directed sides matched | Nonempty source rows | Rows with no surviving original corner | Triangles before cleanup |
|---|---:|---:|---:|---:|
| A minus B | 4,008 | 1,195 | 1 | 1,562 |
| B minus A | 3,780 | 1,142 | 21 | 1,480 |
| Union | 6,420 | 1,995 | 0 | 2,372 |
| Intersection | 1,368 | 342 | 22 | 670 |

The cut-only regions matter. A rule that discards a face when none
of its three original corners survives loses 22 rows of intersection.

### What went wrong with the first triangulation

On these simple contours a CPU experiment emitted triangles and quads
directly and clipped ears on larger loops. Stable order requested 4,404
original orientation signs for A minus B, 2,544 distinct triples with a
per-face cache. The 3.7 all-triples table evaluated 14,850 for the entire
pair. The experimental numbers exclude rounded orientation checks and
other tests. They measure decisions for different amounts of work.

Both stable order and shortest-diagonal priority left **two intersecting
triangle pairs in the union**. All boundary comparisons had passed.
Ranking ears by projected double area divided by longest squared edge,
then retrying a stuck row once with short diagonals, cleared those
contacts. Row 784 required the retry in intersection and B minus A.
For A minus B the quality variant used 2,593 distinct exact triples
and 762 stored orientation tests. Its busiest face still needed 861
distinct triples. A 31-corner outlier deserves its own schedule.

All four quality variants and the four ordinary Manifold operations
passed independent CGAL checks for manifoldness, closure, self-contact
and bounding a volume after conversion to `f32`. All agreed with the
input solids on 2,048 sampled membership tests, including only 14
inside both. The flawed union also passed those probes. Neither the
probes nor the one transverse fixture proves correctness in general.
The CPU reconstruction has no GPU timing and covers no coplanar cells,
holes, ambiguous contacts or branching cuts. Keep a reference route
for those and retain independent contact checks by default.

## One step between boxes

Place one unit box with upper x coordinate 1 and the other from the
next larger `f32` to 2, sharing y and z extents. The positive gap is
2⁻²³. Manifold's default `MeshGL` precision returned a connected
12-triangle union. With relative precision `1e-12` it returned two
components and 24 triangles. At x = 12 a gap of 2⁻²⁰ gave the same
pattern. Both settings preserved gaps of two and four steps in these
tests. Both one-step outcomes passed independent mesh checks.

[Manifold's constants](https://github.com/elalish/manifold/blob/v4.0.0/include/manifold/common.h)
and [tie rules](https://github.com/elalish/manifold/blob/v4.0.0/src/boolean3.cpp)
depend on scale and use double arithmetic internally. The default
relative precision for `MeshGL` is the binary32 epsilon. Passing zero
to `WithPrecision` restores that default. A one-step gap may disappear
under the [MopMesh decision](boolean_precision.md), too. The exact
threshold remains a design measurement. Do not transplant the CPU
constants or assume subtracting near-equal values in WESL behaves the
same. Keep `metal_strict_math` enabled and fast math off.

## Porting source

Manifold v4.0.0 is [Apache 2.0](https://github.com/elalish/manifold/blob/v4.0.0/LICENSE).
For a direct translation record the pinned revision and source paths,
mark changed files, preserve applicable copyright and attribution
notices, include the license and carry any applicable upstream NOTICE
material when distributing the port. Check file-specific notices.
See [Apache 2.0 section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution).
Keep the Apache-covered portions identifiable alongside MopMesh's BSD
code. CGAL and [Trueform](boolean_trueform_study.md) remain algorithmic
references only. This study adds no ported production code.
