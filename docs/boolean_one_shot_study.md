# How much of a Boolean must survive?

For one requested mesh, borrow Manifold's way of pairing the edges
of the selected loops. For repeated selections, borrow Trueform's
separation of a sparse arrangement from extraction. In both cases
take CGAL's lesson that adjacency can be maintained during refinement.
Keep an explicit decision about the geometry *after* rounding to
`f32`. A correct pairing of indices alone cannot settle that question.

## What the four libraries actually build

- **Manifold** chooses an operation early. It finds signed intersections
  in both edge–face directions. Winding propagates along uncut edges.
  [Scale-dependent tie breaking](https://github.com/elalish/manifold/blob/v4.0.0/src/boolean3.cpp)
  makes the choice of operation relevant even before extraction.
  [Assembly](https://github.com/elalish/manifold/blob/v4.0.0/src/boolean_result.cpp)
  counts signed inclusions, scans for space, then pairs partial original
  edges, new edges and whole edges. The algorithm knows the other half
  of an edge as it writes it. It [triangulates the surviving loops](https://github.com/elalish/manifold/blob/v4.0.0/src/face_op.cpp)
  and [removes degeneracies](https://github.com/elalish/manifold/blob/v4.0.0/src/edge_op.cpp).
  This makes cleanup and face identity part of a fair comparison.
- **CGAL** refines **both** sides even for one operation.
  The [visitor](https://github.com/CGAL/cgal/blob/v6.1.1/Polygon_mesh_processing/include/CGAL/Polygon_mesh_processing/internal/Corefinement/Visitor.h)
  orders nodes along shared edges and retriangulates affected faces.
  The [output builder](https://github.com/CGAL/cgal/blob/v6.1.1/Polygon_mesh_processing/include/CGAL/Polygon_mesh_processing/internal/Corefinement/Face_graph_output_builder.h)
  selects patches using connectivity, with special cases for shared
  surfaces. On the original bunny and teapot this gave just four
  patches per operand. The [return value](https://github.com/CGAL/cgal/blob/v6.1.1/Polygon_mesh_processing/include/CGAL/Polygon_mesh_processing/corefinement.h)
  indicates whether it could produce manifold output. Converting that
  output to another coordinate representation is a separate operation.
- **Trueform** uses the same underlying graph for [one operation](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/csg/make_boolean.hpp)
  and for [repeated selections](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/csg/make_csg_mesh.hpp).
  Its [arrangement](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/arrangement/arrangement_graph.hpp)
  represents an unchanged face without storing a child list. On the
  bunny and teapot only 187 of 2,150 source faces need children.
  Its integer lattice and graph diagnostics apply during construction.
  We can check the exported coordinates independently.
- **[BoolMesh](boolean_boolmesh_study.md)** computes directional
  edge crossings and winding on prepared operands, then sizes and
  assembles the chosen output before triangulation. Four calls repeat
  that work. Its single-precision comparison is limited to the
  bunny and teapot. The larger corpus study covers the original three
  libraries.

MopMesh's [one-shot trial](boolean_performance.md#check-one-shot-coverage-against-ranked-fast)
already skips triangulation of rejected cells. It takes its original
corner votes from cut cells and joins untouched triangles. There is
no reusable classification. It still builds triangle candidates,
materializes cut endpoints and writes source rows. Before the
[seam experiment](boolean_performance.md#check-the-retained-half-of-each-crossing),
it skipped linking without replacing the connectivity information
that Manifold has during assembly.

## Same requests, same output checks

Run the native research drivers from the [three-library study](boolean_trueform_study.md#timing-boundaries)
on the 134 intersecting size-three placements used by the GPU
comparison. Use the prepared inputs after the same two capture
exclusions. All four requests on each placement count, giving
536 opportunities per row. No repair in the checker. The native
runs measure coverage, with no time comparisons on this set.

| Algorithm | Emitted | Passed six solid flags | Passed all seven | Failed quality, including overlaps |
|---|---:|---:|---:|---:|
| CGAL 6.1.1, double constructions | 536 | 534 | 318 | 217 |
| CGAL 6.1.1, exact constructions | 536 | 534 | 318 | 217 |
| Manifold, default face grouping | 536 | 535 | 396 | 140 |
| Manifold, unique source face IDs | 536 | 534 | 243 | 293 |
| Trueform, direct | 536 | 534 | 318 | 217 |
| Trueform, shared graph | 536 | 534 | 318 | 217 |
| MopMesh wide ranked Fast | 452 | 452 | 284 | 168 |
| MopMesh wide one-shot with probes | 392 | 392 | 242 | 150 |

The [complete MopMesh run](boolean_performance.md#try-quality-ranked-ears-on-a-complete-pair)
and [one-shot run](boolean_performance.md#check-one-shot-coverage-against-ranked-fast)
measure successful emissions separately from final validation. The
six [solid checks](mesh_validation.md) cover manifoldness, closure,
nondegeneracy, self-contact, winding and shell orientation. The
seventh requires a usable projection frame. A nonzero triangle can
fall below the relative altitude threshold of 1/4096 and still
represent the requested region. All counts use the exported `f32`
positions. The counts of failed quality overlap the contact failures.

Across the **3,216 external results**, the strict Metal validator and
independent integer [contact audit](../tests/support/audit.rs) found
the same affected outputs as CGAL's self-intersection test. None
had a zero-area face. Every export passed index topology. Quality
verdicts agreed with an integer area and length comparison. No library
received credit for an empty or missing file.

The two CGAL configurations gave identical sets of oriented triangles
on every mesh after ignoring numbering and cyclic shifts. Trueform's
direct and shared OFF files matched byte for byte. Manifold with
face IDs gave the same position multiset as exact CGAL on 527 of
536 operations, yet the same oriented triangles on only five.
Removing the explicit IDs changed the triangles on 460 of the
536 operations and reduced the total triangle count from 648,622
to 543,480. The gain in frame quality came with changed geometry.
Face IDs here are a control for grouping. They cannot stand in for
a user's material, UV or normal constraints.

## Where a successful return can mislead

| Case | Operation | Contact witnesses in the indexed exports, zero-based |
|---|---|---|
| Teapot and Blub, X | B minus A | CGAL 182 and 1280, Trueform 308 and 1334 |
| Teapot and Holder, Y | Intersection | CGAL 127 and 350, Trueform 88 and 262 |
| Teapot and Blub, Y | Union | Manifold default 2497 and 2612, with IDs 2703 and 2829 |
| Teapot and Blub, Y | A minus B | Manifold with IDs 395 and 399 |

For both CGAL cases, re-export both constructions in double precision.
The same connectivity passed before conversion and failed after
conversion to `f32`. This includes the exact construction kernel.
The double export of Manifold's default union also passed before
rounding. The subtraction with face IDs had a contact even in the
double export. Requesting double output from Trueform while retaining
float inputs left the same coordinates on the three placements. A
separate 64-bit lattice with float output also reproduced its two
contacts. Keep these observations specific to the tested drivers
and placements. The library return values have different meanings.

On Teapot and Blub, Y, Fast refused the pair on source row 1986.
All four one-shot results passed the six solid checks, failed frame
quality and passed the sampled distant region checks. **All four
native operations in every configuration also failed frame quality
on this placement.** For example, CGAL and Trueform both exported
three thin triangles for A minus B. A strict frame check would
reject a useful class of results that the other libraries return.

For embedded results, the integer audit compares deterministic
near and far membership probes to the operation on the inputs.
The sample sets include output faces and can differ across methods.
No far disagreements were observed. Counts below pool the four
operations. An ambiguous probe is excluded from the affected count.

| Native configuration | Far probes | Near differences / probes | Ambiguous |
|---|---:|---:|---:|
| Either CGAL kernel | 102,288 | 2,127 / 102,288 | 0 |
| Manifold default | 102,370 | 1,574 / 102,369 | 1 |
| Manifold with face IDs | 102,314 | 2,183 / 102,314 | 0 |
| Trueform direct or shared | 102,302 | 2,103 / 102,302 | 0 |

Sampling can miss thin regions and small disconnected components.
A closed embedded mesh can enclose the wrong solid. These results
do not establish containment, absence of drift or a general ordering
of the libraries.

## Repeating the export checks

Use the [prepared corpus](boolean_corpus.md) and its research opt-in.
The external drivers remain separate. The test consumes plain indexed
OFF files and never links a CPU Boolean implementation into MopMesh.
The input placement is [defined here](../tests/support/seam/batch/corpus.rs)
and the two exclusions are [fixed here](../tests/support/seam/batch/corpus/differences.rs).
Use size three, omit self pairs and keep the intersecting placements.
For each one create a directory such as `teapot-blub-y` inside
`MOPMESH_BOOLEAN_EXPORTS`. Write the two placed source meshes as
`a.off` and `b.off` in their original order. The checker verifies
their positions and triangle indices before reading any results.

Use the operation suffixes `difference`, `intersection`, `union` and
`reverse` under these filename prefixes, for example
`epick-four-union.off`. Export enough digits to preserve each
floating point value through text. The trial used 17 significant digits.

| Prefix | External call |
|---|---|
| `epick-four-`, `epeck-four-` | CGAL 6.1.1, `corefine_and_compute_boolean_operations` with all four destinations |
| `m-four-`, `m-fourIDs-` | Manifold 4.0 series, four independent operations, `GetMeshGL`, default grouping or one face ID per source triangle |
| `t-`, `t-graph-` | Trueform 9c39e59e9ded, prepared inputs, 32-bit lattice, zero input tolerance, direct calls or one graph and four selections |
| `boolmesh-` | Separate [BoolMesh f32 run](boolean_boolmesh_study.md) with `MOPMESH_EXPORT_ENGINE=boolmesh` |

Run [the ignored test](../tests/support/seam/batch/corpus/exports.rs)
with strict Metal. `MOPMESH_EXPORT_CASE` restricts a diagnostic replay
to one directory. The full study reported 134 placements and 3,216
of 3,216 files. Keep any missing or empty outputs in the denominator.

```sh
MOPMESH_CORPUS=prior_art/boolean-corpus MOPMESH_STANFORD_RESEARCH=1 \
MOPMESH_BOOLEAN_EXPORTS=/path/to/exports \
cargo test --locked --release --features workgroup-bench --test flat_cuts \
  -- --ignored --nocapture --test-threads=1 exports::native_outputs
```

The records give vertex and face counts, failed and unresolved check
masks, topology, flat and thin counts, minimum altitude ratio, first
illegal contact, embedding, far and near probes and mismatches,
ambiguities, the GPU quality witness and minimum ratio. Compare
counts by operation and placement. A `-1` contact pair indicates no
witness. The independent CGAL check separately reads the same
outputs and checks manifoldness, closure, self-intersection and
whether each surface bounds a volume.

## Why wide Fast declined 21 pairs

Run [`ranked_declines`](../tests/support/seam/batch/corpus/complete.rs)
on the same cases. The diagnostic splitter continues examining children
after a fault. Its first refusal, reason, classification status and output
status matched a separate uninstrumented run on all 134 pairs. Counts
were zero on every refusal. The diagnostic is gated separately from
other experiments that use the same word.

- **19 first failures were capacity.** Count the three original corners
  and the distinct non-original cut keys on each source triangle before
  splitting. Just **40 of 207,072** source rows exceeded 32 corners.
  Eleven of those 19 pairs had a single oversized triangle. At most five
  rows in one pair exceeded the bound. The largest row needed 107
  corners, on Cable and Holder, Z. That pair needed 124 extra corners
  across five rows. All pairs together needed 690 extra corners.
- **Two first failures were precision.** Teapot and Blub, X failed on
  row 1652. A child with a usable frame turned the wrong way. On Y,
  row 1986 had a child with an unusable frame and the opposite projected
  turn on stored coordinates. In both final attempts one failing child
  had at least one unconstrained edge. Neither witness establishes that
  there is an acceptable alternate diagonal. Merely skipping the frame
  test would leave a turn error.

| Corners that fit on each face | 24 | 32 | 48 | 64 | 80 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| Pairs fitting that width, out of 134 | 93 | 115 | 123 | 131 | 133 | 134 |

These are storage counts. A larger allocation would still have to pass
the geometric checks. One mask word currently represents at most 32
corners. Widening every row would also increase the cost of the
quadratic repair table. Instead, test a bounded overflow area for the
few large rows and an ordered loop representation for transverse cuts.
Keep source identities, final winding checks and a zero-output refusal
if that area fills. A complete-pair retry can recover an unsupported
one-shot configuration only where the complete path itself succeeds.

## Production implications

1. **Direct Fast** can decide a single operation before triangulating.
   Give each original edge one ordered sequence of intersection keys.
   Two adjacent faces should consume opposite traversals of that
   sequence. Pair the two new halfedges from each cut. This would
   extend the measured seam check to the rest of the selected
   boundary. Test that all directed edges have one reversed partner
   and all selected vertices have a single fan, including after
   rounding. Preserve an independent region check in the test suite.
2. **Refuse or recover on actual geometry problems.** Missing partners,
   inconsistent votes, collapsed stored triangles and changed crossing
   order need a different construction or a refusal before publication.
   When only the discarded surface fails, use the selected topology
   and stored geometry to decide whether the requested operation is
   possible. Keep a complete fallback for unsupported configurations.
   An optimization must include its retry cost in a mixed batch.
3. **Report frame quality separately.** Keep the existing validation
   bit. Require usable frames when the next algorithm will project
   onto those triangles. Measure seam cleanup both with and without
   protected attributes. Respect the requested movement policy and
   keep every operation at zero extra cleanup as a control.
4. **Keep verified coverage and reuse explicit.** A selected boundary
   cannot establish the current pair-wide Verified result. For callers
   who will select again, keep the shared classification with sparse
   changed-face storage. The one-shot buffer may be overwritten as
   soon as its result is published.

This study changes neither the default effort nor the validation
contract. See the [dispatcher criteria](boolean_dispatch.md#when-a-single-operation-is-known)
for the remaining API and performance gates.

## How much does selecting before triangulation buy on large faces?

Manifold can discard a loop before filling it. CGAL's local
triangulation can handle domains with additional constrained
boundaries. Trueform retains the subdivision of a changed source
face across selections. Compare the storage each strategy would need
for a [simple ring walk](../shaders/workgroup/cut_paths.wesl).

Run `corpus::trace::ring_widths` with the same prepared corpus.
The [integer reconstruction](../tests/support/cut_rings.rs)
starts from the input vertices. It identifies proper edge crossings
by plane signs, connects incident segments by source edge and
opposite face, and orders boundary hits using exact positive
fractions. Walk forward along a triangle edge and across the cut
to the next boundary. The sign before entering the cut determines
which side of the opposite solid this ring belongs to. Check
that every subsequent vote in the ring agrees. Remaining closed
contours need a different walk. This is a size study on transverse
inputs. It does not move vertices or emit any triangles.

The 40 wide overflows again affected 19 pairs. Seven faces in four
pairs contained a closed interior contour. On Holder and Roller, Z
the original face had **three boundary corners and an interior loop
of 76 vertices**. On Cable and Holder, Z the largest source face had
107 corners and five rings. Its largest outside ring had 49 vertices
and the largest inside had 104. The original bunny face 571 had
three rings, up to 31 outside and 19 inside.

The table counts pairs among the 19 where **all** oversized faces
fit the stated ring limit. Exclude a pair if any oversized face
has an interior contour. Columns for single selections charge only
their retained rings. Smaller source faces stay on the ordinary
splitter. The initial gathering step would still need to hold all
the keys, including the ones in discarded rings.

| Corners per ring | Both sides | A minus B | B minus A | Intersection | Union |
|---|---:|---:|---:|---:|---:|
| 32 | 3 | 5 | 8 | 5 | 8 |
| 48 | 8 | 11 | 11 | 11 | 11 |
| 64 | 13 | 13 | 15 | 13 | 15 |
| 80 | 14 | 14 | 15 | 14 | 15 |
| 112 | 15 | 15 | 15 | 15 | 15 |

Choosing a single operation gives **26 of 76** requests that would
fit 32-corner rings with an enlarged key store. A 64-corner walk
would fit **56 of 76**. These are storage opportunities only. A
practical extension needs an overflow key store, a way to connect
inner boundaries, and explicit checks of each new diagonal after
rounding. Even the largest ring budget here leaves 16 requests
outside this walk.
