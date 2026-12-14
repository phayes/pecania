# Trueform and the cost of reusing a cut

**Manifold won one prepared difference. Trueform won all four results.**
MopMesh already shares a subdivision. The opportunity in
[Phase 3.8](roadmap_boolean_corefinement.md) is to make that subdivision
much cheaper, while testing how much of it a single operation can skip.

## One difference or four results

Wall medians in milliseconds on an Apple M1 Max, 13 December 2026.
The placed `bunny,teapot,3,x` inputs have 452 and 625 vertices, 900 and
1,250 triangles. A is the bunny. Four means A minus B, B minus A,
intersection and union, with four actual indexed meshes. Each trial
starts from resident operands and includes a fresh Boolean construction.

| Library and configuration | A minus B | All four | Preparation of both inputs |
|---|---:|---:|---:|
| Manifold 4.0.0, TBB, unique face IDs | **1.263** | 4.680 | 0.872 |
| Manifold 4.0.0, TBB, default | 1.310 | 4.816 | 0.848 |
| Trueform 0.10.11, TBB capped at 1 | 1.965 | **2.108** | 0.345 |
| Trueform 0.10.11, TBB capped at 10 | 2.473 | 2.704 | 0.194 |
| CGAL 6.1.1, exact predicates, double constructions | 3.829 | 4.686 | Working copies included |
| CGAL 6.1.1, exact constructions | 3.954 | 5.342 | Working copies included |
| [MopMesh 3.7 Fast, wide](boolean_design.md#check-a-retained-split) | 190.11 | 196.04 | Excluded |
| [MopMesh 3.7 Verified, wide](boolean_design.md#check-a-retained-split) | 250.32 | 256.84 | Excluded |

The two MopMesh rows are earlier paired Metal measurements. The
[separate stage profile](boolean_corefinement_study.md#cost-of-one-difference)
gave 190.41 and 251.53 ms for one difference. Both include planning,
submission, GPU output and blocking report readback. Both use strict
Metal math, one workgroup per pair or output per stage, and five timed
runs. Fast omits independent fragment contact checks. Verified includes
them. Neither runs final validation. The CPU libraries return host
arrays and have different internal checks. Treat these as workload
comparisons. The numbers do not predict a GPU speedup.

### Timing boundaries

- The CPU rerun used Apple Clang, `-O3 -DNDEBUG -fno-fast-math
  -ffp-contract=off`, two blocks of 21 samples with the order reversed
  in the second block. Exclude I/O, warmups, diagnostics and independent
  validation. Pool the wall samples. Trueform had five warmups,
  Manifold four and CGAL one per block. The single-thread Trueform
  difference medians were 1.985 and 1.959 ms, the four-result medians
  2.095 and 2.116 ms. A follow-up with caps of 1, 2, 3, 4, 6, 8 and
  10 also favored one thread for this small job.
- [Manifold](boolean_manifold_study.md) forces evaluation and extracts
  `MeshGL`. Use `Split` for intersection and A minus B plus two calls for
  the other results. Four independent calls took 5.030 ms with IDs.
  With IDs, A minus B had 781 vertices and 1,562 triangles, matching
  the other libraries' counts. Default cleanup left 718 and 1,436.
- [CGAL](boolean_corefinement_study.md#what-cgal-actually-did) starts
  with loaded surface meshes. The timer includes working copies,
  all internal setup and extraction to indexed `f32`. Use
  `corefine_and_compute_difference` or one
  `corefine_and_compute_boolean_operations` with all four slots.
- [Trueform v0.10.11](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/agents/usage_cpp.md) uses `f32` input and
  output, triangle views, face membership, manifold edge links and
  a (4, 4) AABB tree per input. Use default primitive intersections,
  zero input tolerance and constrained Delaunay triangulation. Time
  [one Boolean](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/csg/make_boolean.hpp) or one fresh
  [graph](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/csg/make_csg_graph.hpp) and four
  [extractions](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/csg/make_csg_mesh.hpp) with source IDs.

**Starting from arrays changes the comparison.** In a separate timed
run that rebuilt both inputs from resident indexed arrays, Manifold
with face IDs took 2.220 ms for one and 5.708 ms for four. Trueform
without prebuilt tags took 2.257 and 2.398 ms at one thread. The single
result is effectively tied. These are direct timings, not sums of medians.
[Polydera's published comparison](https://polydera.com/algorithms/benchmarking-mesh-boolean-libraries-2026)
also includes setup, but uses an M4 Max, older releases and 100,000 to
one million triangles **per operand**. This fixture cannot rank large jobs.

## What to take from the design

1. **Share expensive work across selections.** On one thread, building
   the graph took 1.892 ms. Extracting the difference took 0.061 ms
   and extracting all four took 0.211 ms. Four independent calls cost
   7.856 ms versus 2.108 ms shared. Measure first result, additional
   selections, retained bytes and total elapsed time separately.
2. **Keep unchanged faces implicit.** The
   [arrangement](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/arrangement/arrangement_graph.hpp)
   gives each source face a slot. Uncut faces have empty child ranges.
   Our diagnostic counted 187 changed slots out of 2,150, 1,079 child
   triangles and 223 new points. Adding 1,963 original triangles gives
   the same 3,042 live fragments as MopMesh. A directory and compact
   child ranges could remove most materialized rows. Unchanged faces
   still need membership, adjacency and appropriate contact coverage.
3. **Separate precision from predicate cost.** Trueform
   [fits a lattice to the bounds](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/exact/pt_converter.hpp).
   Its [default integer type](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/exact/resolve_int_type.hpp)
   for float inputs is 32 bits. In a matched single-thread test,
   widening just the lattice to 64 bits raised the difference from
   1.955 to 3.054 ms. At fixed `f32` output it reduced the number of
   rounded seam points that differed from the exact reference from
   16 to 11 of 223. Each changed coordinate was one representable step
   away (2⁻²⁰ here, with coordinates between 8 and 16). One point
   differed on two axes. Both CGAL variants
   and Manifold with IDs matched all 223. Use exact rational edge hits
   rounded once as a control. Measure conversion and final rounding
   before investing in wider predicates.
4. **Expose what repair did.** Trueform separates
   [input alignment](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/exact/input_lattice.hpp) from
   [bounded graph repair](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/csg/make_csg_graph.hpp).
   On this pair the default graph reported zero moved input points,
   failed rows or repair rounds. In MopMesh record rejected repairs
   and unresolved conflicts as well as successful moves. Budget
   recovery explicitly. An unresolved graph cannot publish a result.

### Independent checks

We saved the first timed result for each of two blocks, four operations
and two routes (direct or shared) in four configurations. These were
the two prepared thread caps in the table, plus unprepared inputs
and a 64-bit lattice each capped at ten. All 64 exports passed CGAL checks for
manifoldness, closure, no self-intersection and bounding a volume.
Direct and shared outputs agreed as oriented triangles after ignoring
order and renumbering at each precision. Each distinct geometry matched
the input Boolean at 2,048 repeatable ray probes using integer arithmetic.
Only 14 samples were inside both solids. These checks can miss a small
region error. They establish neither general robustness nor a drift bound.

Two boxes with a one-step positive gap at x = 1 or 12 remained separate
under Trueform's default. Input tolerances of one and two steps kept the
gap in these tests. Four steps moved four input points and joined the
boxes. Both topologies passed the mesh checks. Compare
[Manifold's default](boolean_manifold_study.md#one-step-between-boxes),
which joined the boxes. A distance setting alone does not specify which
features must survive. Keep [working precision](boolean_precision.md)
and feature protection explicit.

## Use as prior art

The study used Trueform revision
`9c39e59e9ded5a0c5941026930601a882f99aefe`. Follow the project's
[license](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/LICENSE) and [evaluation terms](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/COMMERCIAL.md).
Use the design ideas and external comparisons only. Write MopMesh
independently. Do not copy, translate, bundle or link Trueform code.
Only [Manifold](boolean_manifold_study.md#porting-source) is a candidate
for a direct port among these three libraries.
