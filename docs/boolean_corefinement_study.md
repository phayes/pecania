# Where direct mesh Booleans spend time

**The same cut admits much less work.** On one bunny minus teapot
placement, MopMesh and CGAL subdivided the same 187 source triangles.
After conversion to `f32` the final meshes shared all 781 vertex
positions. They chose different diagonals. The [Phase 3.8 plan](roadmap_boolean_corefinement.md)
changes how we connect, triangulate and classify the pieces.
See [Manifold](boolean_manifold_study.md) for early selection and the
[Trueform comparison](boolean_trueform_study.md) for the cost of all
four results from one cut. This benchmark predates the [3.8 precision
decision](boolean_precision.md). Its unedited runs remain controls.

These are focused measurements and untimed replays from 13 December
2026. The experimental shaders and CPU probes were temporary. No result
below establishes throughput, an error bound or coverage on other meshes.

## Cost of one difference

Use [the 3.7 fixture](boolean_design.md#reproduce) at MopMesh `9b38280`,
`bunny,teapot,3,x`. The prepared inputs have 452 and 625 vertices,
900 and 1,250 triangles. The largest cut face has 31 corners. Both
runs use wide storage, no motion and capacity for 4,096 output faces.
The stock default would try compact storage and refuse this cut.
The compact attempt is outside the comparison.

Medians in milliseconds on an Apple M1 Max. One workgroup per pair
or output per stage, release Rust, `metal_strict_math` enabled, fast
math disabled. Five rotated measurements after warmup. Wall time runs
from prepared operands through fresh planning, encoding and blocking
report readback. The output stays on the GPU. No final validation or
solid preparation is in these timings.

| Stage | Fast, linked only | Verified, wide | Fast, same inputs separated |
|---|---:|---:|---:|
| Candidate search and exact cuts | 3.11 | 3.11 | 0.16 |
| Split and retriangulate | 123.06 | 123.14 | 4.06 |
| Build links and any requested contact checks | 35.43 | 97.86 | 19.93 |
| Classify | 25.43 | 24.80 | 21.93 |
| Select and index | 1.92 | 1.89 | 1.17 |
| GPU pass sum | 188.86 | 250.22 | 47.24 |
| **Wall** | **190.41** | **251.53** | **48.57** |

Stage medians are independent. The separated control moves B by four
units along x. The intersecting pair had 989 candidate face pairs,
223 intersection segments, 1,963 unchanged faces and 3,042 live
fragments before selection. Only 2.4% of the 126,850 wide label slots
were active. The verifier counted 75,772 directed fragment candidates
after box pruning. The classifier made eight membership queries.

### Experimental controls

- In a separate matched Fast run, fresh plans took 193.67 ms with
  stock shader logic. A trial `f32` sign filter and live label iteration
  took 95.42 ms. Reading only the needed partner data during linking
  brought that to 91.38 ms. The three stages changed from 124.85 to
  46.24 ms for splitting, 25.33 to 6.74 ms for classification and
  36.19 to 31.78 ms for linking.
- With contact checks enabled the first two changes took 265.45 to
  162.39 ms in a matched trial that reused allocated plans. A separate
  spatial binning experiment increased link time from 36.34 to 39.08 ms.
- Supplying the accepted triangle lists in advance reduced the filtered
  GPU split from 46.46 to 11.77 ms. It retained cut collection, corner
  construction, rounding and final child checks. This diagnostic
  bypasses arrangement, repair and emission decisions. The measured
  difference includes changes to shader state and memory access.
- Untimed audits compared active corners, weights, triangles, links,
  labels, sides, indexed output and origins with their controls. All
  seven [mesh checks](mesh_validation.md) passed. Timed prototype
  repetitions checked face count. The filter remains unproved.

## What CGAL actually did

The [CGAL Boolean package](https://doc.cgal.org/latest/PMP_Boolean_operations/)
also refines two surfaces into corresponding edges, then selects patches.
We traced its native C++ difference on the same placed input coordinates.

| Warm CPU difference | Exact predicates with double constructions | Exact constructions |
|---|---:|---:|
| CGAL 6.1.1 | 3.66 ms | 3.83 ms |
| [CGAL main at 172aae39f218](https://github.com/CGAL/cgal/tree/172aae39f218cfe9bb05b58dc1190b9f40b8f9b8/PMP_Boolean_operations) | 3.97 ms | 5.91 ms |

Each cell pools two warmed runs of seven, reversing version order.
Copy mutable operands, call `corefine_and_compute_difference` and
materialize vertex and index arrays. Exclude process launch, disk I/O
and independent checks. The CPU produces host arrays and MopMesh
produces GPU buffers. These latencies provide context across different
execution models and contracts. Both versions produced the same
unordered triangle sets after rounding on this case.

The [6.1.1 intersection code](https://github.com/CGAL/cgal/blob/v6.1.1/Polygon_mesh_processing/include/CGAL/Polygon_mesh_processing/internal/Corefinement/intersection_impl.h)
compares edge and face boxes. The [newer search](https://github.com/CGAL/cgal/blob/172aae39f218cfe9bb05b58dc1190b9f40b8f9b8/PMP_Boolean_operations/include/CGAL/Polygon_mesh_processing/internal/Corefinement/intersection_impl.h)
detects shared features and filters face pairs using AABB trees before
edge–face tests. Time through candidate filtering increased from
0.95 to 2.81 ms in separate instrumented exact runs. Most of the
difference on this placement occurred before triangulation.

Nine warmed instrumented 6.1.1 exact calls spent a median 1.17 ms
finding intersections and paths, 0.09 ms splitting edges, 1.67 ms
triangulating and inserting faces, 0.31 ms detecting and classifying
patches, and 0.57 ms assembling output. These are internal times.
The [refinement visitor](https://github.com/CGAL/cgal/blob/v6.1.1/Polygon_mesh_processing/include/CGAL/Polygon_mesh_processing/internal/Corefinement/Visitor.h)
split 191 source edges at 223 nodes and triangulated affected faces
with constraints. The [output builder](https://github.com/CGAL/cgal/blob/v6.1.1/Polygon_mesh_processing/include/CGAL/Polygon_mesh_processing/internal/Corefinement/Face_graph_output_builder.h)
found four patches on each operand. All were classifiable at the seam.

| Work inside projected triangulation | Orientation calls | Exact orientation evaluations | In-circle calls |
|---|---:|---:|---:|
| MopMesh 3.7 | 14,850 | 14,850 | 0 |
| MopMesh trial filter | 14,850 | 682 | 0 |
| CGAL 6.1.1 | 2,592 | 13 | 1,220 |

Count actual projected orientation and in-circle filter calls and their
exact branches inside local triangulation. No CGAL in-circle call
needed fallback on this fixture. These counts exclude other predicates
and constructions. On bunny face 571 alone, MopMesh evaluated all
4,495 triples of 31 corners. CGAL used 334 orientations and 168 circle
tests. Both emitted 53 triangles.

## Two independent replays

**Connectivity.** Capture the active [split rows](corefinement.md#reading-the-tables-in-wesl)
before selection. Withhold the link, label and side buffers. Use reversed
endpoint key pairs within each source face or its three original
neighbors. All 9,126 directed links matched, including 6,068 on intact
original edges, 2,230 between children of one face and 828 on split
source edges. The 187 cut faces contained 157 single paths, 24 pairs
of paths and six triples. The 31-corner face had two paths. All paths
were open within their face, with ends on its boundary.

The complete curves were three loops of 28, 60 and 135 segments.
Join fragments across non-seam edges. At one segment per loop, test the
third vertex on either side against both incident opposite fragments
using exact signs on stored positions. Require agreement and propagate
over each patch. Compare with seeding every crossing, then reveal the
GPU data. All 3,042 labels agreed. A minus B kept 1,119 bunny faces
and reversed 443 teapot faces. This CPU replay assumes ordinary
transverse crossings. It establishes neither a GPU time nor a general
rule for choosing one seed per loop.

**Precision.** Reconstruct the cuts a second way using only the two
placed inputs. On this fixture every coordinate is an integer multiple
of 2⁻²⁰. Intersect each unique source edge with opposing face interiors
in both directions using exact rational arithmetic. Distribute each
hit to both incident faces and the pierced face. All 223 hits round
to the captured nodes. For each affected triangle project along the
largest absolute normal component, breaking ties by first axis. Enumerate
every triple before and after rounding coordinates to nearest-even
`f32`. Evaluate both signs exactly to isolate coordinate rounding.

- **614 of 14,850 triples were exactly collinear.** Of these, 606 lay
  on one source edge. Their feature masks can prove zero directly.
- Rounding coordinates bent 540 of those straight triples and reversed
  32 nonzero signs. A more accurate determinant of the rounded
  coordinates alone would still give those decisions incorrectly for
  the original arrangement. These are intermediate triples, not counts
  of corrupt output triangles.
- The trial filter returned only definite positive or negative signs
  and sent uncertain cases to exact arithmetic. All signs agreed with
  the exact path in the audit. Subtracting the 614 zeros from 682
  fallbacks leaves 68 nonzero signs on this cut. Measure this again
  after changing triangulation. The value of an intermediate precision
  tier depends on which decisions remain and where they occur in the
  slowest lanes.

Of 1,562 output triangles, 1,377 matched CGAL by unordered position
triples at stored precision. The rest used different connectivity.
Both results passed separate manifold, closure, self-intersection and
volume-boundary checks. [Region fidelity](boolean_design.md#check-the-intended-region)
still needs independent tests. Use these counts to guide new controls,
never as a requirement to reproduce CGAL's diagonals.
