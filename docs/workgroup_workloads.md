# Checkpoint A. Which workgroup algorithms to build

**Decision on 12 December 2026.** Start Phase 3.5 with constrained
smoothing and refreshed normals. Then test 3D simplification and
isotropic remeshing. Keep one topology writer per mesh and allow
independent reads to span groups. Revisit partitioning at
[Checkpoint B](refactor_plan.md#checkpoint-b-choose-the-first-device-workload)
with the cost and quality of complete applications.

## What fits and what finishes quickly

These measurements are from one Apple M1 Max on Metal. The inputs are
sheared grids with dense rows. Each row gives the **whole batch**.
[G1](face_queries.md#elapsed-gpu-time) used the default face schedule
with 64 lanes per group. It produced one centroid, area and normal per
face. [G2](flip_comparison.md) used 256 lanes per mesh. The two editing
columns start separately from the original input.

| Meshes × faces | Face query, groups | Query µs | One batch, flips | Batch ms | Full settle, flips | Fused settle ms |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 2,048 | 32 | 11.8 | 192 | 0.52 | 1,024 | 0.77 |
| 64 × 512 | 256 | 17.4 | 3,072 | 0.42 | 16,384 | 1.11 |
| 1 × 32,768 | 256 | 17.2 | 3,147 | 12.53 | 16,384 | 18.31 |
| 16 × 8,192 | — | — | 12,512 | 4.71 | 65,536 | 7.76 |
| 1 × 131,072 | 256 | 32.6 | 12,458 | 31.59 | 65,536 | 53.67 |
| 64 × 8,192 | 256 | 101.6 | — | — | — | — |
| 1 × 524,288 | 256 | 107.6 | 49,894 | 111.93 | 262,144 | 202.01 |
| 1 × 2,097,152 | 256 | 407.1 | — | — | — | — |

Times are elapsed GPU medians. A dash means that comparison did not run
the case. Every measured settle ended without outstanding requests or
CPU angle violations. The single batch asks for every edge. Divide
completed flips by elapsed GPU time for throughput. Flip count alone
says little about geometric quality.

- **Queries.** The default schedule kept up with the large inputs. Stay
  on the current layout. Recheck the schedule on expensive vertex fans
  and [sparsely populated buffers](face_queries.md#gpu-times).
- **Edits.** Start interactive experiments with the measured batches
  of 64 × 512 and 16 × 8,192 faces. Keep those sizes paired. We have
  no G2 edit timing for 64 × 8,192. For a large connected surface,
  measure one step before combining many in one dispatch. At 524,288 faces the frozen patch
  runtime completed fewer flips in one batch but had higher median
  throughput, 765.7 versus 445.8 flips per GPU ms. The workgroup loop
  won the full settle. Neither result predicts the cost of smoothing.
- **Limits.** The 524,288-face grid fit the binding limits. Its 202 ms
  settle would still miss a 16.7 ms frame. Distinguish binding refusal,
  an exhausted iteration budget and a completed job that took too long
  in reports and measurements. The [one-pass test](../src/gpu/spike_bench.rs) exercises
  budget exhaustion. Capacity refusals during a settle can be transient.

## Storage behind the measurements

Counts are live vertex and edge rows across the batch. All workgroup
capacities equal their live counts here. Add one operation's columns to
topology and positions to estimate its data footprint. All sizes are MiB
rounded to three decimals. A dash again means no measurement.

| Meshes × faces | Vertices | Edges | Topology | Positions | Face output, reports and jobs | Flip scratch |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 2,048 | 1,089 | 3,136 | 0.076 | 0.017 | 0.063 | 0.080 |
| 64 × 512 | 18,496 | 51,200 | 1.231 | 0.282 | 1.004 | 1.319 |
| 1 × 32,768 | 16,641 | 49,408 | 1.192 | 0.254 | 1.003 | 1.260 |
| 16 × 8,192 | 67,600 | 198,656 | 4.790 | 1.031 | — | 5.072 |
| 1 × 131,072 | 66,049 | 197,120 | 4.760 | 1.008 | 4.003 | 5.024 |
| 64 × 8,192 | 270,400 | 794,624 | 19.160 | 4.126 | 16.004 | — |
| 1 × 524,288 | 263,169 | 787,456 | 19.020 | 4.016 | 16.003 | 20.063 |
| 1 × 2,097,152 | 1,050,625 | 3,147,776 | 76.039 | 16.031 | 64.003 | — |

The [packed layout](../src/workgroup/layout.rs) has eight header words,
then 16 descriptor words and `4E + 3F + V` relation words per mesh.
Positions use 16 bytes per vertex. The [face path](../src/workgroup/gpu/faces.rs)
adds 32 bytes per face, 16 per mesh and 12 per scheduled group here.
The [flip measurements](flip_comparison.csv) count the claim and edit
buffers and the harness's valence binding. Ignore a padding position,
uniforms, instrumentation, readback and driver allocations here. A
general runtime upload can reserve additional scratch for other operations.

Compare **each binding** with the device's storage and buffer limits.
Also check dispatch dimensions, index arithmetic and available memory.
Extra capacity for growth costs space in the associated attributes and
scratch even before the first split. Plan using the reserved counts.

## What the public APIs suggest

These comparisons cover documented behavior. The last column describes
the design choices to test in MOPMesh.

| Reference | What callers supply and get back | What to test here |
|---|---|---|
| [libigl normals](https://libigl.github.io/tutorial/#normals) | From vertex and face matrices, choose the normal domain and weighting. A corner can have a different normal on each side of a crease. | Distinguish area weighting from uniform weighting with unequal face areas. Keep corner shading separate from the geometric vertex normal. |
| [Geometry Central smoothing](https://geometry-central.net/surface/algorithms/remeshing/) | Its Laplacian step moves toward the neighbor mean in the tangent plane. Callers choose the step size and boundary behavior and get the average distance moved. | Start with unrestricted interior motion, then compare tangential motion. Track maximum displacement as well as the mean so one large move is visible. |
| [Geometry Central remeshing](https://geometry-central.net/surface/algorithms/remeshing/) | Supply mesh geometry, a motion rule and a boundary condition. A mutation manager can restrict edits. Fixing boundary motion alone still permits boundary edits. | Test a motion lock separately from protecting an edge. Verify both after a split or collapse changes row numbers. |
| [CGAL simplification](https://doc.cgal.org/latest/Surface_mesh_simplification/index.html) and [remeshing](https://doc.cgal.org/latest/PMP_Remeshing/group__PMP__local__remeshing__grp.html) | A stop predicate, placement, cost and filters drive collapses. A sizing field and constraints drive remeshing, with control over projection. | Return the achieved count and stop reason. Exercise projection on newly created vertices as well as moved vertices. |
| [OpenMesh decimation](https://www.graphics.rwth-aachen.de/media/openmesh_static/Documentations/OpenMesh-9.0-Documentation/a05902.html) | Attach one numerical priority module and additional modules that can veto a collapse. The queue ranks eligible candidates by cost. | Let the cheapest candidate violate a seam. A legal, more expensive one must still make progress. |
| [RXMesh cavity operations](https://ahdhn.github.io/RXMeshDocs/rxmesh/dyn/cavity_manager/) | A CUDA block requests local changes and fills accepted cavities. Failed edits can require a retry or a patch split. The caller checks success before writing results. | Distinguish a bid from a committed edit. Ensure a failed growth attempt cannot publish attributes or leave a stale success report visible. |

## First applications and tests

Use the [three downstream consumers](api_design.md#phase-35-consumer-checks)
for each application. The rules below are starting points. The public
API can change as we implement them.

### 3.5a. Smooth a noisy surface and recompute normals

- **Inputs and result.** Validated triangles, positions, caller locks
  and a step size. Pin boundaries and marked features. Write a distinct
  position snapshot and derive area-weighted normals from that snapshot.
  Make partial failure visible to the next GPU consumer.
- **Schedule.** A vertex reads the previous snapshot and writes one
  independent row. Start with one group per mesh so it can count failed
  rows before publishing the result. If a large mesh needs several
  groups, write a count per group and combine those counts in a second
  dispatch. Test a failure outside the first group.
- **Storage.** [Two alternating position buffers](../README.md#smooth-a-surface-and-refresh-vertex-normals),
  one normal and a lock use 52 bytes per vertex slot. A separate
  original position raises that to 68 bytes. Each position or normal
  field also owns a 24-byte report per mesh. Excludes topology, scratch,
  parameter buffers and alignment.
- **Reuse and gaps.** The [public WESL functions](../shaders/workgroup/smooth.wesl)
  use [fan traversal and boundary classification](../shaders/workgroup/query.wesl).
  [Rust passes](../src/workgroup/gpu/smooth.rs) share those functions.
  One report per mesh distinguishes a degenerate normal from a failed
  walk and checks the source version before drawing.
- **Evidence and remaining work.** The [consumer tests](../tests/flat_smooth.rs)
  cover the raised square, asymmetric grid, capped WESL rule, motion locks,
  isolated vertices, degenerate triangles, short walks and recovery.
  [Analysis tests](../tests/flat_analysis.rs) cover a classified crease
  and caller-defined locks on thin triangles. Analysis adds 16 bytes per
  face slot, 4 per vertex mark and 32 per mesh, plus parameters.
  If the caller omits locks the pass allocates a zero-filled table
  costing another 4 bytes per vertex. [Smoothing measurements](smoothing.md)
  separate long walks from a single large mesh among smaller ones. As in [CGAL’s feature detection](https://doc.cgal.org/5.6.2/Polygon_mesh_processing/group__PMP__detect__features__grp.html),
  the angle threshold is strict. Before allowing motion along creases,
  distinguish a simple crease from a corner by counting incident sharp
  edges. Keep shape, size and orientation checks separate when comparing
  results, as [VTK’s quality measures](https://vtk.org/doc/nightly/html/classvtkMeshQuality.html)
  illustrate.
  Following [VTK’s smoothing
  diagnostics](https://vtk.org/doc/nightly/html/classvtkSmoothPolyDataFilter.html),
  we measured drift from the original in addition to motion in the
  last step. A sequence of small steps can still change the shape.
  The [completed 3.5a comparison](smoothing_comparison.md) adds
  analytic shape errors and a control that removes a single pin.

### 3.5b. Simplify a general 3D surface

- **Inputs and result.** Open and closed meshes with a requested face
  budget, protected edges and corner attributes. Return the achieved
  count, stop reason, surviving geometry and transferred attributes.
- **Reuse and gaps.** Reuse [contraction and compaction](collapse.md)
  and [candidate ranking](edit_priority.md). Extend the [heightfield
  example](simplification.md) with 3D error quadrics, placement and
  legality checks. Keep a fixed endpoint first.
- **Prove it.** Use a closed sphere with an odd target, a folded strip
  with a seam and a fully protected mesh. Vary a scalar attribute cost
  in WESL. Compare the sequential greedy reference, one GPU winner, a
  small batch and all compatible winners using [matched counts and
  independent error samples](refactor_plan.md#quality-and-parallelism).
- **Measured on Metal.** [Matched counts](simplification_comparison.md)
  showed why concurrency should be optional. The [Rust pass](surface_simplification.md#use-the-rust-pass)
  preserves the source and publishes new positions and topology. The
  [WESL pass](surface_simplification.md#use-the-wesl-simplifier) lets
  applications control the bindings and edit the mesh in place.

### 3.5c. Remesh an uneven surface

- **Inputs and result.** Give each mesh a target edge length and an
  immutable source surface. Preserve locks, seams and sharp features.
  Report edge-length distribution, triangle quality, surface deviation
  and unresolved edges.
- **Reuse and gaps.** Combine [splits](../shaders/workgroup/split.wesl),
  contractions, flips and constrained relaxation. Add [bounded projection](refactor_plan.md#35c-remesh-toward-a-target-edge-length)
  and a policy for preventing opposite edits from oscillating.
- **Prove it.** Use a planar patch with a fixed rim, a curved closed
  surface and a protected fold. Force a split to exhaust capacity,
  grow and retry. Then have WESL compute shorter targets near bends
  from curvature and vary the split threshold. Measure a neighborhood
  query before and after edits and on a rebuild of the final mesh.

At Checkpoint B, carry the measured bottleneck forward with its inputs,
stopping rule, error tolerance and a budget for extra memory. If reads
dominate, try distributing those reads first. If the bottleneck is
publication across a large connected surface, compare a partitioned
prototype against the single-writer result under the same quality checks.
