# How workgroups process a mesh

**A workgroup can make a decision for the whole mesh while its lanes
work on individual elements.** In a terrain tile, for example, each lane
can find the worst approximation error in part of the tile. The group can
then choose a single sample to insert or decide the tile is finished.

## Two levels of parallelism

During a topology edit, one workgroup owns each independent mesh. The GPU
can run many of these groups at once. Inside a group, a *lane* is one
invocation of the shader. A 64-lane group can cover 2,048 faces in 32
visits per lane. Lane 0 takes faces 0, 64, 128 and so on. Lane 1 starts
at face 1 and uses the same stride.

Mesh data and large temporary arrays live in storage buffers. Lanes can
use small amounts of shared memory and [Nibe collectives](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/refactor_plan.md#what-the-workgroup-tier-takes-from-nibe)
to combine results or broadcast a decision. All lanes call a workgroup
collective in uniform control flow, even lanes with no elements left.

[WGSL barriers](https://www.w3.org/TR/WGSL/#sync-builtin-functions)
coordinate lanes within one group. Use `storageBarrier()` for storage
buffer writes and `workgroupBarrier()` for workgroup memory. When another
group needs a finished result, use ordered dispatches. The host can
record several dispatches in one submission without reading intermediate
results.

## Three examples

**Face geometry.** Each lane reads three corners and writes one face's
centroid, area and normal. The inputs stay fixed and every output row has
one writer. Several groups can share one mesh without partitioning it.
The [Metal measurements](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/face_queries.md#elapsed-gpu-time) show how much
the distribution of the same 32,768 faces matters.

| Input | One group per mesh | Default face schedule |
|---|---:|---:|
| 64 meshes of 512 faces | 24.9 µs | 17.4 µs |
| One mesh of 32,768 faces | 933.5 µs | 17.2 µs |

These are median GPU times for a read-only query on an Apple M1 Max with
64 lanes per group. The [flip measurements](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/flip_comparison.md) show
what changes when each mesh has a single writer group.

**Edge collapse.** Imagine a cylinder with four vertices around its middle
ring. Collapsing either of two opposite edges is legal in isolation. Their
incident triangles are disjoint, yet collapsing both would leave only two
vertices on the ring. For a fixed retained endpoint, each candidate claims
the removed vertex and all its neighbors. After synchronization, candidates
that won every claim can proceed together. Only one of the two ring edges
wins. Distant edits can still happen in that round. The [contraction
tests](collapse.md#selecting-concurrent-contractions) exercise both cases.

**Terrain refinement.** The [heightfield example](heightfield.md#one-submission)
combines compatible edge flips, cached errors on unchanged triangles and
a reduction over all live faces to choose the worst sample. A flat tile
can finish while a mountainous tile keeps refining. Running out of space
leaves a tile waiting for capacity. The GPU tracks each outcome separately,
so a retry can leave completed tiles alone.

## How the algorithms use the same ideas

| Algorithm | Work per lane | Where coordination helps |
|---|---|---|
| [Normals](../examples/shaders/workgroup_smooth.wesl) | Gather incident triangles for a vertex | Each vertex has one output writer. Combine errors across the group |
| [Cotangent weights and curvature](curvature.md) | Measure a face, gather opposite corners for an edge, then walk a vertex fan | Barriers let adjacent edges and vertices share one measurement and degeneracy decision per triangle |
| Quality, features and diagnostics | Check individual triangles, edges or vertex neighborhoods | Count defects, find the worst triangle or combine validity checks |
| [Boundary loops](../examples/shaders/workgroup_boundaries.wesl) | Follow a vertex's outgoing boundary edge | Double the length of each walk every round to find a common start for the loop |
| [Connected components](../examples/shaders/workgroup_components.wesl) | Inspect edges and nominate a neighboring set | [Merge sets and shorten paths](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/refactor_plan.md#35a-geometry-analysis-and-smoothing) until all vertices in each region share a label |
| [Constrained smoothing](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/smoothing_comparison.md) | Read neighbors and, for tangential motion, accumulate an area normal in the same walk | Finish the step before swapping buffers. Test the largest undamped coordinate residual or count complete Taubin pairs |
| 3D simplification | Score legal edge collapses using quadric error metrics | Select compatible edits within the remaining face budget and refresh affected costs |
| Isotropic remeshing | Compare edge lengths with local targets and propose edits | Order split, collapse, flip, relaxation and projection phases so each sees the previous result |

The same distinction helps evaluate later candidates. Subdivision needs
adjacent triangles to agree on the ID of the new vertex on their shared
edge. Independent ray queries against a fixed surface can distribute
the rays across groups. Neither algorithm has a delivery date.

## Where parallelism runs out

[Smoothing measurements](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/smoothing.md) separate two effects. A lane
walking a vertex with hundreds of neighbors can keep other lanes
waiting. A single large mesh can dominate a batch even if every vertex
has exactly six neighbors. Near convergence, only a handful of edges may still need edits.
When one large mesh outlasts a batch, a single writer group can leave
most of the GPU idle. [Checkpoint B](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/refactor_plan.md#checkpoint-b-choose-the-first-device-workload)
measures these costs before we decide where multiple groups should edit
the same surface.
