# Phase 4.1. Partitioning mesh graphs under a size cap

**Status:** open for patches of large meshes. [Meshlets](meshlets.md) are built and
grouped in another way, with ports of meshoptimizer's greedy methods that run in one
workgroup per part of the mesh.

Build a deterministic partitioner for [Phase 4](../ROADMAP.md#phase-4-large-render-meshes-and-meshlets).
Minimise the weight of edges crossing between parts while keeping every
part within its size limits. Use the same driver for three mesh problems.

## Who needs it

Bevy's builder calls METIS `part_recursive` twice per level of detail. [Large meshes](roadmap_large_meshes.md) need the same operation a third time.

| Use | Nodes | Edge weight | Part size | Reference |
|---|---|---|---|---|
| Triangles into meshlets | Up to millions of triangles | Positions two triangles share, 1 to 3 | At most 128 triangles and 256 vertices | [`compute_meshlets`](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/from_mesh.rs#L284) |
| Meshlets into groups | Thousands of meshlets per level | Positions two meshlets share | About 8 meshlets | [`group_meshlets`](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/from_mesh.rs#L445) |
| Faces into patches | Up to millions of faces | Shared edges | The mesh limits of one workgroup | [Step 4.2](roadmap_large_meshes.md#patches) |

## What callers get

- Read compressed rows of neighbours and edge weights, a position and
  weight per node, a target weight and a hard cap. [Step 4.2](roadmap_large_meshes.md#adjacency)
  builds these rows.
- Return a dense part ID per node and the weight of each part. Report
  part count, largest part and total cut weight in one readback.
- Make assignments independent of lane count, subgroup size and dispatch
  order. Report an impossible cap when even one node exceeds it.

## Plan

1. **Seed the parts.** Sort nodes by Morton code with node ID as the tie
   breaker. Apply Nibe's [weighted runs](https://github.com/phayes/nibe/blob/db9e421b/shaders/device/weighted_runs.wesl)
   to the sorted weights. Measure this partition as the baseline and
   keep it available if refinement fails.
2. **Compare cost-based splits.** Test recursive bisection of sorted
   centroids by surface area and underfill. Use segmented scans and
   reductions for one level at a time. Keep the general split in Nibe.
3. **Refine the labels.** Bind the mesh graph to Nibe's
   [capped propagation](https://github.com/phayes/nibe/blob/db9e421b/shaders/graphs/label_propagation.wesl).
   Compare cut weight and fill after each round. On smaller meshlet
   graphs, also try greedy merging within one workgroup.
4. **Enforce both meshlet caps.** Count distinct [render vertices](roadmap_attributes.md#plan)
   in each part. Split any oversized part deterministically, including
   after a fallback. Compare this with enforcing both limits during
   refinement. Bevy targets 126 triangles per part before its final split.
5. **Consider coarsening only if needed.** If cut weight or fill falls
   well short of METIS, contract matched nodes, partition the coarse
   graph and refine on the way back up. Reconsider a separate graph
   package if this needs a hierarchy of graphs or a second consumer
   needs partitioning without positions.

## Checks

- Use meshes with known shared positions and edges. Check part membership,
  sums and cut weights by hand, including a seam that pushes a part over
  the vertex cap while the triangle count fits.
- Compare assignments across repeated runs at 1, 3, 64, 128 and 256 lanes.
  Check all limits again after refinement and fallback.
- Record cut weight, part count and fill beside offline METIS results
  for the same graphs. For meshlets, also measure border length and
  [triangles per meshlet](https://jcgt.org/published/0012/02/01/paper.pdf).

## Open questions

- How much extra cut weight is acceptable for the fill and border lengths the renderer needs?
- Should each part be connected to keep culling effective?
- Does weighing cut edges during spatial splitting justify reading the graph earlier?
- How many refinement rounds pay for themselves, and should the driver use a fixed count or read a progress counter?

## Prior art

Every Phase 4 plan uses the same labels. **Port** means the [reference list](../prior_art/REFERENCES.md#large-render-meshes-and-meshlets) approves the source for direct ports. **Ideas** means read it and write new code.

| Source | Licence | Use | What to take |
|---|---|---|---|
| [Deterministic Parallel High-Quality Hypergraph Partitioning](https://arxiv.org/abs/2504.12013), Krause, Gottesbüren and Maas, 2025 | Paper | Ideas | Coarsening, refinement and rebalancing made repeatable with sorting, prefix sums and binary search. Compare the admission rule with the refinement in step 3. |
| [Jet: Multilevel Graph Partitioning on Graphics Processing Units](https://arxiv.org/abs/2304.13194), Gilbert, Madduri, Boman and Rajamanickam, 2023, with [code](https://github.com/sandialabs/Jet-Partitioner/tree/9ca1fd0cee1bbb50f59557a787131633e768c2fb) | BSD-3-Clause | Ideas | Label propagation alternating with rebalancing passes. As published it starts from a METIS partition made on the CPU, and its tie-breaking depends on atomics. |
| meshoptimizer [`partition.cpp`](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/partition.cpp) | MIT | Port | `meshopt_partitionClusters` groups clusters greedily and serially under a hard cap. Use it as the quality bar for groups. |
| meshoptimizer [`clusterizer.cpp`](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/clusterizer.cpp) | MIT | Port | `meshopt_buildMeshletsSpatial` sorts boxes per axis and splits by cost under triangle and vertex caps. Step 2 follows it. |
| [nv_cluster_builder](https://github.com/nvpro-samples/nv_cluster_builder/tree/2c5634b1b51e1fb2e43cfc630c590d6807372ce0) | Apache-2.0, archived | Ideas | Recursive bisection with underfill, overlap and adjacency costs and a guaranteed size range. |
| [Partitioning Complex Networks via Size-constrained Clustering](https://arxiv.org/abs/1402.3281), Meyerhenke, Sanders and Schulz, 2014 | Paper | Ideas | Label propagation with an upper bound on cluster size, used for coarsening and for refinement. |
| [Performance-Portable Graph Coarsening](https://par.nsf.gov/servlets/purl/10255451), Gilbert, Acer, Boman, Madduri and Rajamanickam, 2021 | Paper | Ideas | Building the coarse graph by sorting edge triples, compared with hashing. Relevant to step 5. |
| [G-kway](https://tsung-wei-huang.github.io/papers/2025-TODAES-gkway.pdf), Lee, Lin, Huang and others, 2025 | Paper | Ideas | Moving an independent set of nodes and keeping the longest prefix of moves that stays balanced. |
| [Virtual Geometry in Bevy 0.16](https://jms55.github.io/posts/2025-03-27-virtual-geometry-bevy-0-16) | Article | Requirements | Why the reference uses shared-vertex weights, a very small imbalance factor and one part per 126 triangles. |
| RXMesh [patcher](https://github.com/owensgroup/RXMesh/blob/3990228e91df0d5d2b5fcbf91827b3e92256f85d/include/rxmesh/patcher/patcher.cu#L773) and its [kernels](https://github.com/owensgroup/RXMesh/blob/3990228e91df0d5d2b5fcbf91827b3e92256f85d/include/rxmesh/patcher/patcher_kernel.cuh#L57) | BSD-2-Clause | Ideas | A working GPU mesh patcher: one seed per connected component, Lloyd iterations on the face graph and extra seeds for oversized patches. Its seed growth claims faces with compare-and-swap, so the first arrival wins. |
| Manifold [`disjoint_sets.h`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/disjoint_sets.h#L41) and [`collider.h`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/collider.h#L411) | Apache-2.0 | Port | Union-find and 30-bit Morton codes. Manifold has no balanced partitioning. |
| BoolMesh [`collider.rs`](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/manifold/collider.rs#L22) | MPL-2.0 | Ideas | A Rust port of Manifold's Morton codes and tree. |
| Trueform [`partition_faces_by_quota.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/remesh/collapse/partition_faces_by_quota.hpp) | Noncommercial or paid | Ideas | The only face partitioner in the three local checkouts. A part grows breadth-first over shared edges until it holds its quota of faces, then the next part starts. It is serial and ignores cut size. Do not copy its code. |
| Trueform [`label_connected_components.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/topology/label_connected_components.hpp) | Noncommercial or paid | Ideas | Connected-component labelling with union-find. Do not copy its code. |
