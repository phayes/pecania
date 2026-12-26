# Phase 4.2. Large meshes

**Status:** open for operations other than simplification. The
[level-of-detail build](meshlets.md#build-levels-of-detail) already simplifies a large
mesh in groups with locked borders that change from level to level.
[`Runtime::simplify`](surface_simplification.md) reduces a whole mesh at once, without patches.

Process a million-triangle mesh in flat buffers shared by all workgroups.
Build editable topology only for patches with locked borders. Give each
patch one writer and move borders between rounds. Extend the [device pass](host.md#order-rows-across-workgroups)
to cover multi-column sorts, scans and reductions for [Phase 4](../ROADMAP.md#phase-4-large-render-meshes-and-meshlets).

## Welding

**Done.** [`Runtime::weld`](welding.md) gives every vertex a dense position index, for a
mesh of any size. It uses a hash table shared by all workgroups instead of the 24 sorting
passes first planned. See the [performance plan](roadmap_performance.md#6-weld-across-workgroups).

## Adjacency

**Done for faces.** [`Runtime::edge_ring`](index_lists.md) links the faces on each edge and
counts border, paired, flipped and crowded edges. `Runtime::vertex_corners` lists the faces
around each vertex. Both take an index list of any size, without building an editable mesh.

Still to do for partitioning:

1. Emit the weighted pairs for the [partitioning driver](roadmap_graph_partitioning.md#what-callers-get).
   For patches, use faces joined by paired edges. For triangles or
   meshlets, sort and deduplicate (position, node) rows, then pair the
   distinct nodes at each position. Emit both directions for each pair.
   Use [Nibe's CSR assembly](https://github.com/phayes/nibe/blob/db9e421b/shaders/graphs/csr.wesl)
   to sum repeated weights and write the compressed rows.

A position shared by k distinct nodes creates k(k−1) directed rows.
Check the count before allocation and choose a limit or a fallback to
shared edges for extreme fans.

## Vertex fields

**Done.** [`Runtime::vertex_fans`](index_lists.md#compute-normals-smoothing-and-curvature)
computes normals, uniform smoothing and curvature for every vertex at once, so none of them
needs patches.

## Sampling and comparison

**Done.** [`Runtime::surface_sampler`](index_lists.md#pick-random-points-and-compare-two-meshes)
picks evenly spread random points on a mesh of any size, and `PreparedSurface::distance_from`
measures how far they are from another mesh.

## Patches

Run an existing single-workgroup operation over a mesh too large for one workgroup.

1. **Partition.** Use the [4.1 driver](roadmap_graph_partitioning.md#plan) to keep each patch within the limits of the operation.
2. **Find borders.** Write a row of position and patch for every corner, sort and remove duplicates. A position that appears with more than one patch is a border. This is the rule in Bevy's [`lock_group_borders`](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/from_mesh.rs#L491).
3. **Copy out.** Compact each patch's faces, weld its vertices to local indices and write one packed mesh input per patch, with border vertices pinned and a map from local to global indices.
4. **Edit.** Build the patch meshes as a batch and edit their interiors.
5. **Merge.** Count the surviving faces per patch, scan and emit them with global indices. An operation that creates vertices also allocates their global indices from a scan.
6. **Repeat.** Partition again from different seeds or with the old borders weighted to fall inside parts. Vertices locked in one round are free in the next.

One counter readback per round sizes the buffers for the next round. Everything else stays on the GPU.

Simplification once used a shorter route that other index-list operations could share. It
[sorted triangles](https://github.com/phayes/pecania/blob/0f9b1f4/shaders/simplification/patches.wesl)
along a curve through space and cut the list at even intervals, so it needed no partitioner,
copy or readback. Moving the curve's grid moved the cuts between passes.

Simplification now [works on the whole mesh at once](roadmap_performance.md#8-simplify-one-large-mesh),
which is about twice as fast. Consider that first for other operations with small, local edits.

## Checks

- On a grid with a known number of border and interior edges, the adjacency rows match values worked out by hand.
- Copying patches out and merging them back with no edit reproduces the input faces.
- A closed mesh simplified per patch and merged has no border edges. A crack at a patch border fails this.
- After two rounds, some vertices that were locked in the first round are gone, and a closed mesh reaches a reduction that one fixed partition cannot.
- Every check repeats at 1, 3, 64, 128 and 256 lanes with identical output.

## Open questions

- Remeshing would need a ring of read-only faces around each patch. How should they get it? Simplification in patches worked without one, because locked border vertices did not move.
- Which moves borders most effectively, new seeds, higher weights on old borders or advancing a front a few layers at a time? A front costs one round of label passing per layer with Nibe's graph primitives.
- How much of a patch may be border before a round stops paying? Trueform keeps at least 12,000 faces per part so the frozen border stays a small share. One workgroup mesh holds at most 21,845 faces, and a meshlet group about 1,000.
- Do `shaders/patches/`, `shaders/parallel/`, `geom::exact`, `spatial::morton` and the unpacked records in `shaders/topology/` (`csr`, `directed_edge`, `edge`, `edge_group` and `face`) get reused, or retired with the examples that import them once this step lands?
- How large can a batch of patches be before per-mesh capacity dominates memory?

## Prior art

Labels follow the [partitioning plan](roadmap_graph_partitioning.md#prior-art).

| Source | Licence | Use | What to take |
|---|---|---|---|
| [GPGPU-Parallel Re-indexing of Triangle Meshes with Duplicate-Vertex and Unused-Vertex Removal](https://arxiv.org/abs/2109.09812), Wald, 2021 | Paper | Ideas | Welding as sort, mark, scan and scatter. The welding steps above follow it. |
| [Parallel unstructured mesh adaptation using iterative remeshing and repartitioning](https://www.scipedia.com/wd/images/b/be/Draft_Soriano_273551634_2265_RR-9307.pdf), Cirrottola and Froehly | Paper | Ideas | Remesh interiors with interfaces frozen, then advance the interfaces by a few element layers so the old ones land inside a part. It reuses an unmodified serial kernel. |
| [External Memory Management and Simplification of Huge Meshes](https://vcg-legacy.isti.cnr.it/Publications/2003/CRMS03/oemm_tvcg.pdf), Cignoni, Montani, Rocchini and Scopigno, 2003 | Paper | Ideas | Why fixed block borders hurt simplification, and loading a region with a margin as the fix. |
| [Billions of triangles in minutes](https://zeux.io/2025/09/30/billions-of-triangles-in-minutes/), Kapoulkine, 2025 | Article | Ideas | The cluster, group, lock and regroup cycle at very large scale on CPU threads. |
| [Dynamic Mesh Processing on the GPU](https://dspace.mit.edu/handle/1721.1/164757), Mahmoud, Porumbescu and Owens, 2025, with RXMesh [ribbons](https://github.com/owensgroup/RXMesh/blob/3990228e91df0d5d2b5fcbf91827b3e92256f85d/include/rxmesh/patcher/patcher.cu#L675), [patch locks](https://github.com/owensgroup/RXMesh/blob/3990228e91df0d5d2b5fcbf91827b3e92256f85d/include/rxmesh/patch_lock.h) and [scheduler](https://github.com/owensgroup/RXMesh/blob/3990228e91df0d5d2b5fcbf91827b3e92256f85d/include/rxmesh/patch_scheduler.h) | BSD-2-Clause | Ideas | Patch-local storage, ribbons as read-only layers and patch slicing. Its conflict handling uses spin locks and a patch queue, so results depend on timing. |
| [Thread Parallelism for Highly Irregular Computation in Anisotropic Mesh Adaptation](https://arxiv.org/abs/1505.04694), Rokos, Gorman, Jensen and Kelly, 2015 | Paper | Ideas | Rounds of independent sets with mesh changes committed as deferred updates. |
| Manifold [`CreateHalfedges`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/impl.cpp#L337) and [`SortVerts`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/sort.cpp#L322) | Apache-2.0 | Port | Pairing half-edges by sorting a key of direction, smaller vertex and larger vertex. Morton ordering of vertices. |
| Manifold [`MergeMeshGLP`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/sort.cpp#L80) | Apache-2.0 | Port | Welding within a tolerance, limited to vertices on open edges: Morton sort, a box query and union-find. A model if the exact weld ever needs a tolerance. |
| Trueform [`partition_faces_by_quota.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/remesh/collapse/partition_faces_by_quota.hpp) and [`collapse_to_target_parallel.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/remesh/collapse/collapse_to_target_parallel.hpp) | Noncommercial or paid | Ideas | The closest local example of the patch scheme: partition the faces, freeze the vertices on part borders, collapse every part in parallel, then run a serial pass over the border region. Here a second round with new borders replaces that serial pass. Do not copy its code. |
| BoolMesh [`edge_topology`](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/manifold/hmesh.rs#L24) | MPL-2.0 | Ideas | The shortest example of adjacency from sorted edge rows. Lone edges become borders. |
| Trueform [`compute_face_membership.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/topology/structures/compute_face_membership.hpp) and [`make_unique_index_map.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/core/algorithm/make_unique_index_map.hpp) | Noncommercial or paid | Ideas | Faces around each vertex by count, scan and scatter. Welding by sort and unique. Do not copy its code. |
