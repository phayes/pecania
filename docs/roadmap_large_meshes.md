# Phase 4.2. Large meshes

**Status:** open for operations other than simplification. The
[level-of-detail build](meshlets.md#build-levels-of-detail) already simplifies a large
mesh in groups with locked borders that change from level to level.

Process a million-triangle mesh in flat buffers shared by all workgroups.
Build editable topology only for patches with locked borders. Give each
patch one writer and move borders between rounds. Extend the [device pass](host.md#order-rows-across-workgroups)
to cover multi-column sorts, scans and reductions for [Phase 4](../ROADMAP.md#phase-4-large-render-meshes-and-meshlets).

## Welding

Give every vertex a dense position index, for a mesh of any size.

1. Write one row per vertex with the bits of x, y and z as three key columns and its index as the payload.
2. Sort the rows stably. Use all three columns in [Nibe's sort](https://github.com/phayes/nibe/blob/db9e421b/docs/tutorial/sort.md#sort-several-columns). Mark each row whose key differs from the previous one.
3. Scatter the marks back to the first vertex of each run and scan them in input order. The scan gives dense indices in order of first occurrence.
4. Gather the index of each vertex's run to fill the remap.

The [performance plan](roadmap_performance.md#6-weld-across-workgroups) proposes a shared
hash table instead, which avoids the 24 sorting passes. Try that first.

Match the [workgroup weld](welding.md) for `unique`, `remap` and `source`. Merge signed zeros before comparing bits and let the first occurrence win.

## Adjacency

Build the relations between faces from an indexed triangle list, without building an editable mesh.

1. Write three rows per face. The key columns are the smaller position index, the larger one and the direction of travel. The payload is the face and corner.
2. Sort, then find runs of equal undirected edges.
3. A run of one is a border edge. A run of two with opposite directions pairs two faces. Anything else goes to the [cleanup pass](roadmap_general_input.md).
4. Count faces per position, scan and scatter to get the faces around each vertex as compressed rows.
5. Emit the weighted pairs for the [partitioning driver](roadmap_graph_partitioning.md#what-callers-get).
   For patches, use faces joined by paired edges. For triangles or
   meshlets, sort and deduplicate (position, node) rows, then pair the
   distinct nodes at each position. Emit both directions for each pair.
   Use [Nibe's CSR assembly](https://github.com/phayes/nibe/blob/db9e421b/shaders/graphs/csr.wesl)
   to sum repeated weights and write the compressed rows.

A position shared by k distinct nodes creates k(k−1) directed rows.
Check the count before allocation and choose a limit or a fallback to
shared edges for extreme fans.

## Patches

Run an existing single-workgroup operation over a mesh too large for one workgroup.

1. **Partition.** Use the [4.1 driver](roadmap_graph_partitioning.md#plan) to keep each patch within the limits of the operation.
2. **Find borders.** Write a row of position and patch for every corner, sort and remove duplicates. A position that appears with more than one patch is a border. This is the rule in Bevy's [`lock_group_borders`](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/from_mesh.rs#L491).
3. **Copy out.** Compact each patch's faces, weld its vertices to local indices and write one packed mesh input per patch, with border vertices pinned and a map from local to global indices.
4. **Edit.** Build the patch meshes as a batch and edit their interiors.
5. **Merge.** Count the surviving faces per patch, scan and emit them with global indices. An operation that creates vertices also allocates their global indices from a scan.
6. **Repeat.** Partition again from different seeds or with the old borders weighted to fall inside parts. Vertices locked in one round are free in the next.

One counter readback per round sizes the buffers for the next round. Everything else stays on the GPU.

## Checks

- The weld across workgroups and the workgroup weld return the same three buffers on inputs small enough for both.
- On a grid with a known number of border and interior edges, the adjacency rows match values worked out by hand.
- Copying patches out and merging them back with no edit reproduces the input faces.
- A closed mesh simplified per patch and merged has no border edges. A crack at a patch border fails this.
- After two rounds, some vertices that were locked in the first round are gone, and a closed mesh reaches a reduction that one fixed partition cannot.
- Every check repeats at 1, 3, 64, 128 and 256 lanes with identical output.

## Open questions

- Does simplification need a ring of read-only faces around each patch? Locked border vertices do not move, so the plan assumes not. Smoothing and remeshing would need it.
- A weld key of three full columns costs 24 radix passes, at four bits a pass. Is sorting by a hash of the position and comparing exactly within equal hashes cheaper?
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
