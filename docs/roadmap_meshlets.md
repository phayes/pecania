# Phase 4.6. Meshlets in the Bevy Meshlet Format

**Status:** the [hierarchy](meshlets.md) is done, with its own tables and
meshoptimizer's compression. Writing the Bevy Meshlet Format was dropped. The plan is
kept for its description of that format.

Build a meshlet hierarchy on the GPU and write a version 3 asset that
Bevy can load. This final step of [Phase 4](../ROADMAP.md#phase-4-large-render-meshes-and-meshlets)
combines the partitioner, patch editor, vertex maps and simplifier.
Keep the file writer independent of Bevy.

## The Bevy Meshlet Format

A meshlet is a cluster of at most 128 triangles and 256 vertices with its own compressed vertices and 8-bit indices. Meshlets are simplified in groups to make coarser meshlets, level after level. At run time Bevy walks a tree of groups and draws a meshlet when its own error is too small to see and the error of the group that replaced it is not.

The Bevy Meshlet Format is the layout that Bevy's [asset](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/asset.rs) defines. This plan targets format version 3, read at Bevy `5c485c4`. A `.meshlet_mesh` file holds these parts in order:

| Part | Size | Contents |
|---|---|---|
| Magic number | 8 bytes | `1717551717668` |
| Format version | 8 bytes | `3` |
| Bounding box of the mesh | 24 bytes | Centre and half extent |
| Tree depth | 4 bytes | |
| One LZ4 frame | Varies | Seven arrays, each a 64-bit count followed by its elements |

The frame holds the arrays in this order:

| Array | Element size | Contents |
|---|---|---|
| Vertex positions | 4 bytes | One bit stream of quantised positions. Each meshlet has its own bit width per axis. |
| Vertex normals | 4 bytes | Octahedral, as two signed 16-bit values |
| Vertex UVs | 8 bytes | Two floats, uncompressed |
| Indices | 1 byte | Local to a meshlet |
| Tree nodes | 400 bytes | Eight children per node: a box, error and child offset each, then a sphere each, then the child counts |
| Meshlets | 32 bytes | Offsets into the arrays above, vertex and triangle counts, bit widths, the quantisation factor and the minimum per axis |
| Culling data | 48 bytes | A box with the meshlet's error, and the sphere of its group |

The header and counts are little-endian. Array elements are written as they sit in memory. The sizes follow from Bevy's struct definitions.

Read the arrays back and write the file from Rust. Target the version
accepted by the reference loader and update the writer when that format
changes. Keep the renderer's node layout, position bit stream, normal
encoding and single UV set in the export step.

## Following Bevy's builder

Every row is a stage of [`from_mesh`](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/from_mesh.rs#L64), in order.

| Stage | Bevy uses | Here | Step |
|---|---|---|---|
| Accept the mesh and pack its vertices | Its own mesh type | Cleanup pass and wedge import | [4.3](roadmap_general_input.md), [4.4](roadmap_attributes.md) |
| Give vertices at one position one index | meshoptimizer `generate_position_remap` | Weld across workgroups | [4.2](roadmap_large_meshes.md#welding) |
| Find triangles that share a position | Hash maps | Sort and reduce by key | [4.2](roadmap_large_meshes.md#adjacency) |
| Split triangles into meshlets | METIS, then meshoptimizer `build_meshlets` | Spatial split and capped refinement, then the meshlet builder below | [4.1](roadmap_graph_partitioning.md), 4.6 |
| Bound each meshlet | meshoptimizer `compute_meshlet_bounds` | Reduce bounds per meshlet | 4.6 |
| Find meshlets that share a position | Hash maps | Sort and reduce by key | [4.2](roadmap_large_meshes.md#adjacency) |
| Group about 8 meshlets | METIS | The same driver on a small graph | [4.1](roadmap_graph_partitioning.md) |
| Lock positions used by two groups | A claim array filled in order | Sort and remove repeats | [4.2](roadmap_large_meshes.md#patches) |
| Simplify each group to half | meshoptimizer `simplify_with_attributes_and_locks` on a thread pool | One workgroup per group | [4.2](roadmap_large_meshes.md#patches), [4.5](roadmap_simplifier.md) |
| Set the group's error | The larger of the simplifier's error and its meshlets' errors | A reduction per group | 4.6 |
| Split each simplified group into meshlets | The same two libraries | The same two passes | 4.1, 4.6 |
| Retry groups that could not be simplified | A queue on the CPU | Counters read back once per level | 4.6 |
| Build a tree of groups, eight children per node | A recursive split on the CPU | A wide tree built on the GPU | 4.6 |
| Compress the vertices of each meshlet | The `bitvec` crate | Bit packing | 4.6 |
| Check the hierarchy | Assertions in `verify_bvh` | WESL checks with a report | 4.6 |
| Write the file | `lz4_flex` | A Rust writer | 4.6 |

## Plan

1. **Meshlet builder.** Turn each part from [step 4.1](roadmap_graph_partitioning.md) into a meshlet. Its vertices are the unique pairs of position and wedge among its corners, as in the [export step](roadmap_attributes.md#plan). Check both size limits before writing 8-bit local indices. Return any oversized part to the [deterministic split](roadmap_graph_partitioning.md#plan).
2. **Bounds.** Reduce a box and an [enclosing sphere](https://github.com/phayes/nibe/blob/db9e421b/shaders/geom/sphere_reduce.wesl) per meshlet. Merge each group's spheres in meshlet order with [`sphere_merge`](https://github.com/phayes/nibe/blob/db9e421b/shaders/geom/sphere.wesl). Compare with [Bevy's bounds](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/from_mesh.rs#L671).
3. **Errors.** A group's error is the larger of the simplifier's [reported error](roadmap_simplifier.md#plan) and the errors of its meshlets. Meshlets cut from a simplified group inherit that group's sphere and error. Errors therefore never decrease on the way up.
4. **Tree.** Sort each level's groups along a Morton curve. Use [Nibe's eight-way plan](https://github.com/phayes/nibe/blob/db9e421b/shaders/spatial/wide_tree.wesl) to reduce bounds and errors. Join the levels, place the root at index zero, keep each group's meshlets contiguous and record the depth in the header.
5. **Bit packing.** Quantise positions on a single grid for the whole mesh. Compute each meshlet's minimum and bit width per axis, then use [packed arrays](https://github.com/phayes/nibe/blob/db9e421b/shaders/collections/device/packed_array.wesl) to write the offsets in Bevy's order. Align each meshlet to a word boundary to keep writes disjoint. Pack octahedral normals as two signed 16-bit values and copy UVs unchanged.
6. **Output allocation.** Every level appends meshlets, indices, vertices and groups. Count, scan and emit, as [device-wide extraction](field_extraction.md#device-wide-extraction) does. Read back one small set of counters per level. They size the next level, end the loop and drive the retry rule.
7. **Level loop.** Connect, group, lock, copy out, simplify, set errors, split, append. A group is stuck when it is a single meshlet or keeps more than 60% of its triangles. Stuck groups rejoin the queue while enough other triangles made progress, and form a last level otherwise.
8. **Checks in WESL.** Check that errors never decrease towards the root, parent spheres enclose their children, each meshlet is reachable once and all size limits hold.
9. **Writer.** Write the [file header](#the-bevy-meshlet-format) and the seven arrays in a single LZ4 frame.
10. **Format reference.** Publish the layouts as a reference page that names the format version, so other tools can read and write the format without reading Bevy's source.

## Checks

- Bevy's loader accepts the file and its meshlet example renders it.
- Every meshlet has at most 128 triangles and 256 vertices, and every index is below its vertex count.
- Unpacking the positions of every meshlet returns the quantised source values. A position shared by two meshlets unpacks to identical values in both.
- The hierarchy checks of step 8 pass. A fixture with one error deliberately lowered fails them.
- For a closed input mesh, the meshlets of each level form a closed surface.
- Check quantisation on negative coordinates and constant axes. Test the last packed word for out-of-bounds reads when a bit width is zero.
- Check culling bounds against decoded positions and compare level selection under changes of instance scale.
- Results are identical at 1, 3, 64, 128 and 256 lanes.
- Measure dispatch count and peak storage per level on a million-triangle input.
- Beside an asset that Bevy builds from the same mesh, record triangles per level, triangles per meshlet and image difference at fixed distances.

## Open questions

- Should quantisation match the reference bit for bit, so the two assets can be compared array by array?
- Is a group always about 8 meshlets? The reference notes that Nanite uses 8 to 32.
- Does a tree built bottom-up along a Morton curve cull as well as the reference's balanced split by cost? Compare node visits on the same asset.
- Does Nibe's octahedral encoding produce the same bits as Bevy's?
- When the two wgpu versions meet, can the arrays stay on the GPU?
- Which LZ4 dependency does the writer use, and does it sit behind a Cargo feature? Bevy uses `lz4_flex`.

## Prior art

Labels follow the [partitioning plan](roadmap_graph_partitioning.md#prior-art).

| Source | Licence | Use | What to take |
|---|---|---|---|
| Bevy [`from_mesh.rs`](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/from_mesh.rs) and [`asset.rs`](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/asset.rs) | MIT or Apache-2.0 | Port | The reference for every stage and for the file format. |
| [Virtual Geometry in Bevy 0.15](https://jms55.github.io/posts/2024-11-14-virtual-geometry-bevy-0-15) | Article | Requirements | Why positions are stored relative to each meshlet at a variable width with one quantisation factor for the mesh, and how errors and spheres are chosen. |
| meshoptimizer [`clusterlod.h`](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/demo/clusterlod.h) | MIT | Port | The whole pipeline in one header, with its fallbacks for groups that cannot be simplified. |
| meshoptimizer [README](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/README.md) | MIT | Port | The meshlet builders, including the spatial one, and the bounds and meshlet encoding functions. |
| [nv_cluster_lod_builder](https://github.com/nvpro-samples/nv_cluster_lod_builder/tree/e27f05a8cb3d4537f0fd4dd40f6f28d0fcd8fb7b) | Apache-2.0, archived | Ideas | Why a sphere must enclose the geometry it was generated from, and the rule for choosing a level. |
| [Nanite: A Deep Dive](https://advances.realtimerendering.com/s2021/Karis_Nanite_SIGGRAPH_Advances_2021_final.pdf), Karis, Stubbe and Wihlidal, 2021 | Slides | Ideas | The original description of clusters, groups, locked borders and the error rules. |
| [H-PLOC](https://gpuopen.com/download/publications/HPLOC.pdf), Benthin, Meister and others, 2024 | Paper | Ideas | Building a tree on the GPU and converting it to wide nodes. As published it uses 64-bit Morton keys and wave intrinsics. |
| [Efficient Incoherent Ray Traversal on GPUs Through Compressed Wide BVHs](https://research.nvidia.com/publication/2017-07_efficient-incoherent-ray-traversal-gpus-through-compressed-wide-bvhs), Ylitie, Karras and Laine, 2017 | Paper | Ideas | Collapsing a binary tree into nodes of eight by cost. |
| [Performance Comparison of Meshlet Generation Strategies](https://jcgt.org/published/0012/02/01/paper.pdf), Jensen, Frisvad and Bærentzen, 2023 | Paper | Ideas | Measures for judging a meshlet builder. |
| [nanite-webgpu](https://github.com/Scthe/nanite-webgpu/tree/b9cd33f65bb3cdba0464717e0fa621d330d2116f) | MIT | Ideas | A WebGPU renderer of this kind. Its hierarchy is built on the CPU with meshoptimizer and METIS. |
| Manifold [`CreateRadixTree`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/collider.h#L128), [`BuildInternalBoxes`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/collider.h#L275) and [`SortGeometry`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/sort.cpp#L248) | Apache-2.0 | Port | A binary tree from Morton codes, boxes merged bottom-up with an atomic counter, and faces sorted along a Morton curve. |
| BoolMesh [`collider.rs`](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/manifold/collider.rs#L104) | MPL-2.0 | Ideas | The same tree in Rust. |
| Trueform [`build_aabb_nodes.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/spatial/tree/build_aabb_nodes.hpp) | Noncommercial or paid | Ideas | A tree with a chosen number of children per node, built top-down on the CPU. Do not copy its code. |
