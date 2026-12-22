# Phase 4.4. Attributes on corners

**Status:** open for edits that create vertices. [Simplification](surface_simplification.md#preserve-normals-and-other-attributes)
only moves corners to existing vertices, so it keeps attributes in the vertex buffer
and needs none of the buffers below.

Store normals and UVs per face corner so [simplification](roadmap_simplifier.md)
and [meshlet export](roadmap_meshlets.md) can preserve hard edges and
texture seams. Map the caller's [attribute rows](calling.md#attributes-and-constraints)
to the topological vertices produced by [input cleanup](roadmap_general_input.md).
Use the same representation for edits and export in [Phase 4](../ROADMAP.md#phase-4-large-render-meshes-and-meshlets).

## The model

A **wedge** is the set of corners around one vertex that share the same attribute values. A vertex inside a smooth, continuously textured surface has one wedge. A vertex on a UV seam has two. The corner of a cube with hard normals has three.

| Buffer | Rows | Contents |
|---|---|---|
| Corner positions | Three per face | The [topological vertex](roadmap_general_input.md#passes) at each corner. This is the mesh's index buffer. |
| Corner wedges | Three per face | The wedge at each corner. |
| Wedge values | One per wedge | Normal, UV and any other values, at a fixed stride chosen by the caller. |
| Face values | One per face | Material and the caller's tag. |

An edge is a **seam** when the two faces on it use different wedges at either endpoint, or have different materials. Everything else is derived from these four buffers.

## Plan

1. **Import.** Start from the render mesh's vertex and index buffers. [Weld](roadmap_large_meshes.md#welding) the positions. Sort the render vertices by position index and then by the bits of their values, and find runs. Each run is one wedge. Two render vertices that repeat the same values fall into one run, so the edge between them is not a seam.
2. **Classify.** Compare corner wedges across each paired edge and flag seam edges and seam vertices. Count the wedges at each vertex.
3. **Collapse.** Keep the surviving endpoint's values and remap only the affected corner indices.
   - Away from seams, the moved corners adopt the single wedge of the kept vertex.
   - When an interior vertex collapses onto a seam vertex, its corners adopt the wedge that the two faces on the collapsing edge already use at the kept vertex.
   - Along a seam, each side maps its wedge at the removed vertex to the wedge on the same side at the kept vertex. The two faces on the collapsing edge name both pairs.
   - Refuse the collapse when some wedge at the removed vertex has no wedge to adopt.
4. **Flip and split.** A flip is allowed only on an edge that is not a seam, where every corner keeps its vertex's wedge. A split adds one wedge on a plain edge and two on a seam, with interpolated values. This is the one edit that grows the wedge buffer.
5. **Export.** For each cluster, sort the rows of cluster, position and wedge over its corners, remove repeats and scan. The scan gives each render vertex its local index, and a gather fills the vertex buffer. The count of unique rows is the number that must stay within a meshlet's limit of 256 vertices.

## Checks

- A cube with hard normals imports as 8 positions and 24 wedges, with every edge a seam.
- Two render vertices at one position with identical values import as one wedge. Keying on the vertex index instead of the values fails this.
- Importing and exporting as one cluster returns the same value at every corner of every face, bit for bit.
- After a collapse along a UV seam, the corners on each side hold the kept vertex's wedge for that side. The fixture gives the two sides different values, so a swap fails.
- An interior vertex collapsed onto a seam vertex adopts the wedge on its own side.
- A collapse from a vertex with three wedges onto one with two is refused.
- Results are identical at 1, 3, 64, 128 and 256 lanes.

## Open questions

- Should the fixed stride also carry tangents, colours or skinning weights for consumers beyond Bevy's meshlet format?
- Are values compared by exact bits, with signed zeros merged as the [weld](welding.md) does for positions?
- Does a split's new wedge take capacity from the same growth rows as topology?
- Are normals kept from the source, as Bevy does, or recomputed after simplification?

## Prior art

Labels follow the [partitioning plan](roadmap_graph_partitioning.md#prior-art).

| Source | Licence | Use | What to take |
|---|---|---|---|
| meshoptimizer [`simplifier.cpp`](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/simplifier.cpp) | MIT | Port | A position remap from exact bits, a loop linking the render vertices at one position, and a seam collapse that moves both sides together. All flat arrays of indices. |
| [Efficient Implementation of Progressive Meshes](https://hhoppe.com/proj/efficientpm/), Hoppe, 1998 | Paper | Ideas | The model of faces, wedges and vertices used above. |
| [New Quadric Metric for Simplifying Meshes with Appearance Attributes](https://hhoppe.com/proj/newqem/), Hoppe, 1999 | Paper | Ideas | Wedges holding several attribute vectors at one vertex, with an error measured against the surface. |
| Lagrange [attributes](https://opensource.adobe.com/lagrange-docs/user/core/attributes) | Not checked | Ideas | Indexed attributes: an index per corner into a value buffer, kept apart from the position indices and unified into one index buffer for rendering. |
| [Edgebreaker on a Corner Table](https://faculty.cc.gatech.edu/~jarek/papers/CornerTable.pdf), Rossignac, Safonova and Szymczak | Paper | Ideas | Topology as two integer arrays per corner. A wedge array sits beside them. |
| Manifold [`Halfedge::propVert`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/shared.h#L271) and the [mesh contract](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/include/manifold/mesh.h#L33) | Apache-2.0 | Port | One property vertex per corner, stored beside the position vertex. Merge vectors that recover position identity without comparing floats. |
| Manifold [`DedupePropVerts`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/impl.cpp#L250) and [`Continuous`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/edge_op.cpp#L284) | Apache-2.0 | Port | Merging property vertices with equal values, and the test for a seam edge. It merges with union-find. Use sorting and runs here. |
| Manifold [`CollapseEdge`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/edge_op.cpp#L1072), [`SplitQuad`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/edge_op.cpp#L772) and [`GetMeshGLImpl`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/impl.h#L569) | Apache-2.0 | Port | Rewiring corners from the removed vertex's properties to the kept vertex's on each side. Interpolating a property for a split. Emitting one render vertex per distinct pair of position and property. |
| BoolMesh [`dedupe_values`](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/manifold/mod.rs#L262) and [`annotate`](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/values.rs#L39) | MPL-2.0 | Ideas | The same model in Rust with one generic value per corner, and attribute transfer through a Boolean. |
| Trueform [`feature_handler.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/remesh/feature_handler.hpp) and [`return_source_ids.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/reindex/return_source_ids.hpp) | Noncommercial or paid | Ideas | Region labels turned into protected edges, and returning source indices so the caller transfers attributes. It has no corner attributes. Do not copy its code. |
