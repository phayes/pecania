# Phase 4.3. General triangle input

**Status:** open for operations that need a clean manifold, such as smoothing and
remeshing. [Simplification](surface_simplification.md) and [meshlets](meshlets.md)
accept irregular input as it is.

Convert indexed render geometry into oriented manifold pieces for
[Phase 4](../ROADMAP.md#phase-4-large-render-meshes-and-meshlets).
Use the [adjacency rows](roadmap_large_meshes.md#adjacency) to cut irregular
edges and split pinched fans before [building topology](../shaders/mesh/build.wesl).
Preserve the source winding and a map back to the input. Lock new cut
boundaries so that independent [simplification](roadmap_simplifier.md#plan)
cannot open cracks.

## Passes

Each pass reads flat rows and writes flat rows. None needs an editable mesh.

1. **Drop degenerate faces. Done** in [`Runtime::clean_triangles`](index_lists.md).
2. **Drop repeated faces. Done** in the same pass, with a hash table instead of a sort.
3. **Separate mirrored faces.** A render mesh draws a two-sided surface as a face and its mirror image, the same three positions in the opposite winding. Keep both. Give the higher face index of each mirrored pair a layer bit and carry the bit in the edge rows, so a face is paired only with faces of its own layer. The two sides become two sheets. Without this rule a face and its mirror would pair on all three edges and form a closed piece that the validator refuses.
4. **Cut irregular edges.** `Runtime::edge_ring` already finds and counts them. In the sorted edge rows of one layer, an edge with more than two faces, or with two faces travelling the same way, becomes a border for each of its faces.
5. **Leave winding alone.** The winding of a render mesh decides which side is drawn, so inconsistent neighbours are cut, never flipped. Callers with geometry only can flip to a consistent orientation first, with [`EdgeRingPass::orient_triangles`](index_lists.md#make-neighbors-face-the-same-way).
6. **Split pinched vertices.** Connect corners across paired edges at each position. Use [Nibe's component labels](https://github.com/phayes/nibe/blob/db9e421b/shaders/graphs/components.wesl) to identify each fan by its smallest corner. Keep the original vertex for the fan with the smallest label. Count, scan and allocate one vertex for each other fan.
7. **Write the maps.** For each output vertex, its position index and source vertex. For each output face, its source face. Flag every vertex and border edge that a cut created.
8. **Report.** Faces dropped for each reason, edges cut, vertices split and the number of pieces, in one readback. The pieces are the connected components of faces over paired edges, from the same primitive.

The output has three kinds of vertex identity. A position is shared by everything at one point in space. A topological vertex is one fan at that position. A render vertex also carries [attributes](roadmap_attributes.md). Later steps name which one they mean.

## Checks

Build each fixture by hand and compare with counts worked out on paper.

- Three triangles on one edge.
- Two tetrahedra touching at one vertex, which has two closed fans and no border edge.
- Two triangles sharing only a vertex.
- A repeated triangle and a triangle that names one position twice. Each leaves one face or none.
- A triangle and its mirror image, which come out as two pieces of one face with three border edges each.
- A two-sided quad of four triangles, which comes out as two sheets of two triangles each.
- A Möbius strip, which cannot be oriented and must be cut.
- A quad whose two triangles disagree on winding.

For every fixture the output passes the strict validator, each output face maps to its source face and the report matches the expected counts. A clean manifold input passes through unchanged. Results are identical at 1, 3, 64, 128 and 256 lanes.

## Open questions

- At an edge with four faces, Manifold pairs the faces two by two in index order and keeps two regular edges. Cutting all four apart is simpler and locks more vertices. Which gives better simplification on real assets?
- How many labelling rounds should run between checks of the change flag? Measure fan graphs and whole pieces separately. Publish labels only after convergence.
- A triangle with three distinct positions on one line passes these passes and has no usable plane. Does it get dropped here or refused by the simplifier's existing plane tests?
- Can matching collapses on both sides of a cut safely replace some of the boundary locks?

## Prior art

Labels follow the [partitioning plan](roadmap_graph_partitioning.md#prior-art).

| Source | Licence | Use | What to take |
|---|---|---|---|
| Manifold [`CreateHalfedges`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/impl.cpp#L337) | Apache-2.0 | Port | Turning a triangle list into paired half-edges by sorting. It pairs the faces on an edge with four faces two by two and removes opposed duplicate triangles. |
| Manifold [`SplitPinchedVerts`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/edge_op.cpp#L1190) and [`DedupeEdges`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/edge_op.cpp#L1295) | Apache-2.0 | Port | Labelling each fan by its smallest half-edge so the split is repeatable. Removing duplicate edges by duplicating a vertex. |
| Draco [`CornerTable::Init`](https://github.com/google/draco/blob/d6c1acf366a9c8745e6f1e96d94c2ddcad279e21/src/draco/mesh/corner_table.cc) | Apache-2.0 | Ideas | The whole cleanup in one place: it refuses to pair mirrored faces, turns irregular edges into borders, creates new vertices for pinched fans with a map to the original and skips degenerate faces. |
| CGAL [Polygon Mesh Processing repair](https://doc.cgal.org/latest/PMP_Mesh_repair/index.html) | GPL or commercial | Ideas | The clearest statement of which vertices to duplicate when orienting and repairing a polygon soup. |
| meshoptimizer [`simplifier.cpp`](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/simplifier.cpp#L296) | MIT | Port | The tolerant option. It classifies each vertex as manifold, border, seam, complex, fringe or locked from whether the opposite directed edge exists. |
| VCGlib [`clean.h`](https://github.com/cnr-isti-vclab/vcglib/blob/ad28ec1fd6f88c62416c6c429ed529b4f2f1daf6/vcg/complex/algorithms/clean.h) | GPL | Ideas | Finding duplicate faces by sorting vertex triples. Its edge repair deletes faces and repeats until clean, which needs a check on the CPU every pass. |
| Trueform [`compute_unique_faces_mask.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/topology/compute_unique_faces_mask.hpp) | Noncommercial or paid | Ideas | Marking repeated faces so the smallest face index survives. It treats a mirrored face as a repeat and drops it, which suits solids and not two-sided render surfaces. Do not copy its code. |
| libigl [`extract_manifold_patches.h`](https://github.com/libigl/libigl/blob/fef4d6da6a192c91eed6b269c3e9c420c495907a/include/igl/extract_manifold_patches.h) | MPL-2.0 | Ideas | A patch as a maximal set of faces joined through regular edges, which is connected-component labelling. |
| Trueform [`split_non_manifold_vertices.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/topology/split_non_manifold_vertices.hpp), [`make_vertex_fan_mint_offsets.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/topology/split/make_vertex_fan_mint_offsets.hpp) and [`make_consistent_face_orientation_plan.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/topology/orientation/make_consistent_face_orientation_plan.hpp) | Noncommercial or paid | Ideas | One vertex per fan with a map back, new vertex counts followed by a prefix scan, and deciding every flip from the untouched input before applying any. Do not copy its code. |
| BoolMesh [`edge_topology`](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/manifold/hmesh.rs#L24), [`split_pinched_vert`](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/simplification/mod.rs#L93) and [`dedupe_edges`](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/simplification/dedup.rs#L100) | MPL-2.0 | Ideas | Rust versions of Manifold's checks and cleanup. `edge_topology` rejects an edge with more than two faces. |
