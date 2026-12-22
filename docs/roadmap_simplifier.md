# Phase 4.5. Simplifier parity

**Status:** done in another way. [Surface simplification](surface_simplification.md) is
now a port of meshoptimizer's simplifier, which works on index lists instead of the
mesh structure that this plan assumes. The plan is kept for its notes and sources.

Extend [surface simplification](surface_simplification.md) to collapse
along borders and seams, include weighted attributes in the cost and
report absolute error. Use [input cleanup](roadmap_general_input.md)
and [corner attributes](roadmap_attributes.md) to simplify the locked
groups needed by [Phase 4](../ROADMAP.md#phase-4-large-render-meshes-and-meshlets).

## What the reference asks for

Bevy's [`simplify_meshlet_group`](https://github.com/bevyengine/bevy/blob/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet/from_mesh.rs#L526) makes one call per group to `simplify_with_attributes_and_locks`.

- The target is half the triangles. There is no error limit.
- Vertices shared with another group are locked.
- The three components of the normal are attributes with weight 0.5 each.
- The `Sparse` option says the group uses a small part of a large vertex buffer.
- The `ErrorAbsolute` option returns the error in the units of the positions.
- A group that keeps more than 60% of its triangles counts as stuck.

## Plan

1. **Classify vertices.** Classify each vertex as interior, border, seam or locked. Pins, vertices flagged by the cleanup pass and vertices with three or more wedges are locked.
2. **Use a collapse table.** A vertex may collapse only onto a kind that the target keeps afterwards. Interior vertices collapse onto anything. Border vertices collapse onto border or locked vertices, along a border edge. Seam vertices collapse onto seam or locked vertices, along a seam edge. Locked vertices never move. Apply this table after cutting irregular neighbourhoods apart.
3. **Add planes for borders and seams.** For every border or seam edge, add to both endpoint clusters a plane that contains the edge and is perpendicular to its face, weighted by the edge length. Without it nothing stops a border from shrinking inward. Add support for weighted rows to the cluster.
4. **Collapse open fans.** A border collapse deletes one vertex, two edges and one face. Extend the count check, link test and claimed neighbourhood to handle open fans alongside interior collapses.
5. **Collapse seams.** Remap the wedges on both sides in the same edit, as the [attribute plan](roadmap_attributes.md#plan) describes. Claim both sides in a single edit.
6. **Weight the attributes.** Extend the scalar cost to several values per wedge with a weight for each. Start from the existing form, a mean and a sum of squared deviations per value, which needs no solve. Compare it on hard edges with the form meshoptimizer uses, where each attribute is a linear function over each face. Endpoint placement only evaluates either one.
7. **Report an error.** Convert the largest accepted cost in a run to a distance. Add an error limit to the request so a run can stop early.
8. **Decide on area weights.** Compare uniform weights with face planes weighted by the square root of their area on meshes with uneven triangle sizes.

The error in step 7 measures distances to original face planes. It
cannot bound the distance between surfaces. As a separate diagnostic,
measure the greatest distance from a removed vertex to its replacement
surface.

## Checks

- A flat open grid with its four corners pinned loses border vertices, and every remaining border vertex lies on the original outline.
- A flat disc without pins keeps its enclosed area within a stated fraction. It fails if the border planes are missing.
- A cylinder with one UV seam is reduced along the seam. Every remaining seam vertex still has two wedges, and the UVs on each side match values worked out by hand.
- A cube with hard normals and subdivided faces reduces to 12 triangles with its eight corners in place when normals carry weight.
- A pyramid whose apex collapses onto a base vertex reports the distance worked out by hand from its side planes.
- The reported error never decreases when the edit limit of the same job is raised.
- The same locked groups go through meshoptimizer offline. Record its triangle counts and errors as fixture data. Pecania reaches the target wherever the reference does. Keep meshoptimizer out of the package.
- Results are identical at 1, 3, 64, 128 and 256 lanes.

## Open questions

- Which distance does step 7 report? The square root of the summed cost is never smaller than the distance to any one plane. Dividing by the number of planes first gives a root mean square, which is what meshoptimizer returns. Choose by comparing level-of-detail selection with an asset built by Bevy.
- Bevy pins version 0.7.0 of the `meshopt` crate. Which meshoptimizer does it bundle, and does that version have the kinds and options described here? Check the bundled version against upstream `67a14bf` before comparing results.
- Is a vertex with three or more wedges locked for good, or may it collapse when every wedge has a counterpart?
- Does a stuck group need meshoptimizer's permissive mode, which lets seam and locked vertices move at the price of attribute error?

## Prior art

Labels follow the [partitioning plan](roadmap_graph_partitioning.md#prior-art).

| Source | Licence | Use | What to take |
|---|---|---|---|
| meshoptimizer [`simplifier.cpp`](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/simplifier.cpp#L296) | MIT | Port | The vertex kinds and collapse table, [edge planes](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/simplifier.cpp#L1085) weighted 10 for borders and 0.5 for seams, [attribute quadrics](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/simplifier.cpp#L847), positions rescaled to a unit box and the [error result](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/simplifier.cpp#L2620). Each vertex moves at most once per pass. |
| meshoptimizer [`clusterlod.h`](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/demo/clusterlod.h) | MIT | Port | What a cluster hierarchy needs from the simplifier: sparse input, absolute error, its own locks, and a group error that is the larger of the children's error and the simplifier's. |
| [Surface Simplification Using Quadric Error Metrics](https://www.cs.cmu.edu/~garland/quadrics/), Garland and Heckbert, 1997 | Paper | Ideas | Plane quadrics, and a perpendicular plane through each border edge to hold the border. |
| [New Quadric Metric for Simplifying Meshes with Appearance Attributes](https://hhoppe.com/proj/newqem/), Hoppe, 1999 | Paper | Ideas | Attribute error measured against the surface, and several attribute vectors per vertex at a seam. |
| [PaMO: Parallel Mesh Optimization for Intersection-Free Low-Poly Modeling on the GPU](https://arxiv.org/abs/2509.05595), Oh and others, 2025 | Paper | Ideas | Choosing independent collapses on the GPU by comparing costs within each edge's neighbourhood, and undoing collapses that make the surface intersect itself. |
| [Fast and Memory Efficient Polygonal Simplification](https://faculty.cc.gatech.edu/~turk/my_papers/memless_vis98.pdf), Lindstrom and Turk, 1998 | Paper | Ideas | Costs taken from the current mesh only. It saves memory and loses the accumulated error that a level of detail needs. |
| [Simplification Envelopes](https://www.cs.umd.edu/gvil/papers/simp_env.pdf), Cohen and others, 1996 | Paper | Ideas | A guaranteed distance bound from offset surfaces. The inside and outside tests do not reduce to sorting and summing. |
| [Probabilistic quadrics](https://github.com/Philip-Trettner/probabilistic-quadrics), Trettner and Kobbelt, 2020 | Not checked | Ideas | A regularised quadric with a closed-form minimum. Relevant only if optimal placement is added. |
| Manifold [`Decimate`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/edge_op.cpp#L405) and [`CollapseEdge`](https://github.com/elalish/manifold/blob/6141fa33dc0f8581ca07c8e30a85c2002b4d5f69/src/edge_op.cpp#L1072) | Apache-2.0 | Port | Costs recomputed in parallel each round, a sort, then a greedy pass that visits each vertex once. An accumulated cost per vertex stops at the squared tolerance. An extra plane wherever a property boundary is crossed. |
| Trueform [`quadric.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/remesh/collapse/quadric.hpp) and [`collapse_to_target_parallel.hpp`](https://github.com/polydera/trueform/blob/9c39e59e9ded5a0c5941026930601a882f99aefe/include/trueform/remesh/collapse/collapse_to_target_parallel.hpp) | Noncommercial or paid | Ideas | Feature-edge planes weighted by the mean trace of the quadric, so the weight follows the mesh's scale. Partitions with frozen borders followed by a serial pass over the borders. Do not copy its code. |
| BoolMesh [`collapse_edge`](https://github.com/komietty/boolmesh/blob/951372ea556fd5418e7087dc6f728cb3f4bb4768/src/simplification/collapse.rs#L48) | MPL-2.0 | Ideas | Short and collinear edge collapses that respect region boundaries. It has no quadric decimation. |
