# Transverse cut paths

[Phase 3.8d](roadmap_boolean_corefinement.md#38d-triangulate-cut-faces)
tests the same diagonals as the full [arrangement](corefinement.md).
The [path walker](../shaders/workgroup/cut_paths.wesl) runs in the
lane that collected this face's constraints. It uses three ideas
from the studies.

* [CGAL](boolean_corefinement_study.md) makes the projected source
  triangle a local triangulation problem.
* [Manifold](boolean_manifold_study.md) walks loops. An earlier CPU
  study showed that changing diagonals in a loop can introduce a
  contact after rounding.
* [Trueform](boolean_trueform_study.md) shares one subdivision
  across operations. Keep every cell here, including cells whose
  boundaries contain no original corner.

## Eligible cells

Work with the certified endpoint masks and unique feature pairs
already collected by the splitter. Keep the original projection
and exact lexicographic order. On each parent edge that order or
its reverse is the boundary order. Each added boundary vertex must
meet exactly one constraint entering the interior. Each interior
vertex must have degree two. The three parent corners must be free
of constraints. Exclude overlapping area cuts.

Start from an unused directed boundary edge. Enter a cut path on
arrival at a terminal and follow it until it exits on the boundary.
Take the next forward boundary edge. Stop on returning to the
starting edge. A directed boundary edge is consumed exactly once.
Each path can be entered only once from either end. Reject a
repeated vertex in a cell. Unvisited interior cycles leave a deficit
in the required `2n − 2 − boundary` triangles. Fall back to the
full graph on these and all other unsupported cases.

## Keeping diagonals

The least-ranked vertex of a simple cell is extreme. Lexicographic
order is a linear functional with successively smaller tie breakers
on this finite set of distinct coplanar points. Its two boundary
neighbors form a strict interior angle. Check its sign and test
chords in that wedge. Reject an intermediate collinear vertex or a
proper crossing of the polygon boundary. Collinear vertices on a
ray from the minimum are ordered by rank. The
[certified turn test](boolean_turn_filter.md) escalates doubtful
signs to the original homogeneous determinant.

Every legal chord incident to the minimum precedes all other
diagonals in the reference order. Those chords cannot cross one
another. Split on any one of them, retaining cyclic order with a
bit mask. If none exists the pivot must be an ear in any
triangulation. Each child cell is independent. With three vertices
left, check orientation and emit. The sum of cell sizes minus two
per cell is preserved on division and decreases on emission.
A stack with one word per vertex suffices. Order output by the
three sorted indices, rotate the smallest first and restore the
parent winding and directed barrier flags.

### Why a crossing cannot survive the walk

Simplicity is also checked by the finished triangles. This argument
works even for a proposed cycle that crosses itself. Splitting a
cycle on a chord or removing an ear introduces two opposite directed
edges. Summing oriented boundaries therefore cancels every diagonal.
Every open path is walked in both directions because its two terminals
each receive one incoming boundary edge. Disjoint degree-two cycles
would violate the triangle count. The only remaining boundary is the
parent's subdivided perimeter.

Every emitted triangle has strictly positive exact projected area in
parent winding. At any point off the finite set of edges, the sum of
their winding numbers equals the winding number of the parent.
Consequently the children cover every such interior point exactly
once. Each interior edge has a triangle on each side. Around an
interior vertex the cyclic fan of strictly positive wedges covers a
small disk at least once, since the total angle is a positive multiple
of a full turn. A crossing or vertex touching an unrelated edge would
give two covers of an open neighborhood, which contradicts the
winding count. This argument concerns the exact projection. The
stored-coordinate and independent contact checks remain necessary.

## Rounded children

Run the same stored-coordinate orientation and shape checks as
the reference. If the first attempt fails, reuse the unused turn
table to store the opposite vertex and incident piece for each
directed edge. This gives both triangles of a proposed flip. Apply
the same four bounded sweeps in rank order, convexity signs, strict
quality score and constraint exclusions. Update both triangles
after a flip, sort the final pieces again and repeat the checks.
There is no point motion, welding or change of precision policy.

The `profile::paths` test compares all four operations under Fast
and Verified on the target. `profile::parallel::paths_batched`
compares live records on the [corpus](boolean_corpus.md). The
[Niffer test](../tests/niffer/flat_cut_paths.test.wesl) covers one
and two paths in both windings, repair, a branch and a disconnected
interior cycle. See the [timings](boolean_performance.md).
