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

Reject a boundary edge from consideration when both ranks exceed
the tip's rank. Lexicographic order is linear on the finite point
set, so the edge cannot return to the chord. Also reject disjoint
boxes with a strict gap of more than two preview cells on either
axis. The exact coordinates of each endpoint can differ from its
preview by at most one cell on each axis, including the two rounding
steps. A gap of exactly two still needs testing. The pivot's two
neighbors passed strict wedge tests. Any other vertex on the open
chord has an incident edge touching neither the pivot nor the tip.
That edge passes both broad tests and exposes the collinearity.

Every legal chord incident to the minimum precedes all other
diagonals in the reference order. Those chords cannot cross one
another. Split on any one of them, retaining cyclic order with a
bit mask. If none exists the pivot must be an ear in any
triangulation. Each child cell is independent. With three vertices
left, check orientation and emit. The sum of cell sizes minus two
per cell is preserved on division and decreases on emission.
Each stack entry has two words. One records the surviving ring
positions. The other records exactly those vertices by rank. Use the
lowest set rank and an inverse map to locate the pivot in constant
time. Form each subpolygon with the same set operations on both
words. There are at most as many entries as vertices.

The `bench_direct_cells` variant handles triangles directly.
For a quadrilateral, the pivot and its
opposite vertex touch all four boundary edges. The two strict wedge
tests certify both children on that diagonal, so there are no other
edges to test. If either sign fails, clip the pivot and check the
remaining triangle.

Order output by the three sorted indices, rotate the smallest first
and restore the parent winding and directed barrier flags. Bucket
triples by their smallest corner and sort only within that bucket.
Three five-bit corner indices and a winding bit occupy the lower
16 bits of each word. The upper bits store a one-based next index,
with zero as the terminator. There are at most 59 triangles.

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

For stored positions, a nonzero turn on the parent's projection axis
already proves the child has area. Check the grid and span on all
three axes, then take that one exact turn directly.

The local update follows the same principle as CGAL and Trueform
flip propagation and Manifold's ear queue. Only a changed incident
triangle can change a diagonal's eligibility. Give each lower endpoint
rank one word of pending higher ranks in the unused adjacency table.
Initially mark all three sides of every triangle. A flip marks all
sides of both replacements, so the four surrounding edges and the
new diagonal are reconsidered. Even a side traversed from the higher
endpoint sets its lower endpoint's bit. Consume pending bits in
increasing rank order. Changes to earlier ranks wait for the next
sweep. A change to a later rank is seen in this sweep. This skips
only unchanged decisions and preserves the original four-sweep limit.
There is no point motion, welding or change of precision policy.

### Repair index experiments

The [trial module](../shaders/workgroup/repair_index.wesl) has five
alternate private layouts plus a 32-bit control for isolated access
timing. All use the same directed queries, scheduling
and quality comparisons. The integrated test keeps the sign table for
the general arrangement. The isolated `bench_paths_only` kernel drops it
when using a trial index and refuses any cut requiring the full graph.
Use that kernel only for the open-path experiment. None of the trial
features are required for ordinary WESL or Rust operations.

* Two words per vertex store membership of triangles 0–31 and 32–58.
  Intersect the endpoint masks and check each common triangle's winding.
  A missing directed side has record zero. More than two matches, two
  with the same direction or a contradictory piece invalidates the
  trial. In the integrated experiment rebuild the entire graph from the
  original immutable patch. Erase both old memberships before installing
  replacements. The opposite corner follows by subtracting the two
  endpoint indices from the sum of the three triangle indices.
* The byte layout holds four one-based triangle IDs per word. Read the
  triangle to recover the opposite corner. In the other three layouts
  each record holds `((triangle + 1) << 5) | opposite`. With 59 triangles
  and 32 corners the maximum is 1,919, exactly representable even in
  binary16. Test two fields per word, native unsigned 16-bit integers
  and half floats. Clear the obsolete diagonal. Both new triangles
  overwrite the four surrounding sides before another lookup.
  Byte IDs also check the stored winding on lookup. Direct records
  rely on the proven path incidence, as in production. Only the audit
  compares their contents against an independent index.

The experimental Metal harness requests `SHADER_I16` and `SHADER_F16`.
WESL 0.6 does not know the native integer extension in the pinned wgpu
fork. For that variant only, the test harness requires exactly one
marked alias in the linked WGSL, specializes its declaration to `u16`
and adds `enable wgpu_int16;` before Naga and Metal compilation.

`profile::repair::access` covers every ID in both layouts, including
31, 32 and 58, adjacent packed fields and replacement writes.
`audit_indexes` compares both directions of every possible edge with
the full table at initialization and after every accepted flip on the
bunny and teapot. Contradictions refuse the audit immediately.
Count repairs, flips and retries, and check that the dense row actually
flipped. A separate test deliberately corrupts an indexed triangle
after a flip. For both masks and byte IDs require rejection of the
lookup and recovery through the immutable graph. Compare every row
after recovery with the original control.

The `profile::paths` test compares all four operations under Fast
and Verified on the target. `profile::parallel::paths_batched`
compares live records on the [corpus](boolean_corpus.md). The
[Niffer test](../tests/niffer/flat_cut_paths.test.wesl) covers one
and two paths in both windings, repair, a branch and a disconnected
interior cycle. It also checks a full-width path with opposing
one-cell preview errors, verifies a flip in both windings and tests
an obstruction at a two-cell gap that clears at three cells. See
the [timings](boolean_performance.md).
