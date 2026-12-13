# General 3D simplification

Phase 3.5b starts with a [serial reference](../tests/support/decimate.rs)
for small surfaces. It lives in the test suite. The WESL scoring
functions are available now. The full simplifier API is still open. The [heightfield example](simplification.md)
continues to use its own exact integer metric and projected placement.

```sh
cargo test --locked --release --no-default-features --test flat_decimate
```

## What one edit means

Give each input vertex a position, scalar and pin flag. Give each face
a material and each corner a UV pair. The CPU tests require well-scaled
f32 inputs. Differences and cross products in f64 must resolve triangle
area. Reject invalid topology, duplicate triangles, zero computed area,
nonfinite input or a negative scalar weight even when the mesh already
meets its target.

For every undirected edge, consider both ways to keep an endpoint.
The survivor retains its original position, scalar and ID.

- A boundary vertex or explicit pin can receive an edit but cannot
  disappear. Pin both endpoints of an edge to preserve it.
- Across each interior edge, compare the two materials and both pairs
  of corresponding corner UVs. A difference at **either** end makes the
  whole edge a seam. Neither endpoint may take either role in an edit.
  This conservative rule can prevent further reductions near a seam.
- Every surviving face changed by the substitution must have a strictly
  positive dot product between its previous and proposed area normals.
  This rejects a flat result or a turn of 90 degrees or more in one edit.
  It does not prevent self-intersection, cumulative drift or UV foldover.
- Independently [rebuild the triangles](collapse.md#independent-check)
  to reject a nonmanifold surface, duplicate triangle or change in
  topology. Test candidates in cost order until the cheapest valid edit
  is known. Restart the search after every edit.

Keep the ID, material and corner order of each surviving face. A replaced
corner takes the unique UV of the retained vertex. All other corners
stay unchanged. The reference checks the entire boundary and seam edge
sets after each edit. Original vertex IDs map directly to their current
representatives, including after repeated contractions.

## Ranking and stopping

At the retained endpoint, sum squared distances to the original planes
incident to every original vertex in the two clusters. A triangle
contributes once per such incidence, even after deletion. Add the
weighted sum of squared scalar differences from those vertices to the
retained scalar. A weight of zero ignores this attribute. If positions
scale by k, scale the weight by k² to preserve the balance.

The reference measures each distance directly with a cross product and
its squared length. It never merges quadric coefficients. Break ties in
the computed cost by removed ID, then retained ID, both in original
numbering. A floating-point GPU implementation needs explicit error
tests for nearly tied costs. Use a local origin for GPU evaluation to avoid
subtracting large world-space terms. Exact agreement under translation
is a control for the CPU fixture.

Check the face target first. All legal edits in this policy remove two
faces, so a result one below the target is allowed. If more work is
needed, check the edit limit before searching again. Only a complete
search can report that constraints prevent further edits.

The [tests](../tests/flat_decimate.rs) include an octahedron simplified
from eight faces to four against a target of five. Its last four faces
cannot be reduced without losing the simplicial surface. A folded strip
has separate material and UV tests, including a seam where only one end
of each edge disagrees. Other cases isolate the effects of pins, scalar
weight, translation, face reversal and the work limit.

## Design checks

[Garland and Heckbert](https://graphics.stanford.edu/courses/cs348a-04-winter/Papers/garland-heckbert.pdf#page=4)
add the original plane quadrics when two clusters merge. Counting an
incidence for each member lets the direct evaluation check the same sum.
[CGAL’s normal filter](https://doc.cgal.org/6.2/Surface_mesh_simplification/classCGAL_1_1Surface__mesh__simplification_1_1Bounded__normal__change__filter.html)
describes a 90-degree limit. Here the test rejects equality too, including
a right-angle turn with positive area.
[meshoptimizer](https://meshoptimizer.org/#simplification) lets applications
protect individual seams separately from soft attribute costs. Keep these
controls separate when trying a less restrictive seam policy.

## Scoring endpoints in WESL

The [endpoint module](../shaders/workgroup/endpoint.wesl) has no bindings
or barriers. Its functions operate on values in one lane. Build one
80-byte `Cluster` per original vertex. Store these alongside the topology
and move them with the [dense vertex rows](collapse.md#dense-rows-and-long-lived-identity).
Use only clusters returned by the module.

```wesl
import mopmesh::workgroup::endpoint::{
    endpoint, add_incident_face, valid_cluster, endpoint_cost, merge_endpoints,
    preserves_orientation,
};

var q = endpoint(position, scalar);
// Repeat for each original triangle incident to this vertex.
q = add_incident_face(q, other_b, other_c);
// Check valid_cluster(q) before considering this mesh.
// Use preserves_orientation on every surviving changed triangle.
let score = endpoint_cost(keep, remove, weight);
// Rank only valid scores. Merge a winning pair of distinct clusters.
if score.valid && accepted {
    let combined = merge_endpoints(keep, remove);
    // Store combined at the survivor.
}
```

A cluster stores the retained sample, two counts, two scalar moments
and an upper triangular factor R. A plane contributes a row (n, 0),
where n is a unit normal. For a displacement d from the stored position,
the geometric error is the squared length of R (d, 1). Append a row
using up to three [Givens rotations](https://www.cs.cmu.edu/~kaess/pub/Dellaert17fnt.pdf#page=70).
Each rotation preserves the sum of squares of the two rows it mixes. Only the last coefficient of the fourth row
can remain, so accumulate its square as a constant. This representation
keeps every term of the final cost nonnegative.

When merging, re-express the removed rows at the retained position by
adding each row's directional dot product with the displacement to its
last entry. Append those rows to the retained factor. Combine scalar
means and sums of squared deviations using the [pairwise update](https://www.osti.gov/servlets/purl/1427275#page=6),
measuring the mean relative to the retained scalar. The weight applies
at query time. Rejected bids need only two evaluations.

### Limits and tests

- The absolute value of each position component and scalar must be at
  most 2³⁰. Each cluster admits 65,536 original vertices and 65,536
  original plane contributions, counting one per vertex-face incidence.
  The nonnegative scalar weight is at most 2²⁰. An invalid construction or merge returns a zero cluster.
  On refusal `endpoint_cost` returns the largest finite f32 and clears
  `valid`. Check this flag before ranking.
- Input planes and both sides of `preserves_orientation` must pass
  the [same scale and altitude tests as curvature](curvature.md#numerical-limits-and-failures).
  A failed input plane invalidates the cluster. A failed proposed face
  vetoes the placement. The dot product and the costs are approximate.
  Close calls can differ across adapters or with a change of merge order.
- The displacement calculation explicitly flushes subnormal differences.
  When the shader used a plain subtraction, the translated scalar tests
  on Metal lost precision after merges. The explicit exponent check
  keeps small offsets separate from large world coordinates there.
  Use locally scaled data when possible. Do not depend on preservation
  of subnormals or portable bitwise results.

```sh
cargo test --locked --release --test flat_decimate -- --include-ignored --nocapture
niffer test flat_endpoint
```

The [shader test](../tests/shaders/flat_endpoint.wesl) replays merge
sequences and evaluates every ordered pair of distinct survivors, even
nonedges, at three weights. The [CPU comparison](../tests/flat_decimate.rs)
checks the same costs before and after merging. It covers 102 snapshots
with 109,476 directed scores, including translations, different
scales and long sequences chosen just to stress the arithmetic. On the
M1 Max, maximum relative error was under 6 × 10⁻⁷ for costs above
10⁻⁵ times the squared coordinate span used by the test. The test uses
a separate absolute tolerance near zero. These are observations on small
fixtures. The [shader cases](../tests/niffer/flat_endpoint.test.wesl) also
check a balanced merge at both count limits with large scalar and
position offsets, and 4,096 consecutive plane additions. Neither test
establishes a general error bound.

## Next comparisons

Compare GPU eligibility to individual reference offers, then
compare one GPU winner with greedy selection over successive edits.
Exercise mixed batches and resource refusal. Cap accepted edits per
round at the remaining need, rounded up. Compare bounded batches and
all compatible winners at matched face counts using independent shape
and attribute errors. A low plane cost alone gives no surface error bound.
