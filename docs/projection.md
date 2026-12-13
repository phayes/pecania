# Project onto the original triangles

Phase 3.5c starts with a [WESL point query](../shaders/workgroup/projection.wesl)
and an [independent double-precision reference](../tests/support/closest.rs).
The point query is available now. Publishing all projected vertex positions
of a mesh together is the next step.

## Keep an immutable reference

Use one `SourceTriangle` per original face, in mesh-local face order.
Make this copy before the first topology or position change. Keep it
for all subsequent iterations, even if the editable mesh changes capacity.
The [test shader](../tests/shaders/flat_projection.wesl) shows the two
dispatches. The first runs `source_triangle(a, b, c)` on the original
corners. The second binds these prepared rows for reading. A query lane
can then project any number of points independently.

```wesl
import mopmesh::workgroup::projection::{SourceTriangle, project_point, HIT};

@group(0) @binding(0) var<storage, read> original: array<SourceTriangle>;

// Inside the application kernel, one query per free vertex.
let hit = project_point(&original, base, face_count, face_limit, candidate);
if hit.status == HIT {
    // hit.face is relative to base. Use hit.barycentric in the
    // original corner order to sample this face's own attributes.
    // Stage hit.point until every required vertex has succeeded.
}
```

`base` and `face_count` select a range in the **original** buffer.
They are independent of the live face count after remeshing. One
prepared triangle occupies 64 bytes. Only feed rows produced by
`source_triangle`. A `Projection` in a storage array has stride 48 bytes.

| Status | Meaning |
|---|---|
| `HIT` | Use `point`, `distance_squared`, `face` and `barycentric`. |
| `LIMIT` | The original count exceeds the caller's bound. No scan starts. |
| `RESOURCE` | The requested nonempty range is outside the binding. |
| `BAD_INPUT` | Invalid query, unsupported triangle, uninitialized row or invalid weights. |
| `EMPTY` | No triangles, or all triangles had zero computed area. |

A failure carries the invalid face ID, zero point, zero score and zero
weights. The scan ignores zero-area
triangles and checks the entire range even after finding a point at
distance zero. One invalid triangle refuses the query. Truncating
the search could otherwise silently choose a more distant face. A
direct call to `project_triangle` applies the same geometric rules
and uses local ID zero.

## What the result means

The GPU first tests the three vertex regions using dot products along
the incident edges. Next it checks the three outside half-planes and
the corresponding closed segments. For an interior hit, a signed subtriangle
area gives the weight opposite the longest edge. Position along that
edge determines the other two weights. This avoids amplifying the
effect of weight errors along a narrow face. If rounding leaves a gap
between regions or an out-of-range weight, compare the three closed
segments in the triangle plane. That removes the common perpendicular
distance, which can hide differences between nearby edges. Reconstruct the point relative to the corner of greatest
weight. An exact corner then returns that original point. The CPU
reference projects onto the plane first. If outside, it minimizes
over all three sides and chooses the smallest squared distance.

The scan visits faces in ascending order and replaces a hit only at
a smaller computed squared distance. Equal scores therefore keep
the lowest original face ID. Float rounding can change the winner
near a tie. A geometric tie at a UV seam does not determine which
material the caller intends. For now use separate source ranges for
independent sheets. This global search has no knowledge of feature
correspondence or which side of a thin shell a point came from.

Use well-scaled finite f32 coordinates of magnitude at most 2³⁰.
The [triangle scale and altitude rules](curvature.md#numerical-limits-and-failures)
apply to nondegenerate faces. Repeated points and collinear corners
with zero computed cross products at all three corners at supported
scales are skipped.
Very small areas can round to zero. Unsupported scales and unresolved
thin faces with nonzero computed area are refused. To reduce cancellation
in a long, narrow triangle, preparation splits the scaled coordinates
into two integer parts and a remainder. It combines the cross products
of the larger parts before adding the low terms. This is a fixed-cost
approximation. [Shewchuk's discussion of determinant roundoff](https://www.cs.cmu.edu/~quake/robust.html)
explains why sign tests close to zero can still be unreliable.

Center the geometry. Compare the overall diameter to the smallest face
because a scan evaluates distant triangles too. Position errors grow
with distance. Errors in weights can grow as the inverse of the face
altitude, so a close point may still have poor attribute weights on a
sliver. Tiny details at large offsets can lose information. The score
is the squared distance to the returned f32 point.

[Open3D's closest-point query](https://www.open3d.org/docs/latest/python_api/open3d.t.geometry.RaycastingScene.html#open3d.t.geometry.RaycastingScene.compute_closest_points)
also returns a triangle ID and interpolation coordinates. Retaining
these lets the caller transfer per-corner attributes after a projection.
[CGAL's spatial index](https://doc.cgal.org/latest/AABB_tree/classCGAL_1_1AABB__tree.html)
permits an arbitrary minimizer at a tie. If we later change traversal
order, keep our source ID as a secondary key and preserve equal-distance
candidates during pruning.

## Check the query

```sh
cargo test --locked --release --no-default-features --test flat_projection
cargo test --locked --release --test flat_projection -- --include-ignored --nocapture
niffer test flat_projection
```

The [comparison](../tests/flat_projection.rs) covers the interior,
all three edges and all three vertices in each corner permutation.
It includes exact ties, invalid inputs, degenerate faces, spare rows,
binding overflows, a strict scan limit and 128 neighborhoods of 17
oblique triangles. The [single-triangle tests](../tests/niffer/flat_projection.test.wesl)
also cover winding reversal, translated coordinates and the relative
altitude cutoff.

On an Apple M1 Max with Metal, all 25,510 queries returned the expected
status, including 25,468 hits. The test requires exact face IDs except
for 60 queries near shared vertices and edges of a folded fan. For those,
check that the chosen face is within 10⁻⁶ of the optimal distance relative
to the fixture scale and compare the result to f64 on that face. For
144 queries at 1,000 or 1,000,000 edge lengths, require a point on the
face, valid weights and a relative squared distance error below 10⁻⁶.

For the remaining distance range, these are the largest absolute errors
observed in each component. Position and squared distance are divided by
the fixture scale and its square, respectively. The narrow group has an area
below 0.001 times that square and includes altitude ratios
near 1/3600. These results apply to the fixtures only.

| Faces | Position | Squared distance | Weight |
|---|---:|---:|---:|
| Ordinary | 3.41 × 10⁻⁷ | 8.85 × 10⁻⁷ | 5.93 × 10⁻⁷ |
| Narrow | 7.46 × 10⁻⁸ | 1.33 × 10⁻⁷ | 1.58 × 10⁻⁴ |
