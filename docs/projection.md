# Project onto the original triangles

Phase 3.5c starts with a [WESL point query](../shaders/workgroup/projection.wesl)
and an [independent double-precision reference](../tests/support/closest.rs).
The [workgroup pass](../shaders/workgroup/surface.wesl) applies the
same query to all free vertices and publishes each mesh together.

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
distance, which can hide differences between nearby edges. Reconstruct
the point relative to the corner of greatest weight. Bound the displacement
by the local triangle box before adding the anchor. This keeps small
increments together on translated faces. An exact corner returns the
original point. For a query already relative to the first corner,
`project_relative(t, offset)` returns a point in that same local frame.
The CPU reference projects onto the plane first. If outside, it minimizes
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

On an Apple M1 Max with Metal, all 25,515 queries returned the expected
status, including 25,473 hits. The test requires exact face IDs except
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
| Ordinary | 2.81 × 10⁻⁷ | 8.85 × 10⁻⁷ | 5.93 × 10⁻⁷ |
| Narrow | 7.46 × 10⁻⁸ | 1.33 × 10⁻⁷ | 1.58 × 10⁻⁴ |

## Project a whole mesh in WESL

The [application shader](../examples/shaders/workgroup_projection.wesl)
chooses its own bindings and supplies a face limit per mesh. Link with
`mesh_read_only`. Use validated topology, distinct buffers and one group
per mesh in each dispatch. Reserve one ordinary scratch word per lane.
Keep the same mesh order if you rebuild or grow the working batch.
Only use dense live prefixes. Compact removed rows before projecting.
An invalid face inside the live range fails capture. All vertices below
the live count participate, including any isolated vertices.

1. Call `capture_surface` once per group on the original batch, before
   moving vertices or editing topology. The pass records one
   `SurfaceReport` per mesh. Missing report slots leave the corresponding
   triangle rows untouched. Keep each report with its prepared triangles. It
   remembers the original face base, count, limit, number of usable
   triangles and source version. Changing the original position buffer
   later has no effect. Recapture only to replace the reference.
2. Call `project_vertices` on the current mesh and published positions.
   Each lane visits a share of live vertices using the current vertex
   base. Each free vertex scans the captured face range. Nibe reductions
   count free vertices and failures and find the maximum squared movement.
   The staged hit rows and pending report are private to the pass.
3. Call `publish_projection` once in the next dispatch for exactly the
   groups you projected. Repeating publication without staging again
   invalidates the destination. Keep the input mesh, positions, version
   slots, hits and progress unchanged. Supply a distinct destination
   field initialized with `position_slot`. The
   group checks the current input version and destination generation
   before copying any positions. On success it publishes the live prefix
   and advances the generation once. A failed mesh keeps its destination
   bytes and generation, with an invalidated position report. Other
   meshes may succeed in the same dispatch. After a staging failure,
   the report preserves that cause even if the inputs later changed.

For a successful group, `projection_matches` checks the projection report
against the destination's current stamp and topology and the original
version in the current capture. Always read the latest slots paired
with these hit rows. A different capture invalidates the face IDs and
weights even if the destination has not moved. After a match, use
`projected`, `max_distance_squared` and the per-vertex results. A free
vertex gets a `HIT` with the original face and corner weights. A nonzero
pin keeps its input point and gets `PINNED` with the invalid face ID.
All rows retain the working position's fourth component. Pins need
finite coordinates. Supply pins explicitly for boundaries and isolated
vertices if they should stay fixed.

An oversized or invalid reference refuses the mesh even when all
vertices are pinned. An empty or entirely collinear reference is usable
when no free vertex needs a hit. A missing hit refuses the whole mesh.
Inspect `status` for the query outcome and `positions` for the field
status, such as stale input, failed row count or generation exhaustion.
`RESOURCE` also covers unavailable snapshots and publication failures.

| Storage | Per element | Indexed by |
|---|---:|---|
| Prepared triangle | 64 bytes | Original face slot |
| Surface report | 44 bytes | Original mesh |
| Pin | 4 bytes | Working vertex slot |
| Projection | 48 bytes | Working vertex slot |
| Projection report | 52 bytes | Working mesh |

The destination uses the usual position field. This pass enforces a
complete set of hits. The remesher must also check the resulting face
orientations and decide which moves to accept. [CGAL's remeshing
API](https://doc.cgal.org/latest/PMP_Remeshing/group__PMP__local__remeshing__grp.html)
separates fixed vertices from constrained edges that may be resampled.
To preserve a road exactly, pin its vertices for this pass and protect
its segments separately during topology edits. The [uniform remeshing
reference](uniform_remeshing.md) also checks distances in both directions
to catch shape loss between projected vertices.

The [mixed-batch test](../tests/flat_surface.rs) erases the original
positions after capture, projects a different working layout and feeds
the new positions to a normals pass in the same submission. It also
checks independent failures, replay, older mappings after recapture,
short bindings, topology changes, scratch exhaustion and retry.

```sh
cargo test --locked --release --test flat_surface -- --include-ignored
```

## Reuse a surface from Rust

The [Rust example](../README.md#project-onto-an-original-surface)
keeps one captured surface through three iterations. A
`ReferenceSurface` holds the capture pass and its output. Build it from
the original batch with `gpu.capture_surface(&source, face_limit)?`.
Record `original.encode(&mut encoder)` once while the original positions
are current. An unrecorded capture has no usable meshes.

Prepare `gpu.project(&trial, &current, Projection::onto(&original))?`
on the working batch. Add `.lock(&pins)` to the plan for fixed vertices.
The trial and output fields must be distinct. The output may be the
same field captured earlier because the projection only reads the copy.
After a layout change, bind the new working fields and rebuild any
pin mask in the new vertex order. Keep the same reference, device,
number of meshes and mesh order. The library checks the count. The
application knows which meshes correspond.

`ProjectionPass::encode` records both dispatches without CPU readback.
For optional inspection, call `prepare_readback` on the capture, pass
or current position field and record each copy after its producer.
Compare `report.matches(capture, destination)` on the latest reports
of the same mesh. Check the live topology revision too if it may have
changed. Decode each live 48-byte row in `pass.hits()` with
`ProjectedVertex::from_bytes`. Pinned rows are distinct from hits so
a caller cannot accidentally sample face zero for a protected point.

The [libigl tutorial](https://libigl.github.io/tutorial/) describes
reusable spatial queries that return closest points, distances and
source elements. [Parry's triangle-mesh queries](https://docs.rs/parry3d/latest/parry3d/shape/struct.TriMesh.html#impl-PointQueryWithLocation-for-TriMesh)
can also bound geometric distance. Here the face limit bounds scan
work. Use `max_distance_squared` to assess motion before accepting
a trial. Keep a separate last accepted field if a later quality check
may reject a successful projection.
