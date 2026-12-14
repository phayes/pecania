# Shell orientation and inside tests

## Prepare a solid and query it

### Migration plan before the API change

The current `prepare_solid` API combines capture and validation.
[Phase 3.8](roadmap_boolean_corefinement.md#explicit-geometry-validation)
plans to separate these steps. Signed distance queries will still
require a validated solid.

### Current API

Capture once. Record the validation checks on that same capture.
Reusing the check without recapturing continues to inspect the old
snapshot, even if the caller has since moved the source vertices.

```rust
let geometry = gpu.prepare_geometry(&positions, Preparation::new(4096))?;
let solid = geometry.validate_solid()?;
let distances = solid.signed_distance(&jobs, count)?;
positions.mark_written(&mut encoder);
geometry.encode_capture(&mut encoder);
solid.encode_validation(&mut encoder);
distances.encode(&mut encoder);
```

Use the same validated, disjoint allocation as a [prepared
surface](prepared_geometry.md). Geometry preparation requests features
and an index. Validation records simplicial topology inspection,
self-contact tests and orientation in sequence. It shares
the topology scratch with other batch operations. Keep them ordered
on one queue. The handle can serve any number of subsequent queries.

- `solid.topology()` gives the inspection reports including validation,
  components and boundary counts. `solid.contacts()` identifies defects
  and unresolved pairs in [contact reports](triangle_contact.md).
- `solid.reports()` contains 32-byte `SolidReport` rows. Only `Solid`
  authorizes signed queries. Reversed and unresolved orientation
  counts have separate first face IDs. The counts are meaningful only
  for `Solid`, `Reversed` or `Unresolved`.
- `solid.surface()` provides the underlying unsigned queries, including
  on open meshes. Recapturing through the surface invalidates the
  solid result. Compare `report.matches(live_descriptor)` using the same
  mesh and allocation.

The [contact limits](triangle_contact.md#check-a-whole-capture)
apply. `geometry.validate_solid_with_budget(tests, visits)` supplies the same per-lane limits
separately to contact and orientation. A refusal leaves no partial
orientation counts. At 65,536 faces the default test budget averages
32 tests per face with 256 lanes, 16 with 128 lanes or 8 with 64 lanes.
[Width selection](boolean_validation.md) depends on the batch and device.
Uneven work or many layers can still exhaust one lane before the others.
Larger meshes report `Unavailable` with
`TooManyFaces` in the underlying contact check.

## Query points

Pack each point as `DistanceJob::new(mesh, epoch, point).words()`.
Input and output strides are both 32 bytes. The first capture
uses epoch one. Read `DistanceHit` from the report buffer or use
`distances.prepare_readback()?`. `region` gives containment. Distance
is negative inside, positive outside and zero on the boundary.
For exact incidence, `face` gives one face containing the query.
On a shared edge or vertex, traversal order can choose any incident face.
Otherwise it gives the rounded nearest face, including when a
positive tolerance turns a near hit into a boundary result.
Refusals provide no face or distance. `Unresolved` can mean insufficient
integer range or a nonzero distance that rounded to zero. `Budget`
permits retry with `signed_distance_with_budget`. The default sign
walk allows 8,192 triangle tests and 262,144 node visits per point.

Set `tolerance` to a positive normal length to treat any computed
distance up to that value as boundary. This is an approximate band
for queries. The default zero uses exact incidence. Magnitude is the
square root of the f32 nearest-point result. Neither the sign check
nor the distance is a volume bake.

WESL callers can use [check_solid](../shaders/workgroup/solid.wesl)
with one linear group per mesh, one spare scratch word per lane and
the same capture, inspection and contact reports. Call
[signed_distance](../shaders/workgroup/signed_distance.wesl)
independently for each point with the descriptor, triangle, node and
solid report bindings from that preparation. Preserve all four until
the last consumer. Compile with [strict math](numerical_contract.md).

## Crossing rule

Work in the same local frame and exact binary range as
[triangle contact](triangle_contact.md). Use the same stored
coordinates, including at the faces of cavities. Reject incomplete
checks. No epsilon displaces the surface.

Cast along positive z. First test exact incidence with each triangle,
including triangles parallel to the ray. For off-surface points
perturb the ray in its projection plane by (ε, ε²). A zero oriented
edge test takes the sign of −dy, or dx if dy is zero. Shared edges have
consistent ownership. A tangency can contribute two crossings, which
leaves the parity unchanged. This is a [half-open point inclusion
rule](https://www.wrfranklin.org/Research/Short_Notes/pnpoly.html).
Each triangle–point test must fit the exact frame in **all three**
coordinates. If a candidate is outside this range, retry positive x
and then positive y. Another ray can avoid that candidate entirely.
A confirmed boundary decides the result directly.
The reported counts cover the sign walk. Only the final axis of a
successful inside or outside result has a complete crossing count.

## Which way should each face point?

Start with an oriented, closed, nonempty manifold with no untested
contacts, degeneracies or self-intersections. Test the side of **each
face** in the context of the whole mesh. This includes every component
without requiring a particular ordering of the shells.

For a face with corners A, B, C, pick the first coordinate axis along
which its projected area is nonzero. Look along the positive axis from
an interior point of the face. Ignore the face itself. Count all
crossings above it. An even count means that the positive side is
outside, so the normal must have a positive component on this axis.
An odd count requires a negative component. A shell around a cavity
therefore has the opposite orientation from the outer shell. The test
also applies to disjoint solids and nested islands.

A rounded centroid could land on the wrong side of a nearby surface.
Use the formal point

```text
P = A + ε(B − A) + ε²(C − A)
```

with ε positive and infinitesimal. Its barycentric weights are all
positive. Every oriented side test is affine in P. Use the first
nonzero sign at A, B, C in order. The first test uses A. When it is
zero the coefficient of ε is the test at B. When both vanish the
coefficient of ε² is the test at C. A projected edge cannot contain
all three corners of this face. For an overlapping projection,
a zero plane test at all three corners would imply coplanar contact.
Refuse that inconsistency.

Walk the BVH with an inclusive axis-aligned box from A to the positive
coordinate limit. Any closed triangle covering the infinitesimal ray
has a box containing its limiting ray at A. This can admit extra
candidates. When every corner of the candidate lies strictly ahead of
A, projection alone decides the crossing. The finite gap persists under
the infinitesimal motion, so the two faces can use independent units
along the ray. Check the shared projected grid in either case. Reject
a candidate outside the required exact predicate range as unresolved. Reversal and unresolved faces are reported separately.

The approach uses [symbolic perturbation](https://arxiv.org/abs/2212.08226).
Compare [CGAL's volume orientation tests](https://doc.cgal.org/6.1.1/Polygon_mesh_processing/group__PMP__orientation__grp.html).

The [Metal tests](../tests/flat_solid.rs) check reversed shells,
an open seam, failed and collapsed inputs, intersecting components,
nested cavities and a material island. They compare 9,331 signed
samples with analytic box, cavity, octahedron, disconnected and concave prism
distances, including rays through edges and vertices. The fixtures
require exact region matches and absolute distance error below 0.00002
in their local units.

## Compare nearest-feature signs

The [application shader](../examples/shaders/workgroup_sign_comparison.wesl)
also estimates the sign from the nearest face, edge or vertex using
[Bærentzen and Aanæs's angle-weighted pseudonormal](https://orbit.dtu.dk/files/3977815/B%C3%A6rentzen.pdf).
Use the face normal for an interior projection, sum the two unit
normals at an edge and weight each incident unit normal by its corner
angle at a vertex. Compare the normal with the vector from the closest
point to the query. A positive dot product predicts outside.

This experiment scans captured IDs for incident faces and is limited
to 256 faces. It declines short normals, small directional cosines,
boundary samples and failed classifications. The [independent test](../tests/support/sign_comparison.rs)
uses off-surface points on a box, a cavity, a concave prism and nested
octahedra. On strict Metal, 644 vertex, 2,574 edge and 3,694 face
predictions all agreed with the analytic sign. No prediction was
skipped on these 6,912 points. Feature counts can change with a tied
nearest point. This comparison measures agreement only. The runtime
continues to use checked crossings, including when rounded projection
could have selected the wrong feature.
