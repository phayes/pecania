# Checking an indexed mesh

A Boolean returns an [indexed mesh](mesh_booleans.md#use-the-indexed-mesh).
Use the construction report to decide whether the buffers contain a result.
You can render, edit or discard it without allocating validation scratch.
Checks use the stored geometry. A [precision-scale change](boolean_precision.md)
can close a gap and still pass every check. Test the intended region
separately when the distinction matters.
To check selected properties on the unchanged result, record a pass.

```rust
use mopmesh::workgroup::{Checks, CheckResult};

let wanted = Checks::MANIFOLD | Checks::CLOSED | Checks::SELF_INTERSECTION;
let pass = mesh.validate(wanted)?;
pass.encode(&mut encoder);
// Bind pass.reports() to the next GPU consumer or use pass.prepare_readback().
// For a decoded MeshCheckReport named row
let accepted = row.result(wanted) == CheckResult::Passed;
let first_contact = row.witness(Checks::SELF_INTERSECTION).zip(row.other_face);
```

A second request can inspect the same buffers. For an arbitrary indexed
surface, including a mesh with open boundaries or broken connectivity,
borrow three GPU storage buffers first.

```rust
let mesh = runtime.indexed_mesh(&positions, &indices, &counts,
                                slots, vertex_capacity, face_capacity)?;
let pass = mesh.validate(Checks::MANIFOLD | Checks::WINDING)?;
pass.encode(&mut encoder);
```

Each slot reserves `vertex_capacity` positions (four f32s, xyz used) and
`face_capacity` triangles (three tightly packed local u32 indices). Supply
two u32 counts per slot in vertex, face order. Capacities are positive
and capped at 196,608 vertices and 65,536 faces. Counts can be zero.
Keep all inputs and reports immutable until their consumers finish.
A generation tag helps correlate diagnostics with the original handle.
Re-import changed buffers. The tag can wrap and grants no authority.

## Reading a report

[Request flags](roadmap_boolean_effort.md#37g-mesh-validation) independently.
`MANIFOLD` checks all vertex fans, including unused vertices.
`CLOSED` counts faces per edge. `WINDING` checks local direction and
allows boundaries. An open disk can pass both manifold and winding checks.
`ORIENTATION` checks shell direction including cavities and needs a closed,
consistently wound, embedded manifold. It runs the prerequisite checks
internally. Their verdicts are only published if requested.

`NONDEGENERATE` tests stored triangle area on the supported integer
grid. `SELF_INTERSECTION` permits contact confined to a shared indexed
vertex or edge. Coincident but separately indexed features can fail it.
`QUALITY` uses the [triangle frame](../shaders/workgroup/triangle.wesl),
including its scale range and strict 1/4096 relative altitude threshold.
Shortest edge and minimum relative altitude are approximate f32 diagnostics
over the inspected faces. A skinny triangle can pass area and contact checks
and fail quality.

- `Passed` requires positive results for every flag in the mask.
- `Failed` identifies a definite violation, even if testing was incomplete.
  For one flag, `witness` returns a local vertex for topology or a face
  for geometry. Contacts also report `other_face`. `violations` counts
  offending vertices, faces or unordered pairs found. Counts can be lower
  bounds if a work limit or unsupported input interrupted the check.
- `Unresolved` means a requested verdict could not be established.
  Inspect `issues` for unavailable input, a bad index (`bad_face`),
  unsupported coordinates, work limits, missing prerequisites or emptiness.
- `Unrequested` applies to omitted checks and the empty mask.
  A combined mask gives precedence to failure, then uncertainty, then
  missing requests. Inspect each flag when deciding how to retry.

A complete empty result has no quality minima or shell orientation.
Those two checks are unresolved. All other requested checks pass on
zero vertices and faces. Isolated vertices without faces instead fail
`MANIFOLD` and carry a missing prerequisite for quality and orientation.
An unavailable result, including either side
of an incomplete XOR, leaves every requested check unresolved. For a
successful XOR inspect both outputs. Choose explicitly how to treat
empty slots when requiring quality or orientation.

## Cost and limits

The [kernel](../shaders/kernels/prepared_mesh_checks.wesl) runs one
workgroup per slot. A call records one dispatch, including the empty
mask. Omit the call for zero work. It emits a 104-byte report per slot
and uses 80 bytes of workgroup state. Topology and orientation allocate
four bytes per reserved vertex and corner for incidence. Other masks
use a four-byte placeholder. Inspect `mesh.validation_scratch_bytes(mask)`
before allocating a pass. Topology alone skips all geometry tests.
Contact and orientation each scan pairs with box rejection. This first
implementation favors low scratch use and can take quadratic time.

Each lane has 262,144 incidence comparisons and a separate
262,144 fan walk steps. Contact and orientation each
have 262,144 candidate visits and 8,192 narrow tests per lane. Exceeding
a budget leaves the affected property unresolved unless a violation was
already found. Issue bits cover the whole slot, including prerequisites.
A flat face can leave contact coverage incomplete while an independent
pair supplies a definite collision witness.

The capacity limits address storage. A vertex of degree above 512
exceeds the incidence budget by itself. Several smaller fans on one
lane can exhaust it too. Even with perfect load balance, at 256 lanes
the visit cap limits a completed self-intersection scan to about 11,600
faces and orientation to about 8,200. At 64 lanes those figures fall
to about 5,800 and 4,100. Imbalance or expensive narrow tests can lower
them further. Explicit solid preparation uses its own indexed traversal.
Exact predicates have [range limits](triangle_contact.md).
Invalid indices block all requested checks before any position access.
Unsupported positions can still permit topological verdicts.

The [WESL API](../shaders/workgroup/checks.wesl) exposes the same flags,
`validate` and `passed`. See the [GPU consumer](../examples/shaders/workgroup_mesh_checks.wesl)
and [raw buffer tests](../tests/support/mesh_checks.rs).
For subsequent solid operations request `mesh.prepare_solid()` on the
Boolean output. That path checks and captures the geometry afresh.
Imported surfaces use the usual [batch preparation](solid_queries.md)
after building connectivity. Passing every mesh check still cannot
establish that a Boolean selected the intended region.
