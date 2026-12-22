# Checking an indexed mesh

A Boolean returns an [indexed mesh](mesh_booleans.md#use-the-indexed-mesh).
Use the construction report to decide whether the buffers contain a result.
You can render, edit or discard it without allocating validation scratch.
Checks use the stored geometry. A [precision-scale change](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_precision.md)
can close a gap and still pass every check. Test the intended region
separately when the distinction matters.
To check selected properties on the unchanged result, record a pass.

```rust
use pecania::workgroup::{Checks, CheckResult};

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

Request [check flags](../src/workgroup/checks.rs) independently.
`MANIFOLD` checks all vertex fans, including unused vertices.
`CLOSED` counts faces per edge. `WINDING` checks local direction and
allows boundaries. An open disk can pass both manifold and winding checks.
`ORIENTATION` checks shell direction including cavities and needs a closed,
consistently wound, embedded manifold. It runs the prerequisite checks
internally. Their verdicts are only published if requested.

`NONDEGENERATE` tests stored triangle area on the supported integer
grid. `SELF_INTERSECTION` permits contact confined to a shared indexed
vertex or edge. Coincident but separately indexed features can fail it.
`QUALITY` uses the [triangle frame](../shaders/geom/triangle_frame.wesl),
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

The [kernel](../shaders/kernels/boolean/mesh_checks.wesl) runs one
workgroup per slot. A call records one dispatch, including the empty
mask. Omit the call for zero work. It emits a 104-byte report per slot
and uses 128 bytes of workgroup memory. It binds eight storage buffers
for every mask, which is WebGPU's default limit. Topology and orientation allocate
four bytes per reserved vertex and corner for incidence. Contact and
orientation allocate about 48 bytes per reserved face for a search tree.
Each buffer that a mask doesn't need is a four-byte placeholder. Inspect
`mesh.validation_scratch_bytes(mask)` before allocating a pass. Topology
alone skips all geometry tests.

A mesh with at most 768 faces compares the boxes of every pair of faces.
In a larger mesh, contact and orientation share one
[tree of face boxes](../shaders/spatial/box_tree.wesl). The tree finds the
faces whose boxes overlap, and only those get an exact test. The faces are
sorted by position first, so a mesh with its faces in random order takes only
a little longer. The largest batch is limited by the size
of one storage binding. With the default 128 MiB, about 680 slots of 4,096
faces fit, or 42 slots of 65,536 faces. Split larger batches.

With every check requested on an Apple M1 Max, one 900-face scan took
7 ms, one 3,840-face ring took 25 ms and one 65,280-face ring took 485 ms.
A batch of 64 rings of 1,536 faces took 22 ms. These times include
submitting the work and reading back the reports.

The Rust runtime uses 64, 128 or 256 lanes, following the
[validation policy](boolean_validation.md) for the number of slots and
their face capacity. The one exception is a batch of seven or more slots
with room for at most 768 faces each, which uses 64.

Each lane has 262,144 incidence comparisons and a separate
262,144 fan walk steps. Contact and orientation each
have 262,144 box tests and 16,384 exact tests per lane. Exceeding
a budget leaves the affected property unresolved unless a violation was
already found. Issue bits cover the whole slot, including prerequisites.
A flat face can leave contact coverage incomplete while an independent
pair supplies a definite collision witness.

The capacity limits address storage. A vertex of degree above 512
exceeds the incidence budget by itself. Several smaller fans on one
lane can exhaust it too. A smooth ring with 65,280 faces fits the exact
test budget at 64, 128 and 256 lanes. A mesh in which many boxes overlap
reaches the limit at a smaller size. Long, thin faces do this, because
one lane does all the tests for a face. So does a distant face that
stretches the mesh's bounds, because the other faces then sort as equals
and the tree separates them poorly. Explicit solid preparation uses its
own indexed traversal.
Exact predicates have [range limits](triangle_contact.md).
Invalid indices block all requested checks before any position access.
Unsupported positions can still permit topological verdicts.

The [WESL API](../shaders/boolean/checks.wesl) exposes the same flags,
`validate` and `passed`. See the [GPU consumer](../examples/shaders/workgroup_mesh_checks.wesl)
and [original raw buffer tests](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/tests/support/mesh_checks.rs).

## Prepare indexed geometry for another operation

Both imported arrays and Boolean results support the same three choices.

- `mesh.validate(Checks::SOLID)` reports closure, manifold topology,
  winding, nondegeneracy, self-contact and global shell orientation.
  Add `QUALITY` to obtain `ALL`. These are diagnostic reports.
- `mesh.prepare_geometry_with_checks(mask)` makes the chosen checks
  mandatory for capture. Use `plan.checks()` for a report pass and
  `plan.build_reports()` for adjacency diagnostics. Plan readbacks
  before consuming the plan. A failed or unresolved flag blocks that
  slot. A copied report cannot authorize a different capture.
- `mesh.prepare_geometry()` omits diagnostic passes. It still builds
  adjacency, checks local edge directions and vertex fans, checks
  indices, counts, finite live coordinates and capture bounds, and
  builds the spatial index. Boundaries are permitted. Unchecked
  [Boolean preconditions](mesh_booleans.md#record-the-passes) apply.

```rust
let geometry = mesh.prepare_geometry()?.encode(&mut encoder);
let solid = geometry.validate_solid()?;
solid.encode_validation(&mut encoder);
let next = solid.pack_with(&cutters, &mut encoder)?;
```

For repeated solid queries, the explicit validation above checks
the captured triangles using their existing spatial index. Keep
the checked handle and its reports. A diagnostic `SOLID` mask alone
cannot authorize signed queries or contact reuse. The
[publication kernel](../shaders/kernels/mesh/publish_indexed.wesl)
also checks the original producer for either half of an XOR. A failed
build or refused result cannot masquerade as a valid empty input.

One runtime allows a single live attachment of a position buffer.
Reuse the capture for additional validations. Before preparing the
same buffer again, drop the original plan or capture and its checked
handles. Diagnostic `mesh.validate` calls need no attachment.

For a reusable XOR, a failed build, unavailable capture, or rejected
required check retires **both** slots. The failing slot retains its
diagnostic and a passing peer becomes unavailable. Repeating a
capture or its validation repeats the corresponding peer check.
An explicit `ORIENTATION` requirement (including `Checks::SOLID`) rejects
an empty peer because there is no shell to orient. Use `validate_solid()`
on the capture for Boolean admission that accepts complete empty slots.
Preparing an XOR also plans the capture guard. The editable output path
checks both peers in certification and skips that guard dispatch.

To publish editable connectivity and retain the output provenance,
use `mesh.prepare_geometry()?.validate_solid()?.encode(&mut encoder)`
on a Boolean result. This path retires unsuccessful slots. Passing
every check cannot establish that a Boolean selected the intended region.
