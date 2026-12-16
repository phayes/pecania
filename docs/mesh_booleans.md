# Direct mesh Booleans

Given two oriented solids, build a fresh indexed boundary for the
regularized union, intersection, difference or symmetric difference.
All geometry stays in meshes. Intersection needs positive volume.
A valid empty result succeeds. Construction alone can return an open or self-intersecting mesh.
Each operation on the same prepared pair reuses its cuts and labels.
For dense cuts, [choose a wider split or a GPU retry](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_width.md).
For large spatially ordered pairs, [adaptive verification](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_adaptive.md)
can reduce the cost of checking the split. These choices are independent.

For a caller-owned workgroup shader, [construct and consume the mesh
in one dispatch](boolean_dispatch.md). Keep the classification for
subsequent selections. The staged Rust path below supports the same
reuse with fewer bindings per pass.

## Construct one result

Use the same prepared geometry and job buffer as in the setup below.
Specify the operation before refinement. The first capacity bounds
candidate pairs, the second covers both sources together, and the last
limits output triangles per slot.

```rust
use pecania::workgroup::{BooleanOp, gpu::BooleanOptions};

let result = geometry.intersections(&jobs, 1, 1024)?
    .encode_one(&mut encoder, 512, BooleanOptions::fast(), BooleanOp::Difference, 1024)?;
```

[`BooleanOptions::fast()`](../src/workgroup/gpu/prepared/pair.rs)
selects ranked diagonals, zero cleanup, wide rows and no independent
contact verification. Set `layout: Some(SplitLayout::Compact)` to limit
storage. Existing effort and layout settings keep their meaning.
`Default::default()` still requests compact Verified.

Ranked Fast automatically uses [one-shot construction](boolean_dispatch.md#when-a-single-operation-is-known)
where supported. On a device with the default eight storage bindings
the same call records staged passes. Check `result.is_single_dispatch()`
to inspect the schedule. Read `result.reports()` before consuming the
geometry. `result.faces()` supplies the source rows for `result.origins()`.
Only referenced pieces are available for interpolation. After cleanup
use the corner donors in `result.edits()`. Call `result.into_mesh()` to
release the donor rows. Capture and validation work on either handle.

Fast can select the wrong region even if the mesh passes solid checks.
Keep the default verification for inputs where omitted contacts matter.
For separate selections or stage reports, use the reusable API below.

### Select the boundary directly

Use `encode_one` for the indexed result with attribute donors. When
only positions and triangles matter, `encode_geometry` takes the same
arguments and returns an `IndexedMesh`. It skips weight projection on
the direct path.

```rust
let mesh = geometry.intersections(&jobs, 1, 1024)?
    .encode_geometry(&mut encoder, 512, BooleanOptions::fast(), BooleanOp::Difference, 1024)?;
```

Both methods have the same device requirements and staged fallbacks.
Vertex numbers, piece order and valid diagonals can differ from a
complete pair. A selected result can succeed when the complete pair cannot
triangulate all its cells. Check the report before using the output.

Both methods can triangulate around holes and use spare face rows
for oversized transverse cuts up to 128 corners per source triangle.
For example, if the two operands have 512 faces in total, passing
520 as the face capacity gives a wide job eight spare rows. This
covers one 35-corner face. To sum several estimates, use
`SplitLayout::Wide.boundary_face_capacity(512, [35, 128])`, which
returns `Some(548)`. The count includes three parent vertices per
face. Use the largest per-job estimate for a batch. When the pool
is too small, recovery can still decline the operation.

Both try alternate diagonals on a failed row. Both may retain a thin
output triangle if its stored orientation is correct. Attribute
transfer projects onto the validated input triangle or its known
edge. Request `Checks::QUALITY` before projecting onto any Fast result.
Recovery can still compute weights and both methods reserve the full
retry storage.
See [direct boundary construction](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_boundary_selection.md)
for the algorithm, caller-owned shaders, limitations and timings.

## Reuse temporary storage

For repeated operations on changing inputs, keep a `BooleanWorkspace`
with the same prepared bindings, job buffer, job count and candidate
capacity. Create it once and reuse it across frames.

```rust
let mut workspace = geometry.intersections(&jobs, 1, 1024)?.into_workspace();
// After updating the captures and corresponding job epochs each frame
let mesh = workspace.encode_geometry(
    &mut encoder, 512, BooleanOptions::fast(), BooleanOp::Difference, 1024,
)?;
```

Each call recomputes intersections. Fused calls reuse temporary buffers
and keep output storage independent. `workspace.encode_one` also keeps
each result's donor rows available for later attribute transfer. Submit
in order on the same queue. To change jobs between calls in one command
buffer, encode a buffer copy between them. For multiple selections on
unchanged inputs, `encode_pair` reuses the actual subdivision.

## Record the passes

```rust
use pecania::workgroup::{BooleanOp, PairJob, gpu::Preparation};

// Two solids at slots 0 and 1 in the same coordinate frame.
// Both are on their first capture. Supply a storage buffer of pair jobs.
let jobs = storage(&device, "A and B", &[PairJob::new(0, 1, 1, 1).words()]);
let geometry = gpu.prepare_geometry(&positions, Preparation::new(256))?;
positions.mark_written(&mut encoder);
geometry.encode_capture(&mut encoder);

let pair = geometry.intersections(&jobs, 1, 1024)?
    .encode_pair(&mut encoder, 512, Default::default())?;

let union = pair.construct(BooleanOp::Union, 1024)?.encode(&mut encoder);
let hole = pair.construct(BooleanOp::Difference, 1024)?.encode(&mut encoder);
```

Each job can have up to 1,024 candidate face pairs and 512 combined
original input faces in this example. `encode_pair` records all stages through classification.
Reuse the returned `PreparedPair` for more selections, including in later
submissions. Leave the captured operands unchanged. To inspect stage
reports, keep the individual plans and record the same commands explicitly.

```rust
let cuts = geometry.intersections(&jobs, 1, 1024)?;
let split = cuts.corefine_with_options(512, Default::default())?;
let pair = split.classify()?;
cuts.encode(&mut encoder);
split.encode(&mut encoder);
pair.encode(&mut encoder);
```

**Unchecked inputs must be closed manifold solids.** Supply consistent
local winding, outward shells, inward cavities and no self-intersections.
A wrong input can yield the wrong region even on a successful Verified
pair. The default verification checks contacts between fragments. It
does not certify either source or the selected output.

To require topology, self-contact and orientation checks including
nested shells, plan the intersections on the checked handle. Record
validation after the capture and before using the handle. Each
validation plan reuses the same geometry and spatial index.

```rust
let checked = geometry.validate_solid()?;
positions.mark_written(&mut encoder);
geometry.encode_capture(&mut encoder);
checked.encode_validation(&mut encoder);
let pair = checked.intersections(&jobs, 1, 1024)?
    .encode_pair(&mut encoder, 512, Default::default())?;
```

Use `geometry.validate_solid_with_budget(tests, visits)` to change the
per-lane limits independently of Boolean effort. Only the checked
handle supports signed distance. A failed, missing or expired check
blocks the pair. Inspect `checked.reports()`, `checked.topology()` and
`checked.contacts()` for the reason. Reuse that handle unchanged for
another pair. Calling `geometry.intersections` directly always assumes
that the caller has established the input conditions. Mix independently
checked and unchecked batches with `pack_with`. The copy preserves each
slot's validation requirements.

To try [early snapping and seam matching](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_matching.md), consume
the unencoded intersection plan with `cuts.match_seams(...)` instead.
Its `encode` returns a classified pair for the same `construct` calls.
This is the path that can avoid exact cutting and fragment verification.

See the [Metal integration test](../tests/gpu.rs) for capture,
submission and readback. The [storage helper](../examples/support/buffers.rs)
uploads job words. Plan separately for the maximum input faces per
solid, [candidate rows per job](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/intersection_curves.md), [combined
source faces per job](corefinement.md), and selected triangles per
output. Keep the [classified pair](classification.md) and its inputs
immutable through all selections and attribute transfers. Rebuild the
pair if either capture or its placement changes. To reuse unchanged
cutters across [successive cuts](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/repeated_booleans.md), capture the
published mesh and call `pack_with`.

## Choose construction work

Use `cuts.corefine_with_options(source_capacity, options)` before
classification. The [policy](../src/workgroup/gpu/prepared/pair.rs)
applies to one dispatch. Inspect `pair.policy()` for the plan and
`mesh.policy()` for the effective cleanup. Early matching has separate
permissions. Its seam reports identify jobs that bypassed full cutting.
The options path uses a scan even on an adaptive runtime. Use
`corefine_with_policy` for strict intermediate quality and adaptive BVH
traversal, or `Runtime::with_contact_reuse` for reuse on verified scans.

```rust
use pecania::workgroup::gpu::BooleanOptions;
let options = BooleanOptions { effort: 0.5, tolerance: 0.0, ..Default::default() };
```

The default `BooleanTriangulation::Ranked` chooses diagonals locally
on transverse faces. It considers both triangles when four corners
remain. Every stored child must pass the strict frame and orientation
tests for this shortcut to succeed. A failed choice rebuilds that face
in the original lexicographic order. Unsupported arrangements use the
general graph. All paths keep the same cut constraints, rounding,
verification policy and workspace size. See the
[matched measurements](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_performance.md#try-quality-ranked-ears-on-a-complete-pair).

To request the original order, including when comparing results with a
previous build, set the new field explicitly. Struct literals listing
every `BooleanOptions` field need this addition or `..Default::default()`.
`BooleanPolicy` also has the new field. Update exhaustive patterns for
either type to include `triangulation` or `..`.

```rust
use pecania::workgroup::gpu::{BooleanOptions, BooleanTriangulation};
let options = BooleanOptions {
    triangulation: BooleanTriangulation::Lexicographic,
    ..Default::default()
};
```

The choice applies to the whole prepared pair. A change of order can
alter piece IDs, interpolation within a face, near-boundary membership
and which pairs succeed at stored precision. Rebuild any mappings from
output triangles to donor corners. The order does not authorize vertex
movement or replace output checks.

| Effort | Split storage | Independent fragment contact checks |
|---|---|---|
| 0 to below 0.25 | Compact | Omitted |
| 0.25 to below 0.75 | Compact | Verified |
| 0.75 through 1 | Wide | Verified |

The [measured default](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_design.md) is 0.5. Set `layout` or `verify_contacts` to `Some(...)`
to override that choice. **Omitting contacts can produce the wrong
region even when the selected surface passes every solid check.**
The fast verifier reports `Linked` (9). It retains links, cut consistency,
stored orientation and diagonal repair. WESL callers compile corefinement,
verification and classification with `deferred_quality`, adding
`linked_only` to verification and classification for fast construction.
Keep `wide_split` consistent across every consumer when using wide rows.

A positive tolerance requests one round of short-edge cleanup after
selection. It limits eligible seam edge length in mesh units. Zero
skips this optional pass. The supported positive range is 2⁻³⁰ through 2³⁰.
Use `construct_with_attributes` to protect materials, normals and UVs.
The distance limits local edits and gives no global region error bound.

**Zero means no extra cleanup.** The [3.8 precision policy](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_precision.md)
allows automatic repair at `f32` resolution, including resolution of
near-coincident surfaces and collapse of tiny seam features. Avoid
relying on bitwise preservation or the survival of sub-resolution gaps.
The current 3.7 implementation can still refuse cases that will be
eligible for this repair.

The lower-level `cuts.corefine(source_capacity)` checks the altitude of
every triangle on both sides of the split. A skinny child that would
disappear from your selection can stop the whole pair. To keep those
children for predicates and require the full quality threshold when
the selected mesh goes through solid capture, change the split call.

```rust
use pecania::workgroup::SplitLayout;
let split = cuts.corefine_for_selection(source_capacity, SplitLayout::Compact)?;
let pair = split.classify()?;
```

This lower-level entry point keeps the lexicographic order.
Use `SplitLayout::Wide` if you can afford [32-corner rows](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_width.md).
Both choices keep the same intersections, greedy repair, rounding,
stored orientation checks, geometric contacts, neighbor links and
classifier. They use fixed rows and a scan, even on a runtime configured
for adaptive BVH traversal. In 3.7 this split has no automatic retry
or point motion. See the [3.8 precision decision](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_precision.md)
for planned changes. A verified split using this path may contain pieces
without a usable projection frame. Use the original face and weights
for attribute transfer. A selected sliver may still lead to
`Resource` with solid code 4 when capture fails.

For many unchanged faces, create the runtime before [building the input meshes](host.md).

```rust
use pecania::workgroup::gpu::Runtime;
let runtime = Runtime::with_contact_reuse(&device);
let gpu = runtime.allocate_empty(&mut encoder, &capacities)?;
```

This scan reuses a contact result only for two unchanged triangles
from one certified operand. It compares the original order, position
bits, vertex IDs, opposite keys, cut flags and live capture. It keeps
all cross-operand and changed-face checks and constructs links in both
directions. Missing proof always takes the ordinary test. Keep source
tables in their original allocation, immutable and together throughout
the job. Reuse works with both quality policies and needs eight storage
bindings and 512 extra bytes of workgroup storage. The mask covers
the first 4,096 source rows of each job, with A first. Rows beyond
that range always take the full test. Reuse is an alternative
to adaptive BVH traversal. See [the measured tradeoffs](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_effort.md).

## Use the indexed mesh

`construct` stops after indexing and any requested seam edits. No
output topology or solid checks are allocated or run automatically.

```rust
let mesh = pair.construct(BooleanOp::Difference, 1024)?.encode(&mut encoder);
// Optional independent checks.
use pecania::workgroup::Checks;
let pass = mesh.validate(Checks::MANIFOLD | Checks::CLOSED | Checks::SELF_INTERSECTION)?;
pass.encode(&mut encoder);
// Only if the application needs a solid.
let checked = mesh.prepare_geometry()?.validate_solid()?.encode(&mut encoder);
```

Read [individual verdicts and witnesses](mesh_validation.md) from
`pass.reports()`. Solid preparation performs its own checks and capture.
Skip the diagnostic pass if only a solid is needed.

Use `mesh.prepare_readback()` and pass the rows for one job to
`BooleanReport::mesh_ready`. On the GPU bind the original reports
array and use `pecania::workgroup::construction::mesh_ready(&reports, slot)`
as in [the WESL example](../examples/shaders/workgroup_indexed.wesl).
Read an `IndexedMesh` slot only if its own report says `Indexed`.
For XOR require both reports to say `Indexed`, including an empty second
slot. An indexed mesh can be open or self-intersecting. It has no
solid certificate. To chain operations, [prepare the result](mesh_validation.md#prepare-indexed-geometry-for-another-operation)
and decide explicitly whether to check that capture. The GPU exposes
four floats per position, three local indices per triangle and one
source piece ID per triangle. For slot i the first vertex is
`3 * capacity * i` and the first face is `capacity * i`. Never infer
live counts from a refused slot.

Treat the positions, triangles, origins and reports as immutable. Submit
construction before validation when using separate command buffers.
Preparation borrows the mesh. The original indexed data remains
available even if solid preparation fails.

For explicit seam controls use `construct_with_cleanup` on a pair
made with `corefine` or `corefine_for_selection`. Supply the
[attribute rows](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_cleanup.md) when those seams need protection.
Use `edits()` to get the optional edit record, then `corners()` for the donors.
The code below assumes a model with no additional attributes.

```rust
use pecania::workgroup::gpu::BooleanCleanup;
let cleanup = BooleanCleanup {
    short_edge: max_cut_length, // in mesh units, chosen by the caller
    ..Default::default()
};
let edited = pair.construct_with_cleanup(
    BooleanOp::Difference, output_capacity, cleanup, None,
)?.encode(&mut encoder);
let checked = edited.prepare_geometry()?.validate_solid()?.encode(&mut encoder);
```

Each call starts from the original selection. This edits the already
selected boundary and cannot save initial intersection work. The limit
controls eligible seam edges. A solid check gives no general bound on
deviation from the intended Boolean region.

## Retry when the compact split fills up

For one pair, read the refinement report after submission. When its
`failure` is `Some((_, RefinementFault::TooManyVertices))`, keep the
completed cuts and original input snapshots. Drop the first split
and any dependent plans if you want to free the compact storage.

```rust
let retry = cuts.corefine_with_options(source_capacity, BooleanOptions {
    effort: 1.0,
    ..Default::default()
})?;
let pair = retry.classify()?;
retry.encode(&mut encoder);
pair.encode(&mut encoder);
let mesh = pair.construct(BooleanOp::Difference, output_capacity)?.encode(&mut encoder);
let wanted = Checks::MANIFOLD | Checks::CLOSED | Checks::SELF_INTERSECTION;
let checks = mesh.validate(wanted)?;
checks.encode(&mut encoder);
```

The caller decides whether to accept the new result. Check construction
and the requested verdicts again. The [tested example](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/tests/support/seam/batch/corpus/design.rs)
used the original cuts, verified wide rows and no optional cleanup. A quality
failure on an already indexed mesh may call for a different decision,
such as retaining it for display or authorizing a short seam collapse.

## Use the checked result

Explicit `mesh.prepare_geometry()?.validate_solid()?.encode(&mut encoder)` returns a
[`CheckedMesh`](../src/workgroup/gpu/prepared/boolean.rs). Check
`reports()` as [64-byte BooleanReport rows](../src/workgroup/boolean.rs)
or use `prepare_readback()`. Only `Valid` authorizes reading a checked
slot. The certificate applies to the geometry. Check `policy()` and the
refinement report separately for the construction work performed.

- `batch()` is the new GPU topology and `positions()` its position field.
  Position rows are `vec4f(x,y,z,1)`. Use the field's reports for later
  edits. The Boolean report describes construction time only.
- `triangles()` holds three local u32 vertex IDs per result face, and
  `origins()` gives its input piece. For output slot m the first face
  is `m * capacity` and the first vertex is `3 * m * capacity`.
  Only `faces` and `vertices` rows are live. These arrays are a record
  of the original result. Editing topology does not update provenance.
- `Difference` computes A minus B, and `ReverseDifference` computes B
  minus A. `Union`, `Intersection` and both differences put job j in
  output slot j. `Xor` reserves slots 2j and 2j+1, validated together.

| Final status | Action |
|---|---|
| `Valid` | Use the mesh, including a possible empty result |
| `NoPair` | Inspect classification, refinement and intersection reports in that order |
| `Stale` | Rebuild the pair for the new capture epochs |
| `Capacity` | Retry the same selection with at least `faces` slots per output |
| `NonManifold` | The selected surface cannot be published as a closed manifold |
| `NotSolid` | Check the solid diagnostic for a geometric or orientation failure |
| `WorkLimit` | The bounded fan walk, vertex lookup or solid check ran out of work |
| `Resource` | Inspect layout, scratch and binding sizes |
| `StitchMismatch` | Inspect construction keys, position mismatches and bucket integrity |
| `PeerFailed` | Inspect the other half of the XOR |

`Selected` and `Indexed` are intermediate states on the checked path. `build` and `solid`
hold WESL status codes from [construction](../shaders/workgroup/build.wesl)
and [solid validation](../shaders/workgroup/solid.wesl) where available.
For XOR retry with the maximum face count over **both** slots.
Refused slots have zero live counts, even if the report records a
nonzero number of selected triangles. Never infer success from a count.

## Which triangles survive

[Evaluate](../shaders/workgroup/boolean.wesl) the operation on the two
sides of each fragment using its [membership label](classification.md).
Skip the triangle when membership stays the same. Keep it facing away
from the result's interior otherwise. A coincident pair gets one donor,
A by default and B for reverse difference. On shared faces with opposite
normals, union drops the internal wall. On a through-hole the cutter's
inside pieces reverse so that their outward direction faces into the bore.

A transverse XOR would keep all four incident triangles at a crossing.
[Walk the shared edges and vertex fans](../shaders/workgroup/selection.wesl)
before selecting an output form. Choose `Split` if all four triangles
would survive on a cut edge or the surviving faces on A fail to form
one arc at a shared vertex. Pure edge and point contacts also split.
In this form, return A minus B and B minus A as two independent
solids. Do not weld them together. Otherwise choose `Joined`, cancel
all coincident pieces, reverse the inside pieces and leave the second
slot empty. This handles flush face contact, nesting and identical
inputs. The form decision applies to the whole job. Explicit solid preparation checks both slots together.

## Stitching and attributes

The selection pass counts and replays with a workgroup prefix sum.
The [index pass](../shaders/workgroup/index_faces.wesl) uses Nibe's
integer hash and linear probing. Each emitted corner claims an empty
slot or finds a match on **both** feature IDs. A claim fixes the key
until the end of this pass. Matches must agree on position and can
only lower the representative corner number. After all insertions,
look up the final minima and prefix-sum the representatives to assign
dense vertex IDs independently of insertion order. No proximity
threshold is involved.

An origin packs the relative [piece ID](corefinement.md) with bit 31
set for reversal. Decode with `piece_face` and `piece_local`. The source
face belongs to A below `faces_a` and B otherwise. Use `source_base`
to address the original pair. For one-shot Fast, use WESL
`boolean::corner` to follow [sparse donor pages](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_boundary_selection.md#holes-and-large-faces)
when bits 23–30 are nonzero. For Rust readback, keep exactly one
job's rows, including spare pages. Use the layout recorded by the
result, and use only live origins for the matching output.

```rust
let stride = layout.face_bytes() as usize / 4;
let start = report.source_base as usize * stride;
let job = &rows[start..][..face_capacity as usize * stride];
let origin = pecania::workgroup::BooleanOrigin(word);
let source = origin.source_face();
let corners = origin.corners(layout, job).expect("live donor piece");
```

The [WESL consumer](../examples/shaders/workgroup_boolean.wesl)
copies the donor's material, interpolates UVs in that face and honors
the output winding. A shared vertex may have a different UV on each
incident face. Reverse directed normals as well if carrying them.
For a different finish on cavity walls, change the material on reversed
cutter pieces.

For optional [in-pipeline cleanup](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_cleanup.md), use
`pair.construct_with_cleanup(op, capacity, options, attributes)`. This
edits the selected, welded boundary before building it. In this mode
`origins()` identifies the surviving face. Use `edits().unwrap().corners()`
for the actual donor and interpolation weights at each output corner.
Apply the same publication gate to both streams.

## Output checks and cost

Build each result with `TriangleBuilder`. Check simplicial topology,
closure, vertex fans, triangle usability, self-contact and shell
orientation on the actual stored positions. [Publish](../shaders/workgroup/certify.wesl)
only after these checks. Failed trials retire their transient rows.
Only one lane of one group per job commits both XOR reports.
Republish position reports after certification to reflect retired
rows, as the Rust pass does. Queue consumers after publication. Always
gate a dependent operation on the Boolean report. A failed slot can
have an up-to-date position field for an empty mesh.

The WESL entry points are [prepared_select](../shaders/kernels/prepared_select.wesl),
[prepared_index](../shaders/kernels/prepared_index.wesl), the existing
build and [solid checks](solid_queries.md), then
[prepared_certify](../shaders/kernels/prepared_certify.wesl). Use one
group per output slot through validation. Selection and indexing need
one free scratch word per lane. Allocate a fresh empty destination with
three vertex and three edge slots per face, up to 65,536 faces per
output. A request for zero allocates one. The index uses four words of
temporary storage per reserved face. Each insertion gets up to
32 probes including spurious failed claims, with a combined limit
of 262,144 probes per lane. At 24 or more lanes, even the maximum
output fits that aggregate probe budget. If an insertion runs out,
discard the trial and rebuild the whole index using chained buckets
in the same storage. Fan walks and the fallback bucket walks have their own
262,144-step budgets per lane. A wider indexing workgroup can
admit jobs that reached `WorkLimit` at a smaller width.
The earlier [refinement limits](corefinement.md#refusals-and-limits)
usually dominate. Check [strict Metal math](numerical_contract.md)
when compiling custom consumers.

The tests integrate signed tetrahedral volume and check winding at
every cell center in the arrangement of the input box planes. They
exercise all five operations on the same 17 pairs, including explicit
refusal of edge-only and point-only unions. A subdivided block cut
through with a square tool gives one closed surface of genus one.
The test checks original triangle order and coordinates, material IDs,
per-corner UVs, a short first attempt, retry, an invalid operand, stale
captures and rollback of both XOR slots.
