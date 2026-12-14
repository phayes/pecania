# Direct mesh Booleans

Given two oriented solids, build a fresh indexed boundary for the
regularized union, intersection, difference or symmetric difference.
All geometry stays in meshes. Intersection needs positive volume.
A valid empty result succeeds. A non-manifold result fails explicitly.
Each operation on the same prepared pair reuses its cuts and labels.
For dense cuts, [choose a wider split or a GPU retry](boolean_width.md).
For large spatially ordered pairs, [adaptive verification](boolean_adaptive.md)
can reduce the cost of checking the split. These choices are independent.

## Record the passes

```rust
use mopmesh::workgroup::{BooleanOp, PairJob, gpu::Preparation};

// Two solids at slots 0 and 1 in the same coordinate frame.
// Both are on their first capture. Supply a storage buffer of pair jobs.
let jobs = storage(&device, "A and B", &[PairJob::new(0, 1, 1, 1).words()]);
let solid = gpu.prepare_solid(&positions, Preparation::new(256))?;
let cuts = solid.intersections(&jobs, 1, 1024)?;
let split = cuts.corefine(512)?;
let pair = split.classify()?;

positions.mark_written(&mut encoder);
solid.encode(&mut encoder);
cuts.encode(&mut encoder);
split.encode(&mut encoder);
pair.encode(&mut encoder);

let union = pair.select(BooleanOp::Union, 1024)?.encode(&mut encoder);
let hole = pair.select(BooleanOp::Difference, 1024)?.encode(&mut encoder);
```

To try [early snapping and seam matching](boolean_matching.md), consume
the unencoded intersection plan with `cuts.match_seams(...)` instead.
Its `encode` returns a classified pair for the same `select` calls.
This is the path that can avoid exact cutting and fragment verification.

See the [full Metal test](../tests/support/booleans.rs) for setup,
submission, diagnostics and attribute transfer. The [storage helper](../examples/support/buffers.rs)
uploads job words. Plan separately for the maximum input faces per
solid, [candidate rows per job](intersection_curves.md), [combined
source faces per job](corefinement.md), and selected triangles per
output. Keep the [classified pair](classification.md) and its inputs
immutable through all selections and attribute transfers. Rebuild the
pair if either capture or its placement changes. To reuse unchanged
cutters across [successive cuts](repeated_booleans.md), capture the
published mesh and call `pack_with`.

## Choose construction work

The default `cuts.corefine(source_capacity)` checks the altitude of
every triangle on both sides of the split. A skinny child that would
disappear from your selection can stop the whole pair. To keep those
children for predicates and require the full quality threshold when
the selected mesh goes through solid capture, change the split call.

```rust
use mopmesh::workgroup::SplitLayout;
let split = cuts.corefine_for_selection(source_capacity, SplitLayout::Compact)?;
let pair = split.classify()?;
```

Use `SplitLayout::Wide` if you can afford [32-corner rows](boolean_width.md).
Both choices keep the same intersections, greedy repair, rounding,
stored orientation checks, geometric contacts, neighbor links and
classifier. They use fixed rows and a scan, even on a runtime configured
for adaptive BVH traversal. There is no automatic retry or permission
to move a point. A verified split using this path may contain pieces
without a usable projection frame. Use the original face and weights
for attribute transfer. A selected sliver may still lead to
`Resource` with solid code 4 when capture fails.

For many unchanged faces, create the runtime before uploading inputs.

```rust
use mopmesh::workgroup::gpu::Runtime;
let runtime = Runtime::with_contact_reuse(&device);
let gpu = runtime.upload(&batch)?;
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
to adaptive BVH traversal. See [the measured tradeoffs](boolean_effort.md).

## Preview and defer validation

Use `preview` to stop after indexing. It retains the usual fragment
checks and classification. It skips the allocation and construction
of output topology and all final solid checks until requested.

```rust
let candidate = pair.preview(BooleanOp::Difference, 1024)?.encode(&mut encoder);
// Optionally submit, inspect the preview, then record on a later encoder.
let checked = candidate.validate()?.encode(&mut encoder);
```

Use `candidate.prepare_readback()` and pass the rows for one job to
`BooleanReport::preview_ready`. On the GPU bind the original reports
array and use `mopmesh::workgroup::boolean::preview_ready(&reports, slot)`
as in [the WESL example](../examples/shaders/workgroup_preview.wesl).
Read a `BooleanCandidate` slot only if its own report says `Indexed`.
For XOR require both reports to say `Indexed`, including an empty second
slot. An indexed candidate can be open or self-intersecting. It has no
solid certificate and cannot serve as a prepared input. The GPU exposes
four floats per position, three local indices per triangle and one
source piece ID per triangle. For slot i the first vertex is
`3 * capacity * i` and the first face is `capacity * i`. Never infer
live counts from a refused slot.

Treat the positions, triangles, origins and reports as immutable. Submit
the preview before validation if using separate command buffers. Validation
consumes the handle, reuses its buffers and produces the same checked
output as `select`. Validate a fresh preview after a geometry change.

For a single round of seam edits, use `preview_with_cleanup` or
`select_with_cleanup` on the same classified pair. Supply the
[attribute rows](boolean_cleanup.md) when those seams need protection.
Use `edits()` to get the optional edit record, then `corners()` for the donors.
The code below assumes a model with no additional attributes.

```rust
use mopmesh::workgroup::gpu::BooleanCleanup;
let cleanup = BooleanCleanup {
    short_edge: max_cut_length, // in mesh units, chosen by the caller
    ..Default::default()
};
let edited = pair.preview_with_cleanup(
    BooleanOp::Difference, output_capacity, cleanup, None,
)?.encode(&mut encoder);
let checked = edited.validate()?.encode(&mut encoder);
```

Each call starts from the original selection. This edits the already
selected boundary and cannot save initial intersection work. The limit
controls eligible seam edges. A solid check gives no general bound on
deviation from the intended Boolean region.

## Use the checked result

`PreparedPair::select` returns a [one-shot pass](../src/workgroup/gpu/prepared/boolean.rs).
Its `encode` consumes the pass and returns a new `BooleanOutput`.
No host readback is required between steps. Check `reports()` as
[64-byte BooleanReport rows](../src/workgroup/boolean.rs) or use
`prepare_readback()`. Each report corresponds to one output mesh.
Only `Valid` authorizes reading output. Keep the last successful
allocation until a replacement succeeds.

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
inputs. The form decision applies to the whole job. The final mesh
checks are required in both cases.

## Stitching and attributes

The selection pass counts and replays with a workgroup prefix sum.
The [index pass](../shaders/workgroup/index_faces.wesl) chains output
corners in buckets using Nibe's hash. Compare both source feature IDs
for equality. Require identical coordinates on every match. Choose
the lowest matching corner as representative independently of the
order of atomic insertions. A second scan assigns dense vertex IDs.
No proximity threshold is involved.

An origin packs the relative [piece ID](corefinement.md) with bit 31
set for reversal. Decode with `piece_face` and `piece_local`. The source
face belongs to A below `faces_a` and B otherwise. Use `source_base`
to address the original pair. The [WESL consumer](../examples/shaders/workgroup_boolean.wesl)
copies the donor's material, interpolates UVs in that face and honors
the output winding. A shared vertex may have a different UV on each
incident face. Reverse directed normals as well if carrying them.
For a different finish on cavity walls, change the material on reversed
cutter pieces.

For optional [in-pipeline cleanup](boolean_cleanup.md), use
`pair.select_with_cleanup(op, capacity, options, attributes)`. This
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
temporary storage per reserved face. Both fan walks and bucket walks
have a 262,144-step budget per lane. The earlier [refinement limits](corefinement.md#refusals-and-limits)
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
