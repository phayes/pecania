# 3.6k. Cleanup during a direct mesh Boolean

Use this option to remove short cuts and reduce seam detail before
building and checking the result. The default [Boolean](mesh_booleans.md)
continues to use the unmodified selected triangles.

```rust
use mopmesh::workgroup::{BooleanOp, gpu::BooleanCleanup};

let options = BooleanCleanup {
    snap_distance: 0.002,
    short_edge: 0.004,
    simplify_distance: 0.01,
    simplify_angle_degrees: 2.,
    max_normal_change_degrees: 10.,
    ..Default::default()
};
let result = pair.select_with_cleanup(
    BooleanOp::Difference, 4096, options, None,
)?.encode(&mut encoder);
let edits = result.edits().unwrap();
```

The numbers are illustrative. Distances use the input coordinate system.
Supply `Some(&rows)` to protect attributes. Use `select_with_cleanup` with
default options for diagnostics without any edits. Use `select` to skip
both additional passes and their allocations.

## Where it runs

The prepared pair retains its exact cuts, verified fragments and region
labels. Selection orients the requested boundary and welds identical
construction keys. [Planning](../shaders/kernels/prepared_cleanup.wesl)
and [compaction](../shaders/kernels/prepared_repack.wesl) run on this
private indexed boundary **before its first topology build**. This leaves
the same pair usable for another operation or an exact retry. It also
means the tolerance cannot rescue a refused cut, reduce corefinement
cost or lower the required pre-edit triangle capacity.

Each new dispatch uses one 64-lane group per pair, including both slots
of XOR. Independent pairs can batch. As elsewhere, the builder and
solid checks operate per output mesh. There is no CPU editing or
intermediate readback. Both pipelines use strict Metal math.

## What can move

Original operand vertices are fixed. The candidates are generated points
on both operands, usually with two outgoing intersection barriers. A
barrier can follow an existing edge. A new subdivision edge can be
internal to a face. Track these separately.

| Control | Candidate |
|---|---|
| `snap_distance` | Prefer a nearby source vertex. Otherwise project onto an incident source triangle's edge from its interior. If unsafe, try an existing adjacent cut hit on the feature. |
| `short_edge` | Collapse a short cut segment to one endpoint, shared by both sides of the seam. |
| `simplify_distance` | Collapse a nearby cut segment or remove a redundant interior point along a new subdivision edge. |
| `simplify_angle_degrees` | For simplification, require adjacent face normals within each operand and the turn of each surviving face to meet this limit. Zero checks exact coplanarity of stored coordinates. |
| `max_normal_change_degrees` | Guard every surviving incident face for every edit. Defaults to 30°. |

Each distance independently defaults to zero, disabling its edit. For
example, a short-edge limit of twice the snap distance can be requested
directly. Positive lengths and UV thresholds must lie in [2⁻³⁰, 2³⁰].
Angles are in [0°, 90°). Nonzero angles use f32 cosine comparisons.
A cosine rounding to one selects the strict test. The distance is a
local travel limit for that operation. It gives no global guarantee
on volume, membership or error after a sequence of Booleans.

The planner builds vertex incidence and checks reverse edges. On an
unmatched edge, split XOR or fan exceeding 32 incident faces it leaves
the entire slot unchanged. Split XOR has two shells whose independent
motions could create overlap. A high fan skips the reverse-edge audit.
For a proposed move require a single fan and preserve exact projected
orientation on the dominant axis of each surviving face. Contractions
also require the simplicial link condition. One deterministic round
arbitrates overlapping closed vertex neighborhoods by edit type, then
quantized squared distance relative to the limit, then vertex ID.
No vertex can be dragged through successive accepted moves. Compaction
drops contracted triangles and retains the order of surviving rows.

## Attributes and diagnostics

The [Rust API](../src/workgroup/gpu/prepared/cleanup.rs) accepts one
`BooleanAttributes` per allocated `FaceSplit` row. For each pair supply
A's faces, then B's, then defaults for any padding up to the pair's
stride. Values follow the original triangle corner order. A group ID
can encode a material or a combined region and material. Feed per-corner
UVs and shading normals, repeating vertex data at each use if appropriate.
Use defaults for missing channels. Within each operand, reject group
changes and compare interpolated values using `uv_tolerance` in UV units
and `normal_tolerance_degrees`. Both default to zero. This demands equal
interpolated values and can lock almost every edit on a textured mesh.
Set small positive tolerances if appropriate. A and B may have
different materials or UVs on opposite sides of a welded edge. With
`None`, the caller has opted out of all attribute checks.

* `edits.reports()` contains a 64-byte `CleanupReport` per output slot.
  Counts refer to the pre-edit boundary and the attempted edits. Check
  unmatched directed edges and the first bad corner, rejected candidates,
  conflicts and maximum accepted travel. Diagnostics survive a refusal.
* `origins()` retains each surviving face's original piece ID and winding.
  Use `edits.corners()` for transfer. Its [Donor](../shaders/workgroup/cleanup.wesl)
  rows follow output triangle winding at three rows per face, 32 bytes
  each. Use the same stride as the output indices. Words 0–2 are f32
  weights, word 3 is the packed source piece with reversal. Fetch source
  attributes using its face and the original pair's source base. Negate
  directed normals on reversal. A merge can borrow another face on the
  same operand. A projected point gets new weights on its target face
  and keeps its prior interpolation on the deformed opposite side.
* Word 4 describes the outgoing directed edge. Bits 0–3 mark the original
  barrier, a new or edited edge, a changed edge and a missing unique
  reverse. Bits 4–6 give the edit at this corner (0 unchanged, 1 vertex
  snap, 2 edge snap, 3 short collapse, 4 simplification). Words 5–7 give
  the original and target vertex IDs and the original directed corner,
  all slot-relative before compaction.
* Budget 80 additional scratch bytes and 32 donor bytes per **reserved**
  corner, plus reports and settings (32 bytes and 64 per attribute row,
  with one dummy row when omitted).

The usual GPU builder and full solid certification run on the actual
edited coordinates. Only `BooleanStatus::Valid` authorizes mesh or donor
access. Check both slots for XOR. On refusal the published mesh is empty.
To recover, issue plain `select` on the same prepared pair. This retry is
explicit. A [regression test](../tests/support/seam/cleanup.rs) moves
a wall into a nearby sealed void without locally inverting a face. The
solid check refuses it and the untouched pair still yields the exact
intersection.

## Background

[Epic's FMeshBoolean](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/GeometryCore/FMeshBoolean?application_version=5.8)
motivated the independent controls and edge tracking. See the
[3.6j comparison](boolean_seams.md) for the earlier alignment,
welding and postprocessing trials. This implementation keeps the
intersection constraints immutable and edits the welded result in
the Boolean itself.
