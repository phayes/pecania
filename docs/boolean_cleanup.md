# 3.6k. Cleanup during a direct mesh Boolean

For the acceleration path see [early snapping and seam matching](boolean_matching.md).
This page covers the separate, later cleanup on a selected boundary.
As of 3.6l, this pass only contracts edges to existing endpoints. The
snap radius moved out of `BooleanCleanup` into the second argument to
`match_seams`. Omit it from late cleanup. A plain `construct` skips
this optional pass. Its zero settings do not disable the
[automatic precision repair planned for 3.8](boolean_precision.md).

Use this option to remove short cuts and reduce seam detail before
building and checking the result. The 3.7 [Boolean](mesh_booleans.md)
uses unmodified selected triangles by default.

```rust
use mopmesh::workgroup::{BooleanOp, gpu::BooleanCleanup};

let options = BooleanCleanup {
    short_edge: 0.004,
    simplify_distance: 0.01,
    simplify_angle_degrees: 2.,
    max_normal_change_degrees: 10.,
    ..Default::default()
};
let result = pair.construct_with_cleanup(
    BooleanOp::Difference, 4096, options, None,
)?.encode(&mut encoder);
let edits = result.edits().unwrap();
let checked = result.prepare_geometry()?.validate_solid()?.encode(&mut encoder);
```

The numbers are illustrative. Distances use the input coordinate system.
Supply `Some(&rows)` to protect attributes. Use `construct_with_cleanup` with
default options for diagnostics without any edits. Use `construct` to skip
both additional passes and their allocations.

## Where it runs

In the examples here the prepared pair retains its exact cuts,
verified fragments and region labels. Selection orients the requested
boundary and welds identical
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
| `short_edge` | Collapse a short cut segment to one endpoint, shared by both sides of the seam. |
| `simplify_distance` | Collapse a nearby cut segment or remove a redundant interior point along a new subdivision edge. |
| `simplify_angle_degrees` | For simplification, require adjacent face normals within each operand and the turn of each surviving face to meet this limit. Zero checks exact coplanarity of stored coordinates. |
| `max_normal_change_degrees` | Guard every surviving incident face for every edit. Defaults to 30°. |

Each distance independently defaults to zero, disabling its edit.
Positive lengths and UV thresholds must lie in [2⁻³⁰, 2³⁰].
Angles are in [0°, 90°). Nonzero angles use f32 cosine comparisons.
A cosine rounding to one selects the strict test. The distance is a
local travel limit for that operation. It gives no global guarantee
on volume, membership or error after a sequence of Booleans.

For short-edge and simplification moves, the f32 squared-distance
comparison reserves eight machine epsilons for rounding. An axis-aligned
move at the limit can still qualify if subtraction is exact under
[Sterbenz’s theorem](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/12/popl18.pdf#page=13)
or one coordinate is zero. Other
borderline proposals are skipped before they contribute to `attempted`.
The reported `max_move` is an approximate f32 length and may round down.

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
Supply finite UVs and normals with components no larger than 2³⁰ in
magnitude. At least one component of each normal must reach 2⁻³⁰ in
magnitude. These requirements apply to padding rows too.

* `edits.reports()` contains a 64-byte `CleanupReport` per output slot.
  Counts refer to the pre-edit boundary and the attempted edits. Check
  unmatched directed edges and the first bad corner, rejected candidates,
  conflicts and maximum accepted travel. At a positive short-edge limit
  `below_spacing` counts input vertices whose nearest distinct f32 position
  exceeds that distance. If it equals a nonzero vertex count, no short-edge
  move can fit. Smaller counts alone cannot predict which edges qualify.
  Diagnostics survive a refusal.
  An earlier `StitchMismatch` from indexing skips cleanup entirely.
  Its failure is visible on the Boolean report, with no edit rows in use.
* `origins()` retains each surviving face's original piece ID and winding.
  Use `edits.corners()` for transfer. Its [Donor](../shaders/workgroup/cleanup.wesl)
  rows follow output triangle winding at three rows per face, 32 bytes
  each. Use the same stride as the output indices. Words 0–2 are f32
  weights, word 3 is the packed source piece with reversal. Fetch source
  attributes using its face and the original pair's source base. Negate
  directed normals on reversal. A merge can borrow another face on the
  same operand.
* Word 4 describes the outgoing directed edge. Bits 0–3 mark the original
  barrier, a new or edited edge, a changed edge and a missing unique
  reverse. Bits 4–6 give the edit at this corner (0 unchanged, 3 short
  collapse, 4 simplification). Codes 1 and 2 are retired. The former
  snap counters at words 8 and 9 of the 64-byte cleanup report are
  reserved and must be zero. Donor words 5–7 give
  the original and target vertex IDs and the original directed corner,
  all slot-relative before compaction.
* Budget 80 additional scratch bytes and 32 donor bytes per **reserved**
  corner, plus reports and settings (32 bytes and 64 per attribute row,
  with one dummy row when omitted).

The usual GPU builder and full solid certification run on the actual
edited coordinates. Only `BooleanStatus::Valid` authorizes mesh or donor
access. Check both slots for XOR. On refusal the published mesh is empty.
To recover, issue plain `construct` on the same prepared pair. This retry is
explicit. If the pair came from [early matching](boolean_matching.md),
plain selection keeps those earlier edits. Recreate the ordinary pair
from the original captures to retry without any edits.
## Background

[Epic's FMeshBoolean](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/GeometryCore/FMeshBoolean?application_version=5.8)
motivated the independent controls and edge tracking. See the
[3.6j comparison](boolean_seams.md) for the earlier alignment,
welding and postprocessing trials. This implementation keeps the
intersection constraints immutable and edits the welded result in
the Boolean itself.

## Measured results

These are historical 3.6k measurements at `5c27308`, including the
retired late snap and retry cases. To reproduce them use that revision
and its instructions. The live benchmark below covers contractions only.

**Keep cleanup opt-in.** It can avoid a second build and certification
for callers that need a cleaner seam. The speed benefit over plain
selection depends on the input. Even a smaller result can cost more
to certify. The edit stages leave the expensive exact verification of
the input fragments unchanged.

Median wall milliseconds on an Apple M1 Max with strict Metal math.
Each cell shows the forward and reverse orders, eight timed rounds
apiece. The [full measurements](boolean_cleanup_timings.csv) include
all controls, work counts, output quality and stage times.

| Difference | Plain | Combined | Combined with attributes | CPU cleanup after publication | Faces, plain → combined |
|---|---:|---:|---:|---:|---:|
| Regular | 416 / 415 | 415 / 418 | 416 / 414 | 604 / 597 | 1,664 → 1,636 |
| Dense | 1,213 / 1,217 | 1,222 / 1,228 | 1,228 / 1,236 | 1,823 / 1,812 | 3,584 → 3,552 |
| Uneven | 1,375 / 1,371 | 1,351 / 1,353 | 1,383 / 1,386 | — | 3,712 → 3,596 |
| Near | 403 / 404 | 405 / 405 | 405 / 406 | — | 1,664 → 1,664 |
| Bent | 1,146 / 1,151 | 1,145 / 1,144 | — | — | 3,584 → 3,552 |

The two new passes together cost 2.55 ms on regular, about 4 ms on
dense and 5.2 ms on uneven with combined settings. On uneven, final
checks fell from about 692 ms to 660–661 ms. Wall medians fell by
18–24 ms (1.3–1.7%). Pairing the samples by round instead gives median
savings of 21 and 25 ms. Short-edge contraction alone came within 2 ms
of combined cleanup on that input. On dense, final checks rose from
631–634 ms to about 639 ms despite the lower face count.

* On the dense pocket the new passes removed 16 of 192 rim segments
  and reduced the number of short edges from 128 to 106. The specialized
  postprocessing sweep removed 64 segments and left 64 short edges.
  Its worst triangle score improved from 0.099 to 0.232. In-pipeline
  cleanup left the worst score at 0.099. The 32–33% wall-time saving
  over postprocessing therefore comes with a different result.
* On the uneven seam, 58 of 256 candidates won, four failed geometric
  checks and 194 lost neighborhood conflicts. The short-edge count fell
  from 192 to 134. The shortest rim edge remained 0.003662. Adding
  attribute checks vetoed 156 candidates and left 24 accepted edits.
  No setting guarantees a minimum final edge length.
* On the near ring, snapping alone moved one point to a vertex and
  18 to edges. The largest move was 1/256. Face count stayed constant
  and volume rose by about 0.0011%. Adding attribute guards to the
  combined policy changed which candidates won. It accepted 20 snaps
  with a largest move of 0.00403. The shortest output edge decreased
  from 0.015625 to 0.01516.
* On the bent case, allowing 5°
  instead of exact coplanarity halved geometric rejections from eight
  to four. Both modes removed 16 points. The selected edits changed
  and volume decreased by about 0.0000006 at 5°.

These are controlled examples of one pocket family. Combined mode
used a snap threshold of 1/128 and accepted snaps only on the near
case. On regular, dense and uneven, all accepted combined edits were
short-edge contractions. On bent they were near-planar simplifications.
Standalone snap used the larger threshold 0.625/n on regular and dense,
where it merged 14 and 16 points respectively with existing edge hits.

To assess a broader workload, vary the tessellation and relative
placement of both operands as in [EMBER, section 5.1](https://www.graphics.rwth-aachen.de/media/papers/339/ember_exact_mesh_booleans_via_efficient_and_robust_local_arrangements.pdf).
The [repeated-cut fixtures](repeated_booleans.md) would also expose
whether local travel accumulates across operations. The timings here
cover individual Booleans.

### Cost of a refused edit

The sealed cavity deliberately defeats the local checks. Four snaps
were accepted locally. Final certification returned `NotSolid` and
published no mesh. An explicit plain retry returned the identical
1,356-face intersection in every round. The [retry measurements](boolean_cleanup_retries.csv)
include timing for the failed edit and both sets of output checks.

| Intersection | Wall ms | Fragment verification ms | Final checks ms |
|---|---:|---:|---:|
| Plain | 391 / 394 | 143 / 142 | 160 / 158 |
| Refused snap and plain retry | 530 / 537 | 143 / 143 | 292 / 291 |

The edits took about 2 ms. Reusing the classified pair avoided a second
fragment verification, but the extra output checks dominated the
139–143 ms penalty. This constructed failure measures the cost of
recovery. It does not estimate how often failures occur in other meshes.

## How to reproduce the measurements

The commands here run the current 3.6l benchmark. The near fixture
uses the short-edge control, and regular and dense use angle in the
former snap slot. The combined and guarded policies only contract.

The [timing test](../tests/support/seam/cleanup/profile.rs) uses the
[3.6j pocket](boolean_seams.md#workload-and-checks). Each timed pocket
operation is a fresh A minus B with one workgroup for each pair stage. Each mode
uses the same input and output capacity within a case. Capacity is the
sum of input face counts plus 64n, where n is the number of subdivisions
per side of the original column. The two inputs contain the following
numbers of triangles.

| Case | A | B | n | Change from the regular construction |
|---|---:|---:|---:|---|
| regular | 1,280 | 1,280 | 8 | Baseline |
| dense | 2,816 | 2,816 | 16 | More samples along the rim |
| uneven | 2,944 | 2,816 | 16 | An extra sample 1/16 along each edge of A's nearby ring |
| near | 1,280 | 1,280 | 8 | A's nearby ring moves from radius 15/16 to 255/256 |
| bent | 2,816 | 2,816 | 16 | Add abs(y)/32 to x and abs(x)/32 to y using the old coordinates |

Translate near and bent by eight units on every axis to keep the stored
f32 coordinates on the independent integer contact oracle's grid.
The [analytic boundary audit](../tests/support/seam/audit.rs) verifies
the planes, areas, winding and volume of every regular, dense and uneven
output. For near and bent, record volume and travel separately. On all
five cases, check the warmup mesh for nonlocal contacts independently
and verify interpolated corner provenance for the GPU edits. Each timed
run must return a valid certified solid with the same triangles,
coordinates and reports as its own warmup.

| Mode | Policy |
|---|---|
| exact | Original selection without cleanup |
| trace | Default zero lengths with the diagnostic and corner streams |
| short | Collapse cut edges of length at most 0.5/n |
| planar | Simplify up to 1/n at zero angular tolerance |
| angle | Simplify up to 1/n at 5° |
| combined | Try short and angle when applicable |
| guarded | Combined with groups of eight consecutive faces, affine UVs and normals, UV tolerance 1/n and normal tolerance 5° |
| post | Plain selection, then the 3.6j CPU straight-rim sweep at 0.5/n and a fresh solid certificate |

The 30° face-turn guard applies to all in-pipeline edits. The post mode
is a specialized comparison with more opportunities to collapse. It
includes rebuilding, uploading and checking an already certified result.
The two approaches can leave different numbers of surviving vertices.

```sh
MOPMESH_CLEANUP=8 cargo test --locked --release --features workgroup-bench \
  --test flat_cuts cleanup::profile -- --include-ignored --nocapture \
  --test-threads=1 > forward.log 2>&1
MOPMESH_CLEANUP=8 MOPMESH_REVERSE=1 cargo test --locked --release \
  --features workgroup-bench --test flat_cuts cleanup::profile -- \
  --include-ignored --nocapture --test-threads=1 > reverse.log 2>&1
python3 tools/boolean_cleanup.py forward.log reverse.log
```

Use strict Metal math with fast math off. After one untimed warmup
per mode, rotate the starting mode each round and reverse the cycle
for the second run. Wall time includes fresh upload, input certification,
the full Boolean, output checks, readback of the mesh, positions and
reports, CPU adoption and volume. Attribute inputs are generated before
timing, packed and uploaded inside it. Corner data stays on the GPU in
timed rounds. Fixture generation, timestamp resolution and independent
audits are outside the timer. This experiment uses the original coordinate frame.

The [summary tool](../tools/boolean_cleanup.py) verifies both schedules,
checks deterministic work and geometry statistics, then computes each
run's medians. The edit total combines the two GPU timestamps per sample
before taking the median. Stage medians need not sum to wall time.
The last three columns give quartiles of each round's wall time minus
the same round's exact time. A negative value means faster.
`small_edges` counts all unique output edges at most 0.5/n long,
including edges away from the rim. The triangle score is 4√3 times
area divided by the sum of squared edge lengths. One is equilateral.
The minimum is the worst score. Rim-only fields are zero when the
analytic audit does not apply. Travel is the largest accepted GPU move
and excludes the CPU postprocessing control.
