# Uniform remeshing

Choose one target edge length per mesh. The [Rust pass](../src/workgroup/gpu/remesh.rs)
runs bounded rounds on the GPU. The [WESL functions](../shaders/workgroup/remeshing.wesl)
let an application use its own bindings and control the same sequence.
Each mesh stops independently and retains its last accepted state.
The [serial reference](../tests/support/remesh.rs) runs in double precision
and measures what [projection](projection.md) alone can guarantee.

```sh
cargo run --locked --release --example remesh_surface
cargo test --locked --release --no-default-features --test flat_remesh -- --nocapture --test-threads=1
```

## Run from Rust

This snippet starts with a batch uploaded to `gpu` and a storage buffer
of `vec4f` points. Upload [the constraint arrays](../README.md#mark-vertices-edges-and-faces)
for the current mesh. Omit optional methods for zero masks, one chart or
projection without sampled distance checks.

```rust
use mopmesh::workgroup::gpu::Remeshing;

let source = gpu.positions(&points)?;
let original = gpu.capture_surface(&source, 4096)?;
let plan = Remeshing::uniform(&original, 1.0, 12)
    .lock(&pins)
    .protect(&road_edges)
    .charts(&face_charts)
    .check_distance(0.25, 256);
let pass = gpu.remesh(&source, plan)?;
let normals = pass.output().vertex_normals(pass.positions())?;

source.mark_written(&mut encoder);
original.encode(&mut encoder);
pass.encode(&mut encoder);
normals.encode(&mut encoder);
```

Use `Remeshing::per_mesh(&original, &targets, max_rounds)` to vary the
target between meshes. Each target is finite and in [2⁻³⁰, 2³⁰].
The capture limit bounds the original face count. The optional sampling
limit bounds the original and trial face counts independently. A capture
must contain at least one triangle and no degenerate faces. Keep the same
mesh order across capture, work and retries.

Give each attribute its own storage buffer covering the entire allocation,
including spare slots. Pins, protected edges and charts are each one u32 per
slot in their respective domains. Use `pass.pins()`, `pass.protected_edges()`
and `pass.charts()` for the remapped output arrays. Read only live rows of
usable meshes. Check a [live position stamp in WESL](../examples/shaders/workgroup_remeshing.wesl)
or use `pass.prepare_readback()?` to copy the [reports](../src/workgroup/remeshing.rs).
The output layout retains its initial allocation metadata. Use the terminal
counts or the live GPU descriptor after editing.

| Stop | Action |
|---|---|
| `Stationary`, `Budget` | Use the last accepted mesh. The zero-round budget copies the validated input with its derived constraints. |
| `NeedCapacity` | Use the last accepted mesh or [grow and retry](../examples/remesh_surface.rs). `required_capacity()` includes the blocked split. Preserve any larger existing capacities. |
| `Unsafe`, `Deviation`, `SampleLimit` | The trial failed a motion, distance or size check. The previous accepted mesh remains usable, including the input when no trial succeeded. |
| `BadInput`, `BadReference`, `Stale`, `Resource`, `Exhausted` | Discard the output of this mesh. Check geometry, capture, versions, storage and counters. |

Read `report.geometry` for minimum, mean and maximum edge length,
worst triangle quality, short and long edge counts and how many of
those violations are protected. `rounds` counts accepted rounds including
a stationary one. Motion and both sampled distances describe the last
accepted round only. Zero distances carry no accuracy claim when sampling
was disabled or no round succeeded. A tolerance is checked on trial
meshes. The fallback input need not satisfy it if the reference differs.

The [example](../examples/remesh_surface.rs) grows one tile and reruns
from the unchanged inputs with the same capture. To continue from a
usable result instead, move all live attributes with the topology,
publish the relocated positions and bind the new pins, edges and charts.
Each new pass starts its own counters and vertex ID scope. `vertex_ids()`
maps survivors to input rows and gives births increasing IDs above that
range. Keep a separate mapping if identity must span executions. Encoding
the same pass again replaces its entire output, including any later edits.

## Drive the rounds in WESL

Use [safe Metal arithmetic](numerical_contract.md). Supply one workgroup
per mesh, one scratch word per lane, full-capacity distinct arrays,
nonoverlapping layout ranges and exclusive access. The [packaged
kernels](../shaders/kernels/remesh_start.wesl) show the bindings. Keep
one zero-initialized 60-byte `Job` per mesh across executions, one
56-byte `Trial`, one 64-byte `Evaluation` and one 96-byte
`RemeshingReport`. Initialize position slots once with `position_slot`.
Use different storage for source, working and output topology. Keep
the original capture immutable.

1. Copy source topology to working storage and validate with all
   simplicial rules. In one lane call `start_remeshing` with the source
   stamp, validation, capture, request and greatest prior output revision
   (including the previous job). Set the working revision to the returned
   revision. Copy that packed buffer to the output.
2. Call `seed_vertices`, then `copy_constraints` from source to working
   arrays. Call `prepare_round` once. It requests a save of the starting
   mesh and prepares the first trial. Save as in step 5.
3. For each budgeted round after the first, call `prepare_round` again.
   In every round run the three [select and apply pairs](#apply-a-topology-trial-in-wesl).
4. In one lane call `begin_motion`, then run the three [motion attempts](#evaluate-projected-motion-in-wesl).
   Call `assess_trial` after each relaxation when sampling. In one lane
   replace the job with `decide_round(job, trial, evaluation)`.
5. Call `copy_constraints` from working to output arrays and then
   [`save_round`](../shaders/kernels/remesh_save.wesl). Only pending saves
   write the output. This also advances working positions for another round.
6. Call [`finish_remeshing`](../shaders/kernels/remesh_finish.wesl) on the
   output once. Synchronize storage before lane zero replaces the position
   stamp and writes the terminal report.

Use separate ordered dispatches for each operation. A WESL caller may
supply different round budgets per mesh. Schedule the maximum. A zero
budget derives locks and skips selection even in a mixed batch. Steps 3–5 repeat
without any CPU decision. A projection-only round needs 13 dispatches
plus preparation after the first round. Sampling adds three dispatches.
Keep budgets small. In addition to the packed topology copies, the
pass keeps the working, projected and output positions, IDs, tags and
per-mesh state. Sampling adds 64 bytes per working face slot.

The [mixed Metal example in the integration test](../tests/support/remeshing.rs)
includes a refused split, a successful split, explicit and chart-derived
protected diagonals, and a stretched octahedron. With target 1 and sampled
limit 0.25 the octahedron retained three rounds, three splits and one flip.
The two sampled distances were 0.234 and 0.245, with five long edges and
worst quality 0.807. These match the rounded serial measurements below.

## One trial per mesh

Start with nonempty, oriented, simplicial triangles and the scale and
shape limits in [the projection guide](projection.md#what-the-result-means).
Save the original triangles once. Use stable vertex IDs, rebuild adjacency
after edits and order equal scores by the sorted endpoint IDs. An input
vertex can be pinned independently of the edges it touches. Pin isolates
and both endpoints of every protected segment. Keep boundary segments,
explicit features and edges between different face charts intact, including
the label on each directed side. Splitting an unprotected diagonal between
two pins is legal.

For target length `h`, the inclusive band is `[2h/3, 4h/3]`. Take at most
one edit of each kind per trial, using the result of the preceding edit.

1. Bisect the longest eligible overlong edge. Check both children on
   each side against the old normal. Rounding the midpoint must leave
   both halves shorter than the parent and at least `2h/3` long. Reject
   new spokes longer than the parent. Reserve one
   vertex, three edges and two faces before accepting the split. A short
   buffer stops this mesh at the previous accepted iteration and reports
   the required live counts, even if a later collapse could free space.
2. Try undersized edges shortest first, removing the lower ID first
   when both directions work. Skip newly split vertices this round. Keep
   the survivor in place. Reject removal of pins, invalid connectivity,
   changed features, face reversals and newly created overlong edges.
3. Flip the eligible diagonal with the largest gain above `1e-6` in the
   worse of its two triangle qualities. Require an absent, in-band new
   diagonal. Each new normal must agree with both old normals.
4. Compute every free vertex's mean neighbor displacement from one
   snapshot. Remove its component along the area-weighted normal. Try
   half, quarter and zero displacement, [projecting](projection.md#what-the-result-means)
   all free vertices to the original surface each time, including new
   points. Reject collapsed or reversed faces. An undefined tangent
   plane stops the trial. Treat the area vector sum as cancelled if
   its length is at most 1/4096 of the sum of the individual lengths.
   Optionally check the sampled errors below.
5. Publish the whole trial or keep the previous mesh, counts and
   progress. Stop on the iteration budget or when a round changes no
   topology and every point is quiet at the first attempt (factor 0.5).
   Use the [same motion threshold](#evaluate-projected-motion-in-wesl) on CPU and GPU. If only a reduced step is that small, keep the previous mesh
   and report the blocking check. Stationary can include violations,
   for example an oversized protected diagonal.

The [geometry processing notes by Botsch and colleagues](https://www.cs.princeton.edu/courses/archive/fall22/cos426/readings/Botsch07.pdf#page=119)
describe the common 4/3 split and 4/5 collapse thresholds. Here a split
just over 4/3 produces halves just above 2/3, so neither half immediately
qualifies for collapse. Relaxation can still move a length across a
threshold. The budget bounds the work even if edits oscillate.

## What to measure

The [fixtures](../tests/flat_remesh.rs) report minimum, mean and maximum
length, short and long edge counts, protected violations, area and the
worst triangle quality. Quality is `4 sqrt(3) area / sum(squared lengths)`,
with 1 for an equilateral triangle. Recheck connectivity, Euler
characteristic, components, boundary loops and locks after each round.
Check for duplicate faces and walk each vertex link as a single directed
cycle or path independently of the packed topology validator.

| Fixture | Target | Budget | Splits / collapses / flips | Edges outside band | Worst quality |
|---|---:|---:|---:|---:|---:|
| Uneven grid with pinned center | 1.1 | 24 | 2 / 2 / 3 | 10 → 2 | 0.203 → 0.783 |
| Fold with a protected ridge | 1 | 10 | 9 / 0 / 5 | 12 → 1 | 0.856 → 0.761 |
| Stretched octahedron, projection alone | 1 | 12 | 4 / 2 / 2 | 12 → 1 | 0.948 → 0.791 |
| Same octahedron, sampled limit 0.25 | 1 | 12 | 3 / 0 / 1 | 12 → 5 | 0.948 → 0.807 |

The octahedron shows why edge length and vertex distance are insufficient.
All output vertices lie on the original, yet surface area falls from 8.283
to 4.532. Sample each triangle at its three vertices, three edge midpoints
and centroid. The largest distance from these samples to the opposite
surface is 0.339 from output to original and **0.991 from original to
output**. The reverse direction catches detail lost to a shortcut.

Following [Hu and colleagues' treatment of approximation error as a separate
constraint](https://www.cs.purdue.edu/homes/bbenes/papers/Hu17TVCG.pdf),
the checked run rejects a trial if either sampled distance exceeds a
caller-specified absolute tolerance. A limit of 0.25 keeps three rounds,
with errors 0.234 and 0.245 and area 7.248. All three step sizes fail on
the next trial. The test replays the accepted prefix to verify rollback.
This conservative policy can stop before other acceptable edits are
exhausted. Seven samples per face can miss a worse point between samples.
This test gives neither a certified Hausdorff bound nor a self-intersection
test. Brute-force comparisons in both directions are for small references.

A full-surface nearest query can cross between nearby sheets, even if
all protected segments retain their endpoints and incident chart labels.
Use separate source ranges when proximity alone cannot identify the
intended surface. Compare GPU results by invariants and quality metrics.
Near-ties in f32, compaction and concurrent edits can change the sequence
of accepted operations.

## Select one edit in WESL

The [workgroup selector](../shaders/workgroup/remesh.wesl) reads the
current mesh and returns the same choice in every lane. Each lane scores
a share of the edges. Four Nibe minima select the price, both stable IDs
and the edge with its collapse direction. A fifth reduction checks inputs.
Allow one scratch word per lane. See the [test shader](../tests/shaders/flat_remesh.wesl)
for a complete set of bindings.

```wesl
import mopmesh::workgroup::remesh::{choose_edit, split_long, SELECTED};

// All lanes, one group per mesh, with a shared target h.
let split = choose_edit(&mesh, m, &points, &ids, &pins, &segments, split_long(h), ctx);
if split.status == SELECTED {
    // Reuse split.edge in split_offer. Reserve space and use split_midpoint.
}
```

Supply a nonempty, validated simplicial mesh, a positive target in [2⁻³⁰, 2³⁰],
and current attribute arrays covering capacity. Use a `vec4f` per
vertex for positions, with geometry in xyz. Use separate `u32` rows for
unique stable vertex IDs, vertex pins and edge marks. Reserve `INVALID`
for a missing ID. Assign a fresh ID to a split vertex. Move stable IDs
with the points during compaction. Finish every retirement before the
next selection. Counts cover dense live prefixes, including any isolates.
Nonzero pins prevent removal. Mark explicit features and chart separators
in the edge array. The selector protects both endpoints of every mark
even if a pin was omitted. Boundary protection is automatic. Also pin
feature endpoints in the position passes.

All three edits use [orientation_agrees](../shaders/workgroup/triangle.wesl).
For each triangle allow a vector error of eight f32 epsilons times its
longest squared side. The dot product must exceed the sum of each error
times the opposite vector length plus their product. This conservative
margin grows relative to the normal on thin triangles. It can reject a
safe near-perpendicular turn. A raw positive f32 dot accepted a reversed
face on Metal in the [regression fixture](../tests/support/remesh_gpu.rs).

After committing a split, refresh the bindings and choose again with
`collapse_short(h, inserted)`, where `inserted` is the new local vertex
row, or `INVALID` if no split happened. Use `improve_shape(h)` after
the collapse. Only `SELECTED` returns an edge. The score is a squared
length or a quality gain. For a collapse, `kept` gives the surviving
local row. Use `edge_vertices(mesh, d, choice.edge).y == choice.kept`
for the `keep_second` argument of `collapse_offer`. `NO_EDIT` means this phase has no eligible edge. `BAD_INPUT`
covers an empty surface, invalid targets, an out-of-range inserted row,
missing stable IDs, unsupported faces and bad geometry. `RESOURCE` covers layout, short bindings or scratch failure.
Apply a choice only to its unchanged input. The selector finishes all
storage reads with a barrier. WGSL may still treat the result as
nonuniform. Keep subsequent barriers outside branches on the returned
status, or use a uniform broadcast before branching. Publication, growth,
movement and projection are separate operations.

[Geometry Central](https://geometry-central.net/surface/algorithms/remeshing/)
distinguishes fixed, tangential and free boundary motion. This pass
chooses fixed boundaries to preserve roads, tile borders and seams.
Count violations on those segments separately before deciding to
spend more iterations. When all remaining violations are protected,
another round cannot fix their lengths under this policy.

[CGAL's protected constraints](https://doc.cgal.org/latest/PMP_Remeshing/group__PMP__local__remeshing__grp.html)
have an initial length condition. Here a protected segment can exceed
the target band. A test keeps the long boundary fixed and refuses a
nearby split that would introduce an even longer interior spoke.
[Dynamic Mesh Processing on the GPU](https://escholarship.org/uc/item/1sm051d2)
resolves overlapping edit regions before writing. This first selector
provides a one-winner baseline for later comparisons with concurrent
edits. Multiple decisions from one snapshot can conflict.

```sh
cargo test --locked --release --test flat_remesh -- --include-ignored
```

On Metal the [selection test](../tests/support/remesh_gpu.rs) ran
101 meshes with 1, 3 and 64 lanes and compared every lane's answer.
Each phase was probed independently on the input mesh. There were 47
split choices, 38 collapses and 64 flips. The test reverses vertex row
order and uses stable IDs whose low 16 bits run in the opposite order.
It checks equal scores, bounds on both sides of each threshold, a
near-neutral diagonal, a midpoint representable only in f64 and a
retired ID inside the live prefix. A short mark array refuses just
the affected mesh, even if only spare capacity is missing.

## Apply a topology trial in WESL

Run the [topology trial](../shaders/workgroup/remesh_trial.wesl) on a
private copy of a validated, oriented simplicial mesh. Keep the accepted
mesh for rollback and keep the immutable original for projection. This
pass handles topology and attribute rows. The application still needs to
relax and project the resulting vertices, check the new faces and decide
whether to publish the trial.

Use the [consumer shader](../tests/shaders/flat_remesh_trial.wesl) and
[Metal test](../tests/support/remesh_trial.rs) as a pair. Use one
workgroup per mesh with at least one scratch word per lane. Submit the
following dispatches in order, keeping the same buffers and exclusive
access to each working mesh. No CPU decisions or readbacks are needed
between them.

1. In one lane initialize the mesh's 56-byte slot with
   `topology_trial(h, revision, next_id)`. After a storage barrier call
   `prepare_trial` in every lane. Supply the current topology revision
   and the next unused stable vertex ID, greater than all IDs ever
   issued for this mesh. Reserve `INVALID` for exhaustion. Pass the
   current points and tags only in the dispatches that need them.
2. Run `select_trial` then `apply_trial` for the split.
3. Repeat the pair for collapse, then for flip. Each selection uses a
   fresh snapshot of the preceding edit. A phase with no eligible
   edge advances without a revision change. A completed or refused
   slot ignores further select and apply calls.

Use the selector's point, ID, pin and segment buffers. Add one `u32`
chart label per face slot. Use zeroes for a single chart. Preparation
marks boundaries and chart separators, pins their endpoints and those
of caller-marked segments, and pins isolates. Only nonzero marks are
significant. Preparation sets bit zero on derived marks and pins. They
persist in an accepted copy. If you change charts or remove protections,
rebuild the masks from the caller’s constraints before preparing again.
Bind the attributes for reading during selection and
writing during application. The largest entry point uses eight storage
buffers including the packed mesh, trial slots and atomic claims.

A split copies the chart on each side, initializes all new marks and
pins to zero and uses zero for the new point's fourth component.
Surviving points keep all four components. A collapse fills holes with
surviving tail rows and remaps every associated attribute, including
the inserted vertex's row. A flip keeps both incident chart labels.
[Geometry Central's mutation guide](https://geometry-central.net/surface/surface_mesh/mutation/)
describes how compaction invalidates element references and updates
attached data. Keep stable IDs with the vertices here. Other application
arrays need their own transfer policy before these edits are usable
with them.

| Final status | What the caller can use |
|---|---|
| `COMPLETE` | Trial topology and attributes, current revision and live counts. `changed` has the `SPLIT`, `COLLAPSE` and `FLIP` bits. `inserted` is the final local row or `INVALID`. |
| `NEED_CAPACITY` | Required vertex, edge and face counts for a full split. Grow from the accepted mesh and retry. |
| `STALE` | The expected revision or chosen site no longer matches. Discard the trial. |
| `SHORTAGE` | Check the layout, attribute capacities, workgroup scratch and claim buffer. |
| `EXHAUSTED` | A revision or stable ID would overflow. Start a new identity scope. |
| `INVALID_INPUT` | Check the target, supported geometry, nonempty surface and ID sequence. |

Use only slots created by the constructor and advanced by these
collectives. The revision does not detect writes to external attributes.
A refusal can follow earlier successful edits on the private copy.
The maximum u32 revision is usable once, and a subsequent edit stops
before wrapping. Claim space is needed only for an actual collapse.
With no changed bits, a refused trial has written no topology, points,
IDs or chart labels. It may still have set pins and edge marks.
Discard the entire copy on refusal. In particular, never use its old
position report for the newly packed rows.

The Metal test compares 85 trial meshes at 3 and 64 lanes against the
serial reference. It matches oriented faces by stable ID, checks chart
labels and compares every live point and mark. Seven meshes accept all
three edits. The test also forces an intervening revision change, a
short claim binding after a split, a split at the last usable revision
and a sparse ID counter. It reads back the accepted topology separately
and verifies that failed trials leave it unchanged.

## Evaluate projected motion in WESL

Capture the original triangles once, before editing. Require a nonempty
reference with every face usable. A degenerate original face makes the
remeshing pass return `BAD_REFERENCE`. After a private
topology trial, use the [motion pass](../shaders/workgroup/remesh_motion.wesl)
to decide whether the updated topology and new positions can be used
together. The [consumer shader](../tests/shaders/flat_remesh_motion.wesl)
shows the dispatches and bindings. It pairs with the
[Metal test](../tests/support/remesh_motion.rs).

1. Initialize one 64-byte `Evaluation` per mesh from the completed
   `Trial` and the original `SurfaceReport`. Use `projected_trial(t, s)`
   for projection and orientation checks alone. Use
   `sampled_trial(t, s, tolerance, limit)` to require an additional
   two-way distance check. Supply a positive, normal finite f32 tolerance
   in position units. The limit caps both face counts separately.
2. Call `relax_trial` in one group per mesh, with one scratch word per
   lane. Bind the post-edit positions and pins for reading. Write to a
   separate position array. A free vertex uses the area-weighted normal
   and mean neighbor displacement. Project it to the original, including
   a new split vertex even when no motion is attempted. Preserve every
   fourth component and keep all pins unchanged. Check every new face
   against its orientation just after the topology edits. Each attempt
   scans all original faces once per free vertex.
3. For sampled trials bind one 64-byte prepared triangle per live working
   face for writing in step 2. Rebind for reading in `assess_trial`.
   The query uses seven samples per face in each direction. It performs
   up to `14 × original faces × trial faces` triangle tests per attempt.
   Reserve this pass for small meshes. Projection alone needs only a
   dummy prepared binding and can skip this dispatch.
4. Repeat steps 2 and 3 twice more. Every attempt starts from the same
   post-edit positions. The motion factors are 0.5, 0.25 and 0. A
   singular tangent plane stops immediately. A rejected displacement
   or distance test can retry. Terminal slots ignore extra attempts.

Only `ACCEPTED` and `STATIONARY` make the new position rows usable.
Use the motion and distance fields only for those results. Stationary
requires no topology edits and every vertex quiet at the first attempt
(factor 0.5). A vertex is quiet if its displacement is at most `1e-6 h`
or its intended tangent step is that small and every coordinate changed
by at most one f32 epsilon times the larger of its two absolute values.
A directed step of a single representable increment still counts when
it exceeds the target-relative threshold.
`changed` adds the `MOTION` bit to the trial edit flags if any vertex
exceeds both thresholds. `max_motion` records the full displacement
including rounding noise.

`DEVIATION` and `UNSAFE` retain the preceding
accepted snapshot, including when only an effectively zero step fits.
Discard the candidate on every refusal. Check for a missing topology
trial, failed or stale capture, short buffers or scratch, bad tolerance
and a face count over the sampling limit. Keep the working snapshot,
reference and all bindings exclusive until the last dispatch. Reports
identify a topology revision and a source field generation. They cannot
detect arbitrary writes to the underlying buffers.

For an accepted sampled trial, `to_original` measures samples on the
candidate and `from_original` measures samples on the original. As in
[CGAL's approximate symmetric distance](https://doc.cgal.org/latest/Polygon_mesh_processing/),
the larger of the two determines acceptance. Compute the samples
relative to the first corner of each target triangle and compare linear
distances. This avoids rounding a world-space midpoint off a translated
face and squaring tiny distances to zero. Identical ordered triangles
have zero error. Other comparisons remain subject to f32 rounding.
The sample set can miss
surface detail. In particular, a pass does not certify a Hausdorff bound.
