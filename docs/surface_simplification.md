# General 3D simplification

Phase 3.5b starts with a [serial reference](../tests/support/decimate.rs)
for small surfaces. The [WESL simplifier](#use-the-wesl-simplifier) supports
greedy and concurrent edits. The [Rust pass](#use-the-rust-pass)
prepares both variants. The [heightfield example](simplification.md)
continues to use its own exact integer metric and projected placement.

```sh
cargo test --locked --release --no-default-features --test flat_decimate
```

## What one edit means

Give each input vertex a position, scalar and pin flag. Give each face
a material and each corner a UV pair. The CPU tests require well-scaled
f32 inputs. Differences and cross products in f64 must resolve triangle
area. Reject invalid topology, duplicate triangles, unresolved faces,
nonfinite input or a negative scalar weight even when the mesh already
meets its target. Both initial and proposed faces must pass the
[scale and altitude checks](curvature.md#numerical-limits-and-failures).
Use f64 for these checks in the reference. The original reference accepted
arbitrarily thin proposals. The first terrain comparison found five extra
bids over eight rounds because of this difference.

For every undirected edge, consider both ways to keep an endpoint.
The survivor retains its original position, scalar and ID.

- A boundary vertex or explicit pin can receive an edit but cannot
  disappear. Pin both endpoints of an edge to preserve it.
- Across each interior edge, compare the two materials and both pairs
  of corresponding corner UVs. A difference at **either** end makes the
  whole edge a seam. Neither endpoint may take either role in an edit.
  This conservative rule can prevent further reductions near a seam.
- Every surviving face changed by the substitution must have a strictly
  positive dot product between its previous and proposed area normals.
  This rejects a flat result or a turn of 90 degrees or more in one edit.
  It does not prevent self-intersection, cumulative drift or UV foldover.
- Independently [rebuild the triangles](collapse.md#independent-check)
  to reject a nonmanifold surface, duplicate triangle or change in
  topology. Test candidates in cost order until the cheapest valid edit
  is known. Restart the search after every edit.

Keep the ID, material and corner order of each surviving face. A replaced
corner takes the unique UV of the retained vertex. All other corners
stay unchanged. The reference checks the entire boundary and seam edge
sets after each edit. Original vertex IDs map directly to their current
representatives, including after repeated contractions.

## Protect a road

The [Rust helper](../README.md#mark-vertices-edges-and-faces) marks a
polyline of existing edges. The simplifier reads only the vertex pins
for explicit protection. It cannot remove vertices along the road,
even on a straight section. Each survivor stays in place. Every edge
between pinned vertices remains, including the unmarked diagonal
from 17 to 25 across the last bend. Adjacent triangles can still
change. The GPU carries each pin with its vertex through
compaction. Use original IDs to identify the surviving segments.
The helper's original dense edge flags do not track row moves.

The [road test](../tests/flat_decimate.rs) uses a flat seven-by-five
grid with one material and continuous UVs. A four-segment path turns
through five interior vertices. With the path pinned, 48 triangles
became 28. Without it, 18 remained and every road vertex disappeared.
The [Metal test](../tests/support/greedy.rs) checks every segment by
its original endpoints and every surviving position, both with serial
edits and with simultaneous winners. The marked job stops at the
constraint limit even though its requested face count is zero.

[CGAL’s simplification guide](https://doc.cgal.org/latest/Surface_mesh_simplification/index.html)
separates preserving an edge from fixing its endpoints. Test both if
we add new placement rules. [Remeshing along a polyline](https://doc.cgal.org/6.2/PMP_Remeshing/group__PMP__local__remeshing__grp.html)
is a different policy. Allowing vertices to slide or splitting long
segments would need explicit opt-in and a rule for carrying feature
identity to new segments.

## Ranking and stopping

At the retained endpoint, sum squared distances to the original planes
incident to every original vertex in the two clusters. A triangle
contributes once per such incidence, even after deletion. Add the
weighted sum of squared scalar differences from those vertices to the
retained scalar. A weight of zero ignores this attribute. If positions
scale by k, scale the weight by k² to preserve the balance.

The reference measures each distance directly with a cross product and
its squared length. It never merges quadric coefficients. Break ties in
the computed cost by removed ID, then retained ID, both in original
numbering. A floating-point GPU implementation needs explicit error
tests for nearly tied costs. Use a local origin for GPU evaluation to avoid
subtracting large world-space terms. Exact agreement under translation
is a control for the CPU fixture.

Check the face target first. All legal edits in this policy remove two
faces, so a result one below the target is allowed. If more work is
needed, check the edit limit before searching again. Only a complete
search can report that constraints prevent further edits.

The [tests](../tests/flat_decimate.rs) include an octahedron simplified
from eight faces to four against a target of five. Its last four faces
cannot be reduced without losing the simplicial surface. A folded strip
has separate material and UV tests, including a seam where only one end
of each edge disagrees. Other cases isolate the effects of pins, scalar
weight, translation, face reversal and the work limit.

## Design checks

[Garland and Heckbert](https://graphics.stanford.edu/courses/cs348a-04-winter/Papers/garland-heckbert.pdf#page=4)
add the original plane quadrics when two clusters merge. Counting an
incidence for each member lets the direct evaluation check the same sum.
[CGAL’s normal filter](https://doc.cgal.org/6.2/Surface_mesh_simplification/classCGAL_1_1Surface__mesh__simplification_1_1Bounded__normal__change__filter.html)
describes a 90-degree limit. Here the test rejects equality too, including
a right-angle turn with positive area.
[meshoptimizer](https://meshoptimizer.org/#simplification) lets applications
protect individual seams separately from soft attribute costs. Keep these
controls separate when trying a less restrictive seam policy.

## Scoring endpoints in WESL

The [endpoint module](../shaders/workgroup/endpoint.wesl) has no bindings
or barriers. Its functions operate on values in one lane. Build one
80-byte `Cluster` per original vertex. Store these alongside the topology
and move them with the [dense vertex rows](collapse.md#dense-rows-and-long-lived-identity).
Use only clusters returned by the module.

```wesl
import mopmesh::workgroup::endpoint::{
    endpoint, add_incident_face, valid_cluster, endpoint_cost, merge_endpoints,
    preserves_orientation,
};

var q = endpoint(position, scalar);
// Repeat for each original triangle incident to this vertex.
q = add_incident_face(q, other_b, other_c);
// Check valid_cluster(q) before considering this mesh.
// Use preserves_orientation on every surviving changed triangle.
let score = endpoint_cost(keep, remove, weight);
// Rank only valid scores. Merge a winning pair of distinct clusters.
if score.valid && accepted {
    let combined = merge_endpoints(keep, remove);
    // Store combined at the survivor.
}
```

A cluster stores the retained sample, two counts, two scalar moments
and an upper triangular factor R. A plane contributes a row (n, 0),
where n is a unit normal. For a displacement d from the stored position,
the geometric error is the squared length of R (d, 1). Append a row
using up to three [Givens rotations](https://www.cs.cmu.edu/~kaess/pub/Dellaert17fnt.pdf#page=70).
Each rotation preserves the sum of squares of the two rows it mixes. Only the last coefficient of the fourth row
can remain, so accumulate its square as a constant. This representation
keeps every term of the final cost nonnegative.

When merging, re-express the removed rows at the retained position by
adding each row's directional dot product with the displacement to its
last entry. Append those rows to the retained factor. Combine scalar
means and sums of squared deviations using the [pairwise update](https://www.osti.gov/servlets/purl/1427275#page=6),
measuring the mean relative to the retained scalar. The weight applies
at query time. Rejected bids need only two evaluations.

### Limits and tests

- The absolute value of each position component and scalar must be at
  most 2³⁰. Each cluster admits 65,536 original vertices and 65,536
  original plane contributions, counting one per vertex-face incidence.
  The nonnegative scalar weight is at most 2²⁰. An invalid construction or merge returns a zero cluster.
  On refusal `endpoint_cost` returns the largest finite f32 and clears
  `valid`. Check this flag before ranking.
- Input planes and both sides of `preserves_orientation` must pass
  the [same scale and altitude tests as curvature](curvature.md#numerical-limits-and-failures).
  A failed input plane invalidates the cluster. A failed proposed face
  vetoes the placement. The [orientation test](uniform_remeshing.md#select-one-edit-in-wesl)
  also vetoes near-perpendicular turns within its rounding margin.
  The dot product and the costs are approximate.
  Close calls can differ across adapters or with a change of merge order.
- The displacement calculation explicitly flushes subnormal differences.
  When the shader used a plain subtraction, the translated scalar tests
  on Metal lost precision after merges. The explicit exponent check
  keeps small offsets separate from large world coordinates there.
  Use locally scaled data when possible. Do not depend on preservation
  of subnormals or portable bitwise results.

```sh
cargo test --locked --release --test flat_decimate -- --include-ignored --nocapture
niffer test flat_endpoint
```

The [shader test](../tests/shaders/flat_endpoint.wesl) replays merge
sequences and evaluates every ordered pair of distinct survivors, even
nonedges, at three weights. The [CPU comparison](../tests/flat_decimate.rs)
checks the same costs before and after merging. It covers 102 snapshots
with 109,476 directed scores, including translations, different
scales and long sequences chosen just to stress the arithmetic. On the
M1 Max, maximum relative error was under 6 × 10⁻⁷ for costs above
10⁻⁵ times the squared coordinate span used by the test. The test uses
a separate absolute tolerance near zero. These are observations on small
fixtures. The [shader cases](../tests/niffer/flat_endpoint.test.wesl) also
check a balanced merge at both count limits with large scalar and
position offsets, and 4,096 consecutive plane additions. Neither test
establishes a general error bound.

## Use the Rust pass

See the [short version in the README](../README.md#simplify-a-surface)
or run the [road example](../examples/simplify_surface.rs).

```sh
cargo run --locked --release --example simplify_surface
```

Specify a target per mesh or use one for the whole batch. The maximum
edit count bounds work on **each** mesh. The default takes one best
edge per mesh per round. Use `.concurrent()` for all compatible winners
within both budgets. Both modes follow the same protection, scoring,
placement and compaction rules.

```rust
use mopmesh::workgroup::gpu::Simplification;

// Two meshes, different targets, at most 32 collapses on each.
let source = gpu.positions(&points)?;
let options = Simplification::per_mesh(&[80, 50], 32)
    .lock(&pins)
    .faces(&corners)
    .scalar_weight(0.125);
let pass = gpu.simplify(&source, options)?;
let normals = pass.output().vertex_normals(pass.positions())?;

source.mark_written(&mut encoder);
pass.encode(&mut encoder);
normals.encode(&mut encoder);
```

- The `points` buffer holds four f32 values per vertex slot. Supply
  positions in xyz and an optional scalar in w. All components must be
  finite and at most 2³⁰ in magnitude. Use zero for an unused scalar.
  Weights range from zero to 2²⁰. Pin masks are one u32 per vertex slot.
- For `corners` upload one [`SimplificationFace`](../src/workgroup/simplify.rs)
  per face slot using `to_words()`. Give each row three UV pairs, a material
  and a tag. Omitting the buffer uses zero UVs, material zero and
  mesh-local input face IDs. Omitting the pins leaves automatic
  protection in force. Include padding up to the specified capacities.
- Use the [report](../src/workgroup/simplify.rs) for this execution.
  `Reached`, `Constrained` and `Budget` publish usable geometry.
  `BadInput`, `Resource`, `Stale` and `Exhausted` invalidate the output
  position field. Discard **all** output rows for that mesh, including
  topology. A later operation using position stamps will refuse those
  positions. A topology-only shader needs an explicit success check.
  Bind `pass.reports()` as an array of `simplify::SimplificationReport`.
  Call `simplification_matches(d, p, r)` with the live output descriptor,
  output position stamp and simplification report for that mesh.
- The output batch has the source allocation layout. Its live counts
  and revisions are on the device. `vertex_origins()` and `faces()`
  map live rows back to the input IDs and face tags. Use `history()`
  for the ordered contractions. These mappings describe the published
  output and cease to be current after further edits.
- Reuse the pass to simplify the current source again. After a source
  topology change, update position, pin and corner rows and republish
  the positions. Raw masks and face rows carry no stamps. The pass
  checks the position stamp, copies the topology, validates the copy
  with simplicial rules and gives it a fresh output revision. The copy
  prevents replay from applying old attributes to compacted rows. Versions
  of the destination increase across runs. Create a new pass on exhaustion.
- The [Rust pass](../src/workgroup/gpu/simplify.rs) shares the batch's
  claim scratch in queue order. It owns a second topology buffer, 96
  state bytes, 16 history bytes, 16 position bytes and four origin bytes
  per vertex slot, 32 bytes per face slot, and per-mesh requests and
  reports, including validation and output position stamps. Absent
  pins need four zero bytes per vertex slot. Absent faces use one dummy
  32-byte input row. Concurrent
  selection additionally reserves 3V + 8E + 2F words per mesh from the
  capacities capped at supported live counts. The original
  [timing study](simplification_comparison.md) excludes the topology
  copy, validation and output pass.

The [Open3D decimation API](https://www.open3d.org/docs/latest/python_api/open3d.geometry.TriangleMesh.html#open3d.geometry.TriangleMesh.simplify_quadric_decimation)
also accepts a triangle target that can remain unmet. Here an application
can distinguish an exhausted edit budget from a constraint stop before
deciding whether more work would help. [CGAL's policy guide](https://doc.cgal.org/latest/Surface_mesh_simplification/index.html)
distinguishes the local edit cost from accumulated surface error. The
Rust report gives the achieved count. A future distance tolerance would
need independent checks on the changed geometry.

The [Rust consumer tests](../tests/support/simplify.rs) check both modes,
including stale input, repeated runs with new data, empty batches, an
invalid mesh beside valid ones, limited work, revision exhaustion and
normals in the same submission. A [downstream shader](../examples/shaders/workgroup_simplification.wesl)
checks the live counts before and after normals refresh. A second
simplification can consume the first result in the same submission.
In a batch with 65,537 isolated vertices in one mesh and unpublished
positions in another, only the valid neighbor proceeds through both stages.

The tilted planar case illustrates a
tie near zero. On the M1 Max, the move from 8 to 0 scored about 3 × 10⁻¹⁵
and the move from 8 to 1 scored zero. Both were zero in the f64 reference.
The GPU chooses by the actual f32 score before comparing IDs. Tests
check all offers, the winning key and the surviving seam. The weighted
fixture separates these scores and checks the exact contraction sequence.

## Use the WESL simplifier

Import [`mopmesh::workgroup::simplify`](../shaders/workgroup/simplify.wesl).
The library declares no bindings. The [application shader](../tests/shaders/flat_greedy.wesl)
shows entry points for initialization, diagnostics and edits.
Its optional `mark_contour` pass sets pins directly from the terrain's
coordinates and chooses a budget. The CPU tests independently compute
the expected survivors. A shader can create a request like this in one
lane of a preparation dispatch.

```wesl
let request = simplification(d.face_count / 2u, 12u, 0.0, d.revision);
jobs[m] = request; // for simplify_one
// For simplify_batch use the following assignment instead.
// jobs[m] = concurrent(request, base, simplification_words(d), INVALID);
```

1. Start with a checked layout and a fresh simplicial validation report
   for this topology. Provide one `Job` per mesh. Arguments to
   `simplification` are the face target, edit limit, scalar weight and
   current revision. For concurrent edits allocate disjoint ranges of
   temporary words. `INVALID` as a cap admits all compatible winners.
2. Call `start_simplification` once per workgroup. Bind positions as
   `vec4f` with the scalar in `w`, and a separate `u32` pin mask.
   Nonzero pins stay fixed. In each `Face` supply three UVs in triangle
   order, a material and an application tag. Use zero for unused
   attributes. Initialize tags to mesh-local face IDs to track survivors.
   Reserve a `Vertex` and a `vec4u` history entry per vertex slot.
3. Dispatch `simplify_one` or `simplify_batch` once per round on the
   same mesh, faces, vertices and jobs. Use the same claims and history
   across rounds. Pass the bound history length in rows to initialization.
   Keep all bindings disjoint across meshes. Do not edit the inputs during
   the run. At most `limit` rounds suffice. Each active round makes
   progress or finishes the job.
4. Consume `job.faces`, `job.steps` and `job.revision` after the final
   dispatch. `simplified(job)` accepts `REACHED` (at or below the target),
   `CONSTRAINED` (no legal edit) and `BUDGET` (out of edits). `ACTIVE`
   needs another round. `BAD_INPUT`, `RESOURCE` and `STALE` signal failure.
   Claims and temporary storage are checked in active rounds. A zero
   concurrent cap fails on the first active round. Earlier rounds may
   already have committed on failure.
5. A live vertex's `q.sample` contains its position and scalar.
   `original` identifies its input vertex. Read faces and vertex states
   at the current descriptor bases plus local IDs. The first `steps`
   history rows at the vertex base give removed ID, retained ID, f32
   cost bits and revision per edit, in order. Before another run, build
   new position and pin arrays for the current rows and a fresh request.
   Reinitializing the same completed job returns `STALE` even if its
   revision matches. Progress counters survive the refusal.
   A new request asserts that the input rows have
   been refreshed. The library cannot infer this from the buffers.
   An active job at revision `u32::MAX` stops with `STALE` before the
   next edit to prevent wraparound. Earlier edits remain committed.

For a custom vertex field, gather the surviving values by original ID.
This works for unchanged endpoint samples, like the original vertex
attributes reused in [meshoptimizer](https://meshoptimizer.org/#simplification).
For a field that combines removed samples, replay the history in order.
For example, add the removed cluster's mass to the retained cluster
before gathering by surviving ID. The [CGAL visitor](https://doc.cgal.org/latest/Surface_mesh_simplification/index.html)
observes individual edits through callbacks. Here the history allows
that work in a later GPU pass without a host decision per edit.

## One GPU winner per mesh

The [WESL control](../tests/shaders/flat_greedy.wesl) is a test consumer.
It uses one workgroup per mesh and eight storage bindings. Its
[Rust driver](../tests/support/greedy.rs) submits strict validation,
initialization, an optional diagnostic pass, bounded edit rounds and
final validation together. Each round is one ordered dispatch. The
host encodes enough dispatches for the longest job. Completed meshes
skip later rounds. There is no readback between edits.

1. Initialize a cluster, original ID, pin and seam flags and a UV pair
   per live vertex. Use [split offers](../shaders/workgroup/split.wesl)
   for the two sides of a seam. Each face carries its material, original
   ID and three UVs. Only vertices away from seams supply replacement UVs.
2. Each lane considers both directions of a share of the edges. Reuse
   the [link check](collapse.md#eligibility) and
   [collapse wedges](../shaders/workgroup/policy.wesl) to inspect surviving
   triangles. For each allowed direction, compute the cost without
   changing either cluster.
3. Use Nibe minima to select the smallest nonnegative f32 cost by its
   bits, then the lowest pair of original IDs at that cost, then the
   corresponding packed edge and direction. A pair of 16-bit IDs fits
   because the initial mesh is limited to 65,536 vertices. It also
   admits at most 21,845 faces so all incidences fit in one cluster.
4. [Plan the edit](collapse.md#committing-one-contraction-per-mesh),
   gather UVs and materials in old corner order, apply the topology
   change, merge the clusters and move surviving rows. Publish the new
   revision once all transfers are complete. Keep an edit log by
   original ID. The application owns the mesh and its associated buffers
   throughout this schedule.

The test binds one scratch word per lane, 20 input bytes, 96 bytes of
cluster and identity state and 16 log bytes per vertex slot, 32 bytes
per face slot and 48 job bytes per mesh, in addition to topology and
validation. The diagnostics use a separate 16 bytes per edge slot.
A bad input, stale revision or missing resource refuses a job.
Ignore temporary state on refusal. Edits published in previous rounds
remain committed.

```sh
cargo test --locked --release --test flat_decimate greedy_winners -- --ignored --nocapture
```

On the M1 Max, 1, 3 and 64 lanes each agreed with the reference on
1,008 directed offers from the initial meshes and the same 60 edits.
The comparison checks the edit log, costs, stopping reasons, surviving
IDs, positions, cluster membership and plane counts, scalar values,
materials and corner UVs. The batch
includes an odd target, exact planar ties, material and UV seams,
pins, work limits, a bad plane, a bad UV, a negative weight, a stale
revision and a short history binding. A separate run with insufficient
workgroup scratch made no edits. Shortening the scratch allocation for
only the second round preserved all ten first-round edits. Restoring
scratch in later dispatches did not restart those jobs.

## Concurrent edits in one workgroup

```sh
cargo test --locked --release --test flat_decimate simultaneous_winners -- --ignored --nocapture
```

The same [test shader](../tests/shaders/flat_greedy.wesl) has a
`step_batch` entry point. Give each mesh a disjoint temporary segment
of 3V + 8E + 2F words using the initial counts of vertices, edges and
faces. It contains the [sort](../shaders/workgroup/order.wesl), one
word per edge for directions and ranks, and the existing
[compaction maps](../shaders/workgroup/contract.wesl).

- Each edge offers its cheaper admissible direction. Sort by the same
  pair of keys as the control. A vertex grants its claim to the earliest
  bid covering it. Winners must own the removed vertex and every one of
  its neighbors. All bids participate, so even a losing bid can block
  a more expensive one. This produces a conflict-free subset in a single
  round. It need not be maximal.
- The cheapest legal bid always wins. A tiled Nibe scan ranks winners
  in increasing cost order. Take the prefix that fits the per-round
  cap, remaining edit limit and half the excess faces rounded up.
  Verify the number of deleted vertices, edges and faces before changing
  any live data. Each winner must delete exactly one, three and two.
- The winners have disjoint closed neighborhoods of removed vertices.
  No winner changes another's removed fan or replaces one of its
  neighbors. A kept vertex cannot be adjacent to any other removed
  vertex. The [link checks](collapse.md#eligibility) therefore remain
  valid during serial replay. Gather corner data before merging the
  endpoint clusters, then move the surviving rows and publish once.
  All edits in one round carry the same new revision.

The [reference](../tests/support/decimate.rs) computes the footprints
from triangles. It rechecks every accepted edit for legality and cost
in both forward and reverse order. Both orders must leave identical
representatives and faces. The one-winner variant must reproduce
greedy selection even when row compaction changes dense IDs.

The simultaneous test adds three copies of a four-component surface,
including an odd target with room for only one edit and a work limit
of three edits. Each component has its own material and each vertex
has a distinct scalar and UV. The test guards each temporary segment
and checks both a zero cap and an allocation one word short on active
jobs. The M1 Max run checked 1,296 directed offers on the
initial meshes. The totals below count successful rounds summed over
meshes. Each bid count includes the surviving orientations of eligible
edges across those rounds. Winners include those deferred by a cap.

| Per-round cap | Bids | Winners | Edits | Successful rounds | Widest round |
|---|---:|---:|---:|---:|---:|
| 1 | 1,886 | 126 | 72 | 72 | 1 |
| 2 | 1,234 | 86 | 72 | 49 | 2 |
| All winners | 1,126 | 76 | 72 | 45 | 4 |

These counts establish progress on the fixtures. They do not measure
GPU time or approximation error. In particular, a relatively costly
local winner in another region can outrank a cheap bid that lost a
claim. Compare the resulting surfaces at matched face counts.

## Matched face counts

The [Metal measurements](simplification_comparison.md) compare greedy,
caps of one and two, and all compatible edits at three face budgets on
each of two surfaces. The parallel variant can reduce time at the cost
of a larger local error. Compare both directions of surface distance
and measure scalar error separately.

## Next comparisons

[CGAL](https://doc.cgal.org/latest/Surface_mesh_simplification/index.html)
uses a priority queue and can filter proposed placements on demand.
The control here rescans every edge each round. Measure those rescans
before adding a cache. A [GPU study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8341488/)
limits each independent region to one edit at a time. [Papageorgiou and Platis](https://users.uop.gr/~nplatis/files/PapageorgiouPlatisGPU.pdf#page=6)
vary the share of independent regions admitted per iteration. If costly
local winners hurt quality here, compare a fraction of winners with
a fixed cap and with a cutoff on the rank among all bids. Retain the
matched face counts and
independent shape and attribute errors. A low plane cost alone gives
no surface error bound.
