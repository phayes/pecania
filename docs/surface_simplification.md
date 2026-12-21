# General 3D simplification

## Scoring endpoints in WESL

The [endpoint module](../shaders/simplification/endpoint.wesl) has no bindings
or barriers. Its functions operate on values in one lane. Build one
80-byte `Cluster` per original vertex. Store these alongside the topology
and move them with the [dense vertex rows](collapse.md#dense-rows-and-long-lived-identity).
Use only clusters returned by the module.

```wesl
import pecania::simplification::endpoint::{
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

## Use the WESL simplifier

Import [`pecania::simplification::simplify`](../shaders/simplification/simplify.wesl).
The library declares no bindings. The [application shader](../tests/shaders/flat_greedy.wesl)
shows entry points for initialization, diagnostics and edits.
Its optional `mark_contour` pass sets pins directly from the terrain's
coordinates and chooses a budget. A shader can create a request like this in one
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
3. Dispatch `kernels::simplification::one` or `batch` once per round on the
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
It uses one workgroup per mesh and eight storage bindings. Submit strict validation,
initialization, an optional diagnostic pass, bounded edit rounds and
final validation together. Each round is one ordered dispatch. The
host encodes enough dispatches for the longest job. Completed meshes
skip later rounds. There is no readback between edits.

1. Initialize a cluster, original ID, pin and seam flags and a UV pair
   per live vertex. Use [split offers](../shaders/edit/split.wesl)
   for the two sides of a seam. Each face carries its material, original
   ID and three UVs. Only vertices away from seams supply replacement UVs.
2. Each lane considers both directions of a share of the edges. Reuse
   the [link check](collapse.md#eligibility) and
   [collapse wedges](../shaders/edit/policy.wesl) to inspect surviving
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

## Concurrent edits in one workgroup

The same [test shader](../tests/shaders/flat_greedy.wesl) has a
`step_batch` entry point. Give each mesh a disjoint temporary segment
of 3V + 8E + 2F words using the initial counts of vertices, edges and
faces. It contains the [sort](../shaders/edit/order.wesl), one
word per edge for directions and ranks, and the existing
[compaction maps](../shaders/edit/contract.wesl).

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

## Use the Rust pass

Specify a target per mesh or use one for the whole batch. The maximum
edit count bounds work on **each** mesh. The default takes one best
edge per mesh per round. Use `.concurrent()` for all compatible winners
within both budgets. Both modes follow the same protection, scoring,
placement and compaction rules.

```rust
use pecania::workgroup::gpu::Simplification;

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
  [timing study](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/simplification_comparison.md) excludes the topology
  copy, validation and output pass.

The [Open3D decimation API](https://www.open3d.org/docs/latest/python_api/open3d.geometry.TriangleMesh.html#open3d.geometry.TriangleMesh.simplify_quadric_decimation)
also accepts a triangle target that can remain unmet. Here an application
can distinguish an exhausted edit budget from a constraint stop before
deciding whether more work would help. [CGAL's policy guide](https://doc.cgal.org/latest/Surface_mesh_simplification/index.html)
distinguishes the local edit cost from accumulated surface error. The
Rust report gives the achieved count. A future distance tolerance would
need independent checks on the changed geometry.

See the [WESL regression tests](../tests/niffer/remeshing/adapt.test.wesl).
