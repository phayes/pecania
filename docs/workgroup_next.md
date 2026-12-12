# Workgroup tier after validation

Updated 12 December 2026. Order following [Gate A](workgroup_gate_a.md).
The numbered items in the [refactor plan](refactor_plan.md) still track
the larger goals. Keep the existing patch runtime working throughout.

## Recommended direction after the first device experiment

Keep **one writer workgroup per independently edited mesh**. One group
can select conflicting edits, reserve complete rows and publish the new
counts. For read-only face queries, distribute independent rows across
more groups on the same layout. The [measurements](face_queries.md)
show why this matters for a batch dominated by one large mesh. Keep the
direct path available for small, sparsely filled buffers.

Keep the public API focused on planning, preparing an operation, binding
resources and recording onto the caller's encoder. On the measured tiles,
[retaining pipelines](heightfield.md#pipeline-reuse) saved more wall
time than reducing the number of face evaluations. The [active list
policy](heightfield.md#refreshing-the-active-list) belongs in the
example for now. Sixteen rounds per list worked well on this device
because no tile can reactivate between two list refreshes. A scheduler
that admits new jobs during a phase has different requirements.

For Phase 4.0, first try **a shared vertex present in three patches**.
Give the copies different local row numbers. Issue competing edits on
two seams, exhaust space on just one replica and inject a stale label
on the third. Rebuild the global mesh independently after every round.
Require a single owner for each identity, complete owner neighborhoods
and agreement from every replica before publishing a new revision.
Keep the previous snapshot usable when the trial fails. Include two
unrelated regions so the test can detect needless serialization.
Measure temporary bytes and progress as well as elapsed time. The
[two-patch result](device_pair.md) alone cannot establish that general
protocol or justify retiring the existing runtime.

## 1. Let another crate own a batch

Implemented in [`mopmesh::flat`](../src/flat.rs), with
[public API tests](../tests/flat_batch.rs). `BatchPlan` sizes the
topology and scratch without allocating storage for unused vertices or
spare rows. The packer and validators are available outside tests.

Bring part of 3.4 forward. Give the workgroup tier an experimental
`mopmesh::flat` module alongside the existing patch API. Use indexed
triangles and a vertex count, so callers can keep their own positions,
including formats the library never sees. Reserve optional spare rows
by kind. Validate winding, boundaries, one fan and unique edges. Retain
the existing rule allowing isolated vertices and opposite-winding
triangle pairs. Keep the topology contract identical on CPU and GPU.
An [optional simplicial rule](../README.md#require-a-simplicial-surface)
rejects opposite-winding pairs after all mandatory checks pass.

- Plan the layout and check arithmetic before allocating the large packed
  buffer. Return the required words for topology, claims and edits and
  rows for each attribute domain. Validate actual application bindings
  including per-face corners. Support raw packed input with the same
  disjointness checks and topology diagnostics. Keep the validated words
  immutable on the CPU.
- Report the initial counts alongside the bases and capacities. Only bases
  and capacities are stable after an upload. An element ID belongs to
  one batch, mesh and kind. A flip preserves an edge slot, but changes
  the endpoints it denotes.
- Exercise this through an external integration test. Include inputs of
  different sizes, empty meshes, isolated vertices, spare capacity,
  short arrays, damaged descriptors and impossible size requests.
  Reuse the same packer in the existing GPU tests.

## 2. Prove the GPU boundary with a consumer

[Optional runtime](../src/flat/gpu.rs) implemented for storage and validation.
[Integration tests](../tests/flat_gpu.rs) exercise recordings over reusable
storage and direct bindings. The [consumer example](../examples/workgroup.rs)
meets the single-submission check below on Metal. Its failure tests cover
descriptor refusal, insufficient claims, invalid rows and a failed Nibe
reduction. The [shader](../examples/shaders/workgroup.wesl) uses eight
storage buffers including the application lock table.

Bring forward a narrow part of 3.1–3.3. Keep the host runtime opt-in for
this tier. Keep the WESL functions usable without its choices of bindings.
A prepared operation owns its pipeline and bind group. Recording an
operation takes a caller encoder and does no submission, readback or
per-dispatch allocation. Check binding sizes, device limits, workgroup
configuration and dispatch limits during setup. Allow storage buffers
to be reused by consecutive operations.

[Shared scratch](../README.md#share-scratch-between-ordered-batches)
is now opt-in. Reserve the largest claim binding and largest edit binding
independently. Ordinary uploads still get private buffers. The
[oneDNN scratchpad discussion](https://cdrdv2-public.intel.com/848105/onednn_developer-guide-reference_2025.1-768875-848105.pdf#page=63)
highlights the tradeoff between memory reuse and concurrent execution.
For GPU work, apply this distinction to the [queue timeline](https://www.w3.org/TR/webgpu/#timelines).
The [submission test](../tests/flat_gpu.rs) records the last writer first
and verifies an earlier result copied out before the overwrite. The CPU
can read that copy after both submissions finish.

The acceptance test uses one command encoder and one submission. Build
two meshes with distinct vertex bases. Bind positions and corner UVs
owned by the application. Compute summaries, apply a custom flip rule,
compute new summaries in a second output and consume both on the GPU.
Read back once at the end. Include one protected seam and one editable
diagonal. Check topology, unchanged protected values, transferred corners,
and detection of a stale summary.

- Keep refusal visible without trusting offsets in a refused descriptor.
  Use one slot per dispatched mesh. Initialize every attempted result,
  including rejection, and test after a successful run over dirty scratch.
  Keep the low-level flip functions' no-write contract. Reserve trusted
  space up front if the consumer already uses eight storage bindings.
- Keep the caller in charge of the descriptor revision. The example
  increments it once per batch that commits changes on that mesh.
  A summary captures the revision it read. Geometry caches also need a
  position revision from the application. Treat revision wrap as requiring
  cache invalidation. Avoid a CPU copy of current GPU counts.
- Validation runs once after import or untrusted writes. If a GPU producer
  is unverified, require a valid status before a consuming operation,
  including when both passes share an encoder. Exercise stale success,
  scratch exhaustion and bad topology separately.

## 3. Attributes and constraints before allocation

The [policy helpers](../shaders/flat/policy.wesl) cover 2.2 and 2.3 for
flips. The consumer checks both UV endpoints and explicit locks on both
faces, the diagonal and all four vertices. Shader tests exercise all nine
face rotations with nonzero bases. Future edits need the same protection
rules and their own transfer and inheritance policies.

Specify policies in terms of old and new local IDs. Build
on the flip delta. A locked edge cannot be removed, a protected vertex
cannot have its incident edges changed, and an attribute discontinuity
cannot silently disappear. In particular a corner UV can differ across
the two faces sharing a vertex. The earlier flip consumer test uses a value
that follows the vertex and cannot prove seam preservation. Test the
policy on discontinuous values and keep it in the consumer when the rule
depends on an application format.

## 4. Grow by one fixed-cost operation

[Fixed-cost reservation](../shaders/flat/growth.wesl) and its
[workgroup tests](../tests/niffer/flat_growth.test.wesl) implement the
first step below. The contract for the caller is

- Start with a checked descriptor and a snapshot of the live counts.
  Resolve conflicts first. Assign stable keys such as parent face IDs.
  Fill one scratch word per key with 1 for eligible, 0 otherwise.
  The caller owns this disjoint range, which may reuse edit storage.
  Do not reuse the output as input flags without rewriting every word.
- Supply the row cost per edit and remaining application room, measured
  in whole vertices, edges and faces. Include every array and corner
  stride. Limit complete records by the tightest additional resource.
  The kernel checks topology capacity independently.
- Use one reserving workgroup per mesh until publication. Call
  `reserve_growth` in uniform control flow. It runs Nibe's
  `allocate_ranges_ordered` on each consecutive tile, adds the previous
  tile totals and keeps only ranks below the tightest resource limit.
  Provide at least one ordinary scratch word per lane with zero-filled
  workgroup memory. A short range or any recorded scratch exhaustion
  refuses the plan. Ignore all output slots on refusal.
- On success, pass each non-`INVALID` rank to `growth_rows` to find its
  first new IDs. Pass `plan.admitted` to get the final counts. Reservation
  writes only scratch. The caller must initialize all admitted rows,
  commit all rewrites, synchronize storage and publish the new counts
  and revision once. No lane may abandon an admitted edit.

[Interior face insertion](../examples/insert.rs) now exercises 2.4 and the
first part of 2.5 on Metal. The CPU triangle model checks the admitted
parents and every transferred attribute, including a shuffled 648-face
grid at five lane counts. Recheck on another hardware backend. A
request identifies a face and a point strictly inside it in a declared
domain. A point on an edge belongs to the later split operation. Snapshot
the live counts once. Reject bad geometry and resolve conflicting requests
before allocating. Keep one request per face or supply a deterministic
tie-breaker for duplicates.

1. Count available winners across every required resource. One insertion
   needs one vertex, three edges, two additional faces and all associated
   attribute and provenance slots. Admit a prefix in increasing face ID.
   Scan selected flags in consecutive face-ID tiles using Nibe's ordered
   range allocation. Atomic append order must never determine admission.
2. Initialize new rows and attributes, then commit rewrites, repair VE
   and backlinks, and produce provenance and dirty marks. Synchronize
   storage before publishing counts and revision. New elements first
   participate in the next round.
3. Compare to an independent CPU model. Require identical admitted IDs
   under shuffled requests and different lane counts. Test room for zero,
   one and every winner. Exhaust each resource separately and prove that
   refusals leave existing data, counts and neighboring meshes intact.
   Both validators must accept every committed result.

[Edge subdivision](../examples/split.rs) uses the same transaction for
interior and boundary splits. One conservative selection round claims the
vertices and reports conflicts separately from capacity exhaustion.
[Tests](../examples/support/split_tests.rs) check retries and inheritance
of labels and chart-specific samples, including reverse boundary edges.

## 5. Refinement

[Projected predicates](../shaders/flat/grid.wesl) cover local placement
and Delaunay tests for integer coordinates within the signed difference
limit. [An i128 oracle](../tests/flat_grid.rs) checks 4,144 cases on
Metal. Rotating a square through four vertex numberings and rerunning
the flip pass keeps the same geometric diagonal.

[Growth between dispatches](../src/flat/gpu/growth.rs) copies old
capacity ranges, live GPU counts and revisions to a larger layout.
[Integration tests](../tests/flat_gpu.rs) cover a shifted descriptor table,
padded attribute bases and a producer in the same command buffer.

[Segment recovery](segment_recovery.md) covers a protected breakline
between existing vertices of a planar triangulation. Include a bounded
recovery pass before refinement and preserve the recovered label.

[Dirty face lists](../shaders/flat/dirty.wesl) track edits and changes
to a vertex's position using the shared fan walk. Their [tests](../tests/niffer/flat_dirty.test.wesl)
compare affected faces to a full rebuild and cover retries and reset.

[Height errors](../shaders/flat/height.wesl) use exact barycentric
weights, a signed 128-bit numerator and a positive 64-bit denominator.
Use the sample location to choose between inserting in a face and
splitting an edge. Reject conflicting elevations at a vertex.

The [adaptive heightfield](heightfield.md) now runs a full projected
refinement loop in one submission, including growth, convergence and
indirect dispatch. [CPU replay](../examples/support/heightfield_tests.rs)
checks the creation stencil and winner at each step. The [nested child
level](heightfield.md#nested-refinement) preserves parent faces in XY and
inherits constraints and materials.

## 6. Coarsening

[Parallel contractions](collapse.md#committing-many-contractions) check
the link condition, select disjoint edits, retire IDs and repair topology
within a workgroup. A [projected placement rule](collapse.md#a-placement-rule-for-heightfields)
protects features. The [bounded quadric cost](simplification.md) ranks
admissible candidates. A [GPU loop](../examples/simplify.rs) now
distinguishes convergence from an exhausted round budget. The
[quality check](simplification.md#measuring-the-actual-error) measures
the continuous height and scalar errors independently of ranking.

## 7. Device tier

The [first device experiment](device_pair.md) checks local meshes,
overlap, owner coverage and stale ribbon data. A seam split exercises
capacity failure and a partially staged edit. It uses the workgroup
split kernel in both copies, with a separate driver for ownership,
global IDs, failure handling and publication.
