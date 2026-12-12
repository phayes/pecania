# Workgroup API and next steps

Updated 12 December 2026. The current [Rust and WESL API](../README.md)
uses `mopmesh::workgroup`. Rust enables `workgroup-gpu` by default.
The original runtime is available with `patch-gpu`. The
[roadmap](../ROADMAP.md#refactor-phases) tracks completion and the
[implementation notes](#1-let-another-crate-own-a-batch) below record
the decisions since [Gate A](workgroup_gate_a.md).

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

## Proposed next stages

### Independent workgroup tests

The [workgroup harness](../src/workgroup/harness.rs) uses shared
[device fixtures](../src/test_support.rs) and [compute helpers](../src/compute.rs).
Only the cross-tier benchmark and its baseline check need both runtimes.
Since Cargo can [skip a target when a feature is absent](https://doc.rust-lang.org/cargo/reference/cargo-targets.html#the-required-features-field),
the [verification driver](../tools/check.py) compares actual test lists
across feature combinations. It also exports WGSL using only `workgroup-gpu`.

Run `cargo test --release --lib workgroup::harness::` for the host checks.
On a machine with a GPU, include the device checks with

```sh
cargo test --release --lib workgroup::harness:: -- --include-ignored --skip _benchmark --skip flat_export_wgsl
```

The [complete GPU suite](../README.md#development-and-references)
executes the standalone workgroup harness and the combined build and checks
the exact set of manual exclusions.

### Phase 4.0 experiment

The [two-patch experiment](device_pair.md) proved a seam split and a
bounded retry for one pair. The next question is whether a local edit
can keep **all** copies consistent when a third patch shares a vertex.
Keep this work in examples until the ownership rules survive these tests.

### A. Establish an independent reference for three patches

Run the [CPU reference](../examples/patch_junction/main.rs) with
`cargo run --release --no-default-features --example patch_junction`.
The [fixture](../examples/patch_junction/surface.rs) partitions 72
triangles into three or four regions. Two adjacent tiles share a column
of vertices but have disjoint junctions. Each patch gets its own row
order, corner rotations and spare capacities.

Each patch includes all triangles touching a vertex of an owned face.
The [reference](../examples/patch_junction/reference.rs) works in the
opposite direction. Each vertex collects its incident face owners.
A triangle must appear on the union of its three corner sets. Its edges
and vertices must appear wherever the triangle does. The lowest incident
face owner owns each edge and vertex. A global edge with just one face
is a physical boundary. A local edge with one face can also be a ribbon cut.

This distinction between adjacency through a side and through a corner
also appears in [p4est's ghost layers](https://p4est.github.io/api/p4est-latest/ghost.html)
and [PETSc's mesh adjacency rules](https://petsc.org/main/manualpages/DM/DMSetAdjacency/).
The [tests](../examples/patch_junction/tests.rs) pin both ends of the
rule. An edge near the center needs four copies even though just two
patches own its faces. A distant corner triangle needs only one copy.

After strict local validation, compare each live row to the reference
for its surface, kind and global ID. Independently rebuild the surface
from owner faces and check orientation, attributes and complete owner
fans. The small dense fixtures use one bit per patch and fewer than
2²¹ IDs per kind. The reference knows the intended attributes, so it
can detect even a wrong label shared by all copies.

### B. Validate a snapshot without editing it

Run `cargo test --release --example patch_junction -- --include-ignored`
on a GPU. The [driver](../examples/patch_junction/gpu.rs) records three
ordered passes. Strict local validation runs one group per patch.
The [surface check](../examples/shaders/patch_junction.wesl) rejects
a local failure before following any connectivity. Otherwise, one group
per surface checks every live row against the expected global table.
An independent reader samples a vertex only on success.

One bit per patch records where each global ID appeared. An atomic OR
detects duplicates. Two [storage barriers](https://www.w3.org/TR/WGSL/#storagebarrier-builtin)
separate clearing, recording and comparing the masks inside a single
group. Exact face membership and orientation, edge IDs and endpoints
prove complete neighborhoods against this trusted input. The experiment
requires an immutable dense layout and 48 bytes of reference data plus
four bytes of scratch per global element.

Nibe reduces fault bits by OR and the first location by minimum. Like
[MPI MINLOC](https://www.mpi-forum.org/docs/mpi-2.2/mpi22-report.pdf#page=192),
the key orders ties explicitly. It packs check, kind, global ID and patch
into 4, 2, 21 and 5 bits. The [Metal tests](../examples/patch_junction/gpu_tests.rs)
compare 155 valid and damaged surfaces at 1, 3, 64, 128 and 256 lanes.
Additional tests change local numbering, place simultaneous failures on
four copies and change only one descriptor revision in a six-patch
surface. Valid neighbors remain readable. Missing local validation or
insufficient reduction scratch disables the reader.

### C. Publish a contested edit across three patches

The [junction example](../examples/patch_junction/main.rs) now submits
two competing requests and a third at a disjoint junction. Its
[edit passes](../examples/shaders/patch_junction_edit.wesl) implement a
bounded experiment with three stable slots per surface, 30-bit priorities
and an exact midpoint on an interior feature edge. Every copy must have
both incident faces. The owner count alone cannot tell us where to bid.

1. Reject invalid inputs, stale requests and unsupported edges. Check
   capacity on every participating patch before reserving anything.
   Report a separate patch mask for each missing resource.
2. Bid for every copy using atomic maximum. Higher priority wins, then
   lower slot. After the dispatch, require every claim and assign
   disjoint global IDs in slot order.
3. Predict the new global table by splitting oriented triangles in
   global ID space. Separately apply the workgroup split to each
   participating patch in a full trial copy. Retain the old IDs next
   to the lower global endpoint. Children inherit the parent's copies,
   including any overlap beyond the new minimum. Refresh revisions
   even on untouched patches of a changed surface.
4. Repeat strict local and global validation. One record selects the
   complete surface. A later reader checks the revision of every
   visible row. The [CPU reconstruction](../examples/patch_junction/split.rs)
   operates directly on indexed triangles and checks that the retained
   copies still cover the required one-ring.

The [tests](../examples/patch_junction/edit_tests.rs) cover changed local
numbering, priority ties, exhausted storage on a third copy, two winners
and an invalid neighboring surface. One further case has two disjoint
two-patch offers and a third spanning all four. When the spanning bid
ranks second, it loses on one side and blocks the lowest bid on the
other. The maximum eligible bid always wins. The round can leave some
independent work for later.

The [priority update literature](https://people.cs.georgetown.edu/~jfineman/papers/pupdate.pdf#page=8)
explains this progress guarantee. [Dynamic Mesh Processing on the GPU](https://escholarship.org/content/qt1sm051d2/qt1sm051d2.pdf#page=13)
uses neighbor locks and reschedules failed attempts. Keep the ordered
passes for reproducibility in this experiment. Measure lost opportunities,
copy volume and dispatch cost before choosing a general scheduler.

### D. Exercise failure, growth and reuse

The [prepared round](../examples/patch_junction/gpu/edit.rs) selects
the original only after validation. Before overwriting trial storage,
it clears the previous validation result. A trial reader requires a
published decision, the correct revision and a fresh successful check.
The [interruption tests](../examples/patch_junction/gpu/edit/recovery.rs)
observe the original both after one patch changes and after the whole
trial passes validation with publication suppressed. A subsequent idle
attempt reuses the same allocations and exposes no previous edit.

The two-copy pattern also appears in [Linux latch sequence counters](https://docs.kernel.org/locking/seqlock.html#latch-sequence-counters).
Here the synchronization contract is ordered dispatches on one queue.
Every reader must finish before the next attempt reuses the storage.
These tests make no claim about simultaneous readers and writers.

The tests exhaust each resource on each participant in turn. A wrong
midpoint on one copy or all copies, or a corrupt endpoint in a newly
allocated edge, discards both winners of that surface. The original
stays byte-for-byte intact and its valid neighbor still publishes.
The reader rejects a replayed decision on a failed trial even when
the trial revision matches, and reserves the last u32 value for INVALID.

The [growth path](../examples/patch_junction/gpu/edit/growth.rs)
preallocates a nonshrinking destination. The GPU copies the visible
topology, attributes and reference table for each surface. It retries
only requests refused for capacity on an unchanged surface. A failed
postcondition gets no retry. If a disjoint request already advanced
the revision, the application must issue a fresh request. The GPU
rechecks all capacities and a second refusal ends the operation.

[Kokkos's fixed-capacity map](https://kokkos.org/kokkos-core-wiki/API/containers/Unordered-Map.html)
also makes insertion failure explicit. Here a per-patch resource mask
distinguishes capacity from contention. The larger allocation is chosen
before submission, so there is no host decision between attempts. The
two attempts share pipelines and keep separate buffers. The full batch
is relocated even when only one patch is short. This bounds the work
and can cost considerably more memory than an ordinary round.

The [growth tests](../examples/patch_junction/edit_tests.rs) compare
all 21 single-resource shortages at three- and four-way junctions with
a run that had sufficient capacity from the start. They also mix
unchanged, published, stale, invalid and twice-refused surfaces in one
submission. A separate test prevents capacity retry after rollback.

### E. Measure the cost before defining the device API

Use independent seams, a heavily contested junction, a mostly idle
batch and a high-valence vertex. Compare a full scan of requests with a
queue of deferred requests. Record successful edits per round, retries,
the longest wait, dispatch count, temporary bytes, GPU timestamps and
host time to prepare and submit. Separate validation and copying from
the edit itself. Compare against one workgroup on the unpartitioned
mesh at sizes where both fit. At larger sizes compare the schedulers
on identical partitions and use the existing patch runtime for
overlapping operations such as queries and flips. Verify the final
surface in every variant.

For a proposed first decision rule, retain the simpler full scan
unless the queue reduces median end-to-end time by at least 10% on
the sparse workload in three independent runs, with at most a 5%
regression on busy workloads. Require exact agreement on accepted
edits, bounded retries and no starvation in the fixed request set.
Record variation and peak storage before accepting a speedup.

Decide which ownership data, allocation policy and scheduling strategy
earn their cost. Keep the simple path if coordination loses. If full
trial copies dominate, test copying only affected patches under the same
failure checks before exposing buffer layouts. Record the decision and
remaining limitations for [Phase 4.0](refactor_plan.md#phase-4-the-device-tier-on-the-kernel).

### F. Turn the evidence into an API

Only after the experiment, try a separate Rust consumer that prepares
resources once, records edits and queries on its own encoder and reads
results on the GPU. Reuse the workgroup conventions for planning,
borrowing buffers, reporting shortfalls and retaining pipelines.
Keep scheduling policy private until a second workload needs it.

Then test real partitioning, ribbon maintenance and slicing. Compare
queries and flips with the existing patch suite. Give cross-patch
splits and insertions their own reference cases. Keep the patch
runtime available until those checks pass. GPU construction with
validation and no required readback is a separate milestone.

### Portability in parallel

As soon as a second physical backend is available, run the
[verification suites](../README.md#development-and-references) and
the workgroup benchmark on it. Record the adapter, driver, lane counts,
limits and shader compiler revision. Repeat the contention and recovery
cases before drawing performance conclusions. Keep software compilation
results separate from hardware timings. Publish advice on when to
switch tiers only after comparing both on the same workloads and at
least two physical GPUs.

## 1. Let another crate own a batch

Implemented in [`mopmesh::workgroup`](../src/workgroup.rs), with
[public API tests](../tests/flat_batch.rs). `BatchPlan` sizes the
topology and scratch without allocating storage for unused vertices or
spare rows. The packer and validators are available outside tests.

Bring part of 3.4 forward. Give the workgroup tier an experimental
`mopmesh::workgroup` module alongside the existing patch API. Use indexed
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

The [default runtime](../src/workgroup/gpu.rs) provides storage and validation.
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

The [policy helpers](../shaders/workgroup/policy.wesl) cover 2.2 and 2.3 for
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

[Fixed-cost reservation](../shaders/workgroup/growth.wesl) and its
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

[Projected predicates](../shaders/workgroup/grid.wesl) cover local placement
and Delaunay tests for integer coordinates within the signed difference
limit. [An i128 oracle](../tests/flat_grid.rs) checks 4,144 cases on
Metal. Rotating a square through four vertex numberings and rerunning
the flip pass keeps the same geometric diagonal.

[Growth between dispatches](../src/workgroup/gpu/growth.rs) copies old
capacity ranges, live GPU counts and revisions to a larger layout.
[Integration tests](../tests/flat_gpu.rs) cover a shifted descriptor table,
padded attribute bases and a producer in the same command buffer.

[Segment recovery](segment_recovery.md) covers a protected breakline
between existing vertices of a planar triangulation. Include a bounded
recovery pass before refinement and preserve the recovered label.

[Dirty face lists](../shaders/workgroup/dirty.wesl) track edits and changes
to a vertex's position using the shared fan walk. Their [tests](../tests/niffer/flat_dirty.test.wesl)
compare affected faces to a full rebuild and cover retries and reset.

[Height errors](../shaders/workgroup/height.wesl) use exact barycentric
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

## Reproducing earlier measurements

The 12 December rebase kept the source of each measured revision intact.
The new commits also include the project status notice in the README.
Use the right column for a checkout on the history of `master`.
The original IDs are useful when reading archived benchmark output.
These revisions predate the public rename and use `shaders/flat/`.

| Original commit | Rebased commit |
| --- | --- |
| `ae29ea1` | `6324ea8` |
| `aa9d309` | `f6e3a3b` |
| `b64de57` | `749d9fe` |
| `ebabf28` | `02de2f1` |
| `b162981` | `47b749f` |
| `d2bdf35` | `4e109d4` |
| `5d39509` | `1d166b1` |
| `2b40cd3` | `1100d16` |
| `aefdb14` | `2989e85` |
| `f8fd1b5` | `2555926` |
