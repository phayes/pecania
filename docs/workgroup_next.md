# Workgroup implementation notes and device experiments

Updated 12 December 2026. These notes record what was built and measured.
The [roadmap](../ROADMAP.md#what-id-like-to-do-next) tracks priorities.
See the [README](../README.md) for current Rust and WESL usage and the
[API design](api_design.md) for aspirational consumer examples.

- [Independent workgroup tests](#independent-workgroup-tests) run with
  the default `workgroup-gpu` runtime.
- [Phase 4.0](#phase-40-experiment) covers junctions, recovery and the
  measured costs of fixed partitions.
- [Phase 3.5](refactor_plan.md#phase-35-workgroup-algorithms-and-tools)
  starts after the G2 flip comparison and before general partitioning.
- [Implementation history](#1-let-another-crate-own-a-batch) starts with
  the public batch builder after [Gate A](workgroup_gate_a.md).
- [Earlier measurements](#reproducing-earlier-measurements) map benchmark
  revisions to the rebased history.

## What the measurements tell us

Keep **one writer workgroup per independently edited mesh**. One group
can resolve conflicts, reserve complete rows and publish the new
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

## Verification and device experiments

### Independent workgroup tests

The [workgroup harness](../src/workgroup/harness.rs) uses shared
[device fixtures](../src/test_support.rs) and [compute helpers](../src/compute.rs).
Only the cross-tier benchmarks and their checks need both runtimes.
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

The [two-patch experiment](device_pair.md) demonstrated a seam split and
a bounded retry. The junction experiment asks whether a local edit can
keep **all** copies consistent when more patches share a vertex. These
examples use fixed partitions. They expose no public device API.

| Stage | State |
|---|---|
| [A. CPU reference](#a-establish-an-independent-reference-for-three-patches) | Complete for three- and four-way junctions |
| [B. GPU validation](#b-validate-a-snapshot-without-editing-it) | Complete on Metal |
| [C. Contested publication](#c-publish-a-contested-edit-across-three-patches) | Complete on Metal for fixed request slots |
| [D. Recovery and growth](#d-exercise-failure-growth-and-reuse) | Complete on Metal through one bounded capacity retry |
| [E. Cost study](#e-measure-the-cost-before-defining-the-device-api) | Keep full scans and trial copies for these fixed fixtures on Metal |
| [F. Device API](#f-turn-the-evidence-into-an-api) | [Per-request results](#f1-report-only-published-splits), [published vertex lookup](#f2-resolve-the-published-midpoint) and [recovery](#f3-recover-from-a-capacity-refusal) tested on Metal |
| [G. Compare the two runtimes](#g-compare-the-two-runtimes) | Read-only face queries measured on Metal. Edit comparisons remain open. |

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

Run `cargo test --release --example patch_junction -- --include-ignored --skip _benchmark`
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

#### E1. One round on one or four patches

Keep the full trial copy for now. **Validation cost more than copying**
in all six [workloads](../examples/patch_junction/gpu/edit/bench/cases.rs).
The clearest benefit of partitioning was admitting two independent
splits in the same round. When every patch needed the whole fan,
partitioning increased both time and storage for the same result.

```sh
MOPMESH_BENCH=1 cargo test --release --locked --example patch_junction \
  gpu::edit::bench::junction_benchmark -- --exact --ignored --nocapture
```

Each pair below gives **one patch / four patches per mesh** for 64
surfaces. The unpartitioned control has one writer group per mesh.
Both sides use the same 11 dispatches, including global validation,
patch claims and publication. This isolates the effect of partitioning
within this protocol. A standalone workgroup split can skip those steps
and select multiple disjoint edits within a mesh.

| Requests | Splits | Lost bids | GPU µs | Wall µs |
|---|---:|---:|---:|---:|
| None | 0 / 0 | 0 / 0 | 1110 / 1361 | 1875 / 2040 |
| Three on every 16th grid | 4 / 4 | 8 / 8 | 1316 / 1659 | 2259 / 3167 |
| One per grid | 64 / 64 | 0 / 0 | 1332 / 1656 | 2316 / 2526 |
| Three competing per grid | 64 / 64 | 128 / 128 | 1330 / 1683 | 2039 / 2408 |
| Two independent seams | 64 / 128 | 64 / 0 | 1362 / 1592 | 2192 / 2375 |
| Three competing per 96-face fan | 64 / 64 | 128 / 128 | 1796 / 2806 | 3372 / 3672 |

Measured 12 December 2026 on M1 Max, Metal, 64 lanes. Each number
is the median of three process medians. The [benchmark](../examples/patch_junction/gpu/edit/bench.rs)
alternates order for six warmups and 24 samples, printing quartiles.
Wall time covers encoding, submission and waiting for completion with
no queries or readback. Host variation was large. The four-patch
contested case took 1885–2521 µs across run medians, including a median
387 µs to encode and submit. The host spent 84–107 ms creating pipelines
including test entry points. Its one-time upload and binding calls took
0.46–0.66 ms for this case, excluding deferred GPU work. CPU packing
and reconstruction are outside the measurements.
Check the timestamped path on fresh buffers and reconstruct the last
visible result after each series, including idle surfaces.

In that contested case, median GPU spans in µs were 492 for validation
and initial selection, 36 for clears and copies, 243 for bidding and
resolution, 46 for prediction, 152 for editing and refreshing tags,
451 for validation and 171 for publication and reading. As in
[Metal counter sampling](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers),
the [timing pass](../examples/patch_junction/gpu/edit/bench.rs) uses pass
boundaries. Three extra marker dispatches bracket the run and transfers,
two inside the total. Spans can overlap and include synchronization.
Use the [uninstrumented path](https://webgpufundamentals.org/webgpu/lessons/webgpu-timing.html)
for decisions about latency.

The edit and reader find their surface by scanning the ordered patch
ranges. Their timings include this fixture-specific lookup and should
not be extrapolated to larger batches.

The grid has 72 faces and stores 126 across four patches. Temporary
buffers grew from 1,613,088 to 2,295,328 bytes per batch, including
trial storage, reports and reserved scratch. The trial copied 452,640
or 892,960 bytes. [RXMesh discusses extreme valence](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/RXMesh_authorversion.pdf#page=12)
as a limit on partitioning. Here the 96-valence center forced all
four patches to store every triangle. Temporary bytes grew from
2,504,480 to 5,686,304 and copy volume from 704,544 to 2,848,800.
Track replica counts alongside patch size when choosing partitions.

#### E2. Deferred requests

**Keep the full bid scan.** The queue missed the predeclared threshold
on every sparse run. We required at least 10% lower median wall time
in each of three processes and at most 5% regression on busy inputs.
Both schedulers [passed the correctness checks](../examples/patch_junction/gpu/edit/bench/schedule.rs).

```sh
MOPMESH_BENCH=1 cargo test --release --locked --example patch_junction \
  gpu::edit::bench::schedule::deferred_benchmark -- --exact --ignored --nocapture
```

One submission runs three rounds, with four patches per surface and room
for three interior splits per patch. Both paths transfer the selected
surface and reconsider all slots. A lost bid gets a **new** request
only after publication and only if its feature and global endpoints
survive. The scan visits every slot in the next bid pass. The queue
appends eligible slot indices and dispatches that pass indirectly.
Both use the original slot to break ties and assign IDs.

The 41 application dispatches include two transfers and two eligibility
passes. The queue also clears its count and plans before each retry.
Wall time includes those clears, indirect dispatch overhead, encoding,
submission and completion. GPU timings use two extra boundary passes.
The table gives median times in µs, scan / queue, using E1's device,
date and sampling method. Each percentage compares wall medians within
one process. Negative means the queue finished sooner.

| Surfaces and workload | Edits by round | Retried bids | Wall µs | GPU µs | Queue change across runs |
|---|---:|---:|---:|---:|---|
| 64 sparse | 4, 4, 4 | 12 | 2772 / 2858 | 1972 / 1984 | −0.4%, +3.1%, +1.4% |
| 64 contested | 64, 64, 64 | 192 | 2869 / 2907 | 1977 / 1988 | +1.3%, −7.1%, +0.6% |
| 64 independent | 128, 0, 0 | 0 | 2580 / 2585 | 1757 / 1756 | −0.4%, +4.2%, +0.2% |
| 64 fans | 64, 64, 64 | 192 | 3987 / 4020 | 3286 / 3297 | +0.8%, −0.9%, +0.6% |
| 64 idle | 0, 0, 0 | 0 | 2641 / 2450 | 1696 / 1693 | −7.3%, +2.9%, −0.4% |
| 256 sparse | 16, 16, 16 | 48 | 4246 / 4256 | 3456 / 3465 | −0.1%, +0.2%, +0.3% |
| 256 contested | 256, 256, 256 | 768 | 4693 / 4562 | 3923 / 3818 | −1.7%, −2.8%, −1.8% |

On the 256 sparse grids the two GPU spans from eligibility through
resolution measured 109 / 115 and 79 / 86 µs. Host encoding and submission
took 624 / 611 µs. Keeping all three rounds for verification required
49,582,272 / 49,606,872 explicit GPU buffer bytes excluding instrumentation
and readback. At 64 grids the figures were 12,395,712 / 12,401,880.
The queue saves bid invocations, but every surface still pays for
validation, transfer, prediction and publication. The linear patch lookup
also grows with the batch.

All eligible requests completed within two retries. The CPU checks every
round against the indexed triangles and compares live rows, decisions,
active plans, queue membership and receipts. Unused plan IDs have no
meaning. A separate test exercises busy, damaged, idle and busy again
on the same buffers. Publishing a smaller snapshot must lower all live
counts. A failed transfer must invalidate the destination, even if it
contains a previously valid patch with the expected revision.

[Dynamic Mesh Processing on the GPU](https://escholarship.org/content/qt1sm051d2/qt1sm051d2.pdf#page=9)
reschedules patches. [Gunrock](https://arxiv.org/abs/1701.01170) processes
active sets of vertices or edges. If sparse workloads matter on larger
meshes, test scheduling **whole active surfaces** so that inactive ones
can skip expensive passes while retaining a proven snapshot. This
experiment only changes which requests bid. Keep the masks, full copies
and scheduling policy private. [Phase 4](refactor_plan.md#phase-4-the-device-tier-on-the-kernel)
also needs general partitioning and comparisons on shared inputs.

### F. Turn the evidence into an API

A private Rust dependency and an application-owned WESL pipeline now
exercise the [planning and reporting conventions](api_design.md#conventions-to-prove)
on fixed junctions. The consumer names a global element, checks the
published revision and recovers from a refusal. Keep slot counts, priority
encoding, copying and scheduling private. Revisit arbitrary partitions,
ribbon maintenance and slicing [after Phase 3.5](refactor_plan.md#checkpoint-b-choose-the-first-device-workload).

#### F1. Report only published splits

The [Rust adapter](../examples/patch_junction/gpu/edit/device.rs) takes
requests in application order. Each names a surface in this batch, a
global edge on that surface, the expected revision and a caller tag.
Use a fresh tag when reusing storage for a different attempt, including
another branch from the same revision. Neither the tag nor the revision
establishes identity across uploads. [Slot map keys](https://docs.rs/slotmap/latest/slotmap/)
also need a matching version and the right container. This trial assumes
append-only IDs and rejects revision exhaustion. A design with deletion
or recycling needs a separate lifetime rule.

The original remains readable while a round is pending. An optional
[dispatch after publication](../examples/shaders/patch_junction_edit.wesl)
projects the decision and plan into a result for each request. A winning
bid alone cannot expose a new ID. Starting a new attempt clears earlier
reports. The projection checks the reservation of each winning split.
If any participating copy fails its checks, every request on that
surface reports rollback, including stale or capacity-limited requests.
The original stays visible on rollback. Invalid input leaves no visible
revision. A capacity refusal permits replay after growth only while
the input revision is still current. A disjoint winner can advance it.

The [application shader](../examples/shaders/patch_junction_consume.wesl)
uses [value helpers](../examples/shaders/junction_result.wesl) and its
own bindings. The [tests](../examples/patch_junction/gpu/edit/device/tests.rs)
compare Rust and WESL on 1,406 constructed reports, including stale tags,
malformed results and exhausted revisions. They also run contested and
disjoint splits and exercise interruption, failed validation and idle
reuse on the real GPU buffers. Run the [junction tests](#b-validate-a-snapshot-without-editing-it).

This prototype lives in the example. The driver still needs a trusted
fixture and uses fixed request slots. The report names the shortage.
[Retry planning](#f3-recover-from-a-capacity-refusal) sizes the replacement.

#### F2. Resolve the published midpoint

Run the [independent experiment](../tools/check_junction.py) with
`python3 -B tools/check_junction.py --gpu --require-tint`. Omit `--gpu`
to check the builds without an adapter. The check builds the junction
example as a temporary private dependency named `junction-prototype`.
It exposes only `device`. The main MOPMesh package has no new module
or feature. The shader-only project sees the result types and helpers
without the producer shaders. Tint checks its WGSL and the Rust project
runs that exact output.

The [Rust caller](../tools/consumers/junction.rs) asks for splits on
three edges of the supplied two-junction grid. Two requests conflict.
The [optional lookup](../examples/patch_junction/gpu/edit/device/lookup.rs)
checks the published revision, gathers each new vertex by global ID
from the actual patches and requires matching coordinates, an agreed
owner and a copy on the owner patch. It checks membership against the
accepted split. [Tests](../examples/patch_junction/gpu/edit/device/lookup/tests.rs)
remove a non-owner copy or corrupt its owner, revision or coordinates.
The application must keep the snapshot immutable.
This linear scan is a correctness check for small fixtures.

For larger partitions, compare the scan with a map from each global ID
to its owner and local copies. [PETSc](https://petsc.org/release/manualpages/PetscSF/PetscSFSetGraphLayout/)
separates global indices from local indices. [p4est](https://p4est.github.io/api/p4est-latest/ghost.html)
tracks the processes that need each local element. Include the cost of
refreshing any map when ownership or local numbering changes.

In the same submission the [application shader](../tools/consumers/junction.wesl)
uses the agreed coordinates and replica count. A sibling edit produces
the same numeric vertex ID at the same revision with different coordinates.
Both languages reject the other edit's sample. One case changes only a
request tag, another changes only the requested edge. Removing the
sample tag check in a temporary copy made the GPU comparison fail.
The [multi-surface case](../examples/patch_junction/gpu/edit/device/tests.rs)
also repeats an ID and revision across surfaces with different owners.

#### F3. Recover from a capacity refusal

The [retry planner](../examples/patch_junction/gpu/edit/device/retry.rs)
offers two choices on the same immutable upload.

- Before submission, `reserve_retry()` sizes an upper bound for all current
  requests. The [standalone caller](../tools/consumers/junction.rs) uses
  this to run the first attempt, relocation, retry, lookup and shading
  in one submission. Starting with no spare rows produces the same two
  published midpoints, contested result and colors as starting with room.
- After readback, `retry_plan(words)` checks one complete report per
  request and narrows the reservation to surfaces with a replayable
  shortage. Pass the original reports in order. If a report is missing
  or suspect, use the conservative reservation. A plausible wrong row
  can suppress a whole surface. Readback can never authorize a split.

Each plan exposes extra vertex, edge and face rows per affected patch
and the full destination layout sizes. The plan checks layout and
device limits before recording. It still allocates a new batch, trial
and verification storage. One winner per patch means overlapping
requests share one allowance. Reserve for every current request on a
selected surface, even if an unsupported edge gets spare rows. A
[regression test](../examples/patch_junction/gpu/edit/device/retry/tests.rs)
hides one of two shortages in the readback. Funding just the other
request caused a partial edit that expired the hidden request on Metal.
Both now succeed. A separate disjoint winner on the first attempt
still prevents all replay on that surface.

Record `plan.encode(encoder)` for just the second reports or
`plan.encode_with_midpoints(encoder)` for reports and samples. Order
the original attempt before the retry and finish both before reuse.
Use `can_retry()` or `split_can_retry` on the first result to decide
whether to read a second result. A missing expected result is a
failure. Skipped slots contain zeros. Their first reports describe
the earlier attempt, including its revision. A sibling retry can
advance the surface. This driver stops after one retry.

[Kokkos](https://kokkos.org/kokkos-core-wiki/API/containers/Unordered-Map.html)
uses explicit capacity recovery for failed concurrent insertions.
[JAX MD](https://jax-md.readthedocs.io/en/main/examples/custom_nl.html)
retries from the last accepted state after overflow. Here the unit of
recovery is one unchanged surface. The fixed upload supplies its replica
membership and live counts. General input, changing ownership, arbitrary
lookup and carrying the edited surface into another operation remain open.

### G. Compare the two runtimes

**G1. Face geometry measured on Metal.** The [comparison](face_queries.md#compare-the-two-runtimes)
uses the same positions and triangles across the public APIs. A separate
single-pass control measures the legacy patch layout with the same Nibe
math. Keep independent face reads on the packed workgroup layout.

**G2. Flip comparison next.** Extend the [existing harness](../src/gpu/spike_bench.rs).
Start each run from fresh copies of the same input. Compare one round of
requests for every edge separately from settling a mesh. Record elapsed
GPU time, wall time, completed flips, outstanding requests, capacity
refusals and remaining violations as applicable. Validate topology after
each run. Different valid choices may complete different amounts of work.
Include individual surfaces and batches and report where a device or
algorithm limit prevents a run.

Use the frozen patch runtime for both comparisons. The public device
tier does not exist yet. G2 ends this investigation until the
[workgroup algorithms](../ROADMAP.md#phase-35-workgroup-algorithms-and-tools)
have exercised the relevant limits. Keep the fixed junction cases as
regression tests in the meantime.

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

This brought part of 3.4 forward. The public builder takes indexed
triangles and a vertex count. Callers can keep positions in their own
format and reserve spare rows by kind. The builder checks winding,
boundaries, one fan per vertex and unique edges. Isolated vertices and
opposite-winding triangle pairs are allowed. An [optional simplicial rule](../README.md#require-a-simplicial-surface)
rejects the latter.

The [layout contract](../README.md#one-workgroup-per-mesh) covers planning,
raw packed input, attribute strides and initial counts. Bases and capacities
remain stable within an allocation after edits. A flip can preserve an
edge slot while changing its endpoints. Integration tests cover mixed sizes,
empty meshes, isolated vertices, spare capacity, short arrays, damaged
descriptors and impossible sizes.

## 2. Prove the GPU boundary with a consumer

The [default runtime](../src/workgroup/gpu.rs) provides storage and validation.
[Integration tests](../tests/flat_gpu.rs) exercise recordings over reusable
storage and direct bindings. The [consumer example](../examples/workgroup.rs)
meets the single-submission check below on Metal. Its failure tests cover
descriptor refusal, insufficient claims, invalid rows and a failed Nibe
reduction. The [shader](../examples/shaders/workgroup.wesl) uses eight
storage buffers including the application lock table.

This brought parts of 3.1–3.3 forward. The runtime is now enabled by
default. WESL functions remain usable with both Rust GPU features
disabled. Setup checks bindings, device limits and launch dimensions.
Recording takes the caller's encoder and performs no GPU allocation,
submission or readback.

[Shared scratch](../README.md#share-scratch-between-ordered-batches)
is now opt-in. Reserve the largest claim binding and largest edit binding
independently. Ordinary uploads still get private buffers. The
[oneDNN scratchpad discussion](https://cdrdv2-public.intel.com/848105/onednn_developer-guide-reference_2025.1-768875-848105.pdf#page=63)
highlights the tradeoff between memory reuse and concurrent execution.
For GPU work, apply this distinction to the [queue timeline](https://www.w3.org/TR/webgpu/#timelines).
The [submission test](../tests/flat_gpu.rs) records the last writer first
and verifies an earlier result copied out before the overwrite. The CPU
can read that copy after both submissions finish.

The example uses one encoder and one submission. It measures two meshes
with distinct bases, applies a custom rule and consumes both old and new
summaries on the GPU. One protected seam survives. The other diagonal
changes and the old summary becomes stale. Three requirements follow.

- Use a trusted, dispatch-indexed slot for each attempted mesh. Refused
  descriptors cannot supply result offsets. The low-level flip functions
  leave storage untouched on refusal.
- Advance the revision once per changed mesh in a batch. Capture the
  revision in each summary and invalidate caches before wrap. Track
  position changes separately from topology.
- Require a current successful validation after untrusted writes, even
  when the validation and consumer share an encoder. Test a stale
  success, short scratch and invalid connectivity separately.

## 3. Attributes and constraints before allocation

The [policy helpers](../shaders/workgroup/policy.wesl) cover 2.2 and 2.3
for flips. The consumer checks both UV endpoints and explicit locks on
both faces, the diagonal and all four vertices. Shader tests exercise all
nine face rotations with nonzero bases. The [split tests](../examples/support/split_tests.rs)
also check chart-specific samples and inherited feature labels.

The [proposed transfer conventions](api_design.md#attribute-transfer-and-recovery)
build on these maps. They must preserve distinct values at corners
sharing a geometric vertex and distinguish changed, moved and retired rows.

## 4. Grow by one fixed-cost operation

[Fixed-cost reservation](../shaders/workgroup/growth.wesl) and its
[workgroup tests](../tests/niffer/flat_growth.test.wesl) implement the
reservation step for growing edits. Callers follow these rules.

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
first part of 2.5 on Metal. The CPU triangle model checks admitted
parents and transferred attributes, including a shuffled 648-face grid at
five lane counts. A request identifies a face and a point strictly inside
it in a declared domain. A point on an edge requires a split. Reject bad
geometry and resolve conflicts before allocating. Keep one request per
face or supply a deterministic tie-breaker for duplicates.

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

The [pair](device_pair.md) and [junction](#phase-40-experiment) examples
reuse the local workgroup split kernel. The driver handles ownership,
global IDs, errors and publication across patches. [Stage E](#e-measure-the-cost-before-defining-the-device-api)
measured fixed layouts. [Checkpoint B](refactor_plan.md#checkpoint-b-choose-the-first-device-workload)
will select the application that should guide a general driver.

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
