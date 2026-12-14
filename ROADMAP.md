# Implementation roadmap

Updated 13 December 2026. This is the delivery checklist. A check marks
completion within the stated coverage. Production readiness has separate
[acceptance gates](#acceptance-gates).

| Where to start | What it covers |
|---|---|
| [What I'd like to do next](#what-id-like-to-do-next) | Current work, two architecture checkpoints and when to resume Phase 4 |
| [How workgroups process a mesh](docs/workgroup_parallelism.md) | What each lane does, when lanes cooperate and when to use more groups |
| [Workgroup algorithms and tools](#phase-35-workgroup-algorithms-and-tools) | Geometry, analysis, smoothing, simplification and remeshing |
| [Prepared geometry, direct mesh Booleans and SDFs](#phase-36-prepared-geometry-direct-mesh-booleans-and-sdfs) | Spatial queries, triangle cuts and field extraction |
| [Boolean effort and optional validation](#phase-37-boolean-effort-and-optional-validation) | Tune construction cost and geometric drift, then choose which mesh properties to check |
| [Faster direct mesh Booleans](#phase-38-faster-direct-mesh-booleans) | Carry connectivity through the cut, triangulate locally and evaluate wider predicates in Nibe |
| [Workgroup API milestones](#workgroup-api-milestones) | Completed steps and independent consumer tests |
| [API design and consumer examples](docs/api_design.md) | Aspirational code that may change as we implement it |
| [README](README.md) | Implemented APIs, runnable examples and buffer contracts |
| [Technical design](MOPMesh_Technical_Design.md) and [refactor plan](docs/refactor_plan.md) | Architecture, rationale and phase numbering |
| [Current evidence](#current-position-and-evidence), [requirements](#requirements-for-every-phase) and [refactor phases](#refactor-phases) | Results, tests and open work |
| [Detailed requirements](#detailed-requirements-and-later-work) and [discoveries](#discoveries-and-implementation-consequences) | Algorithm requirements and longer-term goals |

The [legacy patch record](#legacy-patch-code-record) and [legacy milestones](#legacy-milestones-record)
use the old phase numbers. The legacy code was last checked against that
record on 27 November 2026.

## Direction

Build a **WESL-native mesh processing library with a first-class Rust
runtime**. Writing a custom parallel mesh algorithm in WESL should feel
as natural as writing one with a conventional CPU geometry library.

A shader author should be able to bring their own bindings and policies.
A Rust application should be able to run the same algorithm without
writing a shader. Both paths use the same public WESL functions. The
[December spike](docs/spike_workgroup_mesh.md) motivated the ownership model.

- **`mopmesh::workgroup` is available in both languages.** One writer
  workgroup owns each mesh during edits. Many independent meshes run at
  once. Independent read-only rows can span groups.
- **`mopmesh::device` is a future tier.** Several workgroups would edit
  one mesh using overlapping patches. Reuse flat relations and local edit
  functions. Make ownership, global IDs and ordered publication explicit.
- **The WESL core takes the caller's buffers by storage pointer**, which
  needs the `phayes/wgpu` fork. The fork is pinned in Cargo.toml.
- **MOPMesh uses Nibe 0.2** for collectives, collections and geometry,
  and **workgroup 0.1** for the shared lane configuration and scratch.
- **`patch-gpu` is frozen.** Keep the original `mopmesh::gpu` runtime
  building and tested until its replacement meets the Phase 4 checks.

## What I'd like to do next

**Next is [Phase 3.8, faster direct mesh Booleans](#phase-38-faster-direct-mesh-booleans).**
The goal is to **beat CGAL on a single Boolean**. On the
[bunny and teapot](docs/boolean_corefinement_study.md),
finding the intersections took 3 ms. Splitting faces, finding neighbors
and classifying fragments took 184 ms. Start by measuring the work on
live fragments and reconstructing links from source adjacency. Keep one
workgroup per pair or output per stage through this redesign.

**Booleans target practical [GPU precision](docs/boolean_precision.md).**
Zero requests no extra cleanup. Phase 3.8 allows consistent local
repairs at `f32` resolution, including removal of tiny gaps or slivers.

**Phase 3.7 is complete on Metal.** Retain its caller controls for
[construction](docs/mesh_booleans.md) and [optional validation](docs/mesh_validation.md).
Measure both Fast and the default policy with independent contact checks.
Use the [3.8 results at Checkpoint B](docs/refactor_plan.md#checkpoint-b-choose-the-first-device-workload)
before considering device-wide edits.

**Phases 3.5a and 3.5b are complete on Metal. Phase 3.5c has a working uniform remesher.**
The [serial 3D simplification reference](docs/surface_simplification.md)
covers an odd face target, a folded strip with a seam and fully
protected meshes. The [GPU cost comparison](docs/surface_simplification.md#scoring-endpoints-in-wesl)
checks repeated merges. The [single-winner GPU control](docs/surface_simplification.md#one-gpu-winner-per-mesh)
checks greedy selection, including [near ties](docs/surface_simplification.md#use-the-rust-pass). [Compatible edits](docs/surface_simplification.md#concurrent-edits-in-one-workgroup)
reduced the number of rounds. [Matched face counts](docs/simplification_comparison.md)
show a speed gain and a local error tradeoff. A [WESL application](tests/shaders/flat_greedy.wesl)
sets pins and budgets on the GPU. A [Rust application](examples/simplify_surface.rs)
preserves a road and refreshes normals in the same submission. A [bounded point query](docs/projection.md)
checks projection onto the original triangles. The [WESL mesh pass](docs/projection.md#project-a-whole-mesh-in-wesl)
publishes only complete meshes. [Rust callers](docs/projection.md#reuse-a-surface-from-rust)
can reuse a capture across edits. The [serial remesher](docs/uniform_remeshing.md)
measures shape loss in both directions. The [GPU selector](docs/uniform_remeshing.md#select-one-edit-in-wesl)
chooses an edit per mesh. A [topology trial](docs/uniform_remeshing.md#apply-a-topology-trial-in-wesl)
carries protected geometry through compaction. The [motion pass](docs/uniform_remeshing.md#evaluate-projected-motion-in-wesl)
relaxes and projects a trial and checks both directions of surface error.
The [numerical contract](docs/numerical_contract.md) now covers the Metal
compiler settings and predicate limits. The [bounded loop](docs/uniform_remeshing.md#run-from-rust)
publishes the last accepted round, reports remaining violations and
supports [growth and retry](examples/remesh_surface.rs). Phase 3.6a
adds [prepared point queries](docs/prepared_geometry.md#query-a-snapshot)
using that same capture. A broader verification sweep remains open.
The [smoothing comparison](docs/smoothing_comparison.md)
showed why a local quality check matters even when aggregate error improves.
[Phases 3.6a–m](#phase-36-prepared-geometry-direct-mesh-booleans-and-sdfs)
are complete on Metal. [Two nine-cut tests](docs/repeated_booleans.md)
use the published boundary at each step. [Measurements](docs/boolean_benchmarks.md)
show the cost of single-part cuts, independent batches and validation.
[3.6i](docs/boolean_verification.md) cut the 64-sided bore from about
1.27 s to 0.24 s on an M1 Max with one workgroup per pair and exact
predicates. [3.6j](docs/boolean_seams.md) compared indexed verification,
alignment, welding and seam simplification. [3.6k](docs/boolean_matching.md)
matches complete crossing loops before cutting and falls back per pair.
[Protected cleanup](docs/boolean_cleanup.md) can also edit a selected
boundary before final validation. [3.6l](docs/boolean_rounds.md) found
that longer intervals recovered more complete seams in one pass.
A [validation trial](docs/boolean_rounds.md#is-reducing-that-count-the-first-priority)
saved 41% of total time on one dense mixed job by widening self-contact
and orientation checks from 64 to 256 lanes within one workgroup.
The [production default](docs/boolean_validation.md) now chooses 64,
128 or 256 lanes based on face capacity, mesh count and device limits.
In the [fragment verification experiments](docs/fragment_verification.md),
testing each fragment pair for contact once and querying the prepared
BVHs reduced total time on the dense mixed seam by 30%. Smaller cuts
often ran fastest with a scan and one contact test per fragment pair.
The public verifier shares the exact contact test while retaining
both directions for topology checks. It scans by default and offers
[adaptive traversal](docs/boolean_adaptive.md) for spatially ordered inputs.
[3.6m](docs/boolean_whole.md) compared whole-boundary refinement and
zippering. The [combined experiment](docs/boolean_combined.md) welded
16 of 18 pairs with a wider search, consistent boundary selection
and the original motion limit. [Independent boundary choices](docs/boolean_strips.md)
and partial welding then handled 20 of 22 pairs with at least one
certified weld. The public matcher now uses independent boundaries
and improved spacing. [Shared verification](docs/boolean_shared.md)
runs known full cuts alongside residual cuts. Partial welding remains
experimental because a collision can still require a second expensive
pass. At Checkpoint B, include recapture
and output checks when comparing the remaining bottlenecks with
device workloads. The
[second-backend benchmark](#refactor-phase-0--foundations-done-except-04-which-needs-hardware)
still needs hardware.

| Order | Work | Evidence to take forward |
|---|---|---|
| 1 | [Phase 4.0 G](docs/workgroup_next.md#g-compare-the-two-runtimes) complete on Metal | G1 measured read-only face geometry. G2 compared flips on fresh, shared inputs and checked every result. |
| 2 | [Checkpoint A](docs/workgroup_workloads.md) complete | Measured work on Metal and estimated storage. Selected the first applications and test cases. |
| 3 | [Phase 3.5a](#phase-35-workgroup-algorithms-and-tools) complete on Metal | Measured shape error, triangle quality and cost for three constrained smoothing rules with refreshed normals. |
| 4 | Phase 3.5b complete on Metal | Compared greedy and concurrent [3D simplification](docs/surface_simplification.md) with hard constraints and scalar error. |
| 5 | Phase 3.5c | Remesh toward a target edge length and measure shape and surface error. |
| 6 | [Phases 3.6a–h](#phase-36-prepared-geometry-direct-mesh-booleans-and-sdfs) complete on Metal | Verified direct mesh Booleans, repeated cuts and preparation reuse. Compared extraction, smooth blending and closing. |
| 7 | [3.6i. Faster direct mesh Booleans](docs/boolean_verification.md) complete on Metal | Balanced fragments in one workgroup, culled distant boxes and measured reuse of prepared solid checks. |
| 8 | [3.6j. Matched seams](docs/boolean_seams.md) complete on Metal | A known loop saved 27–28% on the larger timed pair. Compare early short-edge removal with postprocessing. |
| 9 | [3.6k. Early matching and Boolean cleanup](docs/boolean_matching.md) complete on Metal | Early matching saved 34% on the dense pocket and 40% on the uneven one with motion permitted and final solid checks included. |
| 10 | [3.6l. Partial seam matches](docs/boolean_rounds.md) complete on Metal | Direct transfer saved 23–36% on longer intervals. Independent loops saved about 11–13%. Extra rounds reached the same cases as direct transfer. |
| 11 | [3.6m. Whole-boundary matching](docs/boolean_whole.md) complete on Metal | Compared boundary refinement and adaptive zippering against 3.6l. [Independent matching and spacing](docs/boolean_strips.md) recovered opposing rings and improved short splits. |
| 12 | [3.7. Boolean effort and optional validation](docs/roadmap_boolean_effort.md) complete on Metal | Return ordinary indexed meshes. Let callers choose effort, motion and final checks independently. |
| 13 | [3.8. Faster direct mesh Booleans](docs/roadmap_boolean_corefinement.md) next | Preserve adjacency, reduce triangulation work and measure filtered predicates, including software wide floats in Nibe. |
| 14 | **Checkpoint B** | Decide whether a measured bottleneck warrants patch coordination. Keep the single-writer approach where it suffices. |
| 15 | [Resume Phase 4 if justified](docs/refactor_plan.md#phase-4-the-device-tier-on-the-kernel) | For a workload that needs multiple writers, test general partitions and repeated edits before choosing a public device API. |

The numbers preserve the history of the experiments already done in
Phase 4.0. The table gives the development order. The [first release](#release)
still covers Phases 0–3. Portability and packaging work can proceed
alongside the algorithms.

## Current position and evidence

### The workgroup tier

Phases 1–3 are implemented on Metal. The smaller [P2.0–P2.6 tasks](docs/phase2_plan.md#tasks)
cover queries and validation. [Gate A](docs/workgroup_gate_a.md) measured the
shared fan traversal, validation and reductions on Metal. The
[public consumer](examples/workgroup.rs) uses the default Rust runtime,
a custom flip rule and corner UVs. [Face insertion](examples/insert.rs)
now exercises ordered growth, constraints and caller attributes.
[Edge splits](examples/split.rs) cover interior and boundary rounds.
Refinement (2.7) now has [exact projected flip decisions](shaders/workgroup/grid.wesl),
[capacity growth between dispatches](src/workgroup/gpu/growth.rs) and
[segment recovery](docs/segment_recovery.md). The
[heightfield example](docs/heightfield.md) combines them with incremental
error updates, indirect dispatch and GPU convergence. Its second level
preserves parent edges and per-side materials. The [timing study](docs/heightfield.md#refreshing-the-active-list)
compares per-round scheduling with several rounds per list on growing
batches, including inputs with only one busy mesh. Phase 3 now has [packaged
kernels](shaders/kernels/), a [runtime](src/workgroup/gpu.rs) and a
[complete first example](examples/summary.rs).

[Contraction rounds](docs/collapse.md) and [heightfield simplification](docs/simplification.md)
exercise coarsening, cluster costs, feature preservation and an independent
error measurement. The [device experiments](docs/workgroup_next.md#phase-40-experiment)
reuse the same local operations on overlapping patches.

Edge flips are built as library code (refactor phase 1, 8 December 2026):
binding-free WESL under `shaders/workgroup/` for the packed layout, the edge
quad and existing-edge check, selection and the batch functions, with a
crate kernel, a CPU model and GPU tests that match it word for word. Its
benchmark gate (9 December 2026, Metal only) put it at 0.7–1.65x the
spike's variant A for one all-edges batch. A Delaunay settle took 1.07–1.52x
with one dispatch per batch, and 0.82–1.30x settling in one dispatch. See
[the gate's results](docs/spike_workgroup_mesh.md#phase-1-benchmark-gate-p17).
The [G2 comparison](docs/flip_comparison.md) measures the current
workgroup kernel on larger surfaces and independent batches. The older
spike measured edge flips in batches of 1 to 256 meshes with about 8K
faces each.

- One Delaunay settle took 31–167x less GPU time than the legacy code, and
  one all-edges batch 3–23x less (median times; the low end is at 8
  meshes, where small jobs varied most between runs). A batch is 1 dispatch
  against 155–156.
- Topology took 36 bytes per face against 359–411, and scratch 32 against
  about 250.
- Every mesh settled to zero violations and passed the validity checks.
- Giving each lane its own patch was slower once edges crossing patch
  borders were handled, and is not pursued.

Limits of that evidence: flips only, one mesh size, one run of the matrix,
one Apple M1 Max through Metal. Tint later found the spike kernels' barriers
in uniform control flow (step 0.3). The spike's kernel is limited to 65,535
edges per mesh; the library kernel is not, and is tested on a mesh with
about 119,000 edges.

The toolchain moved to the `phayes/wgpu` fork on the spike branch. The whole
existing suite passes there in release, and functions taking storage pointers
compile and run correctly on Metal.

### The legacy patch code

The legacy code has the static adjacency families, canonical vertex, edge
and face attributes, hierarchical scans, geometry operators, and runnable
downstream WESL examples. `GpuEditableMesh` supports parallel edge flips,
inside patches and across patch borders:

- Each batch first flips edges inside single patches in one dispatch with
  one workgroup per patch, rewriting their own slots.
- Then up to eight rounds flip the edges across patch borders by migrating
  ownership to one acting patch, as RXMesh does, which needs spare slots
  (`EditCapacity`, default 2).
- Every query runs on edited meshes through `GpuTopology`, and results from
  before an edit are rejected with `GpuError::Stale`.
- Meshes can be built and partitioned on the CPU (`MeshBuilder`, then
  `GpuMesh::upload`) or entirely on the GPU (`GpuMeshBuilder`); both run the
  same query suite against Alum. Static uploads (`GpuMesh`) are immutable.

The static API review is complete. See the [patch guide](docs/patch_runtime.md)
for input limits and lifetimes. Its deferred findings are listed under
[static API review follow-ups](#static-api-review-follow-ups).

The last full verification run before the fork (27 November 2026, after
legacy phase 5 step 4) passed 81 tests, GPU tests included, in a release
build (four are the GPU build, baseline, flip and Delaunay settle
benchmarks, which return at once unless `MOPMESH_BENCH` is set; the flip and
settle benchmarks were also run). Those test functions cover many fixtures
and patch sizes; the count is not a measure of exhaustive coverage. Clippy
and formatting checks passed, and all five runnable examples ran. GPU
execution has only been verified on Apple M1 Max / Metal; Naga validation
uses no optional capabilities.

Known issues, not being fixed while the code is frozen:

- At the default patch size and `EditCapacity`, a Delaunay settle of 64 or
  256 meshes of about 8K faces ends with 11–677 violations and requests
  still reporting `OutOfCapacity`, on three of the spike's four inputs (all
  but the grid in input order). The likely cause, not proven, is the
  partitioner leaving very small patches. An earlier note here said a settle
  completes at patch size 512; that held for the single meshes tested then.
- <a id="the-slow-cavity-migration-test"></a>The GPU suite does not finish in
  a debug build. One CPU-bound test,
  `cavity_migrate::tests::acting_patches_without_room_change_nothing`, takes
  about 130 s even in release (114 s of it CPU). The cause is in the test
  harness, `migrate_batches`: after every round it reads back the arena,
  masks and maps and checks the whole mesh on the CPU
  (`check_exact_ribbons` about 37% of the test thread's samples,
  `check_invariants` 20%, readbacks 13%, the CPU model's `predict_round`
  and `model_view` 15%, `patch_views` 5%), mostly in `BTreeSet` and
  `BTreeMap` inserts. With no spare room (capacity 1.0) most acting patches
  fail (35,173 failures), so the batches drain slowly: 3,869 rounds over the
  four 4K-face meshes, two patch sizes and three batches, against about
  1,060 rounds and 37 s for `rounds_migrate_like_the_cpu_model` at
  capacity 1.5. A debug build multiplies the `BTree` cost. Making it fast
  without dropping any per-round check means rewriting the frozen
  validators in `gpu::editable::inspect` over flat arrays; checking fewer
  rounds or meshes would weaken the test.
- `tests/bench_delaunay.rs` cannot time its interior pass on the GPU,
  because the example opens that compute pass itself.

Evidence lives in [host topology tests](tests/static_topology.rs),
[GPU integration tests](tests/gpu_topology.rs), [scan tests](src/gpu/scan.rs), and
[downstream linking tests](tests/wesl_package.rs). Fixtures include empty meshes,
boundaries, a hole, disconnected components, a tetrahedron, a 129-face vertex
fan, and grids through 8,192 faces. Scans cover up to 262,145 values. Mesh
results are compared with Alum; integer scan results use arithmetic checks.

## Workgroup API milestones

These six steps establish the conventions for Phase 3.5. The [paired
consumer sketches](docs/api_design.md#ideal-consumer-examples) are
aspirational. The [README](README.md) documents what callers can use today.

1. [x] **Write the ideal consumers first.** Sketch a [live summary](docs/api_design.md#1-read-a-live-summary),
   [projected legalization](docs/api_design.md#2-legalize-two-projected-meshes)
   and a [custom edit that preserves UV seams](docs/api_design.md#3-protect-a-seam-and-transfer-corner-uvs).
   The sketches are complete. Step 6 covers the runnable consumers.
2. [x] **Set naming and execution conventions.** The [calling conventions](README.md#wesl-calling-conventions)
   cover local queries, writes and collectives for a traversal, a reduction
   and a flip. They specify scratch, synchronization, ownership and refusal.
3. [x] **Refactor WESL around those consumers.**
   - [x] [`summarize_mesh`](shaders/workgroup/summary.wesl) serves the
     [packaged kernel](shaders/kernels/summary.wesl) and application shaders.
     A GPU test compares both binding orders on success, bad descriptors
     and short scratch.
   - [x] [`legalize_mesh`](shaders/workgroup/legalize.wesl) serves the Rust
     pass and a [custom shader](examples/shaders/workgroup_legalize.wesl).
     [GPU tests](tests/flat_legalize.rs) compare reports, live revisions
     and topology after inspection, edits and refusal.
   - [x] The [three flip phases](shaders/workgroup/flip.wesl) synchronize
     custom writes and publish a changed revision. The [UV example](examples/workgroup.rs)
     checks both seam endpoints, rotations, offsets and stale revisions.
     [Shader tests](tests/niffer/flat_flip.test.wesl) cover conflicts,
     refusals, revision wrap and reuse.
4. [x] **Simplify Rust.** Give the common path defaults and keep reusable
   pipelines, borrowed buffers and explicit preparation. Prove both paths
   agree, allocate no GPU resources while encoding and leave submission
   and readback to the caller.
   - [x] [Default operations](src/workgroup/gpu/defaults.rs) cover validation,
     summaries and legalization. A [runtime](README.md#reuse-pipelines-across-uploads)
     shares the pipelines across independent uploads. [GPU tests](tests/flat_defaults.rs)
     compare both paths and count resources across reuse and growth.
   - [x] [Typed report copies](README.md#read-reports-on-the-cpu) let the
     application submit and drive polling. [Tests](tests/flat_readback.rs)
     exercise multiple snapshots, cancellation, refusals and reuse.
   - [x] [Local topology queries and attribute arrays](src/workgroup/access.rs)
     replace packed-word indexing in the legalization and UV walkthroughs.
     [CPU tests](tests/flat_access.rs) cover winding order, spare capacity,
     imported gaps, reordered bases and overflow.
5. [x] **Define attribute transfer through edits.** Start with a protected
   seam and a continuous flip, then an interior and a boundary split.
   Check provenance, dirty rows, capacity refusals and relocation against
   a CPU reconstruction. Keep interpolation and material rules in the app.
   - [x] [Flip transfer](README.md#attributes-and-protected-edits) records
     UV sources, changed diagonals and affected cache rows. [Tests](examples/support/flip_transfer_tests.rs)
     reconstruct concurrent changes and cover reuse and short arrays.
   - [x] [Split transfers](README.md#identify-the-limiting-split-resource)
     distinguish missing live attributes from missing spare capacity.
     [Tests](examples/support/split_tests.rs) check both sides independently
     and identify all resources blocking the next edit.
   - [x] [Relocate shortened attribute arrays](README.md#grow-a-batch-between-dispatches)
     with explicit opt-in. [Tests](tests/flat_gpu.rs) cover missing spare
     rows, shifted bases, gaps, aliasing and incomplete final rows.
   - [x] [Retry only splits that ran out of room](README.md#retry-only-splits-that-ran-out-of-room)
     after replacing a short face array. Check both windings, partial
     admission, stale reports and all live rows against a full first attempt.
6. [x] **Test both APIs from separate consumer projects.** The
   [consumer check](tools/check_consumer.py) exercises the
   [paired cases](docs/api_design.md#how-we-will-test-the-design) on Metal
   with public imports. The [guide](README.md) links the running examples.
   - [x] Run the Rust [summary](examples/summary.rs) and [legalization](examples/legalize.rs)
     programs without custom shaders. Reuse an explicit pipeline on two
     layouts and compare reports and connectivity with the defaults.
   - [x] [Compile application-owned WESL](README.md#compile-a-custom-grid-edit)
     with both Rust GPU runtimes disabled and reject writes in read-only
     mode. [Run that WGSL](tools/consumers/shaders.rs) and compare reports
     and topology to the packaged operations.
   - [x] [Compose UV transfers and summaries](README.md#try-a-complete-workgroup-pipeline).
     Check seams, corner values and GPU rejection of the old revision.
   - [x] [Compare a growing edit](README.md#retry-only-splits-that-ran-out-of-room)
     with a full first attempt outside the project. Exhaust the face
     array on both interior and boundary splits.
   - [x] [Reuse borrowed storage](tools/consumers/storage.rs) across
     success, refusal and recovery. Check empty domains, short and aliased
     bindings, dirty scratch, spare rows, guard words and neighbor results.

## Acceptance gates

- **Workgroup tier demonstrated on Metal.** Whole-mesh queries and
  edits now include insertion, splitting, capacity refusals and bounded
  refinement. The [face comparison](docs/face_queries.md#compare-the-two-runtimes)
  measures independent reads through 2,097,152 faces. The [flip comparison](docs/flip_comparison.md)
  separates one round of edits from settling through 524,288 faces.
- **Workgroup API demonstrated on Metal.** [Independent consumers](tools/check_consumer.py)
  exercise the [paired cases](docs/api_design.md#how-we-will-test-the-design)
  with application-owned buffers, including a mixed pipeline with no
  intermediate readback. Registry packaging and other backends remain open.
- **Workgroup algorithms planned.** For each [Phase 3.5 algorithm](#phase-35-workgroup-algorithms-and-tools),
  run the default operation from Rust and from an application-owned WESL
  shader. Build a variation using public WESL functions. Check all three
  against independent references, including constraints and failures.
- **Device tier viability under investigation.** Requires conflict-free edits across
  patches on the flat layout, preserved topology on failure, and bounded
  retries. The [junction tests](docs/workgroup_next.md#phase-40-experiment)
  cover fixed partitions. The older [patch baseline](docs/baseline_benchmark.md)
  used different queries and an earlier flat representation.
- **Switchover understood — not started.** Requires both tiers measured on
  the same meshes across sizes and batch counts.
- **Production viable — not started.** Requires cross-vendor execution and
  performance evidence, reliable capacity handling, stable contracts and
  packaging.

## Requirements for every phase

These apply to the refactor phases and everything after them.

### Cross-cutting edit requirements

- [x] **Caller-defined stable edit priorities for workgroup flips, splits and insertions.**
  Seek stable selection, conflict resolution and capacity admission using
  application-defined priority and deterministic tie-break keys. If stability
  adds no runtime or memory cost, provide it by default without a separate
  mode. If it adds cost, make that cost optional and retain a fast path without
  stable-order guarantees or mandatory stable-key storage/work. Measure before
  deciding whether separate modes are needed. Wherever stability is guaranteed,
  canonical results must not depend on incidental GPU ID allocation order or
  thread scheduling; verify equivalent inputs under different ID assignments
  and request orders. Topology correctness, constraints and transactional
  failure guarantees always apply.
  [Ranked flips](docs/edit_priority.md) implement caller priorities and
  tie keys as an opt-in path with measured overhead. [Ordered growth](shaders/workgroup/order.wesl)
  uses the same priorities for split claims and allocation in both growing
  edits. Extend this requirement to future operations and the device tier.
- **Valid input required; containment on any input.** Decided on 9 December
  2026 (refactor plan, decision 9). Every edit requires a valid mesh and
  leaves one. Kernels refuse invalid local descriptors. Given disjoint
  ranges and sufficient caller buffers, each edit stays within its mesh
  and every loop ends even on malformed topology. Other results on
  malformed topology are unspecified. Validity is checked by separate
  validators, on the CPU and on the GPU, that a caller runs once on
  unverified input. Edits keep only the checks containment needs, and each
  new edit adds its invariants to both validators. Statuses that report bad
  topology are best-effort diagnostics.
- **Application-defined attribute policies.** All topology operations must
  support caller initialization, transfer and invalidation of attributes.
  The implementation checklist is under
  [attribute-aware edits](#attribute-aware-edits-and-incremental-gpu-processing);
  apply it to edge splits and face insertions as well as flips and collapses.

### Initial-release numeric representation

The initial release stores geometry in `f32` and integer data in
`u32`/`i32`. Connectivity indices and arena word offsets use `u32`.
Wider arithmetic stays local to geometric decisions. Today it uses
multiword integers. [Phase 3.8e](docs/roadmap_boolean_corefinement.md#38e-filtered-predicates-and-nibe)
will assess software wide floats as an intermediate filter. The experiment
keeps the mesh format, binding widths and final rounding contract intact.

Host-side `u64`/`usize` size calculations, overflow checks and wgpu API arguments
remain appropriate. Capacity beyond the
32-bit indexing or device limits must produce an explicit error, not a fallback
to wider or packed representations.

Flag bits stored beside an index, such as the direction bit the flat layout
keeps with each face's edge, are part of a layout and not a change of
numeric width. Decision for 2.7 — use Nibe's multiword intermediate
integers for exact orientation, in-circle, segment and height-error
comparisons on a common signed grid. This keeps the sign in cases
with a one-unit residual and avoids overflowing when comparing
rational heights. See the [predicate oracle](tests/flat_grid.rs)
and the [error calculation](docs/heightfield.md).

Subword packing, 16-bit variants, native 64-bit GPU requirements and
wider stored coordinates remain outside the roadmap.

## Refactor phases

Step numbers match the [refactor plan](docs/refactor_plan.md), which has the
reasoning, the open decisions and what "done" means for each phase.

### Refactor phase 0 — Foundations: done except 0.4, which needs hardware

- [x] 0.1 Build on the pinned `phayes/wgpu` fork for WGSL pointer support.
- [x] 0.2 Link Nibe in runtime kernels and downstream shaders. Phase
  3.6a pins Nibe for its BVH modules and keeps `workgroup` 0.1.
  [Package registration and examples](README.md#import-and-compile-wesl)
  use `mopmesh::shader_packages()`. Tests check the shared size override
  and a scratch failure reported across package boundaries.
- [x] 0.3 Check barrier placement with Tint on the spike's kernels. Every
  variant the spike's tests and benchmark compile passes Nibe's
  `tools/tint-check` and a local `tint`; the tool rejects a deliberately
  non-uniform copy. The [spike report](docs/spike_workgroup_mesh.md#shortcuts-taken)
  has the commands.
- [ ] 0.4 Rerun the workgroup-mesh benchmark on a second backend, ideally a
  discrete GPU. Needs hardware. It now times the legacy baseline and the
  library kernel; the library kernel's benchmark-only variants can be
  timed at commit `47b749f` (with Nibe at `795a0b4`) and the spike's
  variants A and B at commit `02de2f1`.
- [x] 0.5 Make workgroup zero-fill a per-pipeline setting, on for any kernel
  that reaches Nibe's scratch. `pipeline::compute_pipeline_with` takes the
  pipeline's options; `compute_pipeline_no_zero_fill` keeps zero-fill off
  for the legacy kernels.
- [x] 0.6 Record the legacy code's known issues (done, above) and fix the
  README's GPU test command (done). Found why the debug suite is
  impractical. Not fixed, because keeping every check means a sizeable
  rewrite of the test-only validators. See
  [known issues](#the-slow-cavity-migration-test).

[niffer](https://github.com/phayes/niffer) tests WESL functions in
`tests/niffer/` at 1, 3, 64, 128 and 256 lanes. [Its configuration](niffer.toml)
resolves both dependencies from Cargo. Run `niffer check` to compile the
tests and `niffer test` to execute them.

The existing GPU tests stay in Rust. A niffer 0.1.0 test is one workgroup
over `u32` buffers that start as one repeated word, and its result is a
returned value. Each existing GPU test needs at least one thing outside
that: host data uploaded to buffers, several workgroups or passes driven by
the Rust host API, whole buffers compared with a CPU model, or a Rust error
path. niffer also cannot attach a buffer to a binding that a library module
declares, such as `topology::patch_map`'s `maps`, so the legacy modules with
their own bindings cannot be tested through it.

### Refactor phase 1 — Workgroup-tier core, flips: complete on Metal

The [Phase 1 plan](docs/phase1_plan.md) is agreed (8 December 2026): three
caller-owned storage buffers, one-word bids, a simple retry contract, and
the flipped edge stored c to d with the caller's metadata code run around
each flip. Its tasks P1.0 to P1.6 are built and verified; the plan's
"What turned out differently" section records where the result differs.
P1.7, the benchmark gate, ran on 9 December 2026 (Metal, one M1 Max). The
spike report's
[Phase 1 benchmark gate](docs/spike_workgroup_mesh.md#phase-1-benchmark-gate-p17)
section has the results and the questions it leaves for the owner. The
owner accepted the library kernel's cost against variant A the same day,
and P1.8 (retiring the spike) and step 1.12 are done.

- [x] 1.1 Layout module: the mesh descriptor and relation accessors as
  binding-free functions over storage pointers. Settle how many buffers the
  core binds. Done: `shaders/workgroup/layout.wesl`; three caller-owned storage
  buffers.
- [x] 1.2 Edge quad and the existing-edge check, with bounded fan walks that
  report when a bound is hit. Done: `shaders/workgroup/quad.wesl`.
- [x] 1.3 Selection: bids, claims and rounds, with no 65,535-edge limit.
  Settle where scratch lives. Done: `shaders/workgroup/select.wesl`; scratch in
  caller-owned storage. Caller-defined priorities (see the
  [cross-cutting requirement](#cross-cutting-edit-requirements)) were
  deferred out of Phase 1 by the owner, to be measured later.
- [x] 1.4 The caller's rule runs in the caller's kernel: the library offers
  candidates, the caller requests, the library selects and applies. Done:
  `shaders/workgroup/batch.wesl`.
- [x] 1.5 One status per requested edge, and a result block per mesh.
- [x] 1.6 Bounded batches with the simple retry contract, and a settle that
  needs no CPU readback: in one dispatch, or as pre-recorded dispatches.
  Windowed long scans are left for later, as the plan allows.
- [x] 1.7 Shared `WorkgroupContext` and `WORKGROUP_SIZE` from `workgroup`,
  plus Nibe's `lowbias32` and bitset helpers. The legacy code keeps `PATCH_LANES`.
- [x] 1.8 A minimal CPU builder, a host test harness, a CPU model of
  selection and the spike's validator. The [builder and validators](src/workgroup.rs)
  became public in 3.4. The [reference models](src/workgroup/harness/) remain test support.
- [x] 1.9 A downstream linking test for the new core, as far as the owner's
  decision allows: an in-repository consumer kernel,
  `tests/shaders/flat_consumer.wesl`, linked through MOPMesh's and Nibe's
  packages. Packaging stays deferred.
- [x] 1.10 Decide how an edit reports what it changed, for attributes.
  Done: `FlipDelta`, with the caller's code before and after each flip.
- [x] 1.11 Delete the spike kernels; keep the report and benchmark harness.
  Done on 9 December 2026, after the owner accepted the benchmark gate's
  result. The spike kernels are last present at commit `02de2f1`; the
  library kernel's benchmark-only variants were removed at the start of
  phase 2 and are last present at commit `47b749f`.
- [x] 1.12 State the input contract in the flip modules' headers: what a
  valid mesh is, what holds on any input, and that "invalid topology" is
  best-effort. Comments only; after the benchmark gate. Done on 9 December
  2026. The headers promise containment for any mesh in a valid layout;
  an invalid layout (a corrupt descriptor) is outside it. The owner
  narrowed decision 9 the same day: a descriptor wrong in itself is to be
  refused by the kernel (built in P2.1). Overlap between meshes stays
  with the layout validator.

### Refactor phase 2 — The rest of the workgroup tier: complete

The [Phase 2 plan](docs/phase2_plan.md#tasks) numbers its smaller tasks
with a `P` prefix. P2.0–P2.4 cover the benchmark cleanup and roadmap item
2.1. P2.5 covers the raw validator in 2.6 and P2.6 covers 2.9. Roadmap
item 2.4 is the separate transaction for edits that add elements.

- [x] 2.1 Flat queries, including a checked descriptor, stored incident
  edge per vertex, traversal, face neighbours, centroids, areas, normals,
  boundary flags, smoothing and per-mesh reductions. Tested through
  `runtime_shaders/flat_query.wesl`. [Gate A timings](docs/workgroup_gate_a.md).
- [x] 2.2 Caller-owned attributes use per-mesh bases. [Flip maps](shaders/workgroup/policy.wesl)
  and [insertion deltas](shaders/workgroup/insert.wesl) support transfer,
  initialization and invalidation in application shaders.
- [x] 2.3 Protected edges, vertices, faces and seams for flips and
  insertion. Children inherit feature labels on authorized edge splits.
- [x] 2.4 [Fixed-cost edit transaction](shaders/workgroup/growth.wesl) with
  stable admission, initialization, commit and publication. Tested
  with face insertion, including each resource limiting the prefix.
- [x] 2.5 Interior edge splits and arbitrary face insertion, with provenance
  and dirty marks.
  - [x] Insert a vertex anywhere inside a triangle and replace it with three
    triangles. Accept caller-supplied positions and attributes, including a
    heightfield sample at the point of maximum approximation error.
  - [x] Validate interior placement in the operation's declared geometric or
    projected domain. A point on an edge is a split of that edge.
  - [x] Preserve winding and initialise attributes through caller policies
    for [interior face insertion](examples/shaders/insert.wesl).
  - [x] [Split edges](shaders/workgroup/split.wesl), including boundary
    edges. Preserve feature labels on both pieces and chart seams.
- [x] 2.6 The [CPU builder](src/workgroup.rs) checks manifold inputs and supports
  spare rows. [Packed validation](src/workgroup/packed.rs) also checks independently
  supplied buffers, including ranges that wrap in `u32` and supplied
  attribute strides. [GPU construction](shaders/workgroup/build.wesl) for small
  meshes checks GPU-supplied counts and indices, with [tests](tests/flat_build.rs)
  for CPU agreement, capacity and retries.
- [x] 2.9 [GPU validation](shaders/workgroup/validate.wesl) checks the same
  topology as the CPU validator after host layout checks. Each workgroup
  produces a report even when its descriptor is refused. Run once on
  unverified input and again after external writes. Both validators accept
  an [optional simplicial rule](README.md#require-a-simplicial-surface).
- [x] 2.7 Refinement on top of the edits: robust planar predicates,
  constraint recovery, parent-to-child refinement, capacity growth between
  dispatches, and processing only dirty elements. Requirements are under
  [mesh algorithms](#mesh-algorithms). The adaptive heightfield example is
  this phase's acceptance case. [Progressive refinement](examples/heightfield.rs)
  covers vertex ancestry and a [nested child level](docs/heightfield.md#nested-refinement)
  with protected coarse edges and inherited materials.
- [x] 2.8 Collapses, with ID retirement and reuse. The [local topology
  check](docs/collapse.md) now agrees with a full CPU rebuild for both
  directions of the tested edges. [Row retirement and handles](docs/collapse.md#dense-rows-and-long-lived-identity)
  support generation-checked reuse and growth. The [first implementation](examples/contract.rs)
  keeps one endpoint and rewrites in place, with no new IDs at commit.
  [Concurrent contractions](docs/collapse.md#committing-many-contractions)
  claim the removed vertex and its neighbours. Multiple winners share
  one workgroup and one publication. [Simplification](docs/simplification.md)
  adds a heightfield placement rule, quadric costs and error measurement.

### Refactor phase 3 — Public runtime and standalone kernels: complete

This records the initial runtime. The [API milestones](#workgroup-api-milestones)
cover the subsequent work on how callers use it.

- [x] 3.1 [Optional WESL entry points](shaders/kernels) for construction, validation,
  topology summaries, [face geometry](docs/face_queries.md) and [bounded projected legalization](shaders/kernels/legalize.wesl),
  linkable directly from the WESL package.
- [x] 3.2 [Rust runtime](src/workgroup/gpu.rs) enabled by default with
  `workgroup-gpu` for upload, borrowed buffers, validation, summaries,
  [legalization](examples/legalize.rs) and growth with the caller's
  encoder. See the [storage and
  lifetime contract](README.md#upload-and-validate-with-wgpu).
- [x] 3.3 [README](README.md) and [examples](examples/summary.rs) start with
  the workgroup API. The [original patch guide](docs/patch_runtime.md)
  and its examples remain available with `patch-gpu`.
- [x] 3.4 The public [builder, layout and validators](src/workgroup.rs) are
  available without either GPU runtime. Reference edit models stay in tests.

### Phase 3.5 workgroup algorithms and tools

Start each algorithm with the smallest useful application. Sketch the
[three consumer cases](docs/api_design.md#phase-35-consumer-checks) together.
Apply these checks throughout 3.5a–c.

- [ ] **Prove composition.** Run all three cases outside the library.
  For instance, let a shader choose edge lengths from curvature while
  reusing the public remeshing operations.
- [ ] **Track reuse.** Update the [inventory](docs/refactor_plan.md#reusable-operations)
  with the public functions each algorithm uses, the tests covering
  them and any gaps that forced the application to duplicate work.
- [ ] **Keep iteration on the GPU where practical.** Test meshes that
  finish independently without intermediate CPU readback. Bound the work
  and storage. Use [per-mesh reports](docs/refactor_plan.md#gpu-resident-iteration)
  to distinguish convergence, stalled progress, a work limit and insufficient capacity.
- [ ] **Measure quality alongside speed.** Compare with a [sequential
  reference](docs/refactor_plan.md#quality-and-parallelism) under the same
  constraints. Where edit order matters, vary the number of edits allowed
  per round. Compare simplification error at equal achieved face counts.

The [design and acceptance cases](docs/refactor_plan.md#phase-35-workgroup-algorithms-and-tools)
describe the workloads in delivery order.

- [x] **[Checkpoint A](docs/workgroup_workloads.md).** Recorded useful
  sizes, estimated storage and measured progress for independent reads and edits. Reviewed
  five public mesh libraries and selected tests for each application.
- [x] **3.5a. Geometry, analysis and smoothing.** See [the constrained
  smoothing example](docs/api_design.md#4-smooth-a-surface-and-refresh-its-normals).
  - [x] [Constrained Laplacian steps and area-weighted normals](README.md#smooth-a-surface-and-refresh-vertex-normals)
    pass the [three consumer tests](tests/flat_smooth.rs), including
    buffer reuse, short walks and stale normals.
  - [x] [Feature classification and triangle quality](README.md#classify-features-and-measure-triangle-quality)
    feed frozen motion locks into smoothing. [Consumer tests](tests/flat_analysis.rs)
    distinguish current measurements from locks tied to the original shape.
  - [x] [Measure long walks and uneven batches](docs/smoothing.md) with
    equal total work and verified position and normal errors.
  - [x] [Bounded GPU iteration](README.md#stop-each-mesh-independently)
    stops meshes independently. [Mixed-batch tests](tests/flat_relax.rs)
    check the final residual, position versions and normals.
  - [x] [Split independent normal queries](docs/smoothing.md#splitting-read-only-normal-queries)
    across groups in a benchmark. Compare one compute pass with two.
  - [x] [Measure cooperative reduction for one long fan per mesh](docs/fan_cache.md),
    including detection, construction and selective rebuilding.
    Leave the public defaults unchanged pending broader workloads.
  - [x] [Oriented boundary loops](README.md#follow-boundary-loops) with
    constant-time successors and a WESL example that counts edges per loop.
  - [x] [Connected components](README.md#label-connected-components)
    label live vertices and [count faces per region](examples/shaders/workgroup_components.wesl)
    in one dispatch. Include isolated vertices and test long strips.
  - [x] [Manifold diagnostics](README.md#inspect-surface-topology)
    validate before counting surfaces, boundary loops and handles.
    [Check failure recovery](tests/flat_inspection.rs) in mixed batches.
  - [x] [Cotangent weights and curvature](docs/curvature.md) separate
    interior estimates from boundary turn. [Compare with an f64 reference](tests/flat_curvature.rs)
    and use a custom mask to constrain smoothing.
  - [x] [Compare Laplacian, Taubin and tangential smoothing](docs/smoothing_comparison.md)
    with the same constraints. [Rust and WESL tests](tests/flat_relax.rs)
    cover the motion rules. The Metal study checks every result against
    an independent reference and includes a control without the pin.
- [x] **3.5b. General 3D simplification.** Extend [contractions](docs/collapse.md)
  beyond the [heightfield example](docs/simplification.md). Use quadric
  error metrics (QEM), target face counts and attribute-aware costs.
  Verify protected geometry, per-corner seams and the actual approximation
  error. Report why a target could not be reached.
  - [x] [Serial fixed-endpoint reference](docs/surface_simplification.md)
    rebuilds topology and rescores original plane and scalar samples.
  - [x] [WESL endpoint scoring](docs/surface_simplification.md#scoring-endpoints-in-wesl)
    agrees with direct f64 distance tests within tolerance on Metal.
  - [x] [Check admissibility and a single GPU winner per round](tests/support/greedy.rs)
    across mixed targets, seam policies and refusal cases.
  - [x] [Compare bounded batches with all compatible winners](docs/surface_simplification.md#concurrent-edits-in-one-workgroup),
    including mixed mesh targets, constraints, work limits and resource failures.
  - [x] [Mark vertices, edges, faces and polylines](README.md#mark-vertices-edges-and-faces).
    Check [road edges](docs/surface_simplification.md#protect-a-road) across
    compaction against an identical mesh with no explicit pins.
  - [x] [Measure throughput, surface distance and scalar error](docs/simplification_comparison.md)
    at matched face counts on an open terrain and a closed ring.
  - [x] Exercise the [public WESL module](shaders/workgroup/simplify.wesl)
    from a downstream shader with host pins and a GPU contour policy.
  - [x] Exercise [Rust defaults](tests/support/simplify.rs) from outside the
    library, including protected geometry, explicit stop reasons and reuse
    in a larger pipeline.
- [x] **3.5c. Uniform isotropic remeshing.** [Remesh toward a target edge
  length](docs/refactor_plan.md#35c-remesh-toward-a-target-edge-length).
  - [x] [Bounded closest points](docs/projection.md) on an immutable set of
    original triangles. Check points, IDs and weights against f64.
  - [x] [Project free vertices in one workgroup](docs/projection.md#project-a-whole-mesh-in-wesl).
    Keep pins fixed and refuse the entire mesh if a required query fails.
    Test independent stops.
  - [x] [Capture and project in Rust](docs/projection.md#reuse-a-surface-from-rust).
    Reuse a captured surface across layout changes.
  - [x] [Check a uniform remeshing reference on the CPU](docs/uniform_remeshing.md).
    Exercise locks, rollback and sampled surface errors in both directions.
  - [x] [Select a split, collapse or flip in WESL](docs/uniform_remeshing.md#select-one-edit-in-wesl).
    Check every lane against a serial search, including protected edges.
  - [x] [Apply all three edits on a private mesh](docs/uniform_remeshing.md#apply-a-topology-trial-in-wesl).
    Preserve chart boundaries, marks and vertex IDs across row moves.
  - [x] [Evaluate projected motion before publication](docs/uniform_remeshing.md#evaluate-projected-motion-in-wesl).
    Check face orientation and optional two-way surface samples after each attempt.
  - [x] **Numerical correctness milestone.** [Require safe Metal arithmetic](docs/numerical_contract.md)
    in the runtime, expose the same setup to WESL consumers and audit
    which predicates are exact, filtered or approximate.
  - [x] [Publish bounded rounds](docs/uniform_remeshing.md#drive-the-rounds-in-wesl)
    with split, collapse, flip, tangential relaxation and projection.
    Expose pins, protected edges, chart labels and surviving IDs.
  - [x] [Report final quality and remaining violations](tests/support/remeshing.rs)
    with sampled deviation in both directions. [Grow and retry](examples/remesh_surface.rs)
    against the same original surface.
- [ ] **3.5 verification and follow-up.** [Compare compiler modes](docs/numerical_contract.md#verification-sweep),
  check geometry against independent references and measure cost on
  larger sets of open, closed and creased meshes. Compare an adaptive
  length field with the uniform baseline after those measurements.

### Phase 3.6 prepared geometry, direct mesh Booleans and SDFs

**BLUF.** Phase 3.6 delivers [direct mesh-to-mesh Booleans](docs/mesh_booleans.md)
on the workgroup tier. Cut intersecting triangles, preserve retained
triangles away from the cut and reuse one prepared pair across operations.
The exact 3.6 cut remains a reference for [3.8 precision tests](docs/boolean_precision.md).
The [measured shortcuts](docs/boolean_benchmarks.md) remain experimental.
Signed distance fields (SDFs) provide a separate path for extraction, blending
and optional draping. Mesh Booleans require no grid or cell size and
never fall back to sampling. [Design and acceptance tests](docs/roadmap_mopmesh_sdf.md#phase-36-delivery-and-acceptance).

- [x] **3.6a. [Prepared geometry](docs/prepared_geometry.md).** Extend
  the 3.5c reference surface with reusable, optional query capabilities.
  - [x] Capture optional vertex and directed edge IDs and build a
    face-order Nibe BVH. Compare nearest points with a full scan and
    [independent CPU reference on Metal](tests/flat_prepared.rs).
  - [x] [Pick a face and list overlapping triangle boxes](docs/prepared_geometry.md#pick-a-face-or-list-box-candidates).
    Test endpoint ties, touching boxes, counting and capacity retry.
  - [x] Preserve source identities, face normals and areas. Track snapshot,
    topology and position changes through [reuse, refit and rebuild](docs/prepared_geometry.md#refresh-after-moving-vertices).
  - [x] [Compare snapshot layouts](docs/prepared_benchmark.md#isolate-the-representation).
    Retain expanded triangles for repeated queries.
  - [x] [Measure BVH build, refit and query ordering](docs/prepared_benchmark.md).
    Test capture cost, reuse and peak buffer sizes on Metal.
  - [x] [Confirm triangle contacts and detect self-intersections](docs/triangle_contact.md).
    Check adjacent faces for overlap beyond their shared edge or vertex.
  - [x] Report components, watertightness, orientation, degeneracies
    and contact checks together. Keep open surfaces usable for unsigned queries.
  - [x] Deliver [containment and on-demand signed distance](docs/solid_queries.md)
    for checked solids. Refuse unresolved crossings.
  - [x] Test [closest-feature pseudonormals](docs/solid_queries.md#compare-nearest-feature-signs)
    against independent references.
    Leave persistent mesh-to-SDF baking unscheduled.
- [x] **3.6b. [Robust intersection predicates and constructions](docs/roadmap_mopmesh_sdf.md#36b-robust-intersection-predicates-and-constructions).**
  [Construct and order shared cuts](docs/cut_constructions.md) with
  integer arithmetic. Detect distinct cuts that round to the same `f32`.
- [x] **3.6c. [Intersection curves and corefinement](docs/roadmap_mopmesh_sdf.md#36c-intersection-curves-and-corefinement).**
  Find candidate pairs with the BVH. Expose shared curves, resolve
  coplanar overlap and split both surfaces using the same cut identities.
  - [x] [Count candidate pairs and expose shared intersection curves](docs/intersection_curves.md)
    with source identities in Rust and WESL.
  - [x] [Triangulate both faces](docs/corefinement.md) with shared constraints and validate the result.
- [x] **3.6d. [Region classification and direct mesh Booleans](docs/roadmap_mopmesh_sdf.md#36d-region-classification-and-direct-mesh-booleans).**
  Label connected faces with caller-defined edge barriers. Reuse one
  prepared pair for union, intersection, both differences and XOR in
  Rust and WESL. Preserve seams, attributes and untouched triangles.
  - [x] [Label face regions](README.md#label-face-regions) and
    [classify the split pair](docs/classification.md) with one probe
    per noncoincident region.
  - [x] [Select and validate the direct Boolean](docs/mesh_booleans.md).
    Keep face and corner provenance, including the reversed cavity.
  - [x] **[Tolerance experiment](docs/tolerance_experiment.md).**
    Swept closing gaps and filling holes under two independent limits.
    Bounded shortcuts cut a convex bore faster in the measured fixtures.
    The [repeated-cut results](docs/boolean_benchmarks.md) support keeping
    the controls experimental.
- [x] **3.6e. [SDF to mesh](docs/roadmap_mopmesh_sdf.md#36e-compare-surface-extractors).**
  [Compared both extractors](docs/field_extraction.md) on identical
  grids. Default to checked Marching Cubes. Offer Surface Nets for
  lower cost. Refuse unproved trilinear configurations.
- [x] **3.6f. [Field composition and smooth blending](docs/roadmap_mopmesh_sdf.md#36f-field-composition-and-smooth-blending).**
  [Blend fields](docs/field_composition.md) from analytic shapes, grids
  and on-demand prepared distances. Tested bridge formation, singular
  contacts and sampling failures across widths and cell sizes.
- [x] **3.6g. [Draped envelopes](docs/roadmap_mopmesh_sdf.md#36g-draped-envelopes-and-morphological-closing-optional) (optional).**
  [Compared closing with smooth union](docs/closing.md) on two separated
  spheres and a grooved block. Verified each node against a CPU ball test.
- [x] **3.6h. [Repeated operations and end-to-end benchmarks](docs/roadmap_mopmesh_sdf.md#36h-repeated-operations-and-end-to-end-benchmarks).**
  [Two nine-cut sequences](docs/repeated_booleans.md) verify published
  geometry, topology and attributes at every step. [Timing, memory and
  measured drift](docs/boolean_benchmarks.md) cover reuse, retries,
  batch size and validation limits. These 3.6 runs used the original
  no-repair policy, superseded by [3.8](docs/boolean_precision.md).
- [x] **3.6i. [Faster direct mesh Booleans in one workgroup](docs/boolean_verification.md).**
  - [x] Compared fresh, reused and repeated cuts with the original
    shaders in two 21-round runs. Checked successes and refusals.
  - [x] Balanced fragments across lanes, rejected disjoint boxes earlier
    and bounded verification and classification separately.
  - [x] Measured contact reuse on unchanged input faces. Recorded
    [decisions for Checkpoint B](docs/boolean_verification.md#what-to-do-next)
    on traversal, repeated checks, filters, repair and tolerance.
- [x] **3.6j. [Matched seams and tolerance](docs/boolean_seams.md).**
  - [x] Compare exhaustive and indexed exact verification. Give a direct
    weld perfect correspondence and check it against full corefinement.
  - [x] Try removing short edges and redundant vertices along the seam,
    including unequal loop sizes. Guard creases, orientation and topology.
  - [x] Measure automatic alignment with bounded drift and exact fallback.
    Include discovery, input capture, output checks and failed attempts.
- [x] **3.6k. [Early matching and Boolean cleanup](docs/boolean_matching.md).**
  - [x] [Snap and simplify](docs/boolean_matching.md) before exact subdivision, verify the changed
    geometry and fall back on unmatched inputs in one workgroup per pair.
  - [x] Measure [avoided cuts, fragment checks, failures and wall time](docs/boolean_matching.md#measured-results).
  - [x] In a single workgroup, collapse short segments and simplify
    near-planar cuts before the first output build.
  - [x] Track introduced edges, weld failures and corner donors. Protect
    triangle groups, UVs, normals and topology. Certify the edited mesh.
  - [x] Benchmark each control and the combination against exact selection.
    Record [latency, edit counts and triangle quality](docs/boolean_cleanup.md#measured-results).
- [x] **3.6l. [Partial seam matches in one workgroup](docs/boolean_rounds.md).**
  - [x] Retire late snapping. Keep short-edge removal and planar simplification.
  - [x] Compare single-pass matching, longer intervals, independent loops
    and bounded rounds with exact fallback. Include failed proposals.
  - [x] Separate the cost of combined verification from final output
    checks and measure validation at 64 and 256 lanes on one dense pair.
  - [x] [Choose validation widths](docs/boolean_validation.md) across
    small, dense, sparse, batched and reused geometry. Keep one workgroup
    per mesh and all final checks.
- [x] **[Fragment verification before 3.6m](docs/fragment_verification.md).**
  - [x] 2a. Time traversal, link construction and exact contact separately.
  - [x] 2b. Compare the exhaustive scan with prepared BVHs for unchanged
    bounds and conservative current bounds after snapping. Check the full
    candidate set, directed links, barriers, winding and refusals.
  - [x] 2c. Test whether a symmetric predicate can be shared safely.
    Measure total time including index updates, memory and any retries.
  - [x] Promote the one-sided scan. It saved 5–22% on exact workloads.
    Preserve both directed link checks, the work cap and the first
    observed fault. An exhausted owner can leave a collision unobserved.
    Either refusal blocks selection.
  - [x] [Measure adaptive BVH selection](docs/fragment_verification.md#adaptive-bvh-selection)
    against the one-sided scan. A MopMesh capacity check plus a live
    fragment count saved up to 19% on dense pockets. This count-only
    policy stays experimental. No change to Nibe.
- [x] **3.6m. [Whole-boundary matching after 3.6l](docs/boolean_whole.md).** Ran both experiments
  on direct mesh Booleans with one workgroup per pair per stage.
  - [x] Adapt [Biermann, Kristjansson and Zorin’s boundary refinement](https://cims.nyu.edu/gcl/papers/biermann2001abo.pdf#page=6).
    Establish a common ordering along the crossing curve. Snap close
    counterparts and split either side wherever a counterpart is missing.
    Charge discovery of that curve, including any cuts needed to find it.
  - [x] Adapt [Schmidt and Brochu’s adaptive zippering, §3.2](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=3).
    Move both loops simultaneously toward their nearest counterparts.
    Split stretched edges, collapse short edges and search again.
    Weld when each vertex has a unique, reciprocal partner and the
    loops agree in order. Stop on stalled progress or a spent budget.
  - [x] Compare each with 3.6l and exact cutting on uneven, offset and
    curved loops, sparse or missing anchors, and nearby competing loops.
    Track successful welds, drift from original donors, rounds, edits,
    triangle quality, failed attempts and total time through validation.
    Refresh bounds after motion. Protect attributes, verify the combined
    geometry and retry from immutable inputs on refusal. Use strict Metal
    math with fast math disabled.
  - Both whole-loop trials welded 11 of 13 pairs. Wider discovery with
    3.6l direct insertion got 10 without increasing permissible travel.
    Consistent ring selection worked on the offset cutter.
  - [x] [Combine wider discovery with consistent boundary selection](docs/boolean_combined.md)
    in the same workgroup. The combined matcher welded 11/13 original
    pairs and all five cases designed to stress offsets and side selection.
    Wide search alone welded 11/18 overall. Two competing-loop cases
    still retried exact cutting.
    Keep this experimental pending broader coverage and quality checks.
  - [x] [Choose sides independently and improve short splits](docs/boolean_strips.md).
    On 22 pairs, the local matcher welded 17 completely. Adding the
    residual cutter retained three partial welds. Two pairs retried
    the full exact cut. On the offset uneven mesh, spacing the two
    inserts raised minimum triangle quality from 0.036 to 0.279
    within the same 0.1 motion limit. These timings measured one
    pair at a time.
  - [x] Promote [independent boundary selection and short split spacing](docs/boolean_matching.md)
    to `match_seams`. Keep a fixed label snapshot per pass and the
    original travel limit per donor. Support up to seven inserts on one
    edge per face. Require complete coverage for the public shortcut.
    Rejected pairs retry the original exact cut independently.
  - [x] [Benchmark partial welding in batches](docs/boolean_batches.md)
    of up to 32 independent jobs, one workgroup per pair per stage.
    On M1 Max, 32 partial welds saved 18% of wall time. With 31
    partial welds and one ordinary full cut, time rose by 16–17%.
  - [x] [Share the first subdivision and verification pass](docs/boolean_shared.md)
    across known full cuts and partial welds. In a new three-way
    comparison, the 31 partial welds plus one known full cut took
    7% less time than production and 20.2–21.5% less than separate
    verification. Extra buffers fell from 84 MiB to 264 KiB for
    these 32 pairs. A forced collision in a batch of 16 still added
    28–29% over production. Keep partial welding experimental.
  - [x] [Test the matcher and direct cuts on real models](docs/boolean_corpus.md).
    No real placement reached partial verification. In the main set,
    20 of 134 intersecting placements produced a validated difference.
    The splitter refused 102 for precision and 12 for its vertex limit.
  - [x] [Diagnose the refusals and retry failed faces with local
    diagonal flips](docs/boolean_diagonals.md). The same 134 placements
    now yield 51 validated differences, 59 precision refusals and 24
    vertex-limit refusals. Keep intersection points, shared coplanar
    triangulations, triangle quality limits and all publication checks.
  - [x] [Measure 32-vertex faces and trace early weld proposals](docs/boolean_capacity.md).
    Five additional placements passed, with 35.9% more per-face storage
    for the affected buffers. Keep the compact layout for production.
    Of 134 placements, 79 stopped at boundary selection and none
    reached weld validation. Investigate closed boundaries and selective
    wider retries before expanding the default allocation.
  - [x] [Skip empty candidate ranges during splitting](docs/boolean_lookup.md).
    A 4 KiB workgroup index preserved the raw split bytes on all 134
    placements. On the 51 valid differences it saved a median 11.3%
    in splitting and 2.1% overall. Verification still takes the most time.
  - [x] [Repair the masked contact band before matching](docs/boolean_boundary.md).
    One-ring growth cleared 63 pinched boundaries. Neither matcher
    welded any of the 134 real placements. Even choosing separate
    rims per operation left gaps above the two-sided movement budget
    wherever both rims existed. Keep growth experimental.
  - [x] [Retry an entire failed face with new diagonals](docs/boolean_retile.md).
    Search fixed seven individual faces. Every precision-refused
    placement still contained another face with no acceptable triangle
    on a required edge. Keep the existing local flips. Further gains
    require changing points, constraints or arithmetic on those faces.
  - [x] [Retry only promising wide splits](docs/boolean_retry.md).
    Reusing exact cuts with a GPU veto reduced 24 retries to eight
    while retaining all five additional valid differences. Summed wall
    time beat always-wide by 6.0% in the original singleton study.
  - [x] [Gate indexed verification by observed traversal cost](docs/boolean_adaptive.md).
    Offer adaptive selection for spatially ordered pairs. Keep scans
    as the default for the mixed corpus.
  - [x] [Support wide rows and GPU retries in direct Boolean batches](docs/boolean_width.md).
    Both opt-in policies recovered five differences. Adaptive saved
    1.35% in total against wide at the same memory cost, losing all
    six batches with retries. Keep compact as the default.
  - [x] Consolidate [Boolean benchmark controls](docs/boolean_width.md#reproduce).
    Share the case list, timings, production layouts and verifier
    entry point. Preserve the host retry reference and historical
    data. Remove the singleton allocation workaround.

### Phase 3.7 Boolean effort and optional validation

**BLUF.** A Boolean returns an ordinary indexed mesh. Effort controls
construction work. Tolerance controls additional seam cleanup. The caller
can use the mesh immediately, run checks such as
`mesh.validate(Checks::MANIFOLD | Checks::CLOSED | Checks::SELF_INTERSECTION)`,
or explicitly request solid certification. Construction never runs final
validation. [Design, evidence and acceptance tests](docs/roadmap_boolean_effort.md).
The [3.8 precision decision](docs/boolean_precision.md) supersedes
the original zero-motion policy.

**Completed experiments and first implementation**

- [x] **3.7a.** [Measure construction work](docs/boolean_effort.md#where-the-time-goes)
  on 134 placements. Keep diagonal repair. Keep omission of fragment
  contact tests experimental.
- [x] **3.7b.** [Audit stored geometry](docs/boolean_slivers.md) across
  four selections. Report topology, contact, winding, triangle quality
  and sampled region agreement separately.
- [x] **3.7c.** [Reuse proved contacts](docs/boolean_effort.md#can-we-inherit-unchanged-contacts)
  from one immutable, certified operand. Compare against exhaustive
  and adaptive verification, including proof cost.
- [x] **3.7d.** [Test seam tolerance](docs/boolean_effort.md#what-does-a-distance-budget-buy).
  Short seam collapses recovered 18 more checked differences on top
  of 74 with deferred quality and wide storage. No real placement
  qualified for an early weld.
- [x] **3.7e.** [First Rust and WESL implementation](docs/mesh_booleans.md#choose-construction-work).
  Measured contact reuse, deferred triangle quality, indexed previews
  and checked output. Step f replaced that API.

**Completed in one workgroup per job per stage**

- [x] **3.7f.** [Return an ordinary mesh](docs/mesh_booleans.md#choose-construction-work).
  Replaced preview and automatically checked entry points without
  compatibility wrappers. Effort below 0.25 skips independent fragment
  contact checks. All settings retain diagonal repair. Setting a positive
  tolerance enables short-edge cleanup.
- [x] **3.7g.** [Make mesh validation composable](docs/mesh_validation.md).
  Seven independent flags report verdicts and witnesses for indexed meshes.
  Solid preparation remains an explicit request.
- [x] **3.7h.** [Replay deferred fragment checks](docs/boolean_design.md#check-a-retained-split).
  A retained split beat rebuilding on the bunny and teapot. Immediate
  verification finished sooner. Retention stays experimental.
- [x] **3.7i.** [Check Boolean fidelity](docs/boolean_design.md#check-the-intended-region).
  A misplaced cavity passed all seven checks and a volume identity.
  Independent probes detected it.
- [x] **3.7j.** [Integrate and benchmark the API](docs/boolean_design.md).
  Compared construction, selected checks and explicit preparation.
  Verified wide retry, seam collapse, sub-ULP limits and attribute guards.

### Phase 3.8 Faster direct mesh Booleans

**Beat CGAL on one warm bunny minus teapot difference.** The fastest
[measured CGAL result](docs/boolean_corefinement_study.md#what-cgal-actually-did)
was 3.66 ms. MopMesh Fast took 190.41 ms. Treat 10 ms as an intermediate
milestone. [Remeasure both on the same machine](docs/roadmap_boolean_corefinement.md#beating-cgal)
and report Fast, Verified and batch throughput separately.

**Support two ways to compose Booleans.** Provide a callable WESL
function for a complete indexed result inside a caller's workgroup
in one dispatch. Let callers who want multiple results keep a
prepared pair and select again without repeating intersection,
subdivision or classification. Test fusion alongside workgroup
scheduling, even while the single-result target is still out of reach.

**Build the neighbors as we split the mesh.** Keep the prepared inputs,
consistent feature identities and reusable pair data. Replace
the all-triples turn table and global neighbor search on ordinary cuts.
Use CGAL as an algorithmic reference and an independent CPU comparison.
Implement the Rust and WESL algorithms independently, without copying CGAL
code or adding a runtime dependency.

**Select before triangulating where possible.** The
[Manifold study](docs/boolean_manifold_study.md) suggests sharing
crossings and membership, then building only the requested boundary.
Test it against full subdivision with one and four selections. Port
useful Manifold routines under their Apache 2.0 terms. Keep the
[working precision](docs/boolean_precision.md) explicit in both paths.

**Share a sparse subdivision for multiple outputs.** In the
[three-library comparison](docs/boolean_trueform_study.md), Manifold
was fastest on one prepared difference (1.26 ms). Trueform was fastest
on all four results (2.11 ms). Its graph stored children for just 187
of 2,150 faces. Test both schedules before fixing the storage layout.
Use Trueform for ideas and timing only. No code ports or dependency.

The [study](docs/boolean_corefinement_study.md) separates measurements
from hypotheses. The [implementation plan](docs/roadmap_boolean_corefinement.md)
defines the comparisons, failure paths and promotion criteria.
The [3.8 measurements](docs/boolean_performance.md) track work in progress.

- [ ] **3.8a. [Reproduce the baseline](docs/roadmap_boolean_corefinement.md#38a-baseline-and-low-risk-changes).**
  Time construction by stage. Test live labels and cheaper partner reads.
  Compare automatic precision with the original no-repair control.
- [ ] **3.8b. [Prepare adjacency and trace cuts](docs/roadmap_boolean_corefinement.md#38b-prepared-adjacency-and-cut-paths).**
  Share directed crossing events, test early classification and bypass
  separated pairs beyond the working resolution and permitted travel.
- [ ] **3.8c. [Build links locally](docs/roadmap_boolean_corefinement.md#38c-local-links-and-sparse-storage).**
  Compare every directed link against the current verifier before changing triangulation.
  Keep unchanged faces implicit and allocate children only for changed faces.
- [ ] **3.8d. [Triangulate along cut paths](docs/roadmap_boolean_corefinement.md#38d-triangulate-cut-faces).**
  Compare selected loops, polygon ear clipping and incremental constrained triangulation.
  Share work on the busiest faces within the group.
- [ ] **3.8e. [Filter expensive predicates](docs/roadmap_boolean_corefinement.md#38e-filtered-predicates-and-nibe).**
  Prove simple zeros and bound `f32` error. Count remaining decisions before
  testing `f48` or higher precision in Nibe against direct integer fallback.
- [ ] **3.8f. [Classify from the seam](docs/roadmap_boolean_corefinement.md#38f-classification-and-selection).**
  Compare early selection with one shared classification for all four outputs.
  Retain containment and coincidence handling.
- [ ] **3.8g. [Reduce verification work](docs/roadmap_boolean_corefinement.md#38g-independent-contact-verification).**
  Measure the verified default separately. Require proof before omitting any contact.
- [ ] **3.8h. [Integrate and decide](docs/roadmap_boolean_corefinement.md#38h-integration-and-promotion).**
  Rerun CGAL, Manifold and Trueform for one and four outputs.
  Check wall time, throughput, storage, refusals and region fidelity.
  Publish the measured policy in Rust and WESL.

### Checkpoint B

- [ ] **After 3.8.** Compare full 3.5–3.8 pipelines on one large
  connected mesh and batches of smaller ones. Identify the limiting
  operation, expected benefit of partitioning, quality requirements and
  costs the device tier must beat. Keep improving the workgroup tools
  if no measured workload warrants a general scheduler.

The constrained triangulation experiment is local to a cut face. A
general triangulation API, Loop subdivision and midpoint subdivision
remain unscheduled.

### Refactor phase 4 — Device tier on the kernel: paused after G2

General partitioning, ribbon updates, slicing and a public device
interface wait for Checkpoint B. Keep the
[legacy runtime](docs/patch_runtime.md) frozen and tested meanwhile.

- [ ] 4.0 Design and spike: ribbons and ownership over flat patches, IDs,
  the cross-patch protocol (including the review of bid-then-act against
  RXMesh's try-lock loop, deferred from legacy phase 5), partitioning,
  allocation across patches, slicing and failure recovery, and what a
  valid mesh and containment mean across patches and which validator
  checks them. The [two-patch experiment](docs/device_pair.md) covers
  strict local validation, global identity, owner fans and replica checks.
  A [cross-patch split](docs/device_pair.md#splitting-one-seam-edge)
  preserves both originals on insufficient space or a failed trial and
  [retries after growth](docs/device_pair.md#growth-and-one-retry).
  The [junction experiment](docs/workgroup_next.md#phase-40-experiment)
  validates three and four copies, resolves competing seam splits and
  publishes disjoint winners together. A failed trial preserves its
  source and a capacity refusal can retry once after growth.
  - [x] [A–D](docs/workgroup_next.md#phase-40-experiment) Reference, GPU
    validation, contention, failure recovery and bounded retry on fixed fixtures.
  - [x] [E](docs/workgroup_next.md#e-measure-the-cost-before-defining-the-device-api)
    Measure editing, validation and copying with one or four patches per
    mesh. Compare full and queued bids over three rounds on fixed partitions.
  - [x] [F. Independent consumers](docs/workgroup_next.md#f-turn-the-evidence-into-an-api)
    distinguish published splits from bids, resolve midpoint replicas and
    recover from capacity refusals on the paired junctions. The private
    experiment supports both a single submission and sizing after readback.
  - [x] [G1. Face queries](docs/face_queries.md#compare-the-two-runtimes)
    measured on Metal with the public APIs and a fused patch control.
  - [x] [G2. Flip comparison](docs/flip_comparison.md) measured throughput,
    refusals and residual work on larger shared inputs on Metal.
  - [ ] After Checkpoint B, exercise arbitrary partitions, changing
    ownership, ribbon maintenance and repeated edits. Test slicing and
    scheduling with a real consumer before choosing a public format.
- [ ] 4.1 Build it: queries and flips at parity with the legacy tests, plus
  cross-patch splits and insertions, patch slicing and capacity growth
  across patches with their own acceptance tests.
- [ ] 4.2 Construction of large meshes on the GPU, with no mandatory CPU
  readback (see the legacy [GPU construction follow-ups](#gpu-construction-follow-ups)
  for what the existing build taught).
- [x] The [workgroup test harness](docs/workgroup_next.md#independent-workgroup-tests)
  runs and exports its shaders independently of `patch-gpu`.
- [ ] 4.3 Remove the legacy patch code once 4.1's tests pass.

### Refactor phase 5 — Switchover guidance: not started

- [ ] Benchmark both tiers on the same meshes from about 1 K to 2 M faces,
  alone and in batches, on at least two GPUs and backends.
- [ ] Publish where the device tier starts to win, and why.

## Legacy patch code: record

What was built before the refactor, kept for its measurements and decisions.
Legacy phases 0 to 6 are kept as they were written, apart from status notes.

- Phase and milestone numbers in this section are the old numbering. The old
  phases 7, 8 and 9 are now [Mesh algorithms](#mesh-algorithms),
  [Measurement and portability](#measurement-and-portability) and
  [Release](#release).
- Unchecked items about the patch code are frozen: not scheduled, and either
  superseded by a refactor phase (noted where so) or revisited in refactor
  phase 4.
- Two unchecked items are not about the patch code and stay live. Curating
  benchmark meshes (phase 0 below) is needed by refactor phase 5.
  Non-blocking construction and editing (under GPU construction follow-ups)
  is a requirement on the new tiers, scheduled at refactor steps 1.6, 2.6
  and 4.2.

### 0 — References: mostly complete

- [x] Record RXMesh and OpenMesh revisions and retain upstream license notices.
- [x] Use Alum as a best-effort CPU oracle and development dependency. We
  accept differences from it; edits that don't match Alum's operations are
  checked against project CPU models instead (decided 27 November 2026).
- [x] Download OpenMesh and build OpenMeshCore as a secondary reference.
- [x] Add synthetic correctness fixtures.
- [ ] Curate reproducible benchmark meshes, sizes, provenance and licenses.
- [ ] Configure CUDA RXMesh execution for matched reference benchmarks when hardware is available.

OpenMesh is not connected through Rust FFI; current comparison tests use Alum.
See [reference setup](prior_art/REFERENCES.md).

### 1 — Infrastructure: prototype foundation complete

- [x] Integrate Rust/wgpu with caller-owned devices, queues and command encoders.
- [x] Compile WESL and export a Cargo shader package for independent downstream linking.
- [x] Separate reusable `shaders/` modules from concrete `runtime_shaders/` bindings.
- [x] Provide an importable 64-lane scan collective and hierarchical GPU scan.
- [x] Validate shaders with Naga; run GPU tests explicitly, failing if no adapter is available.
- [x] Check arena/result sizes, scalar addressing and relevant dispatch limits.

Errors are consolidated into `GpuError` and pipeline setup shares one private
helper module. Device-profile selection and scratch/pipeline reuse across
queries still need measurement; these are follow-up hardening tasks, not
evidence of production readiness.

### 2 — Static topology: connectivity complete; broader acceptance open

- [x] Validate oriented manifold triangle inputs, including supported boundaries.
- [x] Build deterministic partitions, EV/FE connectivity, vertex-star ribbons and ownership.
- [x] Provide patch/local handles and canonical host/GPU vertex attributes.
- [x] Implement GPU FV, EV/EF, VF, VE/VV, FF and edge-diamond results.
- [x] Document canonical IDs, ordering, strides, sentinels and empty-buffer behavior.
- [x] Verify query results across patch sizes against Alum, including repeated execution.
- [x] Run downstream boundary and neighborhood compositions using the public WESL package.
- [x] Add canonical edge and face attributes with identity checks and reference tests.
  One generic `Attribute<E, T>` / `GpuAttribute<E, T>` keyed by handle type,
  as in RXMesh; query results are GPU attributes.
- [x] Review the static API and buffer contracts before expanding them further.
- [x] Stage topology in workgroup memory and evaluate patch-local traversal.
  Done in legacy milestone 3 (see the
  [legacy milestones](#legacy-milestones-record)).
- [x] Measure locality against an unpartitioned GPU baseline. The first
  [baseline](docs/baseline_benchmark.md) showed no benefit. After staging,
  at 2.1 M faces and patch size 512, the arena beats the flat layout on
  shuffled meshes (edge records 0.37–0.43x, batched adjacency 0.69–0.71x)
  and is level with it in input order, at 65–75 B/face against 36 flat.

### GPU construction follow-ups

The GPU build is public as `GpuMeshBuilder` (see the
[strategy](docs/gpu_build_strategy.md) for how it works and is tested).

- [ ] **Non-blocking GPU construction and editing.** Extend the existing
  asynchronous-build follow-up into an end-to-end GPU-resident path: keep
  validation, live counts, edit results and indirect dispatch arguments on
  the GPU, with no mandatory CPU readback between processing and rendering.
  `build` currently waits for validation; retain validation in the new path
  and gate dependent GPU work on its result. Extend the GPU pending counts
  and indirect dispatches already used by cross-patch edit rounds. Support
  constructing editable meshes directly from GPU-generated geometry, without
  an intervening CPU mesh or mandatory count/status readback. Expose
  optional asynchronous status inspection for callers that need diagnostics.
  Verify invalid input, empty output and failed edits cannot trigger invalid
  downstream processing or rendering.
  The [workgroup example](examples/generated.rs) covers this path through
  actual indexed draws, including stale edit results and a corrupted mesh.
  Large-mesh construction and cross-patch scheduling remain in 4.2.
- [x] **Host writes for GPU-built attributes.** `GpuAttribute::write_values`
  replaces an attribute from a slice, for meshes with no CPU attributes.

- [ ] **Port more build logic into `shaders/`** (corner grouping, the fan walk,
  patch membership, local-ID lookup) when editing shows the interfaces it
  needs. Only value-level helpers have moved so far (`shaders/build/`).
- [ ] **Move CPU code used only to check the GPU behind a feature.** The
  public Rust API is for running the GPU shaders, not for running the
  algorithms on the CPU. Comparison-only CPU code (the alternative split
  methods, the explicit split, the arena validator, and eventually
  `MeshBuilder` itself if the GPU build replaces it) should sit behind a
  non-default feature such as `cpu-reference`, used by the tests. Until then
  it stays crate-private.
- [ ] **Revisit the edge ID ordering promise.** Ascending (smaller, larger)
  vertex-pair order costs a per-vertex count, scan and rank pass on the GPU.
  Once the GPU build is benchmarked, measure that cost and check whether
  callers still need stable, face-order-independent IDs; if not, numbering
  edge leaders in corner order is cheaper.
- [ ] **Check whether an RXMesh-style split is needed.** Lloyd iterations
  (`prior_art/RXMesh/include/rxmesh/patcher/`) give compact, near-equal
  patches. Deferred: build it only if the GPU build benchmark shows Morton
  patches hurting ribbon overhead or query times. First benchmark (2.1 M
  faces): Morton within 2–3% of breadth-first on ribbon overhead, query times
  within noise except centroids (+19%); not needed yet. Re-check on real,
  irregular meshes.
- [ ] **Speed up the GPU build further.** Done so far: one workgroup per
  patch-row sort, and a header kernel instead of a mapped arena (2.1 M
  faces: 173 → 145 ms; 32 K faces: 24 → 12 ms). Remaining: patch contents
  is still 63 ms at 2.1 M faces, mostly outside the sort (member writes,
  grouping, local-ID binary searches); at 32 K faces the 8-pass Morton sort
  and per-dispatch overhead keep the GPU build slower than the CPU path and
  Alum. Do the profiling item below before the next round.
- [ ] **Profile the GPU build per kernel.** The benchmark's stage breakdown
  submits and waits per stage, which hides which kernel inside a stage is
  slow. Test builds can now time every compute pass: install
  `pipeline::instrument::PASS_TIMESTAMPS`, as the baseline benchmark does.
  Record per-kernel times for each grid size and split in the benchmark doc
  before choosing the next optimization.
- [ ] **Fix the GPU build's slowdown on high-valence vertices.** A 2.1 M-face
  UV sphere (two poles of valence 1448) builds in 3.1 s against 109 ms for a
  grid, while the CPU build is unaffected. It falls with patch size (522 K
  faces: 1170 ms at patch size 32, 100 ms at 512) and on shuffled input, so
  it likely comes from patches whose ribbons hold a pole's whole fan.
  Profile per kernel on the sphere first.
- [ ] **Maybe: a fully deterministic GPU path that matches the CPU exactly.**
  An optional mode keeping every intermediate in canonical order (sorted
  corner and patch rows) with a split the CPU can reproduce bit for bit
  (input order, or integer-exact Morton keys). It would restore word-for-word
  CPU comparison at some speed cost, and could serve callers who need results
  identical to the CPU builder. Decide after the fast path is benchmarked.

### Static API review follow-ups

Deferred findings from the milestone 1 review, to settle with measurements:

- [ ] **Shared face-vertex intermediate (P2).** `VertexFaceQuery`,
  `AdjacencyQuery` and `FaceCentroidQuery` each compile and run their own
  `FaceVertexQuery` (and two compile their own scan). Measure before adding
  shared-intermediate inputs.
- [ ] **Per-call allocation (P3).** Every `encode` allocates outputs,
  scratch and uniform buffers; the scan allocates one uniform per level.
  Measured in the [baseline](docs/baseline_benchmark.md): batched adjacency
  creates 16 buffers per call, and at 2.1 M faces its wall time exceeds
  summed GPU pass time by about 8 ms on either path. That is 73% of the
  flat path's wall time. The gap also includes encoding and inter-pass gaps.
  Measure reusable buffers against it.
- [ ] **Selective adjacency (P4).** `AdjacencyQuery` always computes VE/VV,
  FF and diamonds together. Measure selective execution.
- [ ] **Explicit counts in two shaders (L3).** `face_centroids.wesl` and
  the benchmark's `baseline_face_neighbors.wesl` bound loops with `arrayLength`, so they need
  exact-size inputs. Switch to explicit counts when buffers are pooled or
  oversized.
- [ ] **`missing_docs` (D-1).** Enable it for the public API in the release
  phase.

### 3 — Static algorithms: operators implemented and measured

- [x] Implement face centroids and a reusable edge-length helper.
- [x] Validate weighted boundary lengths and neighborhood statistics in downstream examples.
- [x] Add face/vertex normals and face areas with documented numerical behavior.
  Vertex normals are area-weighted (Alum's "accurate" weighting), gathered
  over VF rows because WGSL has no float atomics; RXMesh scatters with
  edge-length weights instead. Their sum order follows the unordered VF row,
  so results may differ in the last bits between runs; measure the cost of
  a fixed order before promising more. Costs are in the
  [baseline report](docs/baseline_benchmark.md#queries-without-a-twin):
  2.4 ms at 2.1 M faces, 10.4 ms with shuffled IDs.
- [x] Add reductions and smoothing, including boundary policies and reference checks.
  Following RXMesh: whole-attribute `ReduceQuery` (sum/min/max for f32, u32,
  i32) and `DotQuery`, like its `ReduceHandle`; `SmoothQuery` takes an
  optional fixed-vertex mask, and `BoundaryQuery` supplies boundary flags for
  it, like the `v_boundary` attribute in RXMesh's remesh smoothing. Arg-min/max
  and tangent-plane projection are not implemented. Smoothing reads the global
  VV transpose; revisit if Milestone 3 changes traversal.
- [ ] Decide whether a standalone edge-length batch API is useful; the WESL primitive already exists.
- [x] Add runnable downstream examples alongside each new operator family.
  `examples/smoothing.rs` composes boundary flags, smoothing, vertex normals,
  areas and reductions with its own bending shader.

### 4 — Local dynamics: complete; one measurement left open

- [x] Introduce editable storage, active masks, capacity metadata and full conflict footprints.
  `GpuEditableMesh` holds spare slots, active/owned/interior masks and owner
  tables; a flip's conflict footprint is its four corner vertices.
- [x] Implement a single interior edge flip, then parallel compatible flips.
  `EdgeFlipQuery` runs claim, reserve and commit dispatches; downstream WESL
  can run the same stages with its own rule through `topology::flip_pass`
  (`examples/delaunay_flips.rs`). Cavity discovery/staging is not started.
- [x] Test failure/rollback behavior and topology preservation against Alum operations.
  Attribute preservation waits until attributes can be edited.
- [x] Run queries on editable meshes and reject results from before an edit (`GpuError::Stale`).
  Queries take `&impl GpuTopology`; topology results and derived attributes
  carry a `TopologyStamp`. `tests/gpu_edited.rs` compares every query after
  many flips with a fresh upload of the replayed triangles.
- [x] In-kernel local queries, step 1 (RXMesh style): `topology::local_query`
  and `topology::patch_queries` build edge diamonds and vertex neighbors per
  patch in shared memory, checked against the global queries, including
  after flips (`tests/gpu_local_query.rs`). The flip claim stage runs one
  workgroup per patch and settles conflicts there; statuses are indexed by
  edge ID. See `docs/local_dynamics_plan.md`.
- [x] Time per-patch claims against the previous per-request claims. At
  2.1 M faces and patch size 512, one all-edges batch drops from 155–169 ms
  to 30–35 ms in input order and from 544–566 ms to 35–38 ms shuffled.
- [x] Step 2: one per-patch flip dispatch, as RXMesh's cavity manager.
  Selection repeats in the workgroup until the set of flips is maximal
  (greedy by priority), and flips rewrite their own slots, so they need no
  spare capacity. A Delaunay settle at 2.1 M faces takes 9 batches and 208 ms
  instead of 15 and 346 ms. See `docs/local_dynamics_plan.md`.
- [ ] Measure workgroup-memory claims and patch-local request lists,
  especially for shuffled meshes.

### 5 — Boundary dynamics: frozen

Frozen on 8 December 2026. Steps 5 and 6 and the follow-ups below are
superseded by the device-tier design gate in the
[refactor plan](docs/refactor_plan.md) (its Phase 4), which reviews the
locking protocol with these measurements in hand.

Cross-patch edits follow RXMesh: the patches around an edit agree on one
acting patch, which takes over the faces around the edit and copies what it
needs from its neighbours; the neighbours then drop the copies they no
longer need. The plan was decided on 27 November 2026: lock by bidding,
then act; per-patch hash maps from global IDs to slots; a cleanup pass as in
RXMesh.

- [x] Step 0: CPU simulation of migration (`src/gpu/bench_migration.rs`),
  to size footprints, capacity and rounds before GPU work.
- [x] Step 1: per-patch ID maps (`GpuEditableMesh::maps`,
  `topology::patch_map`), `mark_edited`, and an invariant checker run after
  every edit test (`00d2883`).
- [x] Step 2: scheduling (`topology::cavity_rounds`). Each round, edits bid
  for every patch around them, relayed through vertex owners; edits whose
  footprints don't overlap proceed together, and the top bid always wins.
  The acting patch is the one owning the most faces around the edit's
  corners. Checked word for word against a CPU prediction (`b89e846`).
- [x] Step 3: migration and cleanup (`topology::cavity_migrate`). Owners
  copy what the acting patch lacks; an acting patch without room fails
  before writing anything; ownership moves; every patch involved keeps
  exactly what its owned faces need. Checked every round against the CPU
  model, with queries unchanged and failed rounds leaving the arena
  untouched (`b42c87e`).
- [x] Step 4: cross-patch flips. `EdgeFlipQuery::encode` and the new
  `finish_pass` (for custom WESL rules) flip edges across patch borders in
  up to eight rounds after the interior pass; new status `Retry`; default
  `EditCapacity` raised to 2, as in RXMesh's Delaunay app. Checked edge for
  edge against a CPU prediction; the Delaunay example's rule settles 65x65
  and 129x129 skewed grids at patch size 512 with zero violations. At patch
  size 16, edges left report `OutOfCapacity` (patch splitting, Phase 6).
  (`336f98b`)
- [x] Rounds with no pending request launch no workgroups: a plan stage
  writes each round's indirect dispatch sizes from a GPU pending count.
  This removes the rounds when nothing crosses a border, but saves little
  otherwise: settle and all-edges batches keep requests pending in every
  round.
- [ ] Step 5 (deferred 27 November 2026): cut the cost of the cross-patch
  rounds, measure, and document the design as built in
  `docs/local_dynamics_plan.md`. Each batch records up to 154 passes; at
  524 K faces an all-edges batch is 4–8 ms of interior flips plus 80–106 ms
  of cross-patch rounds, and at 32 K faces 0.7–1 ms plus 17–22 ms. A
  Delaunay settle of 513x513 takes 14 batches and about 1.3 s. Every round
  makes full passes over all requests, vertices and patches while few are
  pending.
  - [x] Profiled (27 November 2026): `MOPMESH_BENCH_STAGES=1` prints each
    pass label's GPU time, per-round totals and the GPU span (clears
    included). At 524 K faces, cleanup took 27–33 ms, flip selected
    12–14 ms, lead+bid+relay 20–35 ms, the fills 9–13 ms; each of the 8
    rounds cost about the same, however few requests were selected.
  - [x] Gate the per-patch stages on what the round selected, as RXMesh
    blocks return at once when their patch has no cavities. Resolve flags
    acting patches and owners of selected corners; ring flags the owners
    of every cavity face, edge and vertex as involved. Ring, claim, fill,
    transfer and cleanup run only on involved patches, preflight and flip
    selected only on acting patches.
  - [x] Cleanup rebuilds a patch's map only for kinds it dropped a copy of,
    or all three on a failed acting patch.
  - [x] Relay visits each face's footprint once, without repeats.
  - Result, 524 K faces at patch size 512, all-edges batch, identical
    statuses: cross-patch GPU time 78–109 ms → 54–73 ms (−27 to −38%);
    gating gave most of it, the relay and map-rebuild changes about 5%
    more. Delaunay settle of 513x513: 1113 ms before (one run); in an
    interleaved A/B, 801–870 ms with gating alone and 745–761 ms with all
    three. That benchmark times the host's submit to completion and once
    read 910 ms for the final build, so compare GPU times where possible.
    At 32 K faces nothing changed (11–16 ms): 154 passes of fixed cost
    dominate there, so fusing stages is the lever for small meshes.
    Remaining split at 524 K: cleanup 15–17 ms (most patches are involved
    in every round of an all-edges batch), bid 7–10 ms, lead 4–6 ms, relay
    7–11 ms, fills 7–10 ms.
  - Shortcut: cleanup no longer rebuilds every involved patch's maps, so a
    fill that skips silently (see the follow-ups below) now leaves a stale
    map entry until that map is next rebuilt.
  - [x] Cleanup erases dropped copies from the maps in place, and rebuilds
    a map only once its erase count (a new per-kind header word,
    `MAP_HEADER_WORDS` 6 → 9) passes a quarter of its entries, or on a
    failed acting patch. `map_claim` never reuses erased entries, so the
    bound matters: with entries at least twice the capacity, it leaves
    `map_claim` room for every free slot, so no acting patch fails on a
    full map that preflight would pass, and keeps occupancy at or below
    3/4. Codex and the advisor reviewed the design: a fixed occupancy
    threshold was rejected, because it can fail actors that have free
    slots. Codex's review of the committed code ran out of credits partway
    through. By then it had found no counterexample to the bound or the
    barrier order, and it flagged that the synthetic threshold test
    doesn't cover concurrent erasures. `rounds_migrate_like_the_cpu_model`
    now asserts that real rounds cross the threshold (1321 rebuilds, with
    invariants checked after every round).
  - Shortcut: an erase count only rises, so it overcounts when `map_set`
    reuses an erased entry, and the map is rebuilt early.
  - Result (27 November 2026), interleaved A/B against d810c2e, 524 K
    faces, identical statuses: cleanup 14.5–18.5 → 5.8–7.9 ms per batch;
    cross-patch GPU time 53–59 → 43–52 ms (in order) and 65–69 → 59–64 ms
    (shuffled); claim, fill and transfer unchanged. Delaunay settle of
    513x513 (7 runs per invocation, three invocations each): 936–944 →
    791–808 ms.
  - Tried and dropped: loading `cavity_actor`'s four leader records once
    instead of ~320 repeated atomic loads. Loading all 36 words up front
    made bid 0.7–1.3 ms slower; loading only the filled slots matched the
    original but did not beat it, so the repeated loads were cache hits.
    Bid's cost is elsewhere: it reads every request each round, and does
    scattered `taken` loads and `atomicMax` bids.
  The candidates left are listed under "Further cross-patch round speedups"
  at the end of this phase. The roadmap's earlier flip timings (Phase 4, the Delaunay settle) predate
  the cross-patch rounds and are stale until this rerun.
- [ ] Step 6 (deferred 27 November 2026): review bid-then-act against
  RXMesh's try-lock host loop with Codex and the advisor, with the code and
  step 5's measurements in place.
- [ ] Bounded retry queues and handle invalidation, beyond flips.
- Follow-ups and shortcuts from steps 3–4, not scheduled:
  - [ ] The cross-patch glue (gather, merge, finish, plan) lives in runtime
    shaders and Rust, so a WESL-only consumer can't run cross-patch flips;
    expose it as public value-based WESL functions, as `flip_pass` is.
  - [ ] The full test suite has only been verified in release builds; in
    debug, the library's GPU tests ran over 45 CPU-minutes without
    finishing. Find the slow test and make debug verification practical.
  - [ ] Used-slot counts never shrink after cleanup frees slots, and slot
    allocation always scans from the first mask word.
  - [ ] Fill and transfer skip silently if a slot or map lookup is missing,
    which preflight should rule out; `finish_pass` panics on limits it
    checked before recording.
  - [ ] Small cleanups: `encode_round`'s `migrate` and the migration
    encoder's `planned` flags could become one enum; the `rotate` test
    helper exists in three copies.
- Further cross-patch round speedups after step 5 (524 K faces, all-edges
  batch, unless noted). Complete the existing sparse-request processing and
  dispatch-fusion work below as part of the progressive refinement pipeline;
  the other candidates remain measurement-driven follow-ups:
  - [ ] Build rebuilt maps in workgroup memory. When cleanup does rebuild a
    map, it clears the table in storage and then inserts every active slot
    with atomic probes into storage. Building the table in workgroup memory
    and writing it out in one pass would make each rebuild cheaper.
  - [ ] Erase a failed acting patch's unused claims instead of rebuilding
    its maps. A failed actor's maps hold IDs it claimed but never filled,
    and today cleanup rebuilds all three of its maps. Erasing only the
    entries with no slot would leave the rest alone and count toward the
    erase threshold like any other erasure. Failures are rare in an
    all-edges batch, so measure how often this runs before doing it.
  - [ ] Compact the pending requests into a list. Every round's flat stages
    (bid, check, claim, resolve) read every request, though most stop
    being pending after the first rounds. A compacted list of pending
    requests, with the flat dispatches sized by it, would cut bid's
    per-round cost (7–12 ms per batch), which comes from reading requests
    rather than from `cavity_actor`. The flagged patches could get the same
    treatment for the per-patch stages.
  - [ ] Stop clearing the per-vertex records every round. Each round clears
    14 words per mesh vertex before lead runs, however few vertices the
    round touches. Clear only the records a round wrote, or tag each record
    with its round and treat a stale tag as empty.
  - [ ] Fuse small stages. A batch records 154 passes, and at 32 K faces
    their fixed cost dominates (11–16 ms of cross-patch time), so fewer
    passes is the lever for small meshes. Earlier notes suggested fusing
    claim with resolve and the three fills. But each depends on the whole
    previous dispatch: resolve reads every claim, and edge fills look up the
    vertices that vertex fills copied. Fusing therefore needs a design
    change, such as doing that work per patch within one workgroup, not
    just merging passes.

### 6 — Growth: steps 0 and 1 done; the rest superseded

Re-homed on 8 December 2026. ID allocation, interior edge splits and face
insertion are built first on the flat layout (refactor steps 2.4 and 2.5),
where IDs are local to a mesh. Cross-patch splits, patch slicing and capacity
growth belong to the device-tier rebuild (refactor step 4.1), and collapses
to refactor step 2.8. Steps 0 and 1 and their measurements stand as records
of the legacy code. Steps 2 to 6 below were never started in the patch code;
they are kept for their design notes, which were written for the patch
layout (global IDs, patch slots, per-patch maps) and need redoing for the
flat one.

Planned 27 November 2026 with the user, after review by Codex and the
advisor (Alum only breaks ties):
- **Global IDs with spare room**, not RXMesh's (patch, slot) handles. An
  ID factor in `EditCapacity` (default 2) sizes owner tables, attributes and
  results; unused IDs have `INVALID_ID` owners. New IDs come from atomic
  chunks per acting patch; freed IDs are reused only from the next batch.
  Patch-local attribute storage is a measured follow-up.
- **Order:** CPU simulation, ID room, interior edge splits, arbitrary face
  insertion, cross-patch splits/insertions, then patch slicing and capacity
  growth. Make the progressive refinement pipeline functional before
  implementing collapses and decimation. Global renumbering (compaction with
  remaps) is deferred; free-ID recycling and shrinking used counts stay in scope.
- **Collapse keeps one endpoint and rewrites in place**, unlike RXMesh's
  new-vertex fill-in: no new IDs or slots at commit.
- **Atomic ID allocation**; tests compare up to renaming through the
  results' parent → new ID maps. Wherever stable priorities are guaranteed,
  allocation order must not determine edit priority or canonical geometry.
  Prefer this by default if free; permit allocation-dependent priorities on
  a fast path only if stability has a cost.

Steps:
- [x] Step 0: CPU simulation of splits and collapses
  (`src/gpu/bench_migration/growth.rs`, `7ccad51`). Findings:
  - **Collapse footprint {b} ∪ link(b)** (the removed vertex and every
    vertex sharing a face with it) is exact: zero stale copies, ribbon gaps
    and inexact patches on five meshes at patch sizes 64–512, while a
    quad-only control fails. It also collapses more per batch than
    {a, b} ∪ both links (32 K → 9.6 K faces against 14.5 K in 12 batches).
    Corners: 7/11/16 (median/p99/max), 183 at a sphere's poles.
  - **Uniform patch capacity fails on high-valence meshes.** Sizing every
    patch by the largest costs 3–3.6× today's patch bytes at 32 K faces,
    but at 2.1 M faces the UV sphere's poles make it 8× (6.1 GiB) at patch
    size 512 and 22× at 128. Sizing each patch by the larger of its own
    count and the median count, with a 2× spare pool at the median size,
    costs 2.3–3.0× on every mesh, including the sphere. **This reverses the
    plan's uniform capacity; the patch capacity policy is decided at step
    4 (slicing), which is the first step that needs it.** Maps are over
    half of the patch bytes and are the cheapest lever.
  - Splitting edges to half the mean length grows faces 2.3–4× and runs
    patches out of room at capacity 2 without slicing, as expected.
- [x] Step 1: ID room and liveness, with no new edits. `EditCapacity::with_ids`;
  header words 0–2 are ID capacities; an allocator block (next unused ID,
  live counts) starts the editable mask buffer; `GpuTopology` reports
  capacities and `has_unused_ids`; every query marks unused IDs
  (`INVALID_ID` connectivity rows, zero geometry and flags, empty CSR rows
  with the true total as the last offset); reductions and dot products take
  the mesh and skip unused IDs; flips of unused edge IDs report
  `NotAnEdge` (new WESL `flip_reject_unused`, `element_alive`). Tests: a
  spread-ID fixture (ID `i` becomes `2i + 1`) compared with static uploads
  for every query, plus flips on it.
  - Cost, all-edges flip batch at about 787 K edges (patch size 512, five
    runs each, statuses identical): GPU time against `11527c8` is level on
    the grid (48.8 against 48.9 ms) and 12–16% higher on the sphere, torus
    and irregular grid (for example 56.1 → 65.0 ms on the torus). Per-ID
    buffers are twice as long; the cavity rounds' per-request stages now
    stop at the next unused edge ID, which made no measurable difference.
    Single stages vary by up to 2x between runs of the same commit, so an
    interleaved A/B belongs with Phase 5 step 5's profiling.
  Full tables: [docs/growth_simulation.md](docs/growth_simulation.md).
- [ ] Step 2 (Phase 6.2): ID allocation and interior edge splitting
  (`EdgeSplitQuery`). Complete the planned allocator and single-patch splits.
  Design reviewed with the advisor (Codex had run out of credits); not
  started in code:
  - Keep `flip_finish` and the flip layout as they are; add a
    `split_finish` in `flip_pass.wesl` with its own layout, which adds the
    maps binding. `flip_selected` is already at the limit of 8 storage
    buffers, so flips must not gain one; check that the emitted flip WGSL
    has no binding 7. Pass "check connected" to `select_round` as a
    call-site constant.
  - Decide admission before claiming anything: count the patch's selected
    splits, compare with free slots per kind (capacity minus active
    popcount) and ID room (compare-and-swap on the next-unused-ID words),
    and admit that many, so slot claims can't fail and need no release.
  - The commit loop must skip `INVALID_ID` when it reads a slot another
    lane has just claimed.
  - Provenance: the new vertex, the first new edge and the first new face
    (bump allocation makes each split's IDs consecutive) in state words
    0–2, keeping the four corners in words 3–6. This breaks once free
    lists arrive in step 5.
  - The CPU predictor takes storage IDs from GPU provenance. Evaluate
    caller-defined stable keys against allocation-dependent edge-ID hashing.
    Use stable priorities by default if free; otherwise offer them optionally.
    Verify canonical results survive changes in allocated IDs wherever the
    stable guarantee applies.
- [ ] New insertion operation, after Step 2: **arbitrary face insertion**.
  Insert a vertex anywhere inside a triangle and replace it with three
  triangles. Accept caller-supplied positions and attributes, including a
  heightfield sample at the point of maximum approximation error. Validate
  interior placement in the operation's declared geometric/projected domain;
  define boundary-point handling separately from edge splitting. Preserve
  winding, initialize attributes through caller policies, and emit provenance
  and dirty neighborhoods with transactional failure behavior.
- [ ] Step 3 (Phase 6.3, extended): cross-patch edge splits and face
  insertions, including ownership migration and ribbon repair for both
  operations. Verify shared copies, constraints and attributes after edits.
- [ ] Step 4 (Phase 6.4): patch slicing and capacity growth. Complete as
  planned, with the patch capacity decision above; support repeated local
  refinement without requiring a complete mesh rebuild.
- [ ] Step 5 (Phase 6.5): collapses (footprint lists, link condition, free
  lists). **Deferred until the progressive refinement pipeline in Phase 7 is
  functional**, together with its dependent QEM decimation work.
- [ ] Step 6: measure and document growth and refinement, then extend the
  measurements to collapses when the deferral gate is met.

## Detailed requirements and later work

Use the [phase checklist](#refactor-phases) for delivery order. These
requirements also cover extensions beyond the initial workloads.

### Rendering attributes and import

Workgroup examples already transfer corner UVs and propagate feature labels.
The [API milestones](#workgroup-api-milestones) cover transfer during flips
and splits. Phase 3.5 extends constraints to smoothing, simplification
and remeshing. General rendering import and welding remain unscheduled.

- [ ] **Face-corner attributes.** Store UVs, shading normals and tangents per
  face corner, independently of geometric vertices, preserving texture seams
  and hard edges without disconnecting topology. Define corner addressing,
  winding and attribute lifetime through topology edits; test shared vertices
  with discontinuous rendering attributes.
- [ ] **Attribute-aware mesh import.** Weld intentionally shared geometric
  vertices while preserving face-corner rendering attributes. Make welding
  policy explicit rather than merging every coincident position. Detect and
  handle unsupported non-manifold topology explicitly, with documented
  rejection or an explicit repair policy and diagnostics.
- [ ] **Edge and face constraints; protected edges and vertices.** Represent
  seams, creases, material boundaries and locked vertices as inputs to
  refinement, remeshing and simplification. Prevent topology operations from
  removing or moving designated geometry while permitting caller-controlled
  subdivision. Carry the smoothing fixed-vertex mask into edit constraints;
  define propagation through edge splits, face insertions and collapses.
  Preserve terrain boundaries, roads, riverbanks and other feature breaklines,
  including their projected geometry and constraint identity after subdivision.

### Attribute-aware edits and incremental GPU processing

Steps 1.10, 2.2, 2.4, 2.5 and 2.8 established the workgroup mechanisms.
The remaining requirements here span operations, downstream applications
and the future device tier.

- [ ] **Attribute-aware topology edits.** Expose custom WESL policies to
  initialize, interpolate, transfer, preserve, recompute or invalidate vertex,
  edge, face and face-corner attributes during flips, edge splits, face
  insertions and collapses. Accept caller-supplied insertion attributes and
  explicit validity state for derived data. Apply attribute changes with the
  topology transaction so rejected edits preserve both. Respect seams,
  material boundaries and protected geometry; test discontinuous attributes.
- [ ] **Edit provenance and stable IDs.** Expose GPU-readable created,
  modified and retired element records, including parent/child mappings, so
  downstream buffers can be updated without rebuilding the entire mesh.
  Cover recycled IDs and collapses as well as newly allocated ones. In the
  device tier, preserve identity when an element moves between patches.
  Define how consumers distinguish a retired ID from its later reuse (for
  example, generations or explicit retirement epochs).
- [ ] **Dirty geometry tracking.** Track modified, created and retired
  geometry and affected neighborhoods on the GPU, including position-only
  changes. [Dirty face lists](shaders/workgroup/dirty.wesl) implement the first
  step on the workgroup tier. Let consumers incrementally recompute derived attributes, spatial
  structures and Bevy meshlets. Define dirty-record lifetime and consumption
  across batches; compare incremental results with complete rebuilds.
- [ ] **GPU-side buffer allocation and recycling.** Row and ID allocation
  within one mesh is refactor step 2.4; pools shared across meshes are not
  scheduled. Extend that allocation and ID free lists to variable-sized
  allocations within GPU buffer pools, including temporary processing storage and downstream
  meshlet outputs. Reclaim capacity without routine host synchronization;
  define exhaustion, fragmentation and safe reuse while GPU consumers still
  reference old data. Distinguish GPU suballocation from host-created backing
  buffers, with an explicit policy when a pool needs more capacity.

### Mesh algorithms

Step 2.7 delivered [bounded grid predicates](tests/flat_grid.rs),
[recovery between existing vertices](docs/segment_recovery.md) and the
heightfield example. General triangulation remains open. [Phase 3.5](#phase-35-workgroup-algorithms-and-tools)
builds on those operations and the contractions from 2.8.

- [ ] **Robust planar constrained Delaunay triangulation.** Extend Delaunay
  flipping with orientation and incircle predicates, geometric flip validation,
  constraint recovery and deterministic tie-breaking by default if free,
  otherwise optionally. Geometric ties must be handled correctly regardless
  of reproducibility guarantees. Triangulate in a
  caller-defined projected plane independently of surface elevation; preserve
  protected breaklines and permit only controlled subdivision. Define and test
  near-collinear, cocircular and degenerate cases. Establish the predicates'
  robustness contract within the current numeric policy; any required precision
  extension needs an explicit design decision rather than an implicit f32
  tolerance presented as robust.
- [x] **Adaptive heightfield refinement example.** [Exact sample errors](shaders/workgroup/height.wesl)
  drive the [GPU loop](examples/shaders/heightfield.wesl). [Replay tests](examples/support/heightfield_tests.rs)
  cover changed triangles, full scans, capacity growth and inherited labels.
  [Nested refinement](docs/heightfield.md#nested-refinement) preserves projected
  coarse faces and their attributes. Progressively refine a
  coarse mesh by inserting vertices at points of greatest approximation error.
  Demonstrate constrained triangulation, incremental error evaluation using
  dirty neighborhoods, and GPU-resident convergence with GPU counts and
  indirect dispatch. Extend to parent-to-child hierarchical refinement with
  provenance and inherited constraints/attributes. Validate errors against full
  reevaluation; verify stable results across request/allocation orders wherever
  stability is guaranteed. If separate modes are needed because stability has
  a cost, compare their performance and validate correctness in both.
  The pipeline is functional when repeated refinement, constraint preservation,
  capacity growth and convergence run without mandatory CPU readback, including
  parent-to-child refinement and explicit capacity/failure reporting.
- [x] **GPU mesh simplification (3.5b).** [3D endpoint collapses](docs/surface_simplification.md)
  use quadric error metrics, an optional scalar and hard constraints for
  pins, boundaries, material changes and corner UV seams. The
  [integer heightfield example](examples/simplify.rs) keeps its own metric.
- [ ] Evaluate alternative placements and additional rendering attributes
  for geometry reduction and the Bevy meshlet LOD experiment below.
- [x] **Uniform isotropic remeshing (3.5c).** Reuse the validated edits and
  constrained motion from 3.5a. Check sampled deviation and report
  unresolved edges, exhausted capacity or exhausted iteration budget.
- [ ] For both pipelines, measure topology preservation, geometry quality
  and throughput, including constrained meshes and repeated edits.

### Measurement and portability

Measurement runs alongside each phase. Step 0.3 checked shader uniformity.
Step 0.4 still needs a second hardware backend.

- [x] [Measure independent growth](docs/heightfield.md#timing-independent-tiles)
  on 1 to 256 small tiles. Compare cached and recomputed errors, relocation,
  host setup, empty rounds and a known convergence budget on Metal.
- [x] [Reuse prepared pipelines](docs/heightfield.md#pipeline-reuse) across
  batches, bind fresh resources after growth and measure setup separately.
- [x] [Measure active list reuse](docs/heightfield.md#refreshing-the-active-list)
  including a single busy mesh among 255 settled tiles. Refresh on every
  transition that can reactivate a tile.
- [ ] Extend the measurements to recycled IDs, sparse edit requests,
  larger real inputs and GPU construction through refinement with a
  downstream consumer. Repeat on a second backend before recommending
  one scheduling policy for the library.
- [ ] Measure where scratch lives: storage against workgroup memory for the
  claim table on small meshes (refactor step 1.3).
- [ ] Evaluate optional subgroups using native 32-bit values.
- [x] [Share scratch across ordered batches](README.md#share-scratch-between-ordered-batches)
  with separate claim and edit capacities, a preflight check and explicit
  lifetime and concurrent-use rules. Steps 1.6 and 3.2 cover the workgroup
  runtime. By default each batch reuses its own buffers across passes.
  The legacy patch runtime keeps its per-call allocations until removal in 4.3.
- [ ] Validate additional GPU vendors and backends and record capabilities
  and regressions (refactor step 0.4, then phase 5).

### Release

The [standalone consumer check](tools/check_consumer.py) builds the
documented WESL-only, Rust, mixed and legacy patch configurations in
separate Cargo projects. This catches accidental [feature unification](https://doc.rust-lang.org/cargo/reference/features.html#feature-unification)
with test dependencies. Tint accepted all five standalone shader modules.
On Metal the summary example returned the expected counts, and custom
WGSL matched the packaged operations at 3 and 64 lanes. The two Rust legalization
paths agreed on both packed and padded layouts. The registry package
check remains open. Cargo refuses to package the versionless Git
dependency on wgpu. Supplying a registry version would change the
source. With all validation flags and capabilities enabled, registry
Naga 31.0.1 rejected 27 of 30 flat exports on storage pointer parameters
(21 writable, six read-only). The three accepted exports were
`flat_grid`, `flat_height` and `flat_qem`. Keep the fork until the
replacement accepts the complete set and passes the runtime tests.

- [ ] Stabilize public Rust/WESL contracts, packaging and reproducible dependency setup.
- [x] [Local verification matrix](tools/check.py) for all four Cargo feature
  combinations, CPU tests, WGSL export, Tint, native GPU tests and Niffer.
  Run `python3 tools/check.py rust shaders gpu` on a new adapter. The
  [second hardware check](#refactor-phase-0--foundations-done-except-04-which-needs-hardware)
  remains open.
- [ ] Validate the release package in a clean consumer project with a WGSL
  compiler supporting unrestricted pointers.
- [ ] Publish benchmark methodology/results, examples, topology constraints and release notes.
- [ ] Publish to crates.io when acceptance criteria are met. Blocked while
  MOPMesh depends on a wgpu fork.

The 0.1 scope planned before the refactor was static queries, attributes,
geometry and experimental local cavities, all on the patch code. Replaced on
8 December 2026: a first release is the workgroup tier's core, queries and
edits with the public runtime and examples (refactor phases 0 to 3), and the
device tier and switchover guidance follow. The current Cargo
version does not mean that release scope is complete.

## Separate crate: `mopmap_bevy_meshlet_experiment`

A planned experimental crate targeting
[Bevy's meshlet renderer in `bevy_pbr`](https://github.com/bevyengine/bevy/tree/main/crates/bevy_pbr/src/meshlet),
using MOPMesh for end-to-end GPU geometry processing. It can start after
refactor phase 2; hierarchical generation also needs collapses and
simplification. Keep MOPMesh's editable
topology separate from Bevy's compact rendering representation: the crate
owns conversion and Bevy-specific integration, while reusable topology,
attributes, provenance, dirty tracking and allocation remain in MOPMesh.

- [ ] **GPU meshlet export.** Generate Bevy-compatible compressed geometry,
  meshlet indices, render attributes, bounding volumes and buffer offsets
  entirely on the GPU. Start with full export and validate against the
  renderer's expected formats before adding incremental updates.
- [ ] **GPU hierarchical meshlet generation.** Group and simplify meshlets
  recursively on the GPU, producing Bevy-compatible LOD hierarchies, BVH nodes
  and geometric error bounds without CPU preprocessing. Build on MOPMesh's
  QEM simplification and attribute-aware error costs.
- [ ] **Incremental meshlet updates.** Consume edit provenance, dirty geometry
  and GPU allocation to rebuild affected meshlets and update hierarchy
  dependencies, bounds and LODs without CPU readback. Include created and
  retired geometry, and validate against full regeneration.
- [ ] **Direct Bevy meshlet integration.** Let camera and shadow passes consume
  GPU-generated meshlet buffers, keeping geometry processing and rendering
  GPU-resident. Make upstream Bevy changes where required, including GPU
  counts, offsets and buffer lifetime handling.

First pin a Bevy revision and establish its buffer/encoding contracts. Then
validate full export and direct rendering, add hierarchical generation, and
finally incremental updates. Acceptance includes camera and shadow rendering,
LOD/error and bounds validation, capacity exhaustion and retirement handling,
and evidence that the normal processing-to-rendering path requires no CPU
readback. This is planned integration work, not a claim of current Bevy support.

Bevy's compressed output is a separate rendering-format boundary. The core's
32-bit topology/numeric policy remains unchanged; any packing or numeric-width
requirements for the exporter need their own format decision and validation.

## Legacy milestones: record

The execution milestones completed on the patch code before the refactor,
with their measurements. Open items inside them are frozen, as in the
[legacy record](#legacy-patch-code-record). "Phase" here means a legacy
phase.

1. **Static API and architecture review — done.** It covered layouts,
   identity/device requirements, ordering, sentinels, error handling,
   pipeline setup, batched-query cost and temporary allocations. Fixes landed
   with regression tests; the deferred findings are listed under
   [static API review follow-ups](#static-api-review-follow-ups) and feed the
   benchmark baseline.
2. **Benchmark baseline — done on generated meshes; follow-ups below.** The
   [baseline report](docs/baseline_benchmark.md)
   compares the patch arena with an unpartitioned WESL baseline (the same
   connectivity in global arrays) on generated grids, spheres, tori and
   irregular grids, each also with shuffled IDs, at 32 K–2.1 M faces and
   patch sizes 32–512. It reports setup, bytes per face, ribbon overhead,
   wall and per-pass GPU time, dispatches, buffers and bind groups. It was
   last rerun on 27 November 2026 at commit `2dcee78`, after the staged
   kernels moved to 128-lane workgroups and 512 staged edges. At 2.1 M faces
   and the default patch size of 512, the arena beats the flat layout on
   shuffled meshes (edge records 0.37–0.43x, batched adjacency 0.69–0.71x)
   and is level with it in input order (0.92–1.16x and 0.85–0.96x), from
   5.8x and 2.9x for edge records and adjacency in Milestone 2. Memory is
   65–75 B/face against 36 flat. Scratch bytes are not measured, because Metal does not
   report buffer memory. The [approximate comparison against Alum](docs/approximate_benchmark.md)
   remains for the GPU build and single-thread CPU numbers. Open:
   - [ ] Report scratch bytes per query, from wgpu's buffer-memory counter
     on Vulkan/DX12 or a test-only tally on Metal.
   - [ ] Rerun on real scanned meshes (`MOPMESH_BENCH_OBJ`) once the Phase 0
     benchmark meshes are curated.
   - [ ] Rerun on a second adapter, ideally a discrete GPU.
3. **Workgroup-local traversal (Milestone 3) — done.** Each staged query runs one workgroup per patch and
   finds each edge's faces in workgroup memory. Editing is a headline feature
   and the design follows RXMesh, so static and editable meshes share one
   patch layout and one set of staged kernels. The
   [staging plan](docs/workgroup_staging_plan.md) has the design, decisions
   and per-step results.
   - [x] Step 1: prototype the staged edge-record kernel.
   - [x] Step 2: static arena takes the editable header, patch records and
     a full mask buffer (decided 26 November 2026). Edge records and face
     vertices run per patch. Memory fell from 129–145 to 83–103 B/face.
   - [x] Step 3: edge records, FF and diamonds come from one staged pass;
     boundary flags from another. Outputs match the global kernels word for
     word, on static and editable meshes. At 2.1 M faces, shuffled
     adjacency fell from 12.4–12.9 to 9.7–10.1 ms, against 13.1–13.3 ms
     flat; input order is still 4.5–5.3 against 2.8–2.9 ms.
   - [x] Step 4 skipped (27 November 2026): VV alone is 0.9–1.1 ms in input
     order and 2.4–2.7 ms shuffled, a quarter of shuffled adjacency, so
     staging it could save little and would likely slow input order.
   - [x] Step 5: clean benchmark rerun (three runs) and
     [report](docs/baseline_benchmark.md) update.
   - Follow-ups, not scheduled:
     - [x] Profile the staged pass (27 November 2026): workgroup memory,
       not staging work, cost most of its time. Per-patch kernels now run
       128-lane workgroups with 512 staged edges and no zero-fill
       (`2dcee78`): edge records, boundary flags and input-order adjacency
       1.2–3.2x faster, flip batches 13–40% faster.
       See the [profile](docs/workgroup_staging_plan.md#staged-pass-profile).
     - [ ] Shuffled adjacency barely improved (9.0–9.6 ms against 13.1 ms
       flat). The staged pass's scattered global writes of FF and diamonds
       are the likely cost; not profiled.
     - [x] Patch size 32 recovered most of its loss with the profile fix:
       edge records 0.69 ms on the 523 K-face grid, against 0.61 ms in
       Milestone 2.
     - [ ] `local_query` declares about 7 KB of workgroup memory; check
       whether its users pay the same occupancy cost.
     - [x] Default patch size is now 512 (decided 27 November 2026), as in
       RXMesh: it beat 128 on every staged query and used 65–75 against
       83–103 B/face.
     - [ ] Per-face queries are 9–27% slower than in Milestone 2; an
       all-active static reader could recover 5–15%.
     - [x] Batched adjacency regressed by 1.1–1.2 ms in input order at
       `ab98f19`; `e6f8663` fixed it, confirmed by the rerun.
     - [ ] Explain why smoothing takes different times depending on the
       adjacency build (on shuffled meshes, about 9 to 15 ms per ten
       steps). VV row order, which the scatter leaves unspecified, is the
       likely factor.
     - [ ] Staging FE is untried.
4. **Complete useful static functionality — done.** Edge/face attributes,
   normals, areas, boundary flags, reductions and smoothing landed with
   documented contracts, reference checks and the `smoothing` example. Their
   costs are in the [baseline report](docs/baseline_benchmark.md#queries-without-a-twin).
   Still open from Phase 3: the edge-length batch API decision.
5. **Local dynamics (Phase 4) — done.** Parallel interior flips, one
   dispatch per batch, with in-kernel local queries.
6. **Cross-patch dynamics (Phase 5) — steps 0–4 done.** Edge flips cross
   patch borders by RXMesh-style migration. Steps 5 (cost) and 6 (lock
   review) are superseded; see [legacy phase 5](#5--boundary-dynamics-frozen).
The milestones that followed these in the old plan (growth, the refinement
pipeline, rendering attributes, collapses and Bevy meshlets) are now
scheduled under [Refactor phases](#refactor-phases) and
[Detailed requirements and later work](#detailed-requirements-and-later-work).

CUDA benchmark availability need not block the initial same-adapter
comparison against the unpartitioned WESL baseline.

## Discoveries and implementation consequences

Entries are in the order they were learned. The earlier ones come from the
legacy patch code; the last two are what led to the refactor.

- **Correctness came before locality.** The first patch queries read storage
  buffers directly, and edge incidence cost owned edges times local face
  count per patch. Staging each patch in workgroup memory (legacy milestone
  3) brought the arena level with a flat layout in input order and ahead on
  shuffled meshes at 2.1 M faces. VF and VE/VV still transpose globally.
- **Owned-face limits do not bound total patch size.** Full vertex-star ribbons
  can grow substantially around high-valence vertices. Measure actual patch
  footprints before selecting workgroup arrays or claiming a fixed memory budget.
- **Composition has allocation costs.** Query objects reuse pipelines, but each
  encode allocates outputs/scratch. `AdjacencyQuery` computes VE/VV, FF and
  diamonds together. Measure selective execution and scratch reuse before
  committing to a larger abstraction.
- **Ordering is part of the API.** Canonical edge IDs are constructed IDs, not
  Alum IDs. CSR rows are unordered; FF preserves input edge-slot order; diamonds
  pair opposites with incident faces rather than forming a cyclic cavity.
  Editing operators must reconstruct orientation explicitly.
- **WGSL layout needs explicit contracts.** Contiguous u32 FV/FF triples use 12-byte
  records, unlike 16-byte WGSL vec3 array strides. GPU attributes therefore
  support scalar/vec2/vec4 representations; positions use padded vec4 values.
  Empty buffers contain placeholders with zero logical records.
- **Portable helper APIs use values.** An early storage-pointer function
  approach failed baseline shader validation. Current helpers accept values;
  consumers load their own buffers. Collective scan calls require all 64 lanes
  in uniform control flow, with zero padding rather than early returns.
  The refactor reverses this: on the `phayes/wgpu` fork, functions taking
  storage pointers compile and run correctly on Metal (spike, 8 December
  2026), and the new core is written that way.
- **One workgroup per small mesh beats patches at small sizes.** On meshes
  of about 8K faces, a ribbon-free kernel with all lanes cooperating settled
  Delaunay flips 31–167x faster than the patch code and used a tenth of the
  memory, on one M1 Max through Metal. Giving each lane its own patch was
  slower once edges crossing patch borders were handled. See the
  [spike report](docs/spike_workgroup_mesh.md).
- **Attributes are snapshots.** Host edits require explicit uploads; GPU writes
  do not update host data. Queue writes affect the next submission, including
  commands already encoded. Attribute updates do not revalidate geometry.
- **Lifetimes and identities are distinct.** Keep the caller's queue alive while
  encoding/submitting work. Every attribute and query result reports a
  `MeshId`; built-in queries check typed attribute inputs, and downstream
  compositions compare IDs themselves. Device identity is documented as a
  caller responsibility and not checked. Handles are not generation-checked.
- **Reusable operators are core scope.** Both runnable examples import only
  public WESL symbols and choose their own bindings. Common operations belong
  in the library, and runtime wrappers use them. New families need linking and
  GPU-result checks, not just internal shader compilation.
- **Portability remains an evidence gap.** Baseline Naga validation and Metal
  execution do not establish Vulkan, DX12, browser or cross-vendor behavior.
  Capacity/edit failures and large real-world datasets are also untested.

## Beyond the initial release

Remeshing, decimation, face-corner attributes, pooled GPU allocation and the
separate Bevy meshlet experiment are planned above but are not part of the
first release (see [Release](#release)). Richer
visualization/inspection tools and browser integration remain possible extensions. Numerical solvers, automatic differentiation and full
CUDA API parity remain deferred. Downstream examples are required core work,
not stretch goals.
