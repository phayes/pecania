# Refactor plan: two tiers on one flat kernel

Updated 13 December 2026. This plan explains the phase numbers and the
engineering decisions behind them. Use the [roadmap](../ROADMAP.md#what-id-like-to-do-next)
for priorities, the [README](../README.md) for current usage and the
[paired Rust and WESL sketches](api_design.md) for the approved direction.
The sketches are aspirational and will evolve during implementation.

Phases 1–3 are implemented on Metal. A [second backend](#phase-0-foundations)
remains open. The [implementation notes](workgroup_next.md) record the
workgroup results and the Phase 4.0 experiments. The next step is
[Phase 3.8](roadmap_boolean_corefinement.md). Measure the redesigned
single-workgroup Booleans before deciding whether to build a general
partitioner. Phase numbers preserve the earlier experiments. The roadmap
gives the execution order.

## Bottom line

- **One writer workgroup per mesh today.** `mopmesh::workgroup` is public
  in both languages. Many meshes can run in parallel. Independent read-only
  rows can use more groups without partitioning the mesh.
- **Coordinated patches for a future device tier.** A larger surface can
  use flat relations per patch and the same local edit functions. The
  proposed `mopmesh::device` adds partitioning, ribbons, global identity
  and coordination between dispatches.
- **Functions take the caller's buffers.** The WESL core declares no bindings
  and no entry points. Functions take storage pointers, so they need WGSL's
  `unrestricted_pointer_parameters` and the `phayes/wgpu` fork. There is no
  second, value-only engine.
- **MOPMesh uses Nibe** for collectives, hashing, bitsets and geometry.
  Both libraries use `workgroup` for lane configuration and shared scratch.
- **Scratch lives mostly in storage.** The spike's kernel declares 20 bytes
  of workgroup memory. Claim tables and candidate lists are in buffers the
  caller provides, so mesh size is not tied to workgroup memory. Device
  limits still apply: a storage binding is 128 MiB by default, and IDs and
  offsets are 32-bit words with a few bits reserved.
- **The original patch runtime is frozen.** Keep `patch-gpu` building
  and tested until Phase 4 replaces it.

| | Legacy patch code | Workgroup implementation and device goal |
|---|---|---|
| Stored mesh | Patch arena, masks, owner tables, per-patch ID maps | Flat relations per mesh or patch, plus a small descriptor |
| WESL core | Value helpers, plus modules that fix bindings at group 1 | Binding-free functions over storage pointers |
| Workgroup size | `PATCH_LANES` constant | `workgroup::context::{WORKGROUP_SIZE, WorkgroupContext}` |
| Small-mesh edits | Interior pass plus up to 154 cross-patch passes | One dispatch per batch |
| Large-mesh edits | Cross-patch rounds over the patch arena | Device tier over flat patches (Phase 4) |
| Utilities | MOPMesh's own scan, hash, bit and geometry helpers | Nibe |

## Decisions made

All by the owner on 8 December 2026, after the spike.

1. The workgroup tier supports meshes within storage and indexing limits.
2. The device tier remains a separate goal.
3. Guidance on when to move from the first to the second comes last, from
   benchmarks.
4. The device tier is rebuilt on the workgroup tier's kernel and layout.
5. The initial integration used a path dependency on `/opt/nibe` for joint
   development. The 11 December migration uses the published crates (step 0.2).
6. The plan and documents originated on the spike branch. The recorded
   [revision map](workgroup_next.md#reproducing-earlier-measurements) links
   earlier measurements to the rebased history.
7. The legacy patch code is frozen until Phase 4 replaces it. It keeps
   building on the fork and its tests keep passing, but it gets no new
   features, no port to Nibe, and no fix for the settle failure the spike
   found (recorded in the roadmap as a known issue).
8. A first release is Phases 0 to 3: the workgroup tier with its public
   runtime and examples. The device tier and switchover guidance follow.

By the owner on 9 December 2026, after the review of Phase 1:

9. **Valid input is the caller's to establish; containment is the
   library's.** Every edit requires a valid mesh, and on one it leaves a
   valid mesh. On any mesh words at all, an edit stays contained, provided
   no two meshes' ranges overlap: it writes only inside its own mesh's
   ranges and scratch, never past a capacity, and every loop ends. A
   descriptor that is wrong in itself is refused before anything is
   written. Whether ranges overlap is for the layout validator, which the
   caller runs once on a layout it did not build with the library. On an
   invalid mesh the results are otherwise unspecified. (Narrowed by the
   owner on 9 December 2026 from "on any input at all"; the
   [phase 2 plan](phase2_plan.md) has the reasoning and builds the
   descriptor check.) Checking validity is a separate step with its own
   functions, one on the CPU and one on the GPU, which a caller runs once
   on input it has not verified; edits preserve validity, so it need not be
   run again unless the caller's own code writes the mesh words. Edits keep
   only the checks containment needs. A status such as "invalid topology"
   is a best-effort diagnostic, not a promise to detect bad input.

The workgroup implementation uses the spike's variant A. A single mesh
has no internal patches or ribbons.

On 12 December 2026 the project adopted a [joint Rust and WESL API
direction](api_design.md). Write both consumer examples first. Make the
WESL functions useful with application bindings, expose the same algorithms
through ready-made operations in Rust and preserve access to raw storage.
Evaluate changes against independent consumers before stabilizing names.

## Design decisions and open questions

The [Phase 1 plan](phase1_plan.md) records the alternatives and measurements
behind the first three decisions.

1. **Bindings.** The flip path uses three caller-owned storage buffers.
   The mesh buffer holds all four relations. Claims are atomic and
   candidates, statuses and results share the edit buffer. The
   `mesh_read_only` condition selects a read-only pointer for query kernels.
2. **Scratch.** Mesh-sized scratch lives in storage. A faster path using
   workgroup memory for small claim tables would need measurements.
3. **Bids.** One `lowbias32(edge ^ seed)` word per vertex, with a separate
   taken bit. This gives a unique bid for fixed IDs. [Ranked flips](edit_priority.md)
   use caller priorities and stable tie keys. Distinct pairs give the
   same priorities across renumbering. The extra work is opt-in.
4. **Order of admission when room runs out (Phase 2).** Stable selection is
   not enough for stable results: when a mesh has room for only some of a
   batch's edits, which ones are admitted must not depend on scheduling. The
   spike appends candidates in whatever order lanes reach an atomic counter,
   so admitting "in lane order" over that list would not be stable. Admission
   follows the stable request key in [fixed-cost reservation](../shaders/workgroup/growth.wesl).
   The [refinement measurements](heightfield.md#timing-independent-tiles)
   include growth. They do not isolate the cost of sorting competing requests.
5. **Shader dependencies.** Register `mopmesh::shader_packages()` with
   the resolver. Tests cover direct and transitive imports and check that
   the host can set the linked overrides. Registering the root alone
   can give transitive imports different names.
6. **Device tier design (Phase 4).** The [first experiment](device_pair.md)
   verifies flat ribbons, owners, IDs and bounded retries for two patches.
   The [junction experiment](workgroup_next.md#phase-40-experiment) adds
   three- and four-way coverage, contention, rollback and growth. The
   [fixed-partition measurements](workgroup_next.md#e-measure-the-cost-before-defining-the-device-api)
   favor full scans and trial copies. General partitioning and slicing remain open.

## Phases

The steps below record original requirements and later decisions.
The [delivery checklist](../ROADMAP.md#refactor-phases) tracks completion.

### Phase 0: foundations

0.1 **Toolchain.** MOPMesh pins `phayes/wgpu` for WGSL unrestricted pointer
    support and explicit control of floating-point compilation on Metal. This choice is independent of the compiler used by Nibe's tools.

0.2 **Shader dependencies.** Cargo and niffer resolve the pinned
    `nibe_gpu` Git revision and `workgroup` 0.1. Both are build and normal
    dependencies because generated WESL package code refers to both.
    The build script registers them for runtime shaders. Consumers can
    register the whole set through [one helper](../README.md#import-and-compile-wesl).
    Nibe 0.2 removed the old WESL feature gate.
    - `runtime_shaders/nibe_link.wesl` exercises reductions and storage
      pointers on Metal. `tests/nibe_package.rs` checks the linked names,
      GPU results and scratch exhaustion.
    - The [read-only example](../examples/shaders/workgroup_counts.wesl) calls
      [the summary collective](../shaders/workgroup/summary.wesl), which
      reduces counts with Nibe and checks the shared scratch status.
      The [flip consumer](../tests/shaders/flat_consumer.wesl)
      exercises the read-write path.

0.3 **Uniformity check.** WGSL requires barriers in uniform control flow, and
    the project checks this with Tint using Nibe's `tools/tint-check`. That tool compiles exported WGSL
    through Chrome; it does not specialise overrides or run kernels, so it
    checks the uniformity rule and nothing more. This is a gate: Phase 2
    makes counts mutable, and loop bounds read from writable storage are
    likely to fail the rule unless they pass through `workgroupUniformLoad`.
    - *Done.* Every spike variant the tests and benchmark compile, and the
      Nibe link kernel, pass both the Chrome check and a local `tint`. The
      tool rejects a copy of variant A that reads its candidate count with
      `atomicLoad`, which is the Phase 2 hazard above. The ignored test
      `spike_export_wgsl` wrote the files; it was retired with the spike
      kernels (step 1.11), and `flat_export_wgsl` now writes the library
      kernels, the counts and flip consumers and the Nibe link kernel. Rerun
      the check on every new kernel the same way.

0.4 **A second backend.** Rerun the workgroup-mesh benchmark on Vulkan or
    DX12, on a discrete GPU if one is available. Needs hardware from the
    owner. The benchmark now times the legacy baseline and the library
    kernel. To time the library kernel's benchmark-only variants as well,
    run it at commit `47b749f`, with Nibe at `795a0b4`; for the spike's
    variants A and B, at commit `02de2f1`.

0.5 **Workgroup zero-fill.** MOPMesh's pipelines turn off wgpu's zero-fill of
    workgroup memory; `workgroup::scratch` arenas rely on it. Make the
    setting per pipeline, and keep zero-fill on for any kernel that reaches
    workgroup scratch, directly or through a collective. Several collectives use
    it internally, including the reductions and `allocate_ranges_ordered`
    (see the [Nibe table](#what-the-workgroup-tier-takes-from-nibe)). New
    kernels therefore start with zero-fill on; turning it off is a measured
    optimisation for kernels shown not to need it.
    - *Done.* `pipeline::compute_pipeline_with` takes wgpu's compilation
      options, whose default zero-fills, together with override constants;
      the Nibe link kernel uses it. `compute_pipeline_no_zero_fill` (named
      `compute_pipeline` until Phase 1) keeps zero-fill off for the legacy
      kernels. No test shows a kernel failing without
      zero-fill on Metal, so the setting rests on Nibe's contract.

0.6 **Record known issues.** Done with this plan: the roadmap lists the
    legacy flip path's settle failure, and the README's GPU test command now
    uses a release build.
    - *Done:* the slow test is CPU-bound in its harness, which checks the
      whole mesh on the CPU after each of about 3,900 rounds. The roadmap's
      known issues have the profile and what a fix would take. Not fixed:
      keeping every check means a sizeable rewrite of the test-only
      validators, and checking less would weaken the test.

### Phase 1: workgroup-tier core, flips

The goal is the spike's variant A as supported library code. The
[Phase 1 plan](phase1_plan.md) has the detailed design and tasks, and the
owner's decisions on open decisions 1 to 3 (8 December 2026).

1.1 **Layout module.** The mesh descriptor and accessors for the three
    relations, as binding-free functions over storage pointers. Settle open
    decision 1 here.

1.2 **Edge quad and the existing-edge check.** The spike's check walks the
    faces around one vertex and gives up after 4,096 steps, silently blocking
    the flip. Walk both fans in step so the cost is the smaller fan, and
    report an explicit status when a bound is hit.

1.3 **Selection.** Bids, claims and rounds, with open decisions 2 and 3
    settled. Test that the selected set is the same at 128 and 256 lanes and
    under different ID assignments wherever stability is promised.

1.4 **The caller's rule.** WGSL has no function pointers, so the caller's
    kernel supplies the decision: the library offers candidates, the caller's
    code requests or declines, and the library selects and applies. This is
    the shape `flip_pass` has today.

1.5 **Statuses.** One per requested edge, covering what `FlipStatus` reports
    now.

1.6 **Bounded, resumable batches.** A dispatch runs a bounded number of
    rounds and leaves undecided candidates for the next one.
    - Bounding rounds does not bound everything: long scans and fan walks
      need their own limits or resumable cursors.
    - Statuses must tell apart "converged", "deferred to the next dispatch"
      and "a bound was hit". No edits applied while requests are still
      undecided is not convergence.
    - Define when a stored candidate is still valid after other edits.
    - An in-dispatch settle loop (offer, select, apply, repeated up to a
      bound) needs a `storageBarrier()` after each apply, before the next
      offer reads the mesh.
    - Counts stay on the GPU, so no readback is needed. An indirect dispatch
      sets a dispatch's size, not how many dispatches run; a settle is
      therefore a fixed number of pre-recorded passes that become empty once
      the mesh has converged, or passes the caller encodes later.
    - Test reuse of scratch that is not zeroed, and batches where meshes
      finish at different times.

1.7 **Nibe adoption for this tier.** Replace `PATCH_LANES` and
    `local_invocation_index` plumbing with `WorkgroupContext`, and local
    helpers with Nibe's, as the table below lists.

1.8 **A minimal builder and test harness.** A CPU function that writes the
    flat layout from positions and triangles, a crate-private host harness,
    a CPU model of the selection, and the spike's mesh validator promoted to
    test support. Alum stays a best-effort reference.

1.9 **A downstream linking test.** A separate consumer with its own bindings
    and entry point links the new core through the public package, as
    `tests/wesl_package.rs` does for the current one.

1.10 **Hooks for attributes.** A flip already invalidates values derived
    from its edge and two faces. Decide in this phase how an edit reports
    what it changed, so Phase 2 does not have to rework the flip.

1.11 **Retire the spike kernels.** Delete the `spike_*` kernels once the
    library kernel matches their results. Keep the report and the benchmark
    harness.
    - *Done on 9 December 2026*, after the owner accepted the benchmark
      gate's result. The spike kernels are last present at commit
      `02de2f1`. The library kernel's benchmark-only variants were
      removed the same day, at the start of Phase 2, and are last present
      at commit `47b749f`. Details are in the
      [phase 1 plan](phase1_plan.md).

1.12 **State the input contract in the flip modules.** Decision 9, in the
    headers of the layout, quad, selection and batch modules: what a valid
    mesh is, what is guaranteed on any input, and that "invalid topology"
    is best-effort. Comments only. After the benchmark gate.
    - *Done on 9 December 2026.* The layout module's header defines a valid
      layout and a valid mesh and states what holds on any mesh; the quad,
      selection and batch headers refer to it and say what their own
      invalid-topology reports mean. P2.1 added checked descriptor loads.
      Only the batch layout check can establish cross-mesh disjointness.

The original performance target was parity within measurement noise.
The [Phase 1 gate](spike_workgroup_mesh.md#phase-1-benchmark-gate-p17)
records the accepted measurements alongside the CPU and GPU checks.

### Phase 2: the rest of the workgroup tier

2.1 **Queries.** In-kernel traversal (the faces and vertices around a vertex,
    edge diamonds, boundary tests) and the operators built on it: face
    vertices, centroids, areas, normals, boundary flags, smoothing with
    separate source and destination, and per-mesh reductions. Traversal from
    a vertex needs one stored incident edge per vertex. That is enough for a
    manifold vertex with the correct boundary seed. Layout v2 stores the
    outgoing boundary edge for a boundary vertex, and `INVALID` for an
    unused vertex. Every edit that moves endpoints repairs the affected
    seeds. Built in P2.1–P2.4.

2.2 **Attributes.** One value per mesh-local ID, in the caller's arrays at a
    per-mesh base. Edits report what they created and changed so the
    caller's kernel can initialise, transfer or invalidate values.
    [Flip rows and corner sources](../shaders/workgroup/policy.wesl) are available.

2.3 **Constraints.** Protected edges and vertices that flips, splits and
    insertions respect, and how a constraint passes to the pieces of a split
    edge. The [flip example](../examples/shaders/workgroup.wesl) implements
    the rule for vertex, edge and face locks and application-defined seams.
    Add inheritance as each new edit is implemented.

2.4 **The edit transaction.** One contract for every edit that adds
    elements: reserve, initialise, commit, publish.
    - *Reserve* vertex, edge and face rows together, with room for
      attributes and provenance records. A batch decides admission before it
      writes anything, in the stable order of open decision 4. A refused
      edit changes nothing and leaks no IDs. For fixed costs, [ordered
      ranks](../shaders/workgroup/growth.wesl) reserve all kinds together
      using Nibe's `allocate_ranges_ordered`.
    - *Initialise* the new rows and attributes.
    - *Commit* the rewrites of existing rows.
    - *Publish* the new live counts, behind a `storageBarrier()`.
      The [insertion shader](../examples/shaders/insert.wesl) exercises all
      four steps, including simultaneous adjacent faces.
    - Counts are snapshotted once per round through a uniform load. Lanes
      stripe over that fixed range, and elements created in a round are
      first visited in the next one. Loops never chase a growing count.
    - Containment (decision 9) here means no write past a mesh's capacity
      on any input, corrupt counts included.

2.5 **Edge split and face insertion.** Interior first. A point on an edge is
    a split, not an insertion. Each adds one vertex, three edges and two
    faces. Each must write the new rows of all four relations, rewrite the
    faces it keeps and the edge-to-face entries of the surrounding edges,
    set the incident-edge entries, pass on constraints, and emit provenance
    (parent and new IDs) and dirty marks. [Face insertion](../shaders/workgroup/insert.wesl)
    and [edge splitting](../shaders/workgroup/split.wesl) have integer-grid
    examples. Boundary edges consume two new edges and one additional
    face, with a separate fixed-cost round.

2.6 **Building a mesh.** The Phase 1 builder gains the current validation
    (oriented manifold, no repeated corners, opposite-winding pairs
    [allowed](phase2_plan.md#6-what-a-valid-mesh-is)) and spare
    capacity. The [workgroup builder](../shaders/workgroup/build.wesl) constructs
    small meshes from GPU count and triangle rows. The same validation, as a function on its own, is the CPU
    validator of decision 9: it checks a packed buffer a caller did not
    build with the builder, descriptors included. The layout check must
    reject ranges that are disjoint as numbers but wrap in the shader's
    `u32` arithmetic (found in the Phase 1 review). Each later edit adds its
    own invariants to it.

2.9 **A GPU validator.** Built right after 2.1, since it uses the same
    traversal, and before the edits of 2.5, which use it as their check on
    the GPU. A workgroup-tier function with a result block per mesh, for
    meshes built or edited on the GPU by code that is not the library's.
    Ranges, face chains and agreement between the relations are local
    checks; one fan per vertex and no duplicate edge cost about one
    existing-edge check per edge, so it is a one-off, not a per-dispatch
    step. It checks the same definition as the CPU validator, and tests
    hold the two to the same answers. Each later edit (2.5, 2.8) extends
    both.

2.7 **Refinement on top of the edits.** These are separate pieces of work,
    not consequences of 2.5, and the heightfield example needs all of them:
    [exact orientation and in-circle predicates](../shaders/workgroup/grid.wesl)
    in the projected plane (implemented for a bounded integer grid),
    [constraint recovery](segment_recovery.md) between existing vertices,
    parent-to-child refinement, [capacity growth](../src/workgroup/gpu/growth.rs)
    between dispatches (implemented), [selective face processing](../shaders/workgroup/dirty.wesl)
    and dirty marks for position-only changes (implemented for faces).

2.8 **Collapses.** After refinement, the [edge contraction example](collapse.md)
    now covers link checks, disjoint concurrent winners, stable IDs and
    generation-checked reuse. Placement and simplification remain caller
    policies.

Done when a mesh can be built, queried, refined by repeated split or
insertion and flip batches, and read back valid, without a CPU readback
between batches. The [adaptive heightfield example](heightfield.md) exercises
the loop and tracks vertex ancestry. Its [second level](heightfield.md#nested-refinement)
preserves parent triangles in projection, including per-side attributes.

### Phase 3: public runtime and standalone kernels

Phase 3 delivered the first public runtime. Its [API follow-up](../ROADMAP.md#workgroup-api-milestones)
is tracked separately so that an implemented operation and an approved
design sketch have distinct status.

3.1 **Packaged kernels.** The [validator](../shaders/kernels/validate.wesl)
and [summary](../shaders/kernels/summary.wesl) link directly as read-only
roots. The [projected legalizer](../shaders/kernels/legalize.wesl) is a
bounded read-write kernel with protection flags. Packaged kernels and
application shaders share the [summary](../shaders/workgroup/summary.wesl)
and [legalization](../shaders/workgroup/legalize.wesl) functions.

3.2 **Rust GPU runtime.** Default feature `workgroup-gpu` provides upload,
borrowed buffers and reusable passes. Recording into the caller's encoder
leaves submission and readback to the application. Private scratch is the
default. [BatchScratch](../README.md#share-scratch-between-ordered-batches)
can serve batches in submission order, including CPU uploads and GPU builds.

3.3 **Consumer documentation.** The [README](../README.md) starts with
working workgroup examples. Keep proposed signatures in the [design
guide](api_design.md) until [consumer tests](api_design.md#how-we-will-test-the-design)
demonstrate them.

3.4 **CPU API.** The [builder, layout and validators](../src/workgroup.rs)
work with both GPU features disabled. Reference edit models remain in the
test harness.

### Phase 3.5 workgroup algorithms and tools

Start after [G2](workgroup_next.md#g-compare-the-two-runtimes). For each
algorithm, [test three consumers](api_design.md#phase-35-consumer-checks).
Run the default from Rust and application-owned WESL, then change one
policy using only public WESL functions. Verify each result independently.
Exercise refusal, recovery and repeated use. Keep GPU submission and optional
readback under the caller's control. Fixed junctions remain research
fixtures throughout this phase.

#### How the work is divided

Give each mesh one writer group for topology edits. Spread independent
reads across groups where useful. The [architecture guide](workgroup_parallelism.md)
shows how lanes divide each algorithm and where synchronization belongs.

[RXMesh](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/RXMesh_authorversion.pdf#page=7)
assigns a CUDA block to a patch. Our first unit is an independent mesh,
which avoids ownership transfer at a cut. Measure the cost of a long
vertex walk and the time spent waiting for one large mesh as smaller
meshes finish. These are two different sources of uneven work.

#### Reusable operations

Update this inventory as each consumer passes its tests. Link the code
and tests, record where the operation was reused and identify any gaps
in the public API. Extract shared functions when concrete uses agree on
ownership, inputs and failure behavior.

| Operation | Evidence today | Next use to prove |
|---|---|---|
| Neighborhood traversal | [Vertex fan walks](../shaders/workgroup/query.wesl) for [smoothing](../tests/flat_smooth.rs), [tangent planes](../tests/flat_relax.rs) and [curvature](../tests/flat_curvature.rs) | [Check incident triangles before 3D contractions](../shaders/workgroup/simplify.wesl). [Simultaneous winners](simplification_comparison.md) use the same checks. |
| Boundary traversal | [Face-oriented successors](../shaders/workgroup/query.wesl) and [loop labels](../shaders/workgroup/boundary.wesl) for [edge counts](../tests/flat_boundaries.rs) | Preserve boundary loops through edits |
| Connected components | [Vertex component labels](../shaders/workgroup/components.wesl) and [face counts](../tests/flat_components.rs) | Compare per-component counts after simplification |
| Manifold diagnostics | [Inspect topology](../shaders/workgroup/inspection.wesl) using validation, boundary loops, components and a [summary](../shaders/workgroup/summary.wesl) | Check that remeshing preserves components, loops and genus |
| Weighted accumulation | [Area-weighted normals](../shaders/workgroup/smooth.wesl) and [cotangent weights](../shaders/workgroup/curvature.wesl) | Choose adaptive edge lengths from curvature |
| Feature classification | [Creases and frozen motion locks](../tests/flat_analysis.rs) | Preserve classified features through topology edits |
| Iterative relaxation | [Single steps](../tests/flat_smooth.rs) and [bounded Jacobi iteration](../tests/flat_relax.rs) | Reuse tangential motion in remeshing |
| Candidate evaluation and ranking | [Heightfield quadrics](simplification.md), [3D endpoint scores](surface_simplification.md#scoring-endpoints-in-wesl) and [edit priority](edit_priority.md) | [One GPU winner](surface_simplification.md#one-gpu-winner-per-mesh) per round and [concurrent winners](surface_simplification.md#concurrent-edits-in-one-workgroup). [Equal-count error and GPU time](simplification_comparison.md). |
| Conflict-free selection | [Fixed-endpoint contraction claims](collapse.md#selecting-concurrent-contractions) | Cover the full affected neighborhood when a retained vertex moves |
| Incremental updates | [Dirty triangles in refinement](heightfield.md#one-submission) | Refresh geometry and candidate costs after local changes, checking against a full rebuild |
| Surface projection | [Immutable triangle capture and WESL projection](projection.md) | Project relaxed points in 3.5c and compare indexed queries against the scan in 3.6a |
| GPU convergence | [Active tiles](heightfield.md#one-submission) and [per-mesh residuals](../shaders/workgroup/relax.wesl) | Stop meshes independently during simplification and remeshing |

#### GPU-resident iteration

Where practical, let the GPU decide whether each mesh should continue.
Record bounded work with explicit storage limits. Use a loop within one
group or a sequence of ordered dispatches, with no mandatory CPU readback
between steps. Bound work per dispatch as well as the total round count.
For large inputs, split rounds across dispatches and skip finished meshes.
Document any required host intervention and measure its cost.

Test a mixed batch where one mesh already meets its goal, another needs
several rounds and a third cannot proceed. Report work completed and the
reason for stopping per mesh. Distinguish a verified goal from a stall,
an exhausted round budget, insufficient capacity or a detected input
failure. For fixed-step methods, report completion of the requested steps
separately from tolerance-based convergence.

Identify each mesh's output buffer and track topology and position
versions separately. The caller can also use one common destination if
the final pass gathers the results there. Mark a measurement stale if it
predates the last relevant edit or position change. For alternating
buffers, stop two meshes on odd and even steps while a third keeps running.
Have the next GPU pass read each final result and compare its output with
a CPU reference. For growing edits, retry after relocation and verify that
completed meshes stay unchanged.

#### Quality and parallelism

Use a sequential reference with the same input, constraints and numerical
conventions. For snapshot smoothing, compare each step within a stated
tolerance. For order-dependent edits, compare quality as the number of
edits admitted per round changes. Keep correctness checks on topology,
locks, seams and attributes in every run.

For 3.5b, use a [sequential greedy algorithm](https://doc.cgal.org/latest/Surface_mesh_simplification/index.html)
on the CPU as the quality reference. A GPU control should choose the
globally cheapest legal contraction per mesh after each update. Match
placement, costs and stable tie keys. Verify the accepted edge sequence
on a deterministic fixture before allowing more edits per round. Choose
exactly representable costs or gaps wider than the rounding error. Test
exact ties separately.

As in [this GPU simplification study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8341488/),
record time and quality together. Time the GPU control, a small batch and
all compatible winners within budget using the same timing boundaries.
Keep candidate ranking fixed. Record actual batch sizes, rounds, elapsed
time and achieved face counts. Report unmatched counts and stopping
reasons separately.

At matching face counts, measure attribute error on the same source
samples. Estimate [surface deviation in both directions](https://doc.cgal.org/latest/Polygon_mesh_processing/group__PMP__distance__grp.html)
using fixed samples on the original and the same sampling procedure on
each result. Report the largest sampled distance as an estimate. A strict
projection bound needs a separate check.

For 3.5c, hold the target length field and stopping rule fixed and compare
triangle quality, remaining violations and surface deviation. Use the
results to decide whether callers would benefit from controlling how many
edits run in a round.

#### Checkpoint A. Establish the workloads

[Checkpoint A](workgroup_workloads.md) records measured workloads and
storage on Metal, the five-library API review and the first tests for
each application. Retain the split between independent reads and one
topology writer per mesh. Repeat the
comparison on a second physical backend when available.
Review implementation choices against prior art after building each chunk.

#### 3.5a. Geometry, analysis and smoothing

[Constrained smoothing and refreshed normals](../README.md#smooth-a-surface-and-refresh-vertex-normals)
pass the [three consumer checks](api_design.md#phase-35-consumer-checks)
on Metal. The [tests](../tests/flat_smooth.rs) cover unequal incident
areas, adjacent free vertices, locked and isolated rows, cancelling and
zero areas, short walks, alternating buffers and stale results.

[Triangle quality and crease classification](../README.md#classify-features-and-measure-triangle-quality)
now feed two smoothing steps. An [application shader](../examples/shaders/workgroup_analysis.wesl)
can also freeze the vertices of thin triangles.

[Timing on Metal](smoothing.md) separates long walks from uneven mesh
sizes and checks motion, drift and normal error. [Bounded GPU iteration](../tests/flat_relax.rs)
distinguishes convergence, fixed steps, stalls, budget stops and failures.
[Splitting normal queries](smoothing.md#splitting-read-only-normal-queries)
helps large, uneven meshes. Combining dispatches in one compute pass
also benefits equal meshes on Metal. [Sharing one long fan](fan_cache.md)
helped all four disc sizes including index construction. Multiple long
fans, nearly cancelling sums and other adapters still need comparisons.

[Boundary loops](../README.md#follow-boundary-loops) use
[pointer jumping](https://jshun.csail.mit.edu/6886-s21/lectures/lecture2.pdf#page=39)
to find a common start. Each round doubles the length covered by each
vertex's minimum. A shorter loop can wrap and revisit vertices without
changing its minimum. For V live vertices and B boundary vertices this
takes O(V log(B + 2)) total work and at most 32 doubling rounds.
One lane can already follow a single loop using `boundary_next`. The
collective is useful when every vertex needs its loop's label.

[Connected components](../README.md#label-connected-components)
use two words per vertex. Each representative chooses the lowest ID
among neighboring sets, even if that ID is higher than its own. In a
cycle of three or more, the predecessor of the largest ID would instead
choose a smaller neighbor. Breaking mutual choices at the smaller ID
therefore leaves a forest. Each unfinished connected region has at most
half as many sets after each round, so V vertices need at most
floor(log₂ V) rounds for V > 0. Empty meshes need none.

Each round counts how many representatives became children. This bounds
the longest path to a root. Double the distance covered at each jump,
reading from a fixed snapshot as in [Liu and Tarjan's discussion of
shortcutting](https://arxiv.org/pdf/1812.06177#page=4). The smallest ID
in a connected region survives every round. Its chosen neighbor must
choose it back, so it wins their tie. This gives stable labels without
a final pass to find minima. The worst case scans the edges
O(log V) times and does O(V log² V) vertex work for V ≥ 2.
[Tests](../tests/flat_components.rs) check a serial contraction model on
every simple graph with up to six vertices. They compare the GPU's
round counts with that model and the labels with independent flood fills.

[Inspection](../README.md#inspect-surface-topology) validates connectivity
before computing any surface totals. The
[Euler formula for orientable surfaces](https://webhomes.maths.ed.ac.uk/~v1ranick/papers/hirschdx.pdf#page=102)
gives χ = 2C − 2G − B across C connected surfaces with G handles and B
boundary loops in total. Use only vertices incident to edges and subtract
isolated vertices from the graph component count. [Geometry Central's
genus documentation](https://geometry-central.net/surface/surface_mesh/basics/)
highlights the danger of assuming a single component. Our
[tests](../tests/flat_inspection.rs) distinguish a connected two-handle
surface from two separate tori and a disk. Both have total genus two.

These measurements describe connectivity. As in [Open3D's mesh
checks](https://www.open3d.org/docs/release/tutorial/geometry/mesh.html),
test self-intersections separately before drawing conclusions about a
geometric enclosure.

[Cotangent weights and curvature](curvature.md) share face measurements
across all incident edges and vertices. [Consumer tests](../tests/flat_curvature.rs)
feed a custom curvature mask into a Rust smoothing step.

[Tangential motion and Taubin pairs](../tests/flat_relax.rs) use the
same locks, step limits and final publication. One walk collects both
the displacement and the current area sum for tangential smoothing.
[Taubin pairs](../README.md#reduce-shrinkage-with-complete-taubin-pairs)
use the committed step count to choose the coefficient.

For an eigenmode of the identity minus the uniform neighbor average
with eigenvalue k, one pair scales the mode by (1 − 0.5k)(1 + 0.53k).
[Taubin's analysis](https://graphics.stanford.edu/courses/cs468-01-fall/Papers/taubin-fair-surface.pdf#page=4)
suggests a test independent of a second implementation. On a periodic
16 × 16 triangulation, two of the six neighbors are in the same ring
and two in each adjacent ring. A sinusoid along the rings has
k = 2(1 − cos θ)/3 where θ is the phase increment between rings.
The [test](../tests/flat_relax.rs) checks a broad wave and an alternating
ripple together. Four pairs amplify the broad wave slightly and remove
almost 90% of the ripple amplitude.

The coefficients match [Open3D's defaults](https://www.open3d.org/docs/release/python_api/open3d.geometry.TriangleMesh.html#open3d.geometry.TriangleMesh.filter_smooth_taubin).
We keep the neighbor weights uniform so the same linear operator
applies to both steps. Open3D weights by inverse distance.
[CGAL](https://doc.cgal.org/latest/PMP_Remeshing/group__PMP__local__remeshing__grp.html)
also projects a displacement onto the tangent plane. Its centroid
uses area weights. Keep that option for the remeshing study if uniform
weights give poor triangle quality.

The [three-rule comparison](smoothing_comparison.md) completes 3.5a on
Metal. On a rippled torus, four Taubin pairs reduced RMS distance to
the clean surface by 84%. On a clean torus, tangential smoothing
improved the fifth percentile of triangle quality but the worst
triangle deteriorated when one vertex was pinned. In 3.5c, test a
local quality and orientation check alongside projection.

#### 3.5b. Simplify a general 3D surface

The [fixed-endpoint implementation](surface_simplification.md) covers
the following baseline on Metal. The [Rust pass](../examples/simplify_surface.rs)
starts from an unchanged source and the [WESL consumer](../tests/shaders/flat_greedy.wesl)
manages its own buffers. Use the [matched-count comparison](simplification_comparison.md)
when considering other placement or selection policies.

Reuse the [contraction checks and identity rules](collapse.md) and the
[heightfield cost experiment](simplification.md). Begin with endpoint
placement on open and closed 3D triangle meshes. Test other placements
against that baseline. Check topology, orientation, locked vertices,
material boundaries and per-corner discontinuities before ranking allowed
candidates. Let the application supply attribute weights and hard constraints.

Try a face budget as an upper bound per mesh. An interior collapse
removes two faces, so a closed mesh may pass just below an odd target.
Check concurrent candidates against the remaining budget to avoid
unnecessary removals. Return the achieved count and distinguish a reached
target, no admissible contraction, exhausted work budget and a resource
refusal. Test a batch in which one mesh reaches its target while
another is constrained. Independently measure surface deviation and
attribute error. A low quadric cost alone does not bound either.

#### 3.5c. Remesh toward a target edge length

The [bounded closest-point query](projection.md) now handles independent
samples. The [WESL pass](projection.md#project-a-whole-mesh-in-wesl)
applies it to a complete mesh in one workgroup. [Rust callers](projection.md#reuse-a-surface-from-rust)
can reuse the same capture across projection passes. Keep an
immutable copy of the original triangles on the GPU. For small fixtures,
scan all source triangles per free vertex, skip zero-area triangles and
break distance ties by source face ID. Set and report a triangle limit
before dispatch. Refuse oversized inputs or a missing valid projection
without publishing partial results. Check points on faces, edges and
vertices against a CPU reference. Keep protected vertices fixed.
This gives the remesher a reference implementation before we consider
an acceleration structure.

The [CPU reference](uniform_remeshing.md) uses one target per mesh.
On the GPU the [topology trial](uniform_remeshing.md#apply-a-topology-trial-in-wesl)
selects and applies each split, collapse and flip in turn. The
[motion pass](uniform_remeshing.md#evaluate-projected-motion-in-wesl)
checks orientation and optional surface samples after tangential relaxation
and projection. The [numerical contract](numerical_contract.md) applies
safe arithmetic to Metal geometry kernels and separates exact grid tests
from filtered 3D decisions. The [bounded GPU loop](uniform_remeshing.md#run-from-rust)
publishes accepted rounds, tracks remaining violations and [retries a
blocked split after growth](../examples/remesh_surface.rs). Keep compiler
comparisons and performance measurements for the verification sweep. [CGAL's remeshing sequence](https://doc.cgal.org/6.2/PMP_Remeshing/group__PMP__local__remeshing__grp.html)
is a reference for the phases. State which edges can change, when to project back
to the source surface and how to prevent opposite edits from oscillating.
Bound the iteration count. Preserve seams, sharp features and caller locks
through every round, including growth and retries. Distinguish a fixed
vertex from a segment that cannot be split, collapsed or flipped. Count
oversized protected segments among the remaining violations. Check
for face reversals after projection before accepting a new snapshot.

Track edge-length distribution, poor triangles, distance to the input and
remaining violations. Verify the result on a plane with a boundary, a
curved closed surface and a mesh with a protected crease. Compare uniform
targets with an application-supplied length field after the uniform path
has a reference result.

### Phase 3.6 prepared geometry, direct mesh Booleans and SDFs

Start after 3.5c. [Prepared geometry](prepared_geometry.md) extends its
reference surface with optional acceleration, solid diagnostics and
distance queries. Set the precision and construction rules in 3.6b
before producing shared curves in 3.6c. In 3.6d, label face regions
using caller-defined edge barriers and reuse a prepared pair across
direct mesh Booleans. These must work without a sampled field.
Establish the exact baseline first. Then [test bounded deviation and
opt-in topology changes](roadmap_mopmesh_sdf.md#tolerance-aware-direct-booleans)
with the same solid validation at output precision.
Extraction and blending in 3.6e–f share the output
builder and can evaluate a prepared solid at requested points alongside
analytic functions or caller-supplied samples. No step requires baking
the mesh into a persistent volume.
See the [delivery checklist](../ROADMAP.md#phase-36-prepared-geometry-direct-mesh-booleans-and-sdfs)
and [design and tests](roadmap_mopmesh_sdf.md).

Allow independent reads and writes to disjoint sample or staging rows
across workgroups. Keep one topology writer per output mesh. A scan over
grid cells does not require patch ownership, ribbons or a device mesh API.

### Phase 3.7 Boolean effort and optional validation

[Phase 3.7](roadmap_boolean_effort.md) completed the caller contract
on Metal. Effort, permitted motion and final checks are independent
choices. Keep indexed output separate from explicit solid preparation.

### Phase 3.8 Faster direct mesh Booleans

The [one-pair study](boolean_corefinement_study.md) points to local
triangulation and inherited adjacency. [Manifold](boolean_manifold_study.md)
suggests selecting before triangulation for one output. For several
outputs [Trueform](boolean_trueform_study.md) makes a strong case for
sharing a sparse subdivision. [Test both schedules](roadmap_boolean_corefinement.md)
on the workgroup tier. [Automatic precision repair](boolean_precision.md)
is allowed at zero additional tolerance. Measure lost gaps and slivers.
Keep independent contact checks available and
enabled by default. Evaluate software wide-float filters in Nibe without
changing stored positions or replacing the exact fallback.

#### Checkpoint B. Choose the first device workload

After the [3.8 integration decision](roadmap_boolean_corefinement.md#38h-integration-and-promotion),
compare the full 3.5–3.8 applications. Retain the
[3.6h workloads](roadmap_mopmesh_sdf.md#36h-repeated-operations-and-end-to-end-benchmarks)
and [3.7 caller choices](boolean_design.md). Separate one-time
preparation from repeated queries. Measure intersection, splitting,
verification, classification and output construction separately. Compare first and
subsequent operations on one prepared pair with successive cuts on
recaptured outputs. Include the cost of bounding error, validating
results and retrying uncertain cuts in the tolerance comparison. Record
where the exact path wins. For the field path, isolate
sampling and extraction costs from topology construction.

For each pipeline, compare a single connected surface and batches with
similar total work. Separate time spent in traversal, selection, updates,
storage growth and host submission. Count useful edits and measure output
quality under the same constraints. Include a mixed batch with one slow
mesh. Identify which limit remains after exploiting independent reads and
batch parallelism.

Select a workload where distributing writers could justify the extra
storage, synchronization and replica maintenance. Record the existing
result, quality criteria and cost to beat. Reopen general Phase 4 work
against that case. Keep the single-writer path where it meets the workload's
needs. If no measured case justifies partitioning, record that result and
continue work on the workgroup tools. If the cause is unclear, run a
targeted experiment before choosing a partition format.

### Phase 4: the device tier on the kernel

4.0 **Design and experiments.** [Two patches](device_pair.md) established
a seam split and bounded recovery. The [junction work](workgroup_next.md#phase-40-experiment)
extends this to multiple owners and replicas. [The cost study](workgroup_next.md#e-measure-the-cost-before-defining-the-device-api)
and [private consumers](workgroup_next.md#f-turn-the-evidence-into-an-api)
cover fixed fixtures. [G2](flip_comparison.md) closed this investigation. The
following decisions belong to the work resumed after Checkpoint B.

- Which ribbon elements guarantee complete owner fans across arbitrary
  partitions, and how do we distinguish physical boundaries from cuts?
- How do we assign global identity, replicate attributes and refresh
  copies when ownership changes? Which invariants can a validator check
  without a trusted global table?
- What preconditions must the driver establish for the local kernel?
  How do we maintain containment, bound retries and preserve a published
  snapshot when one patch fails?
- How do the current bids compare with neighbor locks and rescheduling?
  Would scheduling whole active surfaces help where queuing individual
  bids did not? Revisit partial copies if copying dominates on larger meshes.
- How should partitioning, allocation, slicing and rebalancing use
  device-wide primitives? What replaces the original GPU sort and scan?

Before exposing a device API, apply the [same consumer tests](api_design.md#how-we-will-test-the-design)
to operations shared with the workgroup tier. Keep patch coordination
explicit in both languages.

4.1 **Build it.** Parity with the legacy tests covers queries and flips. The
    legacy code has no cross-patch splits or insertions, so those need their
    own acceptance tests.

4.2 **Construction of large meshes on the GPU**, with no mandatory CPU
    readback. The legacy GPU build's lessons are in the roadmap's GPU
    construction follow-ups. Its acceptance check is the device tier's GPU
    validator on what it built.

4.3 **Remove the legacy patch code** (`shaders/topology/`, the cavity, build
    and global-query runtime shaders, and their Rust modules) once 4.1's
    tests pass.

### Phase 5: switchover guidance

Benchmark both tiers on the same meshes from about 1 K to 2 M faces, alone
and in batches, on at least two GPUs. Publish where the device tier starts to
win and why.

## What the workgroup tier takes from Nibe

The first row uses the standalone `workgroup` package. Other paths are
relative to `nibe_gpu`. The table includes possible extensions as well as
the modules already used. [Projected predicates](../shaders/workgroup/grid.wesl)
and [height errors](../shaders/workgroup/height.wesl) implement their own
domain checks and use wider integer arithmetic for exact comparisons.

| Need | Module | Notes |
|---|---|---|
| Workgroup size and lane index | `workgroup::context` | Shared by the application, MOPMesh and Nibe |
| Dispatch sizing | `dispatch` | Current flat kernels index meshes by `group.x` |
| Priority hash | `hash::integer` (`lowbias32`) | |
| Sharing one lane's value with the workgroup | `collectives::broadcast` (`broadcast_u32`) | |
| Per-mesh sums, minima and maxima | `collectives::reduce` | Uses workgroup scratch |
| Admission of row and ID requests | `collectives::allocate`, `collections::device::id_counter` | Ordered allocation follows lane order. Establish request order first. |
| Flag and mask bits | `collections::bitset`, `collections::device::bitset` | The device functions take storage pointers |
| Triangle area, normal, centroid | `geom::triangle` | |
| Prepared geometry in 3.6a | `spatial::bvh_build`, `spatial::bvh` | Plan, refit and stackless queries using the pinned Nibe revision |
| The Delaunay rule in the example | `geom::delaunay` (`delaunay_flip_needed`) | Takes the tangent of the tolerance and has numeric preconditions; not a robust predicate for constrained triangulation |
| `normalize_or_zero` | `math::vector` | Returns zero below a squared length of 2^-102, where MOPMesh's checks for exactly zero |
| Position checks in the builder | `bits::float` | |

So the tier does use `workgroup::scratch`, through the reductions and
ordered allocation, and those kernels need workgroup zero-fill (step 0.5).
Not needed as planned: `collections::workgroup`,
`collections::device::hash_map`, the histogram and the segment sort. The
device tier may need some of them.

## Where each open roadmap item goes

| Roadmap item | Goes to |
|---|---|
| Caller-defined stable edit priorities | 1.3 for selection, 2.4 for admission |
| Application-defined attribute policies; attribute-aware edits | 1.10, 2.2 |
| Edit provenance and stable IDs | 2.5; retirement and reuse of IDs in 2.8 |
| Dirty geometry tracking, including position-only changes | 2.5, 2.7 |
| Edge and face constraints, protected geometry | 2.3 |
| Non-blocking, GPU-resident editing | 1.6 |
| Non-blocking GPU construction | 2.6 follow-up for small meshes; 4.2 for large |
| ID allocation, interior edge splits, face insertion | 2.4, 2.5 |
| Capacity growth | 2.7 for one mesh, between dispatches; Phase 4 across patches |
| Cross-patch splits and insertions; patch slicing | Phase 4 |
| Sparse-request processing and dispatch fusion | 2.7 (dirty elements only) on the workgroup tier; Phase 4 for the device tier |
| Geometry, analysis and smoothing | Harness in 2.1, public operators and end-to-end workloads in 3.5a |
| Collapses, QEM simplification | Contractions and heightfield example in 2.8, general 3D reduction in 3.5b |
| Isotropic remeshing | 3.5c, followed by an adaptive target experiment |
| Face-corner attributes and import | Transfer examples in 2.2 and 2.5, transfer contracts in the [API milestones](../ROADMAP.md#workgroup-api-milestones). General import is unscheduled |
| GPU-side buffer allocation and recycling | 2.4 within a mesh; pools across meshes not scheduled |
| Grid predicates, segment recovery, parent-to-child refinement, adaptive heightfield example | 2.7 |
| Prepared spatial queries, direct Booleans and SDF extraction | 3.6 builds on bounded projection from 3.5c |
| General constrained triangulation and subdivision | Candidates for later work |
| Legacy phase 5 steps 5 and 6 (cross-patch cost, lock review) | Superseded by 4.0 |
| GPU build follow-ups; static API review follow-ups | Frozen with the legacy code; revisited in Phase 4 |
| Persistent scratch buffers | [Sizing, lifetime and ordered reuse](../README.md#share-scratch-between-ordered-batches) in 3.2 |
| Batches of small, independently growing meshes | [Measured on Metal](heightfield.md#timing-independent-tiles). Extend to both tiers in Phase 5 |
| Additional GPU vendors and backends | 0.4, then Phase 5 |
| Release: stable contracts, packaging, a clean-consumer check, publishing | After Phase 3. The wgpu Git dependency still blocks publishing to crates.io |
| Bevy meshlet experiment | Unchanged; after Phase 2 |

## Future upstream needs

The current workgroup tier needs no changes to Nibe. Ordered allocation
and [recycling](collapse.md#dense-rows-and-long-lived-identity) have
working implementations. Revisit device-wide primitives when the
partitioner has a measured workload.

## Risks

- **The direct comparison with legacy edits covers flips.** Growth and
  scheduling have [separate measurements](heightfield.md#refreshing-the-active-list).
  A list can span several rounds only while jobs cannot wake mid-phase.
- **One GPU, one backend.** Steps 0.3 and 0.4 exist to find problems early.
- **The fork.** MOPMesh and its consumers depend on an unreleased Naga
  feature until it ships upstream. Browser support does not follow from the
  native fork.
- **Shared configuration.** Keep the package registration and scratch
  tests when upgrading either dependency. A duplicated override or allocator
  can compile and still give wrong results.
- **A single writer can limit throughput** on a large connected mesh.
  Independent [face reads](face_queries.md#compare-the-two-runtimes)
  already scale across groups. Compare [flip timings](flip_comparison.md)
  with complete applications at Checkpoint B.
- **The device tier is experimental.** Fixed junctions exercise shared
  vertices, but the tests assume a known global table. Keep layouts
  flexible until partitioning and scheduling have been measured.
- **Two code paths exist until Phase 4 lands.** The legacy code gets no
  fixes beyond keeping its tests passing.
