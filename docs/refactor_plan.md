# Refactor plan: two tiers on one flat kernel

Status: proposed on 8 December 2026. On this branch so far: the throwaway
spike and Phase 0, except step 0.4, which needs hardware.
The [spike report](spike_workgroup_mesh.md) has the measurements this plan
rests on. The [roadmap](../ROADMAP.md) tracks progress against the phases
below.

## Bottom line

- **Two supported APIs.**
  - The *workgroup tier*: one workgroup owns one whole mesh. Many meshes run
    at once as many workgroups. An edit batch is one dispatch.
  - The *device tier*: one mesh spans many workgroups, as patches with
    ribbons, with coordination between dispatches.
- **One layout and one edit kernel for both.** A mesh, or a patch of a
  larger mesh, is stored in the flat layout the spike used (edge to vertices,
  face to edges, edge to faces) and edited by the same functions. The device
  tier adds only partitioning, ribbons and coordination between patches.
- **Functions take the caller's buffers.** The WESL core declares no bindings
  and no entry points. Functions take storage pointers, so they need WGSL's
  `unrestricted_pointer_parameters` and the `phayes/wgpu` fork. There is no
  second, value-only engine.
- **MOPMesh depends on Nibe** for workgroup configuration, collectives,
  hashing, bitsets, allocation and geometry helpers.
- **Scratch lives mostly in storage.** The spike's kernel declares 20 bytes
  of workgroup memory. Claim tables and candidate lists are in buffers the
  caller provides, so mesh size is not tied to workgroup memory. Device
  limits still apply: a storage binding is 128 MiB by default, and IDs and
  offsets are 32-bit words with a few bits reserved.
- **Today's patch code stays working until the device tier replaces it.** It
  is frozen meanwhile: no new features and no port to Nibe.

What this adds, changes and removes:

| | Now | After |
|---|---|---|
| Stored mesh | Patch arena, masks, owner tables, per-patch ID maps | Flat relations per mesh or patch, plus a small descriptor |
| WESL core | Value helpers, plus modules that fix bindings at group 1 | Binding-free functions over storage pointers |
| Workgroup size | `PATCH_LANES` constant | Nibe's `WORKGROUP_SIZE` override and `WorkgroupContext` |
| Small-mesh edits | Interior pass plus up to 154 cross-patch passes | One dispatch per batch |
| Large-mesh edits | Cross-patch rounds over the patch arena | Device tier over flat patches (Phase 4) |
| Utilities | MOPMesh's own scan, hash, bit and geometry helpers | Nibe |

## Decisions made

All by the owner on 8 December 2026, after the spike.

1. The workgroup tier is a first-class API and supports meshes of any size.
2. The device tier is a first-class API and is not dropped.
3. Guidance on when to move from the first to the second comes last, from
   benchmarks.
4. The device tier is rebuilt on the workgroup tier's kernel and layout.
5. MOPMesh takes Nibe as a path or git dependency on `/opt/nibe`, so Nibe can
   change alongside it.
6. The plan and doc updates live on the spike branch.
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

Following from the spike's result and decision 4, and not stated separately
by the owner: inside one workgroup the mesh has no patches or ribbons (the
spike's variant A), and lane-per-patch is not pursued.

## Open decisions

Each has a recommendation. They are settled in the phase named.

1. **Binding budget (Phase 1).** The spike binds eight storage buffers, which
   is WebGPU's default limit, and leaves none for a caller's own data.
   - *Recommended:* pack each mesh's descriptor and three relations into one
     `array<u32>`, keep claims in one `array<atomic<u32>>`, and candidates in
     one scratch `array<u32>`. That is three buffers. The remaining five must
     also hold positions, statuses, attributes and provenance.
   - *Alternative:* keep one buffer per relation and require callers to raise
     the limit.
   - Packing changes the function signatures, not only the bindings. WGSL
     forbids passing the same buffer to two pointer parameters when one is
     written, even at disjoint offsets. So each function takes one pointer to
     the packed array plus offsets, where the spike's `flip_quad` takes three
     pointers.
   - Query kernels that only read need their own accessors: a pointer to a
     read-only buffer and a pointer to a writable one are different types.
   - Measure the cost of the extra offset arithmetic before fixing the API.
2. **Scratch placement (Phase 1).** The owner's original preference was hot
   scratch in workgroup memory. The spike put the claim table in storage and
   did not measure the alternative.
   - *Recommended:* storage is the general path, because it does not tie
     mesh size to workgroup memory. This goes against that preference and is
     the owner's call.
     Measure a workgroup-memory claim table for small meshes as an optional
     fast path. At 4,225 vertices, one claim word per vertex is about 17 KB,
     which may cost occupancy; two words per vertex is about 34 KB, over the
     32 KB budget.
   - The caller owns the scratch buffers. Sizes: one or two claim words per
     vertex, and one to five candidate words per edge (the spike used five;
     one word per edge with a re-read of the quad is untested).
   - Neither placement was compared in the spike, and no mesh larger than
     8K faces was measured.
3. **Wider bids and caller priorities (Phase 1).** The spike's 32-bit bid
   limits a mesh to 65,535 edges and a batch to 61 rounds, and its priority
   is a 10-bit hash. The roadmap asks for stable, caller-defined edit
   priorities, free by default if possible.
   - *Candidate design, from Codex's review, untested:* two atomic words per
     vertex (priority, then a unique stable key) and a separate "taken" bit
     per vertex. Each round clears the two words; candidates take the maximum
     priority at each footprint vertex; after a barrier, candidates that
     match the winning priority take the maximum key; after another barrier,
     a candidate that holds both words at every footprint vertex is
     selected. This needs no packed round counter or edge index and no
     64-bit atomics.
   - It adds a barrier per round and a second claim word. Measure it against
     the spike's single word before promising stable priorities at no cost.
4. **Order of admission when room runs out (Phase 2).** Stable selection is
   not enough for stable results: when a mesh has room for only some of a
   batch's edits, which ones are admitted must not depend on scheduling. The
   spike appends candidates in whatever order lanes reach an atomic counter,
   so admitting "in lane order" over that list would not be stable. Admission
   has to follow the stable request key. Its cost is unmeasured.
5. **How Nibe is packaged for a path dependency (Phase 0).** Settled in
   step 0.2: a `nibe_gpu` crate in Nibe's repository.
   - *Deferred by the owner:* how downstream consumers register and link
     Nibe, including the transitive proof through a public MOPMesh module.
   - *Deferred, possibly a `wesl` issue to raise:* with only MOPMesh
     registered, Nibe links under `import_`-prefixed names that depend on
     registration order. In every case tried it still linked one copy of
     each Nibe module, so names changed but state was not duplicated.
6. **Device tier design (Phase 4).** Ribbons, ownership and IDs over flat
   patches are undesigned. Phase 4 opens with a design and a spike.

## Phases

Each phase lists its steps and what "done" means. Later phases are less
detailed on purpose; each gets its own plan when it starts.

### Phase 0: foundations

0.1 **Toolchain.** Done on this branch: MOPMesh builds on `phayes/wgpu` at
    the commit Nibe pins, and the existing suite passes in release.

0.2 **Nibe as a dependency.** The spike avoided Nibe. The plan as written:
    - Nibe's repository root is the `nibe-cli` crate, and the staged
      `nibe_gpu` package under `target/nibe-package/cargo` is stale (0.1.1,
      no `workgroup` submodules). A path dependency needs a `nibe_gpu` crate
      that lives in the Nibe repository and reads `shaders/` directly.
    - Mechanism to verify, in this order: a small crate whose `build.rs`
      scans Nibe's `shaders/` with `wesl`'s `PackageBuilder` and whose
      `lib.rs` exposes the result, as MOPMesh's own crate does; failing that,
      a committed generated `lib.rs` like the one `nibe package cargo`
      writes, with its include paths adjusted. Neither has been built.
    - MOPMesh needs Nibe as both a normal and a build dependency, because the
      package code `wesl` generates refers to its dependencies' packages. It
      registers Nibe with `PackageBuilder::add_package` and on the runtime
      shader resolver.
    - `wesl` 0.6's package `validate()` checks each module's raw source. It
      applies no feature flags and does not validate dependencies, so it
      proves nothing about flagged modules linking. The proof is compiling
      consumer kernels with the feature `unrestricted_pointer_parameters`
      turned on in the compile options.
    - A package cannot carry a feature requirement. Every downstream project
      that compiles MOPMesh's shaders must turn the feature on itself;
      document that.
    - Done when one MOPMesh kernel imports a Nibe collective and a
      `collections::device` function, links, and runs correctly on Metal,
      and a separate downstream test crate does the same through MOPMesh's
      package.
    - *Done, with one part deferred.* The first mechanism worked: Nibe's
      `crates/nibe_gpu` (branch `claude/nibe-gpu-path-crate`) packages
      `shaders/` in its build script. MOPMesh takes it by absolute path,
      `/opt/nibe/crates/nibe_gpu`, and builds only while that checkout has
      the crate. `runtime_shaders/nibe_link.wesl` calls `reduce_sum_u32` and
      `bitset_try_set` and is checked against the CPU on Metal. The
      downstream integration test `tests/nibe_package.rs` checks that
      MOPMesh's package lists Nibe as a dependency, and compiles and runs a
      consumer that registers both packages. Downstream linking through a
      public MOPMesh module is deferred; see open decision 5.

0.3 **Uniformity check.** WGSL requires barriers in uniform control flow, and
    no tool has checked the spike's kernels. Run them through Tint, using
    Nibe's `tools/tint-check` if it fits. That tool compiles exported WGSL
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
      kernels, their benchmark variants and the Nibe link kernel. Rerun
      the check on every new kernel the same way.

0.4 **A second backend.** Rerun the workgroup-mesh benchmark on Vulkan or
    DX12, on a discrete GPU if one is available. Needs hardware from the
    owner. The benchmark now times the legacy baseline and the library
    kernel. To time the library kernel's benchmark-only variants as well,
    run it at commit `b162981`, with Nibe at `795a0b4`; for the spike's
    variants A and B, at commit `ebabf28`.

0.5 **Workgroup zero-fill.** MOPMesh's pipelines turn off wgpu's zero-fill of
    workgroup memory; Nibe's `workgroup::scratch` arenas rely on it. Make the
    setting per pipeline, and keep zero-fill on for any kernel that reaches
    Nibe scratch, directly or through a collective. Several collectives use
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
      `ebabf28`. The library kernel's benchmark-only variants were
      removed the same day, at the start of Phase 2, and are last present
      at commit `b162981`. Details are in the
      [phase 1 plan](phase1_plan.md).

1.12 **State the input contract in the flip modules.** Decision 9, in the
    headers of the layout, quad, selection and batch modules: what a valid
    mesh is, what is guaranteed on any input, and that "invalid topology"
    is best-effort. Comments only. After the benchmark gate.
    - *Done on 9 December 2026.* The layout module's header defines a valid
      layout and a valid mesh and states what holds on any mesh; the quad,
      selection and batch headers refer to it and say what their own
      invalid-topology reports mean. The headers promise containment for
      any mesh in a valid layout, not for an invalid layout: no function
      checks a descriptor, so a corrupt one can direct writes anywhere.
      That is narrower than decision 9's "any input at all" and is for the
      owner to confirm or change.

Done when the library kernel passes the validator and CPU-model tests on
mixed batches, and its benchmark is within noise of the spike's variant A.

### Phase 2: the rest of the workgroup tier

2.1 **Queries.** In-kernel traversal (the faces and vertices around a vertex,
    edge diamonds, boundary tests) and the operators built on it: face
    vertices, centroids, areas, normals, boundary flags, smoothing with
    separate source and destination, and per-mesh reductions. Traversal from
    a vertex needs one stored incident edge per vertex. That is enough for a
    manifold vertex if a boundary vertex is walked in both directions and an
    unused vertex has an invalid entry. Every edit that moves an edge's
    endpoints, a flip included, must repair it.

2.2 **Attributes.** One value per mesh-local ID, in the caller's arrays at a
    per-mesh base. Edits report what they created and changed so the
    caller's kernel can initialise, transfer or invalidate values.

2.3 **Constraints.** Protected edges and vertices that flips, splits and
    insertions respect, and how a constraint passes to the pieces of a split
    edge. This comes before splits so they are written against it.

2.4 **The edit transaction.** One contract for every edit that adds
    elements: reserve, initialise, commit, publish.
    - *Reserve* vertex, edge and face rows together, with room for
      attributes and provenance records. A batch decides admission before it
      writes anything, in the stable order of open decision 4. A refused
      edit changes nothing and leaks no IDs. Nibe's `id_counter` set
      functions already reserve several kinds at once.
    - *Initialise* the new rows and attributes.
    - *Commit* the rewrites of existing rows.
    - *Publish* the new live counts, behind a `storageBarrier()`.
    - Counts are snapshotted once per round through a uniform load. Lanes
      stripe over that fixed range, and elements created in a round are
      first visited in the next one. Loops never chase a growing count.
    - Containment (decision 9) here means no write past a mesh's capacity
      on any input, corrupt counts included.

2.5 **Edge split and face insertion.** Interior first. A point on an edge is
    a split, not an insertion. Each adds one vertex, three edges and two
    faces. Each must write the new rows of all three relations, rewrite the
    faces it keeps and the edge-to-face entries of the surrounding edges,
    set the incident-edge entries, pass on constraints, and emit provenance
    (parent and new IDs) and dirty marks.

2.6 **Building a mesh.** The Phase 1 builder gains the current validation
    (manifold, oriented, no degenerate or duplicate triangles) and spare
    capacity. Building small meshes on the GPU inside one workgroup is a
    follow-up. The same validation, as a function on its own, is the CPU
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
    exact orientation and in-circle predicates in the projected plane,
    constraint recovery, parent-to-child refinement, growing a mesh's
    capacity between dispatches, processing only the elements marked dirty,
    and dirty marks for position-only changes.

2.8 **Collapses.** Deferred until refinement works end to end, as the roadmap
    already says. Collapses bring ID retirement and reuse, and a way to tell
    a retired ID from its reuse.

Done when a mesh can be built, queried, refined by repeated split or
insertion and flip batches, and read back valid, without a CPU readback
between batches. The adaptive heightfield example is the acceptance case and
also needs 2.7.

### Phase 3: public runtime and standalone kernels

3.1 **Entry-point wrappers.** Optional WESL modules that declare bindings and
    entry points for callers who want a ready-made kernel.

3.2 **Rust runtime, behind a feature.** Upload of mesh batches, encoding into
    the caller's command encoder, borrowed input and output buffers. No
    submits or readbacks inside operators.

3.3 **Examples and README.** Rewrite the examples on the new API, then the
    README, which documents only what is implemented.

3.4 **What the public Rust API keeps from the CPU side.** The roadmap's
    earlier note stands: the public Rust API is for running the GPU shaders,
    and CPU code used only to check the GPU belongs behind a non-default
    feature. The CPU validator and layout check are not such code: callers
    with unverified input need them, so they become public here, with the
    builder.

### Phase 4: the device tier on the kernel

4.0 **Design and spike first.** This is a gate, not a formality. To settle:
    - how a patch stores ribbon elements in the flat layout, and how the
      in-patch kernel treats them;
    - ownership, and mesh-wide against patch-local IDs;
    - the cross-patch protocol. Today's bid-then-act rounds are the starting
      point, and the deferred review of bid-then-act against RXMesh's
      try-lock loop belongs here;
    - partitioning, including what replaces the GPU build's sort and scan
      (Nibe's device-wide algorithm convention);
    - how much ribbon a patch needs for a complete walk around each of its
      vertices, and how a true mesh boundary is told apart from the edge of
      a patch's copy;
    - whether attributes are stored once or copied with ribbons, who may
      write a copied element, and when copies are refreshed;
    - identity and provenance of an element that moves between patches;
    - allocation across patches, patch slicing and rebalancing;
    - recovery when a coordinated edit fails part-way;
    - which of the kernel's preconditions the device tier's wrappers must
      establish before calling it;
    - what a valid mesh is across patches (ribbons, ownership and copies
      included), what containment means there, and which validator checks
      it (decision 9).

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

Nibe's roadmap has a replacement table written against the patch code. Much
of it (the patch ID maps, neighbour staging, `exclusive_scan_64`) has no
counterpart in the flat kernel. This is the list for the new tier; check each
function's semantics when adopting it.

| Need | Nibe module | Notes |
|---|---|---|
| Workgroup size and lane index | `workgroup::context` (`WORKGROUP_SIZE`, `WorkgroupContext`) | |
| Flattened dispatch index | `workgroup::dispatch` | |
| Priority hash | `hash::integer` (`lowbias32_u32`) | |
| Sharing one lane's value with the workgroup | `collectives::broadcast` (`broadcast_u32`) | |
| Per-mesh sums, minima and maxima | `collectives::reduce` | Uses Nibe scratch |
| Admission of row and ID requests | `collectives::allocate`, `collections::device::id_counter` | `allocate_ranges_ordered` uses Nibe scratch; `id_counter` needs the pointer flag |
| Flag and mask bits | `collections::bitset`, `collections::device::bitset` | The `device` module needs the pointer flag |
| Triangle area, normal, centroid | `geom::triangle` | |
| The Delaunay rule in the example | `geom::delaunay` (`delaunay_flip_needed_vec3f`) | Takes the tangent of the tolerance and has numeric preconditions; not a robust predicate for constrained triangulation |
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
| Collapses, QEM simplification | 2.8, after refinement works |
| Isotropic remeshing | After 2.8; not scheduled |
| Face-corner attributes, attribute-aware import | After 2.2; not scheduled |
| GPU-side buffer allocation and recycling | 2.4 within a mesh; pools across meshes not scheduled |
| Robust constrained Delaunay, constraint recovery, parent-to-child refinement, adaptive heightfield example | 2.7 |
| Legacy phase 5 steps 5 and 6 (cross-patch cost, lock review) | Superseded by 4.0 |
| GPU build follow-ups; static API review follow-ups | Frozen with the legacy code; revisited in Phase 4 |
| Persistent scratch buffers | Scratch is caller-owned from Phase 1. The roadmap also asks for capacity, lifetime and concurrent-use contracts; write those in 1.6 and 3.2 |
| Batches of small, independently growing meshes | The workgroup tier's main case; benchmark in Phases 1 and 5 |
| Additional GPU vendors and backends | 0.4, then Phase 5 |
| Release: stable contracts, packaging, a clean-consumer check, publishing | After Phase 3. The fork and the Nibe path dependency block publishing to crates.io until both have releases |
| Bevy meshlet experiment | Unchanged; after Phase 2 |

## Changes for Nibe

Nibe's `docs/dev/roadmap.md` was edited with this plan to say the following.
The work itself is not started.

- A path-dependable `nibe_gpu` crate in the repository (step 0.2).
- The MOPMesh adoption section should describe both tiers. The replacement
  table there applies to the legacy code and is superseded by the table
  above for the workgroup tier.
- The device-wide algorithm convention keeps its driver, but it is now needed
  for Phase 4, not next.
- New follow-ups this plan needs: admission of ID requests in a stable order
  (2.4; Nibe's planned lane-order admission is stable only if the requests
  reach it in a stable order), and free lists for recycled IDs when
  collapses arrive.

## Risks

- **Only flips are measured.** Splits and insertions add allocation, mutable
  counts and more barriers. The spike's lead may shrink.
- **One GPU, one backend.** Steps 0.3 and 0.4 exist to find problems early.
- **The fork.** MOPMesh and its consumers depend on an unreleased Naga
  feature until it ships upstream. Browser support does not follow from the
  native fork.
- **Nibe linking through a MOPMesh module is unproven**; step 0.2 proved
  direct linking only (open decision 5). MOPMesh also builds only while
  `/opt/nibe` has the `nibe_gpu` crate checked out.
- **One workgroup is at most 256 lanes** at WebGPU's default limit. The
  workgroup tier handles a large mesh correctly but slowly; that is what the
  device tier is for.
- **The device tier is undesigned.** Phase 4 could change the flat layout.
  Keep layout changes cheap until its design gate has passed.
- **Two code paths exist until Phase 4 lands.** The legacy code gets no
  fixes beyond keeping its tests passing.
