# MOPMesh technical design and feasibility assessment

Rust / WESL / WebGPU • first written 26 November 2026 • revised 11 December 2026

This document describes the architecture MOPMesh is moving to, the code that
exists today, and how the two relate. The [refactor plan](docs/refactor_plan.md)
has the phases and open decisions, the [roadmap](ROADMAP.md) tracks progress,
and the [README](README.md) documents the API that is implemented now.

## Executive summary

MOPMesh (Mahmoud–Owens–Porumbescu Mesh) is an independent Rust/WESL project
inspired by RXMesh, the Ribbon-matriX Mesh architecture introduced in 2021 and
extended to dynamic topology in 2025. Its goal is GPU-resident triangle mesh
processing on multiple GPU vendors, without a CUDA dependency.

The design has two supported tiers built on one stored layout and one edit
kernel:

- In the **workgroup tier**, one workgroup owns one whole mesh. Its
  invocations cooperate on that mesh, and many meshes run at once as many
  workgroups. An edit batch is one dispatch.
- In the **device tier**, one mesh spans many workgroups as patches with
  ribbons, as in RXMesh, with coordination between dispatches. Each patch is
  stored and edited as the workgroup tier stores and edits a mesh.

The workgroup tier implements flips, traversal and reductions. Its WESL
modules are importable. The flat Rust builder and GPU runners are test-only.

The public Rust runtime still uses the legacy patch-and-ribbon implementation for static queries, typed attributes, GPU construction, and edge
flips inside patches and across patch borders. It works and is tested, but it
is slow and heavy on small meshes, and it is frozen until the device tier is
rebuilt.

A spike on 8 December 2026 measured the workgroup tier's design on meshes of
about 8K faces. It settled Delaunay flips 31–167x faster than the legacy code
and held a tenth of the memory, on one Apple M1 Max through Metal. Only edge
flips, one mesh size, one GPU and one backend were measured. See the
[spike report](docs/spike_workgroup_mesh.md).

Performance parity with CUDA RXMesh is unproven.

## Scope

- Oriented manifold triangle meshes, with boundaries and disconnected
  components.
- A reusable WESL library that other WESL projects import into their own
  kernels and pipelines, independent of MOPMesh's host code.
- Connectivity queries, typed attributes and geometry operators.
- Topology edits: edge flips first, then edge splits and face insertion, then
  collapses.
- Both tiers, with measured guidance on when to use which.
- Alum is a best-effort CPU reference: we accept differences from it, and
  project CPU models serve as oracles where Alum's operations don't match
  ours.
- Deferred: numerical solvers, automatic differentiation and full CUDA API
  parity.

## Decision gates

| Gate | Evidence required | State |
|---|---|---|
| Workgroup tier viable | Correct queries and edits on whole meshes in one workgroup; a measured advantage over the legacy code at small sizes | Shown for flips only, by the spike |
| Device tier viable | Conflict-free edits across patches on the flat layout; bounded retries; no topology corruption | Not started; the legacy code shows cross-patch flips are possible |
| Switchover understood | Both tiers measured on the same meshes across sizes and batch counts | Not started |
| Production viable | More than one vendor and backend, reliable capacity handling, stable contracts and packaging | Not started |

# 1. Upstream, dependencies and licensing

RXMesh is maintained in owensgroup/RXMesh. The 2021 paper introduces the
patch/ribbon structure; Dynamic Mesh Processing on the GPU (2025), by Ahmed
H. Mahmoud, Serban D. Porumbescu and John D. Owens, introduces dynamic cavity
operations. \[1–3\]

## BSD-2-Clause

The upstream repository uses BSD-2-Clause. Its copyright notice is “Copyright
(c) 2022, owensgroup.” The license permits modification, translation,
redistribution, commercial and proprietary use, subject to preservation of
the original notice, conditions and disclaimer. Binary redistributions must
reproduce these in accompanying materials. \[4\]

MOPMesh uses BSD-2-Clause; `LICENSE`, `THIRD_PARTY_NOTICES` and the README
retain project licensing and reference information. A release
dependency/asset audit remains future work. BSD-2-Clause does not expressly
grant patent rights; avoid implying author endorsement through the project
name.

## Dependencies the design relies on

- **The `phayes/wgpu` fork of wgpu 31**, pinned by commit. It carries a draft
  Naga inline pass that implements WGSL's `unrestricted_pointer_parameters`,
  which lets a function take a pointer to a storage buffer. \[17\] MOPMesh and
  every application using it must build against the same commit until the
  feature ships in a wgpu release. Browser support does not follow from the
  native fork.
- **Nibe** (`nibe_gpu`), a WESL utility library licensed MIT or Apache-2.0,
  for collectives, hashing, bitsets and geometry helpers. \[18\] Cargo
  resolves the published 0.2 release. Nibe and MOPMesh both import
  `workgroup` 0.1 for lane configuration and shared scratch.
- **`wesl`** compiles and packages the shaders.

## Running the RXMesh reference without CUDA

| **Option**         | **Assessment**                                                                      |
|--------------------|-------------------------------------------------------------------------------------|
| Remote NVIDIA GPU  | Preferred for reproducible reference outputs and comparable benchmarks.             |
| SCALE              | CUDA compilation targeting AMD; inline PTX and library compatibility merit testing. |
| ZLUDA              | Experimental CUDA translation targeting AMD; compatibility unverified.              |
| HIP / ROCm or SYCL | Substantial additional porting work; not a drop-in solution.                        |
| CPU emulation      | Possible experimental route, unsuitable for performance comparison.                 |

No official non-CUDA RXMesh backend was identified. SCALE and ZLUDA are
candidates for investigation, not validated RXMesh execution paths. \[5–6\]

# 2. Architecture and GPU representation

## Two tiers on one kernel

| | Workgroup tier | Device tier |
|---|---|---|
| Unit of work | One workgroup owns one whole mesh | One mesh spans many workgroups |
| Stored mesh | Flat relations per mesh | The same flat relations per patch, plus ribbons and ownership |
| Parallelism | Invocations cooperate within a mesh; many meshes run at once | Patches run at once, with coordination between dispatches |
| An edit batch | One dispatch | Several coordinated dispatches |
| Suits | Many small and medium meshes | One large mesh |
| State | Flips, traversal and reductions implemented | Planned; today's patch code is its predecessor |

One workgroup has at most 256 invocations at WebGPU's default limit. The
workgroup tier therefore handles a mesh of any size correctly, but a single
large mesh uses a small part of the GPU. The device tier exists for that
case. Where the switch pays is to be measured, not assumed.

Both tiers share one edit kernel. The device tier adds partitioning, ribbons
and coordination between patches; it does not have its own edit operations.

## Layers

| Layer | Responsibility |
|---|---|
| WESL core | Layout accessors, traversal, selection of compatible edits, edit operations, operators. No bindings and no entry points; functions take the caller's storage buffers by pointer. |
| WESL entry points (optional) | Ready-made kernels that declare bindings and call the core. |
| Rust runtime (optional, behind a feature) | CPU mesh construction and validation, upload, pipelines, encoding into the caller's command encoder. |
| Nibe and workgroup | Shared workgroup configuration and scratch, collectives, hashing, bitsets, allocation and geometry helpers. |
| Applications | Compose the core with their own data, rules and pipeline stages. |

The application owns the device, queue, command encoder and submission.
Operators record commands and leave their results on the GPU.

The legacy code has the same intent but meets it differently: its helpers
take values, because Naga used to reject storage pointers, and its patch
readers, flip pass and ID maps fix their bindings at group 1.

## Reusable WESL library requirement

The shader code is a public library as well as the implementation behind the
Rust API. Other WESL projects must be able to import its types, traversal
helpers and operators without adopting MOPMesh's entry points or host
scheduling. A consumer must be able to call MOPMesh from inside its own
kernel, between its own stages, on its own buffers.

- Ship a `wesl.toml` and a Cargo WESL package with explicit public symbols
  and documented module paths.
- Keep the core free of binding numbers and entry points. Concrete bindings
  and dispatch wrappers live in the optional entry-point layer.
- Document storage layouts, capacity requirements, scratch sizes and
  synchronization preconditions with each function: which calls contain
  barriers and must be reached by every invocation in uniform control flow.
- Consumers must turn on the WESL feature `unrestricted_pointer_parameters`
  themselves; a package cannot carry that requirement.
- Common operations belong in the library. The Rust runtime uses the same
  implementations a consumer does.
- Cover library linking with a downstream consumer test that has its own
  bindings and entry point. Syntax-only compilation of internal shaders is
  insufficient.
- Add a small runnable example with each operator family. An example imports
  the packaged library, owns its bindings and entry points, and composes
  public operations with its own data. If an example needs private runtime
  internals or duplicates a common operation, fix the public API first.

## The flat layout

A mesh, or a patch of a larger mesh, is a range of each buffer, described by
a small descriptor of bases and counts. IDs are local to the mesh. One `u32`
word per entry:

| Relation | Words | Contents |
|---|---:|---|
| Edge to vertices | 2 per edge | The edge's two vertices, in its stored order |
| Face to edges | 3 per face | Each edge with one bit saying whether the face runs it reversed, in winding order |
| Edge to faces | 2 per edge | The face running the edge forward, then the one running it reversed; a missing face is a sentinel |

- Face vertices are read through the first two relations.
- Storing each face in the edge slot that matches its direction means a flip
  never searches for "the other face".
- Layout v2 stores one incident edge and endpoint bit per vertex in a
  fourth relation, VE. Boundary vertices use the outgoing boundary edge.
  Isolated vertices hold `INVALID`. Edits repair affected entries.
- The four relations share one packed buffer with the header and one
  descriptor per mesh. Flip claims and edit scratch use two additional
  buffers. The [layout module](shaders/workgroup/layout.wesl) defines the format.

The spike measured 36 bytes of topology per face in this layout, before the
incident-edge words and any spare capacity.

## The legacy patch arena

The legacy code divides a mesh into patches. Each patch owns elements and
holds copies of nearby elements, its ribbon, so neighbourhoods of owned
elements are complete. Elements have mesh-wide IDs and patch-local slots.

- One arena buffer of `u32` words holds a header, patch records, and per
  patch the vertex IDs, edge-to-vertices, face-to-edges, and edge and face
  IDs. A mask buffer holds active, owned and interior bits.
- Editable meshes add spare slots and IDs, owner tables, and per-patch hash
  maps from mesh-wide ID to slot.
- Edge-to-faces is not stored. Kernels that need it run one workgroup per
  patch and build it in workgroup memory, in chunks.
- Measured memory is 65–75 bytes per face for a static mesh at patch size
  512, and 359–411 for an editable one at the default spare capacity.
- The static arena's size in words is `4 + 4F + 7E + sum_p(Vp + 2Ep + 7Fp)`
  in the original design: a header, owned face and edge tasks, and per patch
  the vertex IDs, edge-to-vertices, face-to-edges and face IDs, with
  per-patch counts including ribbons. The arena has since gained patch
  records and masks; the README has the current layout.

The README has the buffer contracts. The device tier will keep the ideas
(patches, ribbons, ownership) and replace this storage with flat patches.

## Numeric representation

GPU data uses native `u32`/`i32` integers and `f32` geometry, with `u32`
indices and word offsets. Vectors and records contain independent 32-bit
fields. There are no 16-bit formats, subword packing of numeric values,
native or emulated 64-bit GPU values, or paired-float precision schemes in
the committed design. Flag bits packed beside an index, as in the
face-to-edges relation, are part of the layout and not a change of numeric
width. Exceeding index or device limits is an error, not a reason to select a
wider representation. Alternative widths or compression need a measured need
and a separate design decision.

Host-side `u64`/`usize` arithmetic for buffer sizes, overflow checks and wgpu
interfaces is unaffected.

Robust planar predicates are the known pressure on this policy: exact
orientation and in-circle tests on integer grid coordinates need wider
intermediate integers. Any such extension needs its own decision.

## IDs and handles

In the flat layout an element is a mesh-local `u32`, and an attribute value
sits at the mesh's base plus that ID in the caller's array. Capacity for new
elements is part of the descriptor. How a retired ID is told apart from its
later reuse is undecided and arrives with collapses.

The legacy Rust handles pair a patch with a local slot. They are
mesh-relative and not generation-checked:

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexHandle {
    pub patch: u32,
    pub local: u32,
}
```

The WESL handle names the patch field `patch_id` because `patch` is reserved
in WGSL.

# 3. CUDA-to-WebGPU adaptation

| **CUDA mechanism**         | **Replacement**                                   |
|----------------------------|---------------------------------------------------|
| Thread blocks / threads    | Workgroups / invocations                          |
| Dynamic shared memory      | Small workgroup variables for coordination; larger scratch in storage buffers the caller provides |
| Warp primitives / CUB      | Nibe's collectives; optional subgroups            |
| Pointers into device memory | Storage pointers as function parameters, through the wgpu fork, plus `u32` offsets |
| 16-bit indices             | Native `u32` indices                              |
| 64-bit atomics             | Claims on native 32-bit atomics; no 64-bit emulation |
| Cross-block locks          | Within a workgroup, bids and barriers; across workgroups, non-blocking claims and separate dispatches |
| Dynamic allocation         | Preallocated capacity per mesh, admission before writing, free lists later |
| Device lambdas / templates | WESL imports; the caller's rule runs in the caller's kernel; Rust generics |

WGSL has no function pointers. Where RXMesh takes a lambda, MOPMesh's library
offers candidates, the caller's code decides, and the library selects and
applies.

## Synchronization rules the design depends on

- `workgroupBarrier()` orders accesses to workgroup memory and
  `storageBarrier()` orders accesses to storage, both among the invocations
  of one workgroup. Neither reaches another workgroup. \[7\]
- Barriers must sit in uniform control flow. Loop bounds that reach a barrier
  come from read-only data, uniforms or `workgroupUniformLoad`, and
  invocations with nothing to do still reach the barrier.
- Storage atomics work across workgroups but are relaxed: an atomic flag does
  not publish other, non-atomic writes.
- There is no portable global barrier or lock. A spin-wait across workgroups
  can deadlock, because waiting workgroups may hold all the execution
  resources. Work that needs every workgroup to finish a phase uses separate
  dispatches.

## Memory and binding budgets

- **Workgroup memory.** Declared workgroup memory limits how many workgroups
  run at once. The legacy staged pass got faster when its staging array was
  halved, even though large patches then needed more passes (see the
  [staged pass profile](docs/workgroup_staging_plan.md#staged-pass-profile)).
  wgpu also zero-fills workgroup memory before each workgroup runs unless a
  pipeline turns that off. The shared workgroup scratch arenas rely on zero-fill.
  WebGPU guarantees 16 KiB of workgroup storage; request more only where the
  adapter offers it.
- **Storage scratch.** The spike's flip kernel declares 20 bytes of workgroup
  memory and keeps one claim word per vertex and its candidate list in
  storage. Whether a claim table in workgroup memory is faster for small
  meshes is unmeasured.
- **Bindings.** WebGPU's default is eight storage buffers per stage, and the
  spike's kernel uses all eight. The library has to leave room for a
  consumer's own buffers.
- **Workgroup size.** 256 invocations is the default limit. The spike was
  1.7–1.9x faster at 256 than at 128 for one mesh, and level for 256 meshes.
- **Device limits.** A storage binding is 128 MiB by default. Select limits
  from the adapter; never assume a subgroup width or progress across
  workgroups.

# 4. Dynamic topology design

## Edits in the workgroup tier

An edit batch on one mesh, as the spike built it for flips:

| Step | What happens |
|---|---|
| 1. Offer | Invocations, striped over the mesh's edges, offer each to the caller's rule. Wanted edits join a candidate list. |
| 2. Bid | Each undecided candidate bids for the vertices of its footprint with an atomic maximum. |
| 3. Resolve | A candidate that holds its whole footprint checks the edit is still valid and is selected. Repeat from 2 until none is undecided or a round bound is hit. |
| 4. Apply | Selected candidates share no vertex, so they write disjoint rows. |

Storage barriers separate the steps. A flip's footprint is its four corner
vertices, and it rewrites 12 words in the spike's layout.

Planned beyond the spike, each in the refactor plan:

- **Priorities.** Caller-defined priorities with a deterministic tie-break,
  so the selected set does not depend on invocation count, scheduling or ID
  assignment. The spike's 32-bit bid limits a mesh to 65,535 edges; a
  two-word claim is the candidate replacement.
- **Bounds.** A dispatch runs a bounded number of rounds and leaves the rest
  for the next. Statuses distinguish converged, deferred, and stopped at a
  bound. Fan walks need their own bounds, reported and not silent.
- **Edits that add elements.** Splits and face insertion follow one
  transaction: reserve rows of every kind together, initialise the new rows,
  commit rewrites of existing rows, then publish the new counts. Admission is
  decided before anything is written, in a stable order, so a refused edit
  changes nothing. Counts are snapshotted per round; invocations never loop
  over a growing range.
- **Attributes, constraints and provenance.** Edits report what they created
  and changed so the caller's code can initialise, transfer or invalidate
  attribute values. Protected edges and vertices are respected and passed on
  through splits. Edits emit parent and child records and dirty marks.

## Edits across patches: the legacy protocol

The legacy code flips edges inside a patch in one dispatch, one workgroup per
patch, then handles edges that cross patch borders in up to eight rounds of
separate dispatches, following RXMesh:

1. Requests bid for every patch around them, relayed through vertex owners.
   Requests whose footprints do not overlap proceed together.
2. One acting patch per request is chosen: the patch owning the most faces
   around the request's corners.
3. Owners copy what the acting patch lacks. An acting patch without room
   fails before anything is written.
4. Ownership moves, the edit is applied inside the acting patch, and every
   patch involved drops the copies it no longer needs.

It is correct against a CPU model, but a batch records about 155 passes, and
at its defaults it does not always finish a Delaunay settle on small meshes
(see the roadmap's known issues).

## Edits across patches: the device tier

Undesigned. The refactor plan opens the device tier with a design and a
spike. The questions include how a flat patch stores its ribbon, how the
kernel treats copied elements, ownership and IDs, whether to keep the
bid-then-act protocol above or use RXMesh's try-lock loop, allocation across
patches, patch slicing, and recovery when a coordinated edit fails part-way.

## Primary risks

- Only flips have been measured in the workgroup tier. Splits and insertions
  add allocation, mutable counts and more barriers.
- The device tier's design could require changes to the flat layout.
- Cross-patch transactions, migration and slicing were the hardest parts of
  the legacy code and remain the hardest parts of the device tier.
- All measurements so far are from one GPU and one backend.

# 5. Implementation

The [roadmap](ROADMAP.md) is the maintained checklist and the
[refactor plan](docs/refactor_plan.md) gives each phase's steps.

## Project layout

```text
src/                       CPU construction, handles, patches, public GPU API
src/gpu/                   Legacy queries, editable meshes, flips, cross-patch rounds, GPU build, benchmarks
shaders/                   The public WESL package (legacy core, topology, geometry and parallel modules)
runtime_shaders/           Entry points with concrete bindings, and the spike kernels
examples/                  Runnable downstream applications and their shaders
tests/                     Host and GPU tests, downstream linking
docs/                      Plans, benchmark reports and the spike report
prior_art/REFERENCES.md    Recorded upstream revisions and setup instructions
```

The new core will be added to `shaders/` beside the legacy modules, which are
removed when the device tier replaces them. The `spike_*` files are
throwaway and go when the library kernel matches their results.

## Host API today and its direction

Today's host API is the legacy one. The caller supplies the device and queue
and owns submission; query objects cache pipelines; results stay on the GPU.

```rust,ignore
use mopmesh::{MeshBuilder, gpu::{AdjacencyQuery, GpuMesh}};

let mesh = MeshBuilder::new()
    .positions(&positions)
    .triangles(&triangles)
    .patch_size(512)
    .build()?;
let gpu_mesh = GpuMesh::upload(&device, &mesh)?;
let query = AdjacencyQuery::new(&device);
let mut encoder = device.create_command_encoder(&Default::default());
let adjacency = query.encode(&device, &mut encoder, &gpu_mesh)?;
queue.submit([encoder.finish()]);
```

The new runtime keeps the same ownership model: encode into the caller's
encoder, borrow the caller's buffers, never submit or read back inside an
operator. It sits behind a Cargo feature, so the WESL package can be used
without it.

Runtime dependencies are `wgpu` (the fork), `wesl-core` and `bytemuck`; WESL
compilation uses `wesl` at build time. Development tools include Alum, Naga,
pollster and wesl. Exact versions are in `Cargo.lock`.

# 6. Validation and performance

## Correctness

Use Alum as a best-effort Rust CPU oracle and development dependency. We
accept differences from Alum, and never choose a slower or more complex
design just to match it. Where an operation differs from Alum's, tests use
project CPU models and invariant checks. Compare canonical topology and
attributes, not identical IDs or operation order.

Invariants every edit must keep:

- The stored relations agree with each other: every face's edges chain head
  to tail, and edge-to-faces holds exactly the faces that face-to-edges says
  run each edge, in the right slot.
- No repeated corner, no directed edge used twice, and the faces around every
  vertex form one fan.
- A refused or failed edit leaves topology and attributes unchanged and leaks
  no IDs.
- Concurrent edits have disjoint footprints.
- Retries terminate or return an explicit status.
- In the device tier: each element has one owner, and copies resolve to live
  elements.

The spike's validator checks the first two groups after every run and is
itself tested on deliberately broken meshes. The legacy code has an invariant
checker run after every edit test, and its results are compared with Alum and
with CPU models.

## Feasibility experiments

| Experiment | What it tested | Result |
|---|---|---|
| Static local queries | Memory footprint and locality benefit of patches | Done. At 2.1 M faces the patch arena beats a flat layout on shuffled meshes and is level in input order ([baseline](docs/baseline_benchmark.md)) |
| Parallel interior flips | Cavity logic and conflict handling in one workgroup | Done in the legacy code |
| Cross-patch flips | Coordination and ownership repair across dispatches | Done in the legacy code; costly in passes |
| One workgroup per mesh | Whether small meshes need patches at all | Done as a spike: not for flips at 8K faces on the one GPU measured ([report](docs/spike_workgroup_mesh.md)) |
| Repeated edge splits | Capacity pressure, allocation and growth | CPU simulation only ([results](docs/growth_simulation.md)) |

## Benchmark design

- Compare the workgroup tier, the device tier, the legacy patch code and a
  CPU reference on the same meshes. Add CUDA RXMesh when matching hardware is
  available, with the same input, criteria and termination.
- Cover mesh sizes from about 1 K to 2 M faces, alone and in batches, on
  regular, high-valence and shuffled inputs.
- Measure GPU time per pass, edits per millisecond, dispatches, bytes per
  face for topology and for scratch, declared workgroup memory, capacity
  failures and time to converge.
- Run on at least two GPUs and backends before publishing guidance. Record
  adapter limits, power source and run-to-run range.

# 7. Related work and prior art

| **Project**                          | **Relevance to MOPMesh**                                                                 |
|--------------------------------------|------------------------------------------------------------------------------------------|
| Parallel Halfedge Subdivision \[10\] | OpenGL compute; parallel topology reconstruction for Loop and Catmull–Clark subdivision. |
| Concurrent Binary Trees \[11\]       | Compact concurrent allocation and hierarchical refinement; not general topology editing. |
| Papageorgiou & Platis \[12\]         | OpenCL parallel edge-collapse simplification; evidence of non-CUDA dynamic editing.      |
| Zayer et al. \[13\]                  | Sparse-matrix connectivity for unstructured grids; direct conceptual predecessor.        |
| Hornet \[14\]                        | CUDA dynamic graph adjacency, incremental updates and memory allocation.                 |
| faimGraph \[15\]                     | CUDA autonomous allocation, recycling and dynamic connectivity.                          |
| PRAgMaTIc \[16\]                     | CPU OpenMP/MPI mesh adaptation; parallel conflict avoidance and topology reference.      |

Alum (https://github.com/ranjeethmahankali/alum), a Rust halfedge mesh
library inspired by OpenMesh, is the selected best-effort CPU test reference.
OpenMesh (https://www.graphics.rwth-aachen.de/software/openmesh/) is
downloaded as a secondary reference. Other potential references include
tri-mesh, plexus and truck; meshopt is useful for simplification comparisons
and parry for geometric queries. Their current APIs, licenses and suitability
require separate review.

## Release scope

The 0.1 scope planned before the refactor was a GPU-resident static mesh in
the patch/ribbon representation, queries, typed attributes, geometry
operations and experimental local cavities. Replaced on 8 December 2026: a
first release is the workgroup tier's core, queries and edits, the public
runtime and examples, and a clean consumer build (refactor phases 0 to 3),
with the device tier and the switchover guidance following. It cannot be published
to crates.io while it depends on the wgpu Git fork. The Cargo
version does not mean any of this scope is complete.

## Feasibility conclusion

GPU mesh editing without CUDA is feasible in WGSL: the legacy code flips
edges across patches correctly, and the spike shows that a whole small mesh
can be edited in one dispatch, quickly and in little memory. What is not yet
shown is the same for edits that add elements, for more than one GPU, and
for a device tier built on the flat layout. Those are the next gates.

# 8. References and source map

**\[1\] RXMesh repository —** https://github.com/owensgroup/RXMesh

**\[2\] RXMesh: A GPU Mesh Data Structure (2021) —** https://doi.org/10.1145/3450626.3459748

**\[3\] Dynamic Mesh Processing on the GPU (2025) —** https://doi.org/10.1145/3731162

**\[4\] RXMesh license —** https://github.com/owensgroup/RXMesh/blob/main/LICENSE

**\[5\] SCALE documentation —** https://docs.scale-lang.com/

**\[6\] ZLUDA —** https://github.com/vosen/ZLUDA

**\[7\] WGSL specification —** https://www.w3.org/TR/WGSL/

**\[8\] wgpu Limits —** https://docs.rs/wgpu/latest/wgpu/struct.Limits.html

**\[9\] WESL documentation —** https://wesl-lang.dev/

**\[10\] Parallel Halfedge Subdivision —** https://github.com/kvanhoey/ParallelHalfedgeSubdivision

**\[11\] Concurrent Binary Trees —** https://github.com/jdupuy/libcbt

**\[12\] GPU-based triangle mesh simplification —** https://users.uop.gr/~nplatis/files/PapageorgiouPlatisGPU.pdf

**\[13\] A GPU-Adapted Structure for Unstructured Grids —** https://doi.org/10.1111/cgf.13144

**\[14\] Hornet —** https://github.com/hornet-gt/hornet

**\[15\] faimGraph —** https://hpdgp.mpi-inf.mpg.de/pappe/faimGraph.pdf

**\[16\] PRAgMaTIc —** https://github.com/meshadaptation/pragmatic

**\[17\] Naga inline pass (draft) —** https://github.com/gfx-rs/wgpu/pull/10355

**\[18\] Nibe —** https://github.com/phayes/nibe

## Upstream source files to inspect at pinned revision

include/rxmesh/patch_info.h, handle.h, rxmesh_static.h, rxmesh_dynamic.h,
cavity_manager.cuh, patch_scheduler.h; apps/ and tests/. Documentation:
https://ahdhn.github.io/RXMeshDocs/.
