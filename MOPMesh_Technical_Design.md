# MOPMesh technical design and feasibility assessment

Rust / WESL / WebGPU • first written 26 November 2026 • revised 12 December 2026

Use this document for the architecture and its evidence. The [roadmap](ROADMAP.md)
tracks delivery and the [refactor plan](docs/refactor_plan.md) records phase
decisions. The [README](README.md) covers current usage. The [API design](docs/api_design.md)
pairs Rust and WESL consumer sketches. Those sketches are aspirational
and may change during implementation.

## Executive summary

MOPMesh (Mahmoud–Owens–Porumbescu Mesh) is an independent Rust/WESL project
inspired by RXMesh, the Ribbon-matriX Mesh architecture introduced in 2021 and
extended to dynamic topology in 2025. Its goal is GPU-resident triangle mesh
processing on multiple GPU vendors, without a CUDA dependency.

The workgroup tier is available in Rust and WESL as `mopmesh::workgroup`.
One workgroup owns topology edits for each mesh. Independent queries can
[share work across groups](docs/workgroup_parallelism.md). The [Rust builder](src/workgroup.rs)
packs and validates independent meshes. The default [GPU runtime](src/workgroup/gpu.rs)
prepares operations for the application's encoder. A shader author can
also use the [WESL functions](shaders/workgroup/) directly, including
traversal, selection, growth and edit operations.

The future device tier will distribute a surface across overlapping
patches. The [two-patch](docs/device_pair.md) and [junction](docs/workgroup_next.md#phase-40-experiment)
examples test how those patches coordinate a split. The original
[patch runtime](docs/patch_runtime.md) remains available under `patch-gpu`
while the experiments run. It is frozen.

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
| Workgroup tier viable | Whole-mesh queries and edits, with an advantage on small meshes | Demonstrated on Metal for [face geometry](docs/face_queries.md#compare-the-two-runtimes) and [edge flips](docs/flip_comparison.md) |
| API usable from both languages | Independent Rust and WESL consumers of the same operations | [Standalone projects](tools/check_consumer.py) agree on summaries and projected legalization on Metal. The [mixed checks](docs/api_design.md#how-we-will-test-the-design) cover corner transfer, relocation, stale results and borrowed storage |
| Algorithms compose through the public API | Run each default from Rust and WESL, then change a policy using public WESL operations | [Planned for Phase 3.5](docs/refactor_plan.md#phase-35-workgroup-algorithms-and-tools) |
| Device tier viable | Conflict-free publication across patches, bounded retries and preservation on failure | [Measured on fixed fixtures](docs/workgroup_next.md#e-measure-the-cost-before-defining-the-device-api). General partitioning, slicing and their costs remain open |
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
  every application using its Rust GPU types must build against the same
  commit. The fork also exposes per-stage Metal compiler controls for the
  [numerical contract](docs/numerical_contract.md). Browser support does
  not follow from the native fork.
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
| Edit ownership | One workgroup per mesh | Multiple patch owners per mesh |
| Stored mesh | Flat relations per mesh | The same flat relations per patch, plus ribbons and ownership |
| Parallelism | Many meshes run at once. Independent reads on one mesh can also span groups | Patches run at once, with coordination between dispatches |
| An edit batch | One dispatch | Several coordinated dispatches |
| Target workload | Batches of independent meshes | One surface needing parallel edits across patches |
| State | Default runtime and importable WESL | Experimental examples only |

One workgroup has at most 256 invocations at WebGPU's default limit.
Lanes can process multiple rows, so device storage and indexing limits
bound the mesh size. A single large mesh may underuse the GPU. Independent
[face queries](docs/face_queries.md) can already use many groups on the
same layout. Editing introduces conflicts between writers.

Reuse the same local relations and edit functions in both tiers. The device
tier also needs partitioning, ribbons, global identity and coordination.
Measure the cost before recommending where to switch. The [inventory of
reusable operations](docs/refactor_plan.md#reusable-operations) tracks where
algorithms already share code and what remains to be tested.

## Layers

| Layer | Responsibility |
|---|---|
| WESL core | Binding-free functions for layout, traversal, selection, edits and whole-mesh algorithms |
| WESL entry points | Optional kernels with concrete bindings and dispatch conventions |
| Rust host library | Planning, packing, CPU validation and report decoding without a GPU runtime |
| Rust GPU runtime | Upload, borrowed storage, reusable pipelines and preparation under the default `workgroup-gpu` feature |
| Nibe and workgroup | Shared lane configuration, scratch, collectives, hashing, bitsets, allocation and geometry |
| Applications | Attribute formats, geometric rules, device, queue, encoder, scheduling and submission |

The public API should let a consumer run a complete operation, compose a
custom algorithm or work directly with storage. The [consumer sketches](docs/api_design.md#ideal-consumer-examples)
show how to move between those levels. Keep the same WESL algorithm
behind a packaged entry point and a custom shader. Distinguish local
queries, exclusive local edits and collectives that every lane must reach.
Recording leaves results on the GPU.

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
- Use a shader compiler with `unrestricted_pointer_parameters` support.
  The [consumer setup](README.md#import-and-compile-wesl) registers the
  packages together and selects read-only access for query shaders.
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

A mesh, or a patch of a larger mesh, occupies a range of each buffer. Its
descriptor holds bases, live counts and capacities. IDs are local to the
mesh. Each relation stores `u32` words.

| Relation | Words | Contents |
|---|---:|---|
| Edge to vertices | 2 per edge | The edge's two vertices, in its stored order |
| Face to edges | 3 per face | Each edge with one bit saying whether the face runs it reversed, in winding order |
| Edge to faces | 2 per edge | The face running the edge forward, then the one running it reversed. A missing face is a sentinel |
| Vertex to edge | 1 per vertex | Incident edge and endpoint bit. A boundary vertex uses its outgoing boundary edge. An isolated vertex holds `INVALID` |

- Face vertices are read through the first two relations.
- Storing each face in the edge slot that matches its direction means a flip
  never searches for "the other face".
- Edits repair the affected vertex-to-edge seeds in layout v2.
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
  records and masks. See the [legacy buffer contracts](docs/patch_runtime.md).

The device experiments retain patches, ribbons and ownership while using
flat relations inside each patch.

## Numeric representation

GPU records use native `u32`, `i32` and `f32` fields. Indices and word
offsets are `u32`. Flags can share an index word, as in the face-to-edge
direction bit. Exceeding the index or device limit is an error. Host
buffer sizing and overflow checks use `u64` or `usize` where needed.

[Projected geometry](README.md#projected-geometry) uses Nibe's multiword
integer intermediates for exact comparisons on a bounded signed grid.
[Height-error evaluation](docs/heightfield.md) also needs wider intermediate
results. The [numeric policy](ROADMAP.md#initial-release-numeric-representation)
keeps the storage format unchanged.

## IDs and handles

A row index is local to a mesh, element kind and snapshot. Attributes
use the corresponding base plus the local index. Face corners occupy
three consecutive values per face. Bases and capacities are stable for
one allocation. Live counts and revisions can change on the GPU.

A flip can change an edge's endpoints while retaining its slot. A
contraction can retire IDs and move surviving rows. Optional [handle
tables](docs/collapse.md#dense-rows-and-long-lived-identity) distinguish
a retired ID from later reuse by generation. Scope handles by batch,
mesh and kind. Track topology revisions separately from identity, and
track position changes separately from topology.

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
| Dynamic allocation         | Preallocated capacity, stable admission, row retirement and relocation between dispatches |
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

The library extends the spike in four ways.

- [Selection](shaders/workgroup/select.wesl) removes the 65,535-edge
  limit. [Optional ranked requests](docs/edit_priority.md) use caller
  priorities and stable tie keys.
- Bounded rounds distinguish deferred work from convergence. Bounded
  [fan walks](shaders/workgroup/query.wesl) report a limit or a broken
  relation separately from completion.
- [Insertion](examples/insert.rs) and [splitting](examples/split.rs)
  snapshot live counts and reserve complete rows for topology and
  application data before initialization. Winners commit rewrites,
  synchronize and publish the new counts. A refused request consumes no IDs.
- [Corner maps](shaders/workgroup/policy.wesl), provenance and
  [dirty lists](shaders/workgroup/dirty.wesl) let the application
  transfer or invalidate attributes. Applications specify constraints,
  interpolation and discontinuities.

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

The [pair experiment](docs/device_pair.md) checks owners, local topology,
seam agreement and owner neighborhoods. The [junction experiment](docs/workgroup_next.md#phase-40-experiment)
adds an independent global reference, bids for all affected patches and
one publication decision per surface. Ordered dispatches validate the trial
before publication. Interruption or validation failure preserves the source.
A capacity refusal on an unchanged surface can trigger one retry after
relocation.

These fixtures use known partitions and spare capacity. They establish a
failure protocol under ordered use on one queue. The cost of trial copies,
scheduling under contention and general ribbon maintenance is still open.

## Primary risks

- [Refinement measurements](docs/heightfield.md#timing-independent-tiles)
  cover growing batches on Metal. Only flips have a direct comparison to
  the legacy edit path on small meshes.
- The device tier's design could require changes to the flat layout.
- Cross-patch transactions, migration and slicing were the hardest parts of
  the legacy code and remain the hardest parts of the device tier.
- All measurements so far are from one GPU and one backend.

# 5. Implementation

The [roadmap](ROADMAP.md) is the maintained checklist and the
[refactor plan](docs/refactor_plan.md) gives each phase's steps.

## Project layout

```text
src/workgroup.rs           CPU batches, layout and validation API
src/workgroup/gpu.rs       Default workgroup GPU runtime
src/gpu/                   Legacy patch runtime
shaders/workgroup/         Public WESL functions
shaders/kernels/           Packaged WESL entry points
runtime_shaders/           Internal harness and legacy entry points
examples/                  Runnable applications and their shaders
tests/                     CPU, GPU and downstream linking checks
docs/                      API design, plans, measurements and experiments
prior_art/REFERENCES.md    Recorded reference revisions and setup
```

## Host API today and its direction

The [working summary example](README.md#run-a-query-from-rust) builds a
`Batch`, uploads a `GpuBatch` and calls `summarize()`. The application
records the pass, submits and optionally reads back a report. Applications
that own storage can [bind existing buffers](README.md#upload-and-validate-with-wgpu).
Disabling both GPU features keeps CPU construction and the WESL package
available.

The [lifecycle](docs/api_design.md#rust-ownership-and-lifecycle) supports
defaults on the uploaded batch and explicit pipeline and binding lifetimes.
The [borrowed storage example](tools/consumers/storage.rs) reuses four
passes and checks that a refusal replaces an earlier successful result.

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

The [CPU validator](src/workgroup/packed.rs) and [GPU validator](shaders/workgroup/validate.wesl)
share a [corpus of damaged inputs](src/workgroup/harness/validation.rs).
The host establishes disjoint storage ranges. A topology check establishes
connectivity. The application remains responsible for geometric validity.
Device experiments also compare the published surface with an independent
reconstruction from indexed triangles.

## Feasibility experiments

| Experiment | What it tested | Result |
|---|---|---|
| Static local queries | Memory footprint and locality benefit of patches | Done. At 2.1 M faces the patch arena beats a flat layout on shuffled meshes and is level in input order ([baseline](docs/baseline_benchmark.md)) |
| Parallel interior flips | Cavity logic and conflict handling in one workgroup | Done in the legacy code |
| Cross-patch flips | Coordination and ownership repair across dispatches | Done in the legacy code; costly in passes |
| One workgroup per mesh | Whether small meshes need patches at all | Done as a spike: not for flips at 8K faces on the one GPU measured ([report](docs/spike_workgroup_mesh.md)) |
| Repeated edge splits | Capacity pressure, allocation and growth | [CPU simulation](docs/growth_simulation.md) for the legacy design and [GPU refinement](docs/heightfield.md) for the workgroup tier |
| Shared junctions | Publication, interruption and capacity recovery | [Three- and four-patch fixtures](docs/workgroup_next.md#phase-40-experiment) on Metal. [Cost study](docs/workgroup_next.md#e-measure-the-cost-before-defining-the-device-api) supports full bid scans on fixed partitions |

## Benchmark design

- Compare the workgroup tier, the device tier, the legacy patch code and a
  CPU reference on the same meshes. Add CUDA RXMesh when matching hardware is
  available, with the same input, criteria and termination.
- Cover mesh sizes from about 1 K to 2 M faces, alone and in batches, on
  regular, high-valence and shuffled inputs.
- Measure GPU time per pass, edits per millisecond, dispatches, bytes per
  face for topology and for scratch, declared workgroup memory, capacity
  failures and time to converge.
- [Compare quality as parallelism changes](docs/refactor_plan.md#quality-and-parallelism).
  For simplification, measure the deviation from the original surface at
  the same achieved face count as a sequential greedy reference.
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

The first release targets the workgroup library, Rust runtime, runnable
examples and independent consumers. The device tier and measured guidance
on when to switch follow separately. The [release checklist](ROADMAP.md#release)
tracks packaging, including the current wgpu Git dependency.

## Feasibility conclusion

The workgroup tier has demonstrated GPU-resident editing, refinement and
coarsening on Metal. Independent Rust and WESL consumers now exercise
the same algorithms. The remaining questions include how patch costs
scale to larger surfaces and which results hold across GPUs and backends.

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
