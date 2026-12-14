# MOPMesh

> **Private exploration project.** MOPMesh is not ready for external use.
> APIs and buffer layouts can change.

<p align="center">
  <img src="misc/logo/pecania.svg" width="320" alt="Pecania logo depicting the Ojiig fisher constellation as a triangular mesh">
</p>

MOPMesh is an experimental WESL library for GPU triangle meshes. Pack
independent meshes together and dispatch **one workgroup per mesh** for
topology edits. Its lanes walk connectivity, choose compatible edits and
update the mesh together. Independent face queries can use several groups
per mesh. The application owns positions, attributes and scheduling.

- [Explore workgroup parallelism](docs/workgroup_parallelism.md) through
  face queries, edge collapses and adaptive terrain refinement.
- [Run a query from Rust](#run-a-query-from-rust) with the default wgpu runtime.
- [Write a WESL kernel](#import-and-compile-wesl) with the same topology buffers.
- [Prepare geometry](docs/prepared_geometry.md), [cut meshes directly](docs/mesh_booleans.md)
  and [reuse cutters](docs/repeated_booleans.md) across operations.
- [Extract a mesh from a grid](docs/field_extraction.md), [blend two fields](docs/field_composition.md)
  or [close recesses](docs/closing.md) in one sampled shape.
- [Refine a heightfield](docs/heightfield.md) with exact projected predicates,
  constrained edges, incremental updates and nested levels.
- [Use the original patch API](docs/patch_runtime.md) for a mesh distributed
  across workgroups. Enable the `patch-gpu` feature for this runtime.

This guide describes the **implemented API**. The [API design](docs/api_design.md)
shows aspirational Rust and WESL examples that may change during implementation.
The workgroup implementation runs on Metal. A second physical backend and
a public device tier for large meshes are [open work](ROADMAP.md#acceptance-gates).

## Run a query from Rust

With a GPU adapter, run the [complete example](examples/summary.rs).

```sh
cargo run --release --example summary
```

The quad has four boundary edges. The second mesh has one triangle,
three boundary edges and an isolated vertex. Both surfaces have Euler
characteristic one. Here is the recording step with an existing device
and command encoder.

```rust
use mopmesh::workgroup::{Batch, MeshInput};

let batch = Batch::build(&[
    MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]),
    MeshInput::new(4, &[[0, 1, 2]]),
])?;
let gpu = batch.upload(&device)?;
let pass = gpu.summarize()?;
pass.encode(&mut encoder);
// Bind pass.reports() in a later pass, or record a prepared CPU copy.
```

The builder validates connectivity. The runtime prepares storage,
pipelines and bindings. You submit the encoder. If another producer writes
topology, [validate it](#upload-and-validate-with-wgpu) before use.

Most [default passes](src/workgroup/gpu/defaults.rs) use 64 lanes.
[Self-contact and orientation](docs/boolean_validation.md) choose 64,
128 or 256 lanes per mesh, with one width for the batch. Boolean fragment
verification uses up to 256 lanes per pair. Each still uses a single
workgroup per stage.
`gpu.validate()`, `gpu.summarize()` and `gpu.legalize(...)` prepare
reusable commands. Each operation builds its pipeline on first use.
Batches sharing scratch and batches grown from them reuse those
pipelines. Each call prepares fresh bindings and report storage, so
you can retain separate before and after results. Keep the pass and
call `encode` again to reuse all its resources. Consume or copy its
previous results first. Each `batch.upload(&device)` starts a fresh cache.
For repeated uploads, [reuse a runtime](#reuse-pipelines-across-uploads).
To inspect results on the CPU, [prepare a report copy](#read-reports-on-the-cpu).
Use an explicit [Summarizer](#record-a-live-summary) to choose another
workgroup size.

| Example | What it adds |
|---|---|
| [generated](examples/generated.rs) | Generate triangles, build, edit and draw with no intervening readback |
| [legalize](examples/legalize.rs) | Improve projected diagonals and preserve protected edges with a built-in pass |
| [workgroup](examples/workgroup.rs) | Record validation, a custom flip, corner UV transfer and a freshness check in one submission |
| [insert](examples/insert.rs) | Add interior vertices with bounded capacity |
| [split](examples/split.rs) | Split interior and boundary edges and preserve seams |
| [contract](examples/contract.rs) | Contract one or more disjoint edges per mesh and preserve surviving handles and labels |
| [remesh_surface](examples/remesh_surface.rs) | [Remesh toward a target edge length](#remesh-toward-a-target-edge-length), preserve a road and retry a split after growth |
| [simplify_surface](examples/simplify_surface.rs) | [Simplify a surface](#simplify-a-surface) with a protected road and refresh normals in the same submission |
| [simplify](examples/simplify.rs) | Coarsen integer heightfields with [quadric costs](docs/simplification.md) and protected feature edges |
| [recover](examples/recover.rs) | Recover a missing constraint between existing vertices |
| [heightfield](examples/heightfield.rs) | Refine samples to a vertical error tolerance and preserve a coarser level |
| [patch_pair](examples/patch_pair.rs) | [Split a seam](docs/device_pair.md) across two overlapping patches and publish both together |
| [patch_junction](examples/patch_junction/main.rs) | [Validate junctions, resolve competing splits and retry after growth](docs/workgroup_next.md#phase-40-experiment) in the device experiment |

Use the same command with the desired example name.

## Rust host setup

For a sibling checkout use the dependencies below. The native examples
use `pollster` to wait for the adapter and device. The legalization,
remeshing and simplification examples also use `bytemuck` for application-owned buffers. Use current
stable Rust.

```toml
[dependencies]
mopmesh = { path = "../mopmesh" }
pollster = "0.4"
bytemuck = "1"
```

The WESL package, CPU builders and report decoder are always available.
Choose the Cargo features for the part that uses wgpu.

| Features | Rust GPU API |
| --- | --- |
| Default (`workgroup-gpu`) | `mopmesh::workgroup::gpu` upload, construction, validation, queries, smoothing, simplification, projection, remeshing, legalization and growth |
| `--no-default-features` | No GPU runtime |
| `--no-default-features --features patch-gpu` | `mopmesh::gpu` patch queries and edits |
| `--features patch-gpu` with defaults | Both runtimes |

Both runtimes re-export their wgpu version as `mopmesh::wgpu`.
The runtime uses the [`phayes/wgpu`](https://github.com/phayes/wgpu) fork of
wgpu 31, pinned by commit in `Cargo.toml`, and works with a device and queue
supplied by your application. Your application must use the same fork
commit.
Use the re-export to avoid mixing wgpu versions. WESL workgroup shaders
require a compiler supporting `unrestricted_pointer_parameters`.

The runtime requests safe arithmetic and precise functions on Metal. For
custom WESL geometry pipelines, set `compilation_options` to
`mopmesh::geometry_pipeline_options(&constants)`. WESL-only consumers
can set `metal_strict_math: true` directly on the fork. See the
[numerical contract](docs/numerical_contract.md) for the complete setup,
input limits and portability.

## Import and compile WESL

Most library functions declare no bindings. Save the [summary shader](#summarize-a-mesh-in-wesl)
below as `my_shaders/workgroup_counts.wesl`. It calls a complete mesh
operation and chooses its own storage bindings.

Cargo pins [Nibe](https://github.com/phayes/nibe/tree/97f8c66) for its BVH
modules and resolves [workgroup](https://github.com/phayes/workgroup) 0.1
from crates.io.
In both Rust and WESL, `mopmesh::workgroup` contains the mesh API.
The separate `workgroup` package supplies lane configuration and scratch
storage. A shader can import both `mopmesh::workgroup::layout` and
`workgroup::context`.

If you package your own shaders with WESL 0.6, a top-level shader module
can shadow a dependency with the same name in the generated Rust. Give
them distinct names or use a private crate alias as in [build.rs](build.rs)
and [lib.rs](src/lib.rs). This affects package generation. Applications
linking shaders through the resolver below can use both imports directly.

A Rust consumer can link all three shader packages with these dependencies.

```toml
[dependencies]
mopmesh = { path = "../mopmesh", default-features = false }
wesl = "0.6.0"
```

Register all packages with the same resolver so direct and transitive
imports use the same workgroup configuration and scratch memory.

```rust
let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
for package in mopmesh::shader_packages() {
    resolver.add_package(package);
}
let mut compiler = wesl::Compiler::default();
compiler.options.features.set("mesh_read_only", true);
let wgsl = compiler.with_resolver(resolver)
    .compile_module(&"package::workgroup_counts".parse()?)?
    .to_string();
```

Pass the resulting WGSL to your GPU API. See the [workgroup setup](#workgroup-shaders)
for pipeline constants. For an editing kernel, omit `mesh_read_only`.
For a built-in query, [compile a packaged kernel](#compile-a-packaged-kernel)
directly.

### Summarize a mesh in WESL

Dispatch one group per mesh along x. This shader puts its results at
binding 0 and the mesh at binding 1. The [packaged kernel](#compile-a-packaged-kernel)
uses the opposite order. Both call the same [collective](shaders/workgroup/summary.wesl).

```wgsl
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::summary::{SummaryReport, summarize_mesh};

@group(0) @binding(0) var<storage, read_write> results: array<SummaryReport>;
@group(0) @binding(1) var<storage, read> mesh: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn count(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&results) { return; }
    let summary = summarize_mesh(&mesh, group.x, ctx);
    if ctx.index == WORKGROUP_SIZE - 1u {
        results[group.x] = summary;
    }
}
```

Every lane receives the same values and can use them immediately. Only
one writes the report. The [example](examples/shaders/workgroup_counts.wesl)
uses the last lane. The dispatch index identifies the slot even if the
descriptor is unusable. Allocate a slot for every attempted mesh.

| Status from `mopmesh::workgroup::summary` | Meaning |
|---|---|
| `SUMMARY_READY` (1) | Use `revision` and `counts` on a validated mesh |
| `SUMMARY_REFUSED` (2) | Bad header, mesh index, descriptor or local relation range |
| `SUMMARY_INSUFFICIENT_SCRATCH` (3) | `missing` is the largest ordinary scratch shortfall recorded so far in this workgroup |

The eight words are status, missing words, revision, vertices with edges,
isolated vertices, edges, faces and boundary edges. Counts and revision
are zero on failure. Zero status means no measurement, either unwritten
or skipped by the application. See the [Rust decoder](#record-a-live-summary).

Reserve two free ordinary scratch words per lane and keep workgroup memory
zero-initialized. A bad descriptor takes precedence over an earlier
scratch failure. The helper checks the descriptor and reads topology.
Check batch disjointness separately and validate after untrusted writes.
See [calling conventions](#wesl-calling-conventions) for composing operations.

## One workgroup per mesh

The [workgroup modules](shaders/workgroup/) operate on a packed batch of
independent meshes. In an edit round, each mesh has one writer group.
Lanes process successive stripes of its elements, so a mesh can have more
elements than lanes. The caller owns the bindings and supplies positions
and other attributes separately.
The [layout](shaders/workgroup/layout.wesl) is at version 2.

Use consistently wound manifold triangles. Empty meshes, boundaries,
disconnected components, isolated vertices and opposite-winding pairs of
triangles are allowed. Duplicate edges and split vertex fans are invalid.
The builder accepts connectivity alone. Check geometry and constraints
separately. A change of position can invalidate geometry results even
when the topology revision stays the same.

The experimental [Rust API](src/workgroup.rs) builds a packed topology from
vertex counts and local triangle indices. Two meshes can use the same
indices and have different attributes. Plan first to inspect storage
requirements, or call `Batch::build(&meshes)` to pack immediately.

```rust
use mopmesh::workgroup::{Batch, Counts, MeshInput};

let triangles = [[0, 1, 2]];
let meshes = [
    MeshInput::new(3, &triangles).with_spare(Counts { vertices: 1, edges: 3, faces: 2 }),
    MeshInput::new(4, &triangles), // one isolated vertex
];
let plan = Batch::plan(&meshes)?;
let sizes = plan.layout().sizes();
let mut uv = plan.layout().corner_values([0.0f32; 2])?;
uv.set_face(1, 0, [[0., 0.], [1., 0.], [1., 1.]])?;
let batch = plan.build()?;
let mut flags = batch.layout().edge_values(0u32)?;
let edge = batch.mesh(1)?.edge_between(0, 2)?;
flags.set(1, edge, 1)?;
assert_eq!(batch.mesh(1)?.face_vertices(0)?, [0, 1, 2]);
assert_eq!(uv.get(1, 0, 2)?, &[1., 1.]);
assert_eq!(batch.words().len(), sizes.mesh_words as usize);
```

Upload `batch.words()` as a storage array of `u32`. Scratch lengths are
also in words. For application arrays, supply the actual bound length in
shader elements and the number of entries per vertex, edge or face.
Capacities include spare rows. CPU descriptors describe the initial upload.
Bases and capacities stay fixed for that allocation. After GPU edits use
the device's current topology, counts and revisions. A [live summary](#record-a-live-summary)
reads the current counts without rebuilding the batch.

**Topology queries** on `batch.mesh(i)?` use local IDs and live counts.
`edge_between(a, b)` scans the live edges in either orientation. For bulk
work, iterate `edges()` once. `face_vertices(f)` returns the triangle in
corner order. These operations read the validated CPU snapshot.

**Attribute storage** uses capacity so you can initialize spare rows.
Call `vertex_values`, `edge_values`, `face_values` or `corner_values`
on the layout with an initial value. Use `mesh_mut(i)?` for bulk
initialization, including spare rows. Corner arrays group three values
per face in this view. Mesh positions use `usize`, local IDs use `u32`.
Each array keeps the original layout after `plan.build()`. For an imported layout, check
`layout.sizes().rows` against your memory budget first. Gaps can dwarf
the topology. The arrays include every row up to the last allocation.

Upload `as_slice()` in your own shader format. When reusing an array,
`as_slice_for(gpu.layout())?` checks each mesh's allocation for that
attribute. Length checks alone can miss a swap of two equal-sized ranges.
Check identity and freshness separately, especially after in-place edits.
Allow a dummy element for an empty GPU binding. After growth, relocate
values to the new layout before using its row addresses.

For existing arrays, use `vertex_row`, `edge_row`, `face_row` or
`corner_row` on the layout. They check local capacity and return absolute
indices including any padding. Check actual lengths separately with
`layout.check_attributes` and an `AttributeBinding` per array. Use
`ElementKind::Face` with stride three for a flat corner array.

Use `Batch::from_words` to validate and adopt an existing buffer.
`check_layout` and `validate_packed` also work on borrowed data with
explicit claim and edit buffer lengths. See [consumer tests](tests/flat_batch.rs).

### Mark vertices, edges and faces

Use [`batch.constraints()`](src/workgroup/constraints.rs) on a validated
CPU snapshot. The first argument selects a mesh in the batch. The other
IDs are local to that mesh. For example, on a seven-column terrain grid
with diagonals from the top left to the bottom right of each cell,

```rust
let mut marks = batch.constraints()?;
marks.pin_vertex(0, 23)?;                       // survey monument
marks.protect_polyline(0, &[8, 9, 17, 24, 25])?; // road edge
let edge = batch.mesh(0)?.edge_between(11, 12)?;
marks.protect_edge(0, edge)?;
marks.protect_face(0, 2)?;
```

A face mark protects all three edges. Each marked edge pins both ends.
Pinning two vertices alone leaves the edge mask unchanged. The fixed-endpoint
simplifier uses only the pins, so it also keeps any other
edges between pinned vertices. A path
requires at least two vertices and must follow existing edges in either
direction. Repeat the first vertex to close it. An invalid ID, a spare
row or a missing segment returns an error without applying any part of
that call. If a road crosses triangles, embed it in the mesh first.

These calls prepare three zero-or-one `u32` arrays. The application
chooses which to upload and bind. Each operation gives the flags meaning.

| Mask | Use |
|---|---|
| `marks.pinned_vertices().as_slice()` | [Smoothing](#smooth-a-surface-and-refresh-vertex-normals) takes the uploaded buffer with `.lock(&pins)`. The [3D WESL simplifier](docs/surface_simplification.md#use-the-wesl-simplifier) reads the same buffer when initializing its clusters. |
| `marks.protected_edges().as_slice()` | [Legalization](#legalize-projected-diagonals) takes `GridAttributes::new(&points).protected_edges(&edges)` and skips those diagonals. [Remeshing](#remesh-toward-a-target-edge-length) takes `.protect(&edges)` and fixes the segments and endpoints. |
| `marks.protected_faces().as_slice()` | A [custom flip policy](#attributes-and-protected-edits) can veto changes to either incident face. |

In WESL read each mask by its own descriptor base plus the local ID,
or generate it directly on the GPU. A flip policy that also consumes
vertex flags as incidence locks freezes more than the specified edges.
Use only the edge mask to preserve selected diagonals during legalization.

The masks include padding and stay separate from topology. Rebuild or
remap them when edits change row identities. For just one mask or a
different propagation rule, use the individual value arrays above.

### Upload and validate with wgpu

Use the default `workgroup-gpu` feature to record validation on the application's device.
Use `GpuBatch::check_limits(plan.layout(), &device.limits())` before
packing when the input size is uncertain. After packing, a typical
sequence is

```rust
let buffers = batch.upload(&device)?;
let check = buffers.validate()?;
check.encode(&mut encoder);
// Bind check.reports() in your next pass and require VALIDATION_OK.
```

Reuse the pipeline and bindings. Recording allocates no GPU buffers,
submits no work and performs no readback. The caller controls the queue.
Validation and edits may reuse the claims in successive passes. Avoid
concurrent writers. Every validation replaces all report slots. Consume
or copy each result before reusing the pass. For manual readback, decode
each slot with `mopmesh::workgroup::ValidationReport::from_bytes` or `from_words`.

For a reusable pipeline with a chosen lane count, call
`Validator::new(&device, 128)?` and `validator.for_batch(&buffers)?`.
To use your own storage, call `BatchLayout::from_words` to check disjoint
ranges and `validator.prepare(&layout, &mesh, &claims)` to bind whole
buffers. The topology rows can be untrusted. Keep the validated header,
offsets, bases and capacities fixed. Validate the layout again if a
producer can change them. The shader cannot check overlap between meshes.
See the [GPU integration tests](tests/flat_gpu.rs).

### Reuse pipelines across uploads

Keep one [`Runtime`](src/workgroup/gpu/defaults.rs) for the device.
Its clones and batches share the default pipelines. Each upload has
private topology, claims and edits. The application owns the queue.

```rust
use mopmesh::workgroup::gpu::Runtime;

let runtime = Runtime::new(&device);
let a = runtime.upload(&batch)?;
let b = runtime.upload(&other)?;
let first = a.summarize()?;
let second = b.summarize()?;
first.encode(&mut encoder);
second.encode(&mut encoder);
```

Use `runtime.allocate_empty(&mut encoder, &capacities)` to build on
the GPU or `runtime.scratch(&layouts)` for ordered scratch reuse.
If wgpu reports a pipeline creation failure through an error scope,
use a fresh runtime or an explicit pipeline after recovery.

### Share scratch between ordered batches

`batch.upload(&device)` and `GpuBatch::allocate_empty` give each batch
private storage. If batches run in order on one queue, create one
[`BatchScratch`](src/workgroup/gpu.rs) for their layouts. It owns the device
handle and two work buffers. Cloning the handle shares both buffers.
Each batch keeps its own topology.

```rust
use mopmesh::workgroup::gpu::BatchScratch;

let scratch = BatchScratch::new(&device, &[batch.layout(), other.layout()])?;
let a = scratch.upload(&batch)?;
let b = scratch.upload(&other)?;
let check_a = a.validate()?;
let check_b = b.validate()?;
check_a.encode(&mut encoder);
check_b.encode(&mut encoder);
// The two reports are separate. The temporary claims are shared.
```

Use `scratch.allocate_empty(&mut encoder, &capacities)` for GPU construction.
For a new layout, `scratch.check_capacity(layout)` checks both buffers
before packing. Upload and construction repeat that check. An undersized
workspace returns `SetupError::TooShort` in bytes before upload or recording.
There is no automatic resize. [Growth](src/workgroup/gpu/growth.rs) gives the
relocated batch private scratch. Existing batches retain their old buffers.

| Whole storage binding | Required length in `u32` words |
|---|---|
| Atomic claims for edits and construction | Maximum `layout.sizes().claim_words` across the layouts |
| Candidates, statuses and results | Maximum `layout.sizes().edit_words` across the layouts |
| Only validation with caller bindings | `layout.validation_claim_words()` for that layout |

These lengths include padding and spare capacity. Reserve at least one
word for a bound empty range. Use `u64::from(words.max(1)) * 4` bytes.
Whole bindings start at byte zero and must fit both the device buffer
and storage binding limits. For validation alone, each mesh needs one
claim per vertex of capacity at its existing claim base. The layout must
still reserve disjoint ranges for flips. For example, two packed triangles
have claim bases 0 and 4. Validation binds seven words including the gap,
while flips need eight. Validation leaves the edit buffer unbound.

**Order all users of the shared words.** Submit a result's consumers
or a copy to separate storage before the next writer. Inside a command
buffer, record them in that order. Across command buffers, queue submission
order matters. The copy can be read back later. Rust lifetimes cannot
detect a stale result. Custom shaders must initialize scratch before
reading it. Dropping the workspace leaves the batches' handles alive.
Destroying a shared buffer through any handle invalidates it for all
users. Keep buffers on one device and use separate workspaces for
concurrent access involving a writer.

The [construction test](tests/flat_build.rs) shares scratch between a
CPU upload and GPU construction. The [submission test](tests/flat_gpu.rs)
preserves the first report before another job replaces it.

### Require a simplicial surface

The default accepts two opposite-winding triangles on the same three
vertices. They form a closed two-face component, or pillow. Use
`ValidationRules::simplicial()` to reject these pairs in addition to
the mandatory checks. Empty meshes and isolated vertices still pass.

```rust
use mopmesh::workgroup::{ValidationRules, gpu::Validator};

let rules = ValidationRules::simplicial();
let sizes = batch.layout().sizes();
rules.validate_packed(batch.words(), sizes.claim_words, sizes.edit_words, &[])?;
let strict = Validator::with_rules(&device, 128, rules)?;
strict.for_batch(&buffers)?.encode(&mut encoder);
```

The CPU reports the lower face ID of the first pair. The GPU also
counts the pairs. `report.fault_count(FaultKind::Pillow)` returns
`Some(0)` if it passed. A value of `None` with a valid status means
the rule was disabled. A mandatory fault also stops the check before
this rule. The lower face ID has the partner across every edge. For custom
shaders call `validate_mesh_with_rules` with `ValidationRules(false)`,
or set boolean override 1001 to false on the packaged validator.
Building and editing retain the original topology contract.

**Report format change.** The experimental validation slot grew from
20 to 22 words. Use `ValidationReport::BYTES` and rebuild linked shaders
with the same package version. The packed mesh layout is unchanged.

### Build small meshes from GPU triangle buffers

```rust
use mopmesh::workgroup::{Counts, gpu::{GpuBatch, TriangleBuilder}};

let capacities = [Counts { vertices: 4, edges: 6, faces: 2 }];
let buffers = GpuBatch::allocate_empty(&device, &mut encoder, &capacities)?;
let builder = TriangleBuilder::new(&device, 64)?;
let pass = builder.for_batch(&buffers, &counts, &triangles)?;
pass.encode(&mut encoder);
// In the next kernel, check each report for BUILD_OK before processing that mesh.
```

The caller supplies two storage buffers, which an earlier GPU pass can
write in the same submission. Put `[vertex_count, face_count]` as two
u32 words per mesh in `counts`. Put three consecutive local indices
per triangle in `triangles`, starting at word `3 * face_base` for each
mesh. Reserve full face capacity in the binding. Vertex positions are
separate. Three edges per triangle suffice when counts are unknown.
`BatchLayout::empty` plans this storage before allocating buffers.
Use `prepare` or `prepare_into` with `TriangleBuffers` for your own storage.

[Construction](shaders/workgroup/build.wesl) requires an empty destination.
It checks index bounds, distinct corners, unique directed sides and
single vertex fans before writing topology. It numbers edges by first
appearance in the input, just like the CPU builder. Isolated vertices
get the `INVALID` seed. Construction leaves all spare rows untouched. A nonempty success
increments the revision once. An empty mesh is also a success.

Only `BUILD_OK` means the current attempt succeeded. A refusal leaves
the entire destination topology untouched, including any previous mesh.
Check the report independently of the descriptor. Reuse the pass to
retry a failed mesh after correcting the input. Already populated
neighbors will report `Occupied`. For optional CPU inspection decode
`BuildReport::from_bytes`. Capacity failures give vertex and face
requirements and either an exact edge count or a lower bound.
The scan uses the same claim and edit scratch as flips.

Use this path for batches of small meshes. Incident-list searches cost
the sum of squared outgoing degrees. A single high-valence vertex can
dominate the dispatch. The [GPU tests](tests/flat_build.rs) compare
every live row with the CPU builder and check failure isolation.

### Draw directly after a GPU edit

```sh
cargo run --release --example generated
```

The [example](examples/generated.rs) records one command buffer from
generation through an offscreen draw. Its [shader](examples/shaders/generated.wesl)
compacts successful, nonempty build IDs into an indirect edit dispatch.
It copies only the three dispatch dimensions into a separate indirect
buffer so the job list can stay bound during editing. A validation pass
then checks the results. The CPU reads back diagnostics and pixels after
drawing.

Use [`write_draw_indices`](shaders/workgroup/draw.wesl) on validated meshes
to reuse the input triangle buffer as a u32 index buffer. The output
indices include `vertex_base`. Bind the whole vertex and index buffers
at offset zero. Write a 20-byte `DrawIndexed` command for **every**
slot, including five zeros for any absent, failed, stale or empty job.
The example draws once per slot with `draw_indexed_indirect`. Its
one-flip completion test is specific to the tiny input tiles.

### Record a live summary

```rust
use mopmesh::workgroup::gpu::Summarizer;

let summarize = Summarizer::new(&device, 128)?;
let pass = summarize.for_batch(&buffers)?;
pass.encode(&mut encoder);
let results = pass.reports();
```

Use the summary on a validated mesh. One workgroup per mesh reads the
current counts and revision. It counts isolated vertices and boundary
edges with Nibe's workgroup reduction. For manual readback, decode each
eight-word slot using `mopmesh::workgroup::SummaryReport::from_bytes` or `from_words`.
`Ready(summary)` includes the total live vertices in `summary.counts`.
`summary.euler_characteristic()` excludes isolated vertices.

Both operations have `prepare_into` variants for caller-owned result
buffers. Use distinct whole storage buffers with one slot per mesh
(one dummy slot for an empty batch). The pass writes the first
`pass.len()` slots. Copy only `pass.output_bytes()` after execution.
An empty dispatch and a larger buffer's tail retain their old contents.
Add `COPY_SRC` if you need to copy results. Use separate buffers or
record a copy between dispatches to preserve both snapshots.

### Read reports on the CPU

The [summary example](examples/summary.rs) shows the native path.
Validation, summaries, legalization, triangle building and face queries
all support the same steps.

1. Prepare `let mut copy = pass.prepare_readback()?;` once. Caller-owned
   report buffers need `COPY_SRC` for nonempty batches. The staging buffer
   holds exactly the written prefix.
2. Record `pass.encode(&mut encoder);` then `copy.encode(&mut encoder)?;`
   before anything overwrites the reports. Submit the encoder yourself.
3. On native targets, drive `device.poll`. Use `copy.try_readback()?`
   for a nonblocking check or `copy.readback().await?` when the application
   drives polling separately. Each completed read yields one typed report
   per mesh in batch order, including individual refusals.

The copy can be reused after consumption. Prepare one per in-flight
snapshot. Empty passes need no staging and yield an empty vector.
A malformed slot fails the read with its mesh number. A successful map
alone cannot prove that a pass ran or that its results are current.
Check wgpu errors and discard the copy if submission fails. On native
targets require a submission index. Browser WebGPU always returns `None`,
so use WebGPU error handling there and await `copy.readback()`.
Check any revision you depend on. For a single map
across multiple buffers, see the [combined copy](examples/legalize.rs).

### Follow boundary loops

For a validated CPU snapshot, `batch.mesh(0)?.boundary_loops()?`
returns one vector of local vertex IDs per loop. Start at the smallest ID
and follow the incident triangles' winding. The closing vertex is implicit.
Loops are ordered by their starts. To follow a single edge in constant
time, use `boundary_next(v)?`. It returns `None` at an interior or isolated
vertex.

```rust
let loops = gpu.boundary_loops()?;
loops.encode(&mut encoder);
// A later pass can read loops.links() and loops.reports().
```

Each live vertex has one [link](src/workgroup/boundary.rs) at
`vertex_base + v`. Its two u32 values are the loop's first vertex and
the next vertex, both local IDs. Both are `INVALID` off the boundary.
After a successful report, `link.first == v` selects exactly one vertex
per loop. No coordinates are required. The start ID makes no distinction
between an outer perimeter and a hole.

The query uses one group per mesh, 8 bytes per vertex slot for links,
another 8 for temporary rows and 24 bytes per mesh for reports. A
report includes the loop count and total boundary vertex count.
Check [`boundaries_current`](shaders/workgroup/boundary.wesl) against
the live topology before reusing links. Rerun after topology changes
and prepare a new pass after relocation. Position changes alone are fine.

In WESL, [`query::boundary_next`](shaders/workgroup/query.wesl) is
a local query. Call `boundary::boundary_loops` from all lanes to label
the entire mesh. The [application shader](examples/shaders/workgroup_boundaries.wesl)
also counts edges per loop in the same dispatch. The [consumer tests](tests/flat_boundaries.rs)
check Rust, standalone WESL and the custom count.

### Label connected components

Two vertices are in the same component when a path of edges connects
them. Each isolated vertex counts as one component. On the CPU,
`batch.mesh(0)?.connected_components()?` gives you `labels()` and
`count()`. A label is the smallest local vertex ID in the component.
A triangle on vertices 1, 3 and 4 with two isolated vertices has
labels `[0, 1, 2, 1, 1]` and count 3.

```rust
let parts = gpu.connected_components()?;
parts.encode(&mut encoder);
// Read parts.labels() and parts.reports() in the next pass.
```

Read one u32 at `vertex_base + v` for each live vertex. Labels can have
gaps. To visit one vertex per component, select `label == v`. The
[report](src/workgroup/components.rs) gives the number of components
and contraction rounds. The query uses 4 bytes per vertex slot for
labels, another 4 for temporary storage and 24 bytes per mesh. It needs
no positions. Rerun after topology edits, check the revision and live
count against the same mesh and rebuild the pass after relocation.

In WESL, call [`components::connected_components`](shaders/workgroup/components.wesl)
from all lanes of a single group per mesh. A successful report makes
the labels available to the same group immediately. For example,
[count faces per component](examples/shaders/workgroup_components.wesl)
by taking the label of any one corner of each face. Isolated vertices
then have zero faces. In a later pass, check `components_current`
before using labels. See the [consumer tests](tests/flat_components.rs).

### Label face regions

Use a nonzero edge mark to block traversal across a cut, a material
boundary or a UV seam. Faces connect across unmarked interior edges.
Sharing a vertex alone never joins regions. An open cut can leave
another route around its endpoints.

```rust
let cpu = batch.mesh(0)?.face_regions(|edge| local_marks[edge as usize] != 0)?;
let patches = gpu.face_regions(&marks)?; // one u32 per edge slot
patches.encode(&mut encoder);
```

Read `patches.reports()` as [RegionReport](src/workgroup/components.rs)
rows. For each successful mesh, read `patches.labels()[face_base + f]`
for the smallest local face ID in the region containing f. Reserve two
u32s per face slot for labels and temporary storage and 24 bytes per
mesh. Use validated topology. Rerun whenever the mesh or marks change,
even if the number of regions stays the same. Recreate the pass after
replacing either buffer. In WESL call [face_regions](shaders/workgroup/regions.wesl)
from all lanes of one group per mesh with one free scratch word per lane.
See the [barrier fixtures](tests/flat_components.rs).

### Inspect surface topology

Use this query when a batch has a checked, disjoint layout but its
connectivity may be invalid. One group validates each mesh before
measuring it. A bad mesh gets its own diagnostic and its neighbors
continue. For connectivity checks alone, use `gpu.validate()?`.

```rust
let inspection = gpu.inspect_topology()?;
inspection.encode(&mut encoder);
let reports = inspection.reports();
```

Each [report](src/workgroup/inspection.rs) exposes `validation()` and
returns complete measurements through `topology()` only on success.

- `Ready` gives a validation report and a `SurfaceTopology` snapshot.
  Call `components()` for the number of connected surfaces,
  `boundary_loops()` for the total boundary count and `total_genus()`
  for the total number of handles. `summary()` gives live counts,
  including isolated vertices. These vertices contribute to none of the
  three surface measurements.
- `Rejected` carries the [validator's report](src/workgroup/report.rs).
  Check its status. If `first_fault()` returns `(kind, id)`, use
  `kind.element_kind()` to tell whether the ID names a vertex, edge or face.
- `Incomplete` identifies the first measurement that failed after
  validation. A positive `missing_words` reports a workgroup scratch
  shortage. Zero means a refused binding.

The default accepts two opposite faces on the same three vertices.
Use `gpu.inspect_topology_with_rules(ValidationRules::simplicial())?`
to reject them. Require a valid result with
`report.validation().fault_count(FaultKind::Pillow) == Some(0)` for
confirmation that the stricter check ran and passed. The [WESL example](examples/shaders/workgroup_inspection.wesl)
uses that rule and selects a single closed genus-zero surface without
isolated vertices. Self-intersections and degenerate coordinates need
separate geometry checks. See the [CPU and Metal cases](tests/flat_inspection.rs).

The pass reuses validation claims in queue order and reserves 24 private
bytes per vertex slot for its work arrays and 128 bytes per mesh for
reports. A closed surface skips the boundary walk. Check `matches` or
[`inspection_current`](shaders/workgroup/inspection.wesl) before
reusing a measurement on the same mesh. Repeat after edits. Rebind
after relocation.

For a validated CPU snapshot, use `batch.mesh(0)?.surface_topology()?`.
If you already have a summary, boundary report and component report
from the same validated snapshot, `SurfaceTopology::from_reports`
combines them without another GPU dispatch. Reports carry no buffer or
mesh identity, so keep them together with their source.

### Compute face geometry

```rust
use mopmesh::workgroup::{FaceGeometry, gpu::FaceQuery};
use mopmesh::wgpu;

let rows = device.create_buffer(&wgpu::BufferDescriptor {
    label: Some("face geometry"),
    size: FaceGeometry::buffer_bytes(gpu.layout()),
    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    mapped_at_creation: false,
});
let query = FaceQuery::new(&device, 128)?;
let pass = query.for_batch(&gpu, &positions, &rows)?;
pass.encode(&mut encoder);
```

Supply one vec4f per vertex of capacity (xyz plus padding). The output
contains two vec4f values per face, `(centroid, area)` and `(normal, 0)`.
Use at least one row per binding, even for empty input. Use valid meshes
and finite coordinates in [Nibe's numeric range](src/workgroup/gpu/faces.rs).
The normal is zero for degenerate or very small triangles.

After the pass, read the `FaceReport` for each mesh. Only consume the
reported live rows starting at `face_base`. A refused descriptor leaves
its geometry untouched. Use `FaceGeometry::from_bytes` for optional CPU
inspection. Track position changes separately from topology revisions.

The query can [share the reads](docs/face_queries.md) for a large mesh
across workgroups. It prepares the schedule once from the capacities,
with a default budget of 256 extra groups across the batch. Use
`query.with_extra_groups(0)` for one group per mesh, for example when
most capacity is spare. Both schedules read current counts on the GPU
and write exactly one report per mesh.

### Smooth a surface and refresh vertex normals

After uploading a validated batch, attach each position buffer **once**.
Use distinct STORAGE buffers with one vec4f per vertex of capacity
(at least one row). Supply a u32 per vertex slot for optional motion
locks. Any nonzero lock fixes that vertex. Boundaries and isolated
vertices always stay fixed. Motion locks do not protect topology edits.

```rust
use mopmesh::workgroup::gpu::Smoothing;

let a = gpu.positions(&positions)?;
let b = gpu.positions(&temporary)?;
let rule = Smoothing::laplacian(0.5).lock(&locks);
let forward = gpu.smooth(&a, &b, rule)?;
let back = gpu.smooth(&b, &a, rule)?;
let normals = gpu.vertex_normals(&a)?;

a.mark_written(&mut encoder);
forward.encode(&mut encoder);
back.encode(&mut encoder);
normals.encode(&mut encoder);
// Bind a.values(), a.reports(), normals.values() and normals.reports()
// in a later pass. The application submits when ready.
```

With Laplacian smoothing each free vertex moves the requested fraction
of the way toward its neighbors' mean, preserving w. Each step reads
one immutable snapshot.
The factor must be in [0, 1]. Use finite coordinates with enough room
for sums, differences, cross products and squared lengths. Smoothing
can shrink a surface or invert a triangle. Normals use the oriented sum
of incident triangle area vectors, including at fixed vertices. Isolated
vertices and area sums with squared length below 2⁻¹⁰² get zero.
Normal w is zero.

Use `Smoothing::tangential(0.5)` to slide vertices within their local
tangent planes. The shader gathers the mean neighbor displacement and
current area normal in the same walk. It projects the displacement into
the tangent plane before applying the factor. Each step computes a new
plane. A free, non-isolated vertex with a zero normal fails the mesh
with `Incomplete` when evaluated. Pin it to skip the projection. A
fixed step with factor zero copies the input without a walk. A tolerance
test still evaluates the projected displacement even at factor zero. Sliding
can still drift off the original surface, especially on tight bends.

**Only consume matching results.** Each field owns one 24-byte
[`VertexReport`](src/workgroup/smooth.rs) per mesh. A position stamp
identifies its buffer, generation, topology revision and live count.
Check the current reports for the same mesh using
[`normals_match`](examples/shaders/workgroup_smooth.wesl) before drawing.
Rust can use `positions_report.normals_match(normal_report)` with a
separate live topology check. Use only the live rows from `vertex_base`.
If a walk fails, discard that mesh's result. The next step rejects it
even when the destination still contains old data. Other meshes continue.

Call `mark_written` after an external write or topology change **only**
when every live position is valid for the current topology. For a
partial upload prepare `gpu.publish_positions(&a, first..end)?` and
encode it after replacing all live rows of just those meshes. Prepared
smoothing steps publish their own results.

The Rust runtime rejects a second attachment to the same buffer while
the first handle or any prepared writer or normal query is live. Keep
buffers distinct across independent runtimes too. Order all recorded
writes before reattaching a buffer. Unmarked writes and reusing topology
revisions can defeat stale-data checks. Growth returns a new batch.
Attach the relocated position buffers afresh and publish them once
all rows are valid. Recompute normals even if revisions were preserved.
If a generation is exhausted, start a new field.

For application-owned WESL, see the [default and capped steps](examples/shaders/workgroup_smooth.wesl)
and [three consumer tests](tests/flat_smooth.rs). Link with `mesh_read_only`,
one linear group per mesh and one free ordinary scratch word per lane.
Initialize each position report once with `position_slot(id)`, assigning
a unique ID from 1 through 0x7fffffff per buffer. Rust reserves the high bit.
Call `mark_written` from lane zero after external uploads. When mixing with Rust, use the Rust handles' reports
directly. Keep the same bindings paired for every write. Call the
[collectives](shaders/workgroup/smooth.wesl) in uniform control flow and
consume results in later dispatches.

### Stop each mesh independently

Use `relax` when the input must survive and each mesh may need a different
number of steps. The next pass can use a single destination, even when
some meshes finished on odd steps and others on even steps.

```rust
use mopmesh::workgroup::gpu::Smoothing;

let a = gpu.positions(&positions)?;
let b = gpu.positions(&temporary)?;
let rule = Smoothing::laplacian(0.5).lock(&locks);
let solve = gpu.relax(&a, &b, rule.until(0.001, 12))?;
let normals = gpu.vertex_normals(&b)?;

a.mark_written(&mut encoder);
solve.encode(&mut encoder);
normals.encode(&mut encoder);
// Read solve.reports() in a later dispatch to require convergence.
```

The residual is the largest absolute coordinate difference between a
free vertex and its target, in position units **before damping**.
Laplacian smoothing uses the neighbor mean. Tangential smoothing
checks only the projected motion. A raised center directly above the
middle of a flat square can already meet that test at full height.
The GPU checks the input and every accepted snapshot, including the last.
The shader averages offsets from a nearby reference point and keeps
the displacement separate from the absolute target. This preserves a
residual even if rounding the move to f32 leaves the position unchanged.
Fixed rows contribute zero. A mesh that starts within tolerance takes no
steps. Use a finite, nonnegative tolerance on the scale of the geometry.
Choose a tolerance above f32 rounding noise. On a tilted surface,
projection can leave a small residual even for purely normal motion.
Check surface quality and
distance from the original shape separately.

Each 36-byte [progress report](src/workgroup/relax.rs) records the accepted
step count, stop reason and destination report. A converged mesh met the
tolerance. A budget stop still exceeds it on the last allowed snapshot.
A stall means the next step would change no coordinates despite exceeding
tolerance. For instance, a factor of zero stalls immediately above
tolerance if a step is allowed. Oscillation can consume the whole budget. All three publish
usable positions and a final residual. Use `rule.steps(12)` for fixed
work without a residual test. A failure invalidates that mesh's output.
Use `report.matches(current_positions)` and check the live topology before
trusting a previous result.

Preparation adds one temporary vec4f per vertex slot. Each encode starts
over from `a`, records one copy, one dispatch per allowed step, one
additional evaluation in tolerance mode and one gather. Keep the budget
modest. Stopped groups skip subsequent walks. Dispatches still run and
no progress readback is needed. Use `with_walk_limit` to bound individual
fan walks. For a few fixed steps with caller-owned buffers, the
[single-step API](#smooth-a-surface-and-refresh-vertex-normals) avoids
the extra copy and gather.

The [application shader](examples/shaders/workgroup_relax.wesl) shows
the same schedule with optional per-mesh damping and a draw check.
Call [the three collectives](shaders/workgroup/relax.wesl) in uniform
control flow. Alternate the destination and temporary buffers starting
with parity zero. Keep topology, locks and parameters fixed until
publication. Never consume the intermediate reports. See the
[mixed-batch tests](tests/flat_relax.rs) for the binding sequence.

### Reduce shrinkage with complete Taubin pairs

```rust
use mopmesh::workgroup::gpu::Relaxation;

let plan = Relaxation::taubin(2).lock(&locks);
let pass = gpu.relax(&a, &b, plan)?;
pass.encode(&mut encoder);
```

The first step moves halfway to the neighbor mean. The second step
recomputes that mean from the new positions and moves away from it
by a factor of 0.53. A pair counts as two accepted steps. Two pairs
use four step dispatches plus the copy and gather. No tolerance check
can stop a mesh halfway through a pair. A zero pair budget copies the
input. Keep the budget modest and allow room for extrapolation.
Taubin smoothing can amplify some variations, change volume and invert
triangles. Measure the output against your application’s requirements.

All three rules accept `lock`, `freeze_features` and `with_walk_limit`.
The [WESL example](examples/shaders/workgroup_relax.wesl) reads pair
counts chosen per mesh. Use the same `taubin(pairs)` goal for start
and advance. Record two advances per pair up to the largest requested
count. A missing step invalidates unfinished meshes. The [tests](tests/flat_relax.rs)
check interrupted pairs, projection, locks and output versions.

For measured guidance, see the [comparison of smoothing rules](docs/smoothing_comparison.md).
On the rippled torus, four Taubin pairs reduced RMS distance to the
clean surface while keeping volume change below 1%. On the clean
torus, a single pin made the worst triangle much thinner for both
tangential and Laplacian steps. Check local quality as well as overall shape.

### Simplify a surface

Use a face target and a maximum number of edits per mesh. In this example
`points` contains one `vec4f` per vertex slot and `locks` contains the
uploaded [pin mask](#mark-vertices-edges-and-faces). Both match the source
topology. Set `w` to zero for geometry alone.

```rust
use mopmesh::workgroup::gpu::Simplification;

let source = gpu.positions(&points)?;
let plan = Simplification::to_faces(100, 32).lock(&locks);
let pass = gpu.simplify(&source, plan)?;
let normals = pass.output().vertex_normals(pass.positions())?;

source.mark_written(&mut encoder);
pass.encode(&mut encoder);
normals.encode(&mut encoder);
```

The [complete example](examples/simplify_surface.rs) checks each road
segment after compaction. Use `Simplification::per_mesh(&targets, 32)`
for distinct targets. Every contraction keeps one endpoint and removes
two faces. A mesh can go one below an odd target. Check
`pass.prepare_readback()?` or use `pass.reports()` in a
[shader that checks the current output](examples/shaders/workgroup_simplification.wesl).
`Reached`, `Constrained` and `Budget` all have usable results.
Discard a failed mesh's outputs. The position report blocks stale reads
by the normal pass.

- `.lock(&pins)` keeps marked vertices fixed. Boundaries stay fixed
  automatically. Omit it to supply no extra pins.
- `.faces(&attributes)` takes one `SimplificationFace::to_words()` row
  per face slot. Material boundaries and discontinuous corner UVs freeze
  both endpoints. `.scalar_weight(0.125)` adds a cost for changing `w`.
- `.concurrent()` trades additional scratch and potentially greater
  surface error for fewer active rounds. See the [measurements](docs/simplification_comparison.md).
- `pass.output()` has its own topology. `pass.vertex_origins()` maps
  live rows to input vertex IDs. `pass.faces()` carries surviving tags
  and updated corners. Each execution restarts from the source. After
  changing source topology, update its position rows, masks and faces
  and publish the positions again.

See [limits, stopping and WESL examples](docs/surface_simplification.md)
for the full contract.

### Project onto an original surface

Capture the source once, then alternate a tangential smoothing step
and a projection. Here `points` holds the uploaded vec4f positions,
`temporary` holds the trial rows and `locks` has one u32 per vertex
slot. Pin the boundaries and features that must stay fixed. A nonzero
lock applies to both steps.

```rust
use mopmesh::workgroup::gpu::{Projection, Smoothing};

let current = gpu.positions(&points)?;
let trial = gpu.positions(&temporary)?;
let original = gpu.capture_surface(&current, 4096)?;
let slide = gpu.smooth(&current, &trial, Smoothing::tangential(0.5).lock(&locks))?;
let project = gpu.project(&trial, &current, Projection::onto(&original).lock(&locks))?;
let normals = gpu.vertex_normals(&current)?;

current.mark_written(&mut encoder);
original.encode(&mut encoder);
for _ in 0..3 {
    slide.encode(&mut encoder);
    project.encode(&mut encoder);
}
normals.encode(&mut encoder);
```

The face limit applies independently to each original mesh. Free
vertices scan the entire reference, including when the working layout
changes. Keep mesh order fixed. On failure that mesh's destination
positions remain untouched and its report becomes invalid. Check
`project.reports()` before consuming results, or use
`project.prepare_readback()?`. These reports describe the last pair
of dispatches. To diagnose the first failure, retain the capture reports
and copy each iteration's reports before the next step overwrites them.
[The guide](docs/projection.md)
covers numerical limits, face IDs, interpolation weights and the
[WESL version](examples/shaders/workgroup_projection.wesl).
Applications must check the resulting shape for flipped triangles
and unwanted jumps between nearby sheets.

### Query a prepared surface

For many independent point queries, capture the original faces once
with `gpu.prepare_surface(&positions, Preparation::new(limit).with_index())?`.
The [Rust guide](docs/prepared_geometry.md#query-a-snapshot) shows
how to supply a point buffer and reuse the result across edits. Add
`.with_features()` to keep original vertex and directed edge IDs.
The [WESL picker](examples/shaders/workgroup_prepared.wesl) reads them
alongside the closest feature, normal and area. Open surfaces work.
These queries provide unsigned distances.

Use [ray and box queries](docs/prepared_geometry.md#pick-a-face-or-list-box-candidates)
on the same snapshot to pick a face or list overlapping triangle
boxes. The box query reports the required capacity on overflow.
See the [Metal measurements](docs/prepared_benchmark.md) for the cost
of capture, indexing and refitting.

For closed meshes, [prepare geometry](docs/mesh_booleans.md#record-the-passes)
with `gpu.prepare_geometry(&positions, plan)?` and record
`geometry.encode_capture(&mut encoder)`. Explicitly request
`let solid = geometry.validate_solid()?` and record
`solid.encode_validation(&mut encoder)` to check
topology, [self-intersections](docs/triangle_contact.md) and
orientation, including cavities. Query containment and signed distance
at individual points with `solid.signed_distance(&jobs, count)?`.
Check each result for unresolved cases.
[Intersect two solids](docs/intersection_curves.md) to obtain shared
points, segments and coplanar areas before choosing a Boolean operation.
[Split both meshes](docs/corefinement.md) along those cuts and check
that the rounded pieces still fit together. [Classify the split pair](docs/classification.md)
once to identify inside, outside and coincident regions.
The [split policy](docs/boolean_width.md) lets dense faces grow from
24 to 32 corners. The adaptive policy retries on the GPU using the
original cuts. Compact remains the default for lower memory use.

### Combine two solid meshes

For [one indexed result](docs/mesh_booleans.md#construct-one-result),
call `cuts.encode_one(&mut encoder, source_capacity, options, operation, output_capacity)`.
`BooleanOptions::fast()` uses wide rows and automatically runs eligible
jobs in [one dispatch](docs/boolean_dispatch.md#when-a-single-operation-is-known).
It constructs the [selected boundary](docs/mesh_booleans.md#select-the-boundary-directly)
and can use spare source rows for oversized cuts. Use `BooleanOrigin`
or WESL `boolean::corner` to follow donor pages. When attributes are
unnecessary, `cuts.encode_geometry` returns just the indexed mesh.
The default options keep contact verification enabled.

For several operations, use `cuts.encode_pair` once and call
[`pair.construct`](docs/mesh_booleans.md#use-the-indexed-mesh)
for each union, intersection, difference or XOR.
Choose [which properties to check](docs/mesh_validation.md)
with `mesh.validate(Checks::MANIFOLD | Checks::CLOSED | Checks::SELF_INTERSECTION)`.
Reuse a result via `mesh.prepare_geometry()?.encode(&mut encoder)`.
[Validate the capture](docs/mesh_validation.md#prepare-indexed-geometry-for-another-operation)
before a signed query. The [WESL example](examples/shaders/workgroup_indexed.wesl)
gates both slots for XOR. The [attribute consumer](examples/shaders/workgroup_boolean.wesl)
shows how to keep face materials and per-corner texture coordinates.

Choose [effort and tolerance](docs/mesh_booleans.md#choose-construction-work)
before splitting with `corefine_with_options`. Effort below 0.25 skips
independent fragment contact tests and can select an incorrect region.
To save work on unchanged triangles while retaining the checks, use
`Runtime::with_contact_reuse`. See [timings and limits](docs/boolean_design.md).

Treat `tolerance: 0.0` as the default precision of a GPU mesh. The
[Boolean precision decision](docs/boolean_precision.md) allows local
`f32` repairs even at zero. Very small gaps and slivers may disappear.
The 3.7 implementation currently skips optional cleanup at zero. Automatic
precision repair is planned for 3.8.

If both meshes have edges near the crossing, try
[`match_seams`](docs/boolean_matching.md) on the unencoded intersection
plan. It can move vertices within a tolerance, match unequal loops and
skip general cutting. A rejected match uses the ordinary cut path.
For optional edits after selection, see [Boolean cleanup](docs/boolean_cleanup.md).

### Extract a solid from scalar samples

Use a smaller cell size for finer sampling. Supply a positive border
and negative values in the interior. Here `samples` holds x-fastest
f32 values at the nodes, and `runtime` is a workgroup GPU runtime.

```rust
use mopmesh::workgroup::{Extractor, FieldJob, SampleGrid};

let grid = SampleGrid::dense([33; 3], [2.0; 3], 0.125);
let job = FieldJob::new(grid, Extractor::MarchingCubes);
let output = runtime.extract(&samples, &[job], 8192)?.encode(&mut encoder);
let result = output.prepare_readback()?;
```

Check for `FieldStatus::Valid` before using a slot. The
[field extraction guide](docs/field_extraction.md) covers sample
strides, refusals, the GPU checks and when to choose Surface Nets.

### Blend fields at a chosen width

The [two-sphere example](examples/field_blend.rs) varies cell size and blend
width independently. [Field composition](docs/field_composition.md)
accepts spheres, values already in a storage buffer and on-demand queries
on prepared solids. Only the combined samples are stored. Check both the
composition and extraction reports before using the result.

For a single combined field, [close recesses with a spherical kernel](docs/closing.md)
using a separate radius in local units.

### Remesh toward a target edge length

Keep a road or a chart seam intact while improving nearby triangles.
Use one target for the batch or supply one length per mesh.
Here `source` is a published position field, `pins` holds vertex locks and
`edges` holds protected edge marks. Boundaries are always protected.

```rust
use mopmesh::workgroup::gpu::Remeshing;

let original = gpu.capture_surface(&source, 4096)?;
let plan = Remeshing::uniform(&original, 1.0, 12)
    .lock(&pins)
    .protect(&edges)
    .check_distance(0.25, 256);
let pass = gpu.remesh(&source, plan)?;
let normals = pass.output().vertex_normals(pass.positions())?;

original.encode(&mut encoder);
pass.encode(&mut encoder);
normals.encode(&mut encoder);
```

The pass preserves the input. Each mesh keeps its last accepted round
if a split needs space or a shape check fails. Check the
[terminal report](docs/uniform_remeshing.md#run-from-rust) before consuming
the result. `geometry.protected_violations` counts protected edges outside
the target band. Sampling measures distances in both directions and
can miss larger errors between samples. The [Rust example](examples/remesh_surface.rs)
grows and retries. The [WESL example](examples/shaders/workgroup_remeshing.wesl)
counts unprotected violations using the current position stamp.

### Classify features and measure triangle quality

```rust
use mopmesh::workgroup::gpu::{Analysis, Smoothing};

let a = gpu.positions(&positions)?;
let b = gpu.positions(&temporary)?;
let reference = gpu.analyze(&a, Analysis::crease_angle_degrees(60.0).lock(&locks))?;
let rule = Smoothing::laplacian(0.5).freeze_features(&reference);
let first = gpu.smooth(&a, &b, rule)?;
let second = gpu.smooth(&b, &a, rule)?;

a.mark_written(&mut encoder);
reference.encode(&mut encoder);
first.encode(&mut encoder);
second.encode(&mut encoder);
```

One group per mesh measures each triangle once, then shares those
results across the vertex walks. `reference.faces()` holds a
[`FaceQuality`](src/workgroup/analysis.rs) at each live face row.
Its xyz is the oriented unit normal or zero. Its w is
`4√3 × area / sum(squared edge lengths)`, ranging from zero for
collinear corners to one for an equilateral triangle. This measures
shape only. It cannot detect an inversion. Follow Nibe’s input bounds
for `triangle_quality_3d`. Every nonzero coordinate difference along
an edge must have magnitude from 2⁻³¹ to 2³⁰. Below a squared
doubled area of 2⁻¹⁰² the normal is zero. Quality has its own cutoff at
2⁻¹²⁶. A tiny right triangle can therefore have a useful shape score
and an undefined normal.

`reference.marks()` holds one u32 per live vertex. Its
[`VertexFeatures`](src/workgroup/analysis.rs) bits can overlap.

| Bit value | Reason for a motion lock |
|---:|---|
| 1 | Boundary vertex |
| 2 | An incident edge has two defined face normals separated by more than the chosen angle |
| 4 | At least one incident triangle has a zero computed normal, including very small triangles |
| 8 | Caller lock was nonzero when the analysis ran |

The crease test uses an f32 cosine threshold. Near parallel and
opposite directions it compares squared chord lengths to avoid rounding
a flat edge into a crease. Equality stays smooth. Rounding can still
change decisions near a threshold. Within about 0.014° of either
endpoint, the f32 cosine rounds to 1 or −1. A 180° threshold disables
this test. An isolated vertex
inherits only its caller lock and stays in place during smoothing.

**Choose the lifetime deliberately.** `freeze_features` pins every
nonzero mark through both steps. It requires successful analysis on the
same topology. Rerun the analysis to adopt new caller locks or a new
reference shape. A topology edit, failed analysis or missing report
invalidates those locks. Using the raw `lock` method bypasses the check.
Pass the caller mask to `Analysis::lock` to combine it with features.

To consume measurements for the current shape, compare
`reference.reports()` with the exact position stamp as well. See
[`analysis_matches` and `frozen_locks_ready`](shaders/workgroup/analysis.wesl).
The [application shader](examples/shaders/workgroup_analysis.wesl)
adds its own bit for vertices touching thin triangles and checks both
lifetimes. [Metal tests](tests/flat_analysis.rs) compare all three paths
against a CPU calculation.

### Measure cotangent weights and curvature

```rust
let a = gpu.positions(&positions)?;
let shape = gpu.curvature(&a)?;
a.mark_written(&mut encoder);
shape.encode(&mut encoder);
// Read shape.reports(), shape.weights() and shape.vertices() in a later pass.
```

A successful [report](src/workgroup/curvature.rs) identifies the source
position stamp, counts live faces and edges and reports how many edge
and vertex rows are undefined. Read `CotangentWeight` at `edge_base + e`
and `VertexCurvature` at `vertex_base + v`.

- Edge weights are signed. Each incident triangle contributes half
  the cotangent of the angle opposite the edge.
- Interior vertices give barycentric area, angle defect, estimated
  Gaussian curvature and a mean curvature normal. Boundary vertices
  give area and integrated turn. Isolated vertices have their own result.
- A degenerate or poorly conditioned triangle marks its incident edges
  and vertices undefined. A failed walk invalidates the whole mesh.
  Use `gpu.curvature_with_limit(&a, max_edges)?` to cap fan walks.

Use finite coordinates with finite edge differences. Read the
[conventions, scale limits and examples](docs/curvature.md) before
choosing thresholds. Check [`curvature_matches`](shaders/workgroup/curvature.wesl)
against live topology and position reports. The [WESL example](examples/shaders/workgroup_curvature.wesl)
uses the measurements immediately to set motion locks.
[Consumer tests](tests/flat_curvature.rs) apply those locks to a
Rust smoothing pass and compare the measurements with an f64 reference.

### Compile a packaged kernel

No Rust GPU runtime or application shader file is required to link the
[validator](shaders/kernels/validate.wesl) and [summary](shaders/kernels/summary.wesl).

```rust
let mut resolver = wesl::resolver::StandardResolver::new(".");
for package in mopmesh::shader_packages() {
    resolver.add_package(package);
}
let mut compiler = wesl::Compiler::default();
compiler.options.features.set("mesh_read_only", true);
let wgsl = compiler.with_resolver(resolver)
    .compile_module(&"mopmesh::kernels::summary".parse()?)?
    .to_string();
```

| WESL module | Entry | Group 0 bindings in order | Result words per mesh |
|---|---|---|---:|
| `mopmesh::kernels::validate` | `validate` | mesh (read), claims, reports | 22 |
| `mopmesh::kernels::summary` | `summarize` | mesh (read), reports | 8 |
| `mopmesh::kernels::boundaries` | `boundaries` | mesh (read), links, temporary links, reports | 6 |
| `mopmesh::kernels::components` | `components` | mesh (read), labels, temporary atomic words, reports | 6 |
| `mopmesh::kernels::inspection` | `inspect` | mesh (read), claims, links, temporary links, labels, temporary atomic words, reports | 32 |
| `mopmesh::kernels::curvature` | `curvature` | mesh (read), source (read), position reports (read), walk limit (read), temporary face rows, weights, vertex curvatures, reports | 10 |
| `mopmesh::kernels::faces` | `by_mesh` or `by_job` | mesh (read), positions (read), geometry, reports, jobs (read, by_job only) | 4 |
| `mopmesh::kernels::positions` | `publish` | mesh (read), positions (read), half-open mesh range (read, vec2u), reports | 6 |
| `mopmesh::kernels::smooth` | `relax` | mesh (read), source (read), source reports (read), destination, factor and walk limit (read), locks (read), destination reports | 6 |
| `mopmesh::kernels::normals` | `normals` | mesh (read), source (read), source reports (read), normals, walk limit (read), normal reports | 6 |
| `mopmesh::kernels::analysis` | `analyze` | mesh (read), source (read), position reports (read), locks (read), cosine and walk limit (read), faces, marks, reports | 8 |
| `mopmesh::kernels::frozen` | `relax_frozen` | mesh (read), source (read), position reports (read), destination, factor and walk limit (read), marks (read), analysis reports (read), destination reports | 6 |
| `mopmesh::kernels::surface_capture` | `capture` | mesh (read), positions (read), position reports (read), face limit (read), original triangles, surface reports | 11 |
| `mopmesh::kernels::surface_project` | `project` | mesh (read), positions (read), position reports (read), original triangles (read), surface reports (read), pins (read), hits, progress | 13 |
| `mopmesh::kernels::surface_publish` | `publish` | mesh (read), positions (read), position reports (read), hits (read), progress, destination, destination reports | 6 |
| `mopmesh::kernels::relax_start` | `start` | mesh (read), source (read), source reports (read), even, initial goal (read), analysis reports (read), destination reports, progress | 9 |
| `mopmesh::kernels::relax_step` | `advance` | mesh (read), current (read), trial, locks (read), round parameters (read), progress | 9 |
| `mopmesh::kernels::relax_finish` | `finish` | mesh (read), odd (read), even, progress, destination reports | 6 |
| `mopmesh::kernels::build` | `build` | mesh (write), claims, edits, counts (read), triangle indices (read), reports | 6 |
| `mopmesh::kernels::legalize` | `legalize` | mesh (write), claims, edits, points (read), protected edges (read), reports | 6 |

Use `mesh_read_only` for every kernel except build and legalize.
Build, boundaries, components, smooth, normals, analysis, frozen,
`surface_capture`, `surface_project` and `relax_step` each need one
ordinary workgroup scratch word per lane and zero-initialized workgroup
memory. Position and surface publication need no scratch. Supply a u32 walk limit in edges, preceded by an f32 factor
for relaxation or an f32 cosine for analysis. Legalize takes an optional u32 override at ID
1000 for the pass limit, defaulting to 16.

Both relaxation parameter blocks start with three words, the u32 step
budget, u32 residual check (0 or 1) and f32 tolerance. Append a u32
frozen flag for [start](shaders/kernels/relax_start.wesl). With raw
locks bind one unused 32-byte analysis slot. With frozen locks bind
the original analysis reports and supply the matching marks as locks.
For [advance](shaders/kernels/relax_step.wesl) append an f32 factor,
u32 walk limit and u32 parity. The even buffer is the destination.

Use one workgroup per mesh along X, except for `by_job`, which needs
one workgroup per entry of a [trusted schedule](shaders/kernels/faces.wesl).
Supply pipeline constants from
`WorkgroupConfig::linear(lanes)` with WESL's `EscapeMangler`. Summary,
inspection and curvature need two ordinary scratch words per lane and zero-initialized
workgroup memory. Validation and inspection accept boolean override
1001 to allow opposite-winding pairs (true by default). With `workgroup-gpu`, `FaceQuery::WGSL`, `TriangleBuilder::WGSL`, `Validator::WGSL`, `Summarizer::WGSL`
and `GridLegalizer::WGSL` also expose the linked sources. The binding-free functions remain in
`mopmesh::workgroup` for custom kernels.

### Legalize projected diagonals

```sh
cargo run --release --example legalize
```

The [example](examples/legalize.rs) measures two quads before and after
a built-in edit. The free quad switches diagonals. The other keeps its
protected diagonal. Both end with zero outstanding requests. Each run
records both summaries and the edit in one submission.

```rust
use mopmesh::workgroup::gpu::GridAttributes;

let grid = GridAttributes::new(&points).protected_edges(&protected_edges);
let edit = gpu.legalize(grid)?;
edit.encode(&mut encoder);
```

Use one `[i32; 2]` per vertex and one `u32` per edge, sized for capacity
and placed at the layout's attribute bases. Bind at least one element
per buffer even when its capacity is zero. A nonzero edge flag preserves
the edge. For an unconstrained mesh use `gpu.legalize(&points)?`. That
form allocates a zero-filled flag table during setup. The default limit
is 16 passes that change the mesh. To select another limit or share a
pipeline across independent uploads, [prepare a reusable grid pipeline](#prepare-a-reusable-grid-pipeline).
For application-owned topology and scratch, call `prepare` or
`prepare_into` with a checked layout and
`GridBuffers { mesh, claims, edits, attributes: grid }`.

Supply a planar triangulation with no crossing edges, coincident surface
vertices or overlapping triangles. The [kernel](shaders/kernels/legalize.wesl)
checks connectivity, coordinate span, nonzero areas and a common winding
across components. It cannot establish the embedding. It uses the
[exact projected rule](#projected-geometry) and leaves protected edges
and vertex rows intact. Slots of flipped edges and incident faces change
meaning. Use a custom pass to preserve attributes on those rows or corners.

Decode each fresh slot with `mopmesh::workgroup::LegalizationReport::from_bytes`.
A pass limit of zero checks input and counts requests without editing.

| Outcome | What the caller can rely on |
|---|---|
| `Converged` | No more unlocked local requests, including when the final allowed pass finishes the job |
| `BudgetExhausted` | A fresh scan found more work. Record another pass to resume |
| `Blocked` | A scan found requests but none could proceed. Check the embedding |
| `Refused` | A precondition failed before edits. Inspect `GridError` and run the validator for topology details |

The first three outcomes describe the committed result. Each reports
the current revision, passes with changes, total flips and remaining
requests. Flip totals above u32::MAX clamp to that value and set
`saturated`. The packaged kernel advances each changed mesh's revision
once per dispatch. Invalidate caches before revision wrap. The number of passes
depends on the conflict order. This kernel uses hashed local edge IDs.
Renumbering can change a bounded prefix. The remaining count includes
all unlocked requests, including conflicts. A zero budget can report
outstanding work without testing whether the next edit can proceed.
A blocked result warrants checking the embedding. In a planar embedding
the replacement diagonal of a strictly convex pair cannot already exist.
Size the budget for your target adapter.

For a custom shader, import `GridState` and `legalize_mesh` from
[`mopmesh::workgroup::legalize`](shaders/workgroup/legalize.wesl).
The [WESL example](examples/shaders/workgroup_legalize.wesl) inspects
each mesh, applies its own budget and reads a summary in one dispatch.
The Rust pass calls the same function with a single budget for the batch.

- Give each workgroup one mesh, one `var<workgroup> state: GridState` and
  the [usual flip scratch](#wesl-calling-conventions). Legalization needs
  no Nibe arena space. The optional summary needs two words per lane.
- Establish disjoint ranges across meshes. Order earlier storage writes
  with `storageBarrier()`. Call from every lane with the same inputs and
  the unchanged entry-point context. The limit can come from storage.
- All lanes receive the same six words. On `GRID_CONVERGED`,
  `GRID_BUDGET` or `GRID_BLOCKED`, the mesh is ready to read. Its revision
  advances once per call that flipped any edges. Each refusal leaves the
  mesh unchanged. Reuse state and scratch immediately on either path.
  Use `legalization_committed(status)` to recognize those three outcomes.
  Broadcast the status before branching around another collective.

### Compile a custom grid edit

Save the [application shader](examples/shaders/workgroup_legalize.wesl)
as `my_shaders/workgroup_legalize.wesl`. With the same [WESL dependencies](#import-and-compile-wesl),
compile the edit with the default writable topology. Linking this edit
with `mesh_read_only` enabled should fail.

```rust
let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
for package in mopmesh::shader_packages() {
    resolver.add_package(package);
}
let wgsl = wesl::Compiler::default()
    .with_resolver(resolver)
    .compile_module(&"package::workgroup_legalize".parse()?)?
    .to_string();
```

The `update` entry takes its own budget per mesh. One dispatch writes
two legalization reports and one summary per mesh, in that order.
The first report inspects demand with a zero budget. The second reflects
the edit. If the edit refuses, the summary is zero. Read the edit report
before consuming the summary.

### Run application shaders with Rust

The [independent runner](tools/consumers/shaders.rs) uses these dependencies
to execute the WGSL produced by the shader-only project. Use
`mopmesh::wgpu` for GPU resources and `workgroup` with WESL's mangler
for [pipeline constants](#workgroup-shaders).

```toml
[dependencies]
mopmesh = { path = "../mopmesh" }
pollster = "0.4"
bytemuck = { version = "1", features = ["derive"] }
wesl = "0.6.0"
workgroup = "0.1"
```

Run [the consumer check](#development-and-references) with `--gpu`.
It compares the application edit to the packaged Rust passes and
compares both summary binding orders on the edited mesh. The same
project compiles the [UV transfer](#try-a-complete-workgroup-pipeline)
and [split retry](#retry-only-splits-that-ran-out-of-room) examples from
their application WESL sources. Those programs derive `Pod` for their
own attribute records.

### Prepare a reusable grid pipeline

Create a `GridLegalizer` once for the device. For each batch, supply
the points and constraints for its layout. Keep the resulting pass
while its buffers stay bound.

```rust
use mopmesh::workgroup::gpu::{GridAttributes, GridConfig, GridLegalizer};

let config = GridConfig::default().lanes(128).pass_limit(16);
let legalizer = GridLegalizer::new(&device, config)?;
let grid = GridAttributes::new(&points).protected_edges(&protected_edges);
let edit = legalizer.for_batch(&gpu, grid)?;
edit.encode(&mut encoder);
```

The [complete program](examples/legalize.rs) uses this pipeline again
with spare rows between the two quads and the other mesh's diagonal protected.
It compares typed reports and final connectivity with `gpu.legalize(grid)`
on each layout. The same example [runs outside the checkout](#development-and-references).

### Try a complete workgroup pipeline

```sh
cargo run --release --example workgroup
cargo test --release --example workgroup -- --ignored
```

The [host](examples/workgroup.rs) uploads two quads with separate positions
and corner UVs. The [application shader](examples/shaders/workgroup.wesl)
asks for Delaunay flips on a projected integer grid. The second
quad has a texture seam across its diagonal, so it keeps that edge.
The application records the following operations in one command encoder.

1. Validate topology and summarize each input. Skip the edit if validation
   fails or the reduction runs out of scratch.
2. Check attribute capacities, select and apply flips, and record the
   [changed rows and UV sources](#attributes-and-protected-edits).
   Advance the mesh revision once if any flip committed.
3. Recheck connectivity, write a second summary, and check both summaries
   against the current revision on the GPU.

This sequence has one submission and one final readback. Both quads still have
five edges. The old summary of the first mesh is stale. The second mesh
and its corner values are unchanged. The example also checks the output
with the CPU validator. It uses small, exactly representable coordinates
and checks both chart IDs and exact UV equality. Even numerically identical
UVs can belong to separate charts. Choose predicates and a seam policy
for your data.

The program then tries a second edit with the original measurements.
The first mesh refuses it with `FlipReport::Stale`, even though validation
succeeded. The protected mesh's measurement is still current. The program
checks that both meshes, the UVs and the change records stay intact.

The [flip API](shaders/workgroup/flip.wesl) checks the expected revision
with `flip_begin_at` and publishes a new one in `flip_end` when a flip
commits. Invalidate cached versions before a revision wraps. A cache of
geometry also needs to track changes to positions independently of
connectivity. See the [three phases](#wesl-calling-conventions).

### Projected geometry

`mopmesh::workgroup::grid::delaunay_grid(a, b, c, d)` tests the current
diagonal `a-b` of triangles `a-b-c` and `b-a-d`. Pass projected `vec2i`
coordinates in either consistent winding. Elevation is independent. Use
one grid for the mesh and keep each axis span at most 2³¹ − 1. The
[Nibe predicates](shaders/workgroup/grid.wesl) are exact on that grid.
Choosing a quantization and handling coincident samples are up to the caller.

`GridFlip.status` distinguishes excessive span, degeneracy, inconsistent
winding, a nonconvex pair, and legal, illegal or cocircular diagonals.
`wanted` requests a flip on an illegal diagonal. On a circle it prefers the
diagonal containing the lexicographically smallest point, independent of
local IDs. Apply the ordinary topological checks, seam and lock policies
as well. A local test alone cannot recover missing constrained segments
or certify an entire triangulation.

### Refine an adaptive heightfield

```sh
cargo run --release --example heightfield
cargo test --release --example heightfield -- --include-ignored
```

The [heightfield example](examples/heightfield.rs) recovers a breakline,
legalizes free diagonals and repeatedly inserts the sample with the
largest vertical error. It splits an edge when the sample lies on it.
Three tiles refine independently in one submission. Up to 16 rounds
share an indirect dispatch list. Completed tiles skip further edits.
Two tiles run out of room and resume after
a GPU copy into larger allocations. The example retains those meshes
and builds a finer level inside the coarse triangles. It preserves the
old edges as projected chains and inherits per-face materials. A combined
readback checks both levels and their individual stopping states.

The [shader](examples/shaders/heightfield.wesl) only reevaluates changed
triangles. [Tests](examples/support/heightfield_tests.rs) check each step
against a CPU rebuild and compare full and incremental GPU scans. The
error guarantee applies at the supplied samples. See the
[algorithm, limitations and measurements](docs/heightfield.md), including
[when to refresh the list](docs/heightfield.md#refreshing-the-active-list).

### Measure vertical error

[Heightfield helpers](shaders/workgroup/height.wesl) take three `vec3i`
triangle corners and a `vec3i` sample. XY uses the bounded projection
above. Z can span the full signed 32-bit range. `height_error_grid`
classifies a sample as outside, at a vertex, along an edge, or strictly
inside a face. It reports degenerate triangles and excessive spans
separately. For an edge, `slot` names its starting corner in face order.

When `height_located(error)` is true, the absolute vertical error is an
exact fraction. Use `height_error_over(error, tolerance)` for a strict
test in integer elevation units. Use `height_error_cmp(a, b)` on located
samples to compare errors across triangles. The signed result is −1,
0 or 1. Nibe's wide products retain the full comparison even when the
cross products exceed 128 bits. [Tests](tests/flat_height.rs) check a
separate plane equation and a quotient-and-remainder comparison.

### Recover a breakline

```sh
cargo run --release --example recover
cargo test --release --example recover -- --ignored
```

The [recovery example](examples/recover.rs) inserts a missing segment
between existing vertices of a planar triangulation. A neighboring mesh
has a locked crossing and stays untouched. The [workgroup routine](shaders/workgroup/segment.wesl)
allows a bounded number of flips per dispatch, including intermediate
diagonals that still cross the target. A partial result can resume in the
same encoder. It preserves nonzero edge labels. Legalize other edges
separately. See the [requirements, statuses and termination proof](docs/segment_recovery.md).

### Attributes and protected edits

The [flip policy helpers](shaders/workgroup/policy.wesl) take values and
declare no bindings. The application decides how to store lock bits
and compare attribute values. For each valid offer `q` on mesh `d`,

- `flip_rows(d, q)` supplies absolute indices for the diagonal, both
  faces and the four vertices affected by the flip. The low-level
  `Quad` and `FlipDelta` use mesh-local IDs.
- `flip_corners(d, q)` assumes three consecutive entries per face.
  Compare the two slots for each endpoint `a` and `b` to find a
  discontinuity. For continuous values, snapshot the six sources in
  `first` and `second` before writing either face. They are in the
  new winding order.
- `flip_allowed(protection)` applies the supplied constraints. A lock
  on the diagonal preserves that edge and its endpoint pair. A vertex
  lock protects its
  incident edges, including prospective new ones. A face lock protects
  its triangle. All four outer edges keep their endpoint pairs, so a
  lock on one of them alone permits the flip. Pass a discontinuity
  flag for seams and material boundaries.

Apply the rule before `flip_request`. The low-level functions cannot
see application constraints. After `flip_apply_one` use the delta
to refresh values such as edge length, face area and vertex valence.

In WESL, `mopmesh::workgroup::layout` provides `vertex_rows_fit`,
`edge_rows_fit`, `face_rows_fit` and `corner_rows_fit`. Pass the descriptor
and the number of shader elements, such as `corner_rows_fit(d, arrayLength(&uv))`.
These checks cover the full allocation, including spare rows. Zero capacity
requires no elements. Check that ranges are disjoint across meshes separately.
For a pass that only touches live rows, use
`attribute_rows_fit(base, count, length)` with the live count. An empty
prefix fits at any base, even outside the array. A [bound runtime array](https://www.w3.org/TR/WGSL/#buffer-binding-determines-runtime-sized-array-element-count)
still needs at least one physical element. Check capacity before growing.

The [flip example](examples/shaders/workgroup.wesl) uses binding 7 for
locks and a record of this pass. It checks capacities before editing.
If `short_attributes` is set, fix the binding and retry. Read the records
only after a fresh, committed edit. Refusal leaves earlier entries in place.
Each committed pass resets the live entries, including on a no-op.

| Column | Dirty rows for one flip | What the application records |
|---|---|---|
| Vertex | Four local vertices | The edit that changed their valence |
| Edge | Diagonal and four outer edges | The edit affecting incident triangles, plus old endpoints on the diagonal |
| Face | Both triangles | The edit and the original UV index of each new corner |

Each owner is the local diagonal ID plus one. Zero means clean. The record
covers one vertex-disjoint set of flips at the published revision. Consume it
before the next round and initialize new rows when growing a mesh. Columns
use separate bases and can belong to different meshes at the same index.
Read and write individual fields. The source indices refer to the old
allocation and snapshot. The example transfers UVs before publication.
An application that needs the original values later must save them.
The [CPU comparison](examples/support/flip_transfer_tests.rs) derives
the expected rows and corner mapping from the two topologies. Adjacent
requests exercise a conflict, a second winner and a final empty round.

For edits that add elements, [ordered reservation](shaders/workgroup/growth.wesl)
assigns new rows in stable key order. It checks topology and application
room before the caller changes any existing rows. See the [reservation
contract](docs/workgroup_next.md#4-grow-by-one-fixed-cost-operation).

### Choose which conflicting flip wins

`mopmesh::workgroup::select::flip_select` gives distinct bids by hashing local
edge IDs with a seed. Use it when those IDs are stable or any compatible
set of flips is acceptable. Use [flip_select_ranked](shaders/workgroup/select.wesl)
when the application supplies priorities.

```wesl
// Group and binding are up to the caller.
@group(0) @binding(3) var<storage, read> keys: array<vec2u>;
// After flip_begin and the flip_request loop, in uniform control flow:
let ready = flip_select_ranked(&mesh, &claims, &edits, d, s, &keys,
    rounds, fan_limit, &state, ctx);
flip_apply(&mesh, &edits, d, s, &state, ctx);
flip_end(&edits, s, &state, ctx);
```

At `d.edge_base + e`, supply a priority in X and a stable tie key in Y.
Higher values win, comparing X first. A flip needs the highest bid at
each of its four corners. Keep keys fixed during selection and update
them when a slot changes meaning. For the same geometric choice after
renumbering, use distinct pairs for conflicting edges, an equivalent
request set and a sufficient fan limit. Equal pairs fall back to the
higher local edge ID. A short table returns false and leaves all requests
for that mesh at `FLIP_RETRY`. Finish the batch in either case.
See the [consumer shader](tests/shaders/flat_priority.wesl) and
[measurements](docs/edit_priority.md).

### Carry priorities through growth

The [order helpers](shaders/workgroup/order.wesl) use the same descending
priority, tie key and local ID as ranked flips. Set `ranked` in a mesh's
control row in the insertion or split examples and supply `key` on
each original face or edge. With `ranked = 0` the examples use increasing
local ID and skip sorting.

1. Use `edit_keys(&edits, base, count, true)` for a disjoint range of
   four words per original item. Check `ok` and call `set_edit_key` once
   per item with its `vec2u`. Call `sort_edits` with all lanes.
2. Use the returned `EditOrder` until the end of the round. For splits,
   pass the same order to `split_claim_ordered` and `split_won_ordered`.
   Write eligibility flags by `edit_slot` and call `reserve_growth`.
3. Fetch each awarded rank by that same slot. Numbers of new rows,
   provenance and the capacity cut now follow the same order. Keep
   per-item decisions indexed by the original ID. Use `edit_item`
   for the inverse mapping.

For disjoint edits a higher-priority request can take the last row.
For conflicting splits it can win the shared vertices first. Use
distinct stable pairs for independence from local IDs. Rebuild the
order when the items or priorities change. See [storage and cost](docs/edit_priority.md#capacity-and-conflicts).

### Insert points in faces

```sh
cargo run --release --example insert
cargo test --release --example insert -- --include-ignored
```

The [host example](examples/insert.rs) gives each quad two requests in
reverse order. One has room for both. The other admits face 0 and leaves
face 1 pending. One workgroup handles each mesh. The [shader](examples/shaders/insert.wesl)
uses eight storage buffers and reuses the flip edit buffer for selection
and status. Each accepted request consumes one vertex, three edges, two
additional faces and one provenance record.

**Domain.** The application supplies points on a common integer grid.
`strictly_inside_grid` uses Nibe's exact orientation predicate for either
winding. It rejects a span greater than 2³¹−1 on either axis across the
four input points, degenerate triangles and points on or outside a side.
A point on an edge needs a separate edge split. Choose a different
placement test for another domain. The [topology operations](shaders/workgroup/insert.wesl)
do not read positions or impose an attribute format.

**Transaction.** Start with verified topology and a fixed descriptor.
The host accepts at most one request per original face ID. Locks on the face or any corner prevent insertion. Old edges retain
their endpoints and locks. Eligible faces get ranks in slot
order, limited by topology, application room and available provenance.
Read decisions only when `result.ok` is 1. Then the rank or `INVALID`
for each slot starts at `edit_base`. The decisions start at
`edit_base + result.original_faces`. Both arrays have the original
length even after the descriptor's face count grows. A refusal code
of 1 means descriptor or edit storage, 2 means failed or absent topology
validation, 3 means insufficient attribute or staging room and 4 means
scan scratch exhaustion. Validate after the last untrusted write, since
a validation report does not track later changes.
The shader overwrites the first `admitted` provenance
records starting at the mesh's face base. Consume these before reusing
the buffer. A refused or empty plan leaves counts and revision unchanged.

**Transfer.** For corners `a,b,c` and point `p`, the original face becomes
`a,b,p`. Two new faces hold `b,c,p` and `c,a,p`. The example preserves
the parent's material and original corner values and takes the new
corner value from the request. It marks affected vertices, edges and faces
dirty. After all new rows are initialized, synchronize storage, commit
the original faces and their incident edge slots, then call
`publish_growth` from every lane. The next round reads the new counts.
See [CPU and GPU comparisons](examples/support/insert_tests.rs).

### Split edges without losing a feature or seam

```sh
cargo run --release --example split
cargo test --release --example split -- --ignored
```

The [host](examples/split.rs) supplies one point per requested edge.
The [shader](examples/shaders/split.wesl) runs one round per mesh per dispatch.
A mesh chooses either interior or boundary edges, so the cost of each
winner in a mesh is fixed. Different meshes can choose different rounds
in the same dispatch.

| Original edge | Additional vertices | Additional edges | Additional faces |
| --- | ---: | ---: | ---: |
| Interior | 1 | 3 | 2 |
| Boundary | 1 | 2 | 1 |

- Use `split_offer` on a checked, valid mesh. A pair of oppositely
  wound triangles with the same opposite corner cannot be split this
  way. They would need duplicate spokes. The example requires a point
  strictly between the endpoints on their segment and the same signed
  grid span as insertion.
- A vertex or face lock vetoes the split. Request 1 permits a free
  edge. Request 2 explicitly permits subdivision of a labeled feature.
  Both halves inherit its label. Each side supplies its own corner value
  for the new point, keeping seams and materials separate. Call
  `split_corners(offer, side)` for each side, skipping maps with
  `ok == false`. The returned `parent` and `child` triples select from
  that side's three original corners plus the new sample at index
  `SPLIT_SAMPLE`. Read the old face before overwriting it.
- Clear the live vertex claims to `INVALID`. Eligible requests bid
  with their slots on all three or four vertices. The lowest slot wins
  each vertex. Only edges winning every vertex proceed
  to ordered reservation. This conservative round can leave room unused.
  A conflict may be retried against the next snapshot.
- Initialize all new rows before committing rewrites. The [library](shaders/workgroup/split.wesl)
  repairs the incident seeds, including when the only face runs the
  edge in reverse. Publish once per mesh. After success, read decisions
  at `edit_base + edge_id` for `edge_id < result.original_edges`. Read
  provenance on the parent only for `DONE` edges. With stored endpoints
  `a → b`, the original ID now means `a → n` and the new ID means
  `n → b`, including for a reverse-facing boundary. Recompute derived
  values such as length on both halves even though the label survives.
  `OTHER_ROUND`, `CONFLICT` and `NO_ROOM` require different follow-up.
  Resolve `BAD_POINT`, `LOCKED` and `BAD_SITE` before requesting again.

See the [split tests](examples/support/split_tests.rs) for reverse
boundary storage, a closed tetrahedron, all nine pairs of triangle
rotations, conflict retries and deterministic capacity cuts.

### Identify the limiting split resource

For a custom growing edit, call `growth_bindings` from
[`mopmesh::workgroup::growth`](shaders/workgroup/growth.wesl) with a
checked descriptor, the total bound row counts as `GrowthRows` and the
mesh's own record budget. Use the minimum length per kind. Count whole
face rows for corner arrays. Pass `INVALID` for an unconstrained resource.

If `short_live` is nonzero, refuse before reading any attributes. Otherwise
pass the returned `room` to `reserve_growth`. This permits short **spare**
ranges only for algorithms that check each admission and never touch the
remaining spare rows. A full-capacity binding adds no further limit.

`GrowthPlan.limited_by` is zero on failure or full admission. On partial
or zero admission with eligible work, it identifies every resource that
blocks the next complete edit. Several bits can be set.

| Resource | Vertex | Edge | Face |
|---|---|---|---|
| Topology capacity | `GROWTH_VERTEX_CAPACITY` (1) | `GROWTH_EDGE_CAPACITY` (2) | `GROWTH_FACE_CAPACITY` (4) |
| Application array | `GROWTH_VERTEX_VALUES` (8) | `GROWTH_EDGE_VALUES` (16) | `GROWTH_FACE_VALUES` (32) |

`GROWTH_RECORDS` (64) covers a separate per-edit record budget.
Check limits again after each growth. Further winners can require more room.

In the split example, consume decisions only when `result.ok == 1`. A
successful plan can have `NO_ROOM` edges. When `ok == 0`, `refusal`
distinguishes layout or order storage (1), failed validation (2), missing
live attributes (3), scan scratch exhaustion (4) and an unusable previous
result on retry (5). For refusal 3,
`result.short_live` names missing inputs. Growing storage cannot
recover those values. For refusal 4,
`missing` reports the scratch shortfall in words.

### Retry only splits that ran out of room

The [split example](examples/split.rs) deliberately removes the last
spare face from a two-mesh batch. In the first run the interior split
succeeds. The boundary split wins its claims but cannot initialize its
child face. Reversing the mesh order then limits the interior split.
The application checks the material and every corner against the original
winding, including the different samples on the two sides of the seam.
`run_with_retry` records both rounds and the move in one command encoder.
It chooses the larger capacities up front, so it pays for relocation even
if there are no pending edits. The GPU decides which requests may retry.

1. Record validation, `split` and validation again. The first round uses
   `growth_bindings` to keep every live face backed by a complete row.
2. [Grow the batch](#grow-a-batch-between-dispatches) with the face
   array in `prefixes`. Copy the round reports and the decision words
   together into fresh storage. Copying one word per old edge slot
   covers every original edge without reading the current counts.
3. Rebind, validate and run `retry`. It checks the previous result,
   published revision and edge counts, then rechecks each `NO_ROOM`
   request against the new snapshot. It clears the other decisions for
   this round. Conflicts stay pending for a separate policy decision.
   Only a round that admits an edit advances the mesh revision.

Use the immediately preceding reports and decisions from the **same**
batch. Keep the request rows, boundary mode, ordering policy and topology unchanged
across the move. A revision cannot detect overwritten scratch or changes
to application data. A refused retry replaces the previous result in
the new allocation. Correct its cause and begin a fresh `split` round.
Preserve each round's results if you need to know
which parent produced each new row. [Tests](examples/support/split_tests.rs)
compare all live topology and attribute rows against a single fully
sized attempt, including after partial admission.

### Recompute only changed faces

The [dirty list](shaders/workgroup/dirty.wesl) holds each local face ID at
most once, regardless of how many of its corners changed. It uses a
Nibe atomic bitset and one list slot per face. Appending is unordered.
Use the face ID for addressing and decisions that affect future edits.

1. Allocate `dirty_face_words(face_capacity)` atomic words per mesh.
   Call `dirty_faces(&words, base, face_capacity)` to check the range.
   Use distinct ranges, with one workgroup owning each list.
   Call `dirty_reset` collectively before first use.
2. Call `mark_face` independently on edited and new faces. For changes to
   vertex positions use `mark_vertex_faces` with stable topology. This
   walks just that vertex's fan. Multiple producers may overlap.
3. After all producers finish, call `dirty_count` collectively. Consume
   the prefix using `dirty_face_at` and the current live face count. Do
   not mark while reading it. An idempotent consumer can retry the same
   prefix. After the last reader call `dirty_clear` collectively. This
   clears only touched membership bits.
4. Combine errors across lanes before branching. On a failed mark or an
   invalid count or item, reset and rebuild the cache. Decide when to
   discard stale geometry independently of the topology revision. If
   capacity changes, drain or rebuild the list, or reserve its eventual
   maximum size up front.

The [workgroup tests](tests/niffer/flat_dirty.test.wesl) compare changed
triangle heights to a full recomputation over overlapping vertex fans,
including a boundary and an isolated vertex.

### Grow a batch between dispatches

With `workgroup-gpu`, a caller can reserve more capacity for specific meshes
without reading counts back. Growth is explicit. It allocates new backing
buffers on the host and copies the live batch on the GPU.

1. Call `gpu.layout().grow_to(&capacities)` with one absolute
   `Counts` per mesh. Include all old capacity, even if it was spare at
   upload. Use the returned sizes to allocate new application arrays.
2. Pass `gpu.prepare_growth(&capacities, &copies)` one
   `AttributeCopy` per array to keep. Each copy needs a whole storage
   source with `COPY_SRC` and a distinct whole storage destination with
   `COPY_DST`. Use a positive four-byte-aligned row size and at least one
   complete row in each buffer, even for empty meshes. For corner UVs
   stored as three `vec2f` per face use 24 bytes per face. Pack each
   array by one element kind. Mixed-domain arrays need a custom transfer.
3. After recording the old writers, call `growth.encode(encoder)`.
   Use the returned `GpuBatch` and new attribute arrays to bind subsequent
   passes. Submit them in order. Keep both sets of buffers alive through
   their GPU use and budget for both allocations.

Counts, revisions and local IDs survive the move. Prepared passes, scratch
and cached absolute row indices belong to the old allocation. Imported
padding can disappear. By default every old capacity row is copied. Initialize new
rows before publishing them. The CPU descriptors still show counts and
revisions at initial upload. See the [API](src/workgroup/gpu/growth.rs) and
[one-submission test](tests/flat_gpu.rs).

If an array ends in spare capacity, use
`gpu.prepare_growth_with_prefixes(&capacities, &full, &prefixes)`.
Keep ordinary copies in `full`. For arrays in `prefixes`, growth copies
each complete row backed by the old buffer, skipping gaps and ignoring
trailing words that do not complete a row. Both buffer sizes must be
multiples of four bytes. Every destination still needs full capacity.
Bind whole buffers starting at byte zero.

**Check live coverage first.** Preflight requires one complete source row
and coverage of the live rows at upload. GPU-built meshes start with zero
host counts. Growth keeps the same snapshot. Only the GPU knows which rows
became live later. Use this path when all writers have honored the bound
lengths, for example through [`growth_bindings`](#identify-the-limiting-split-resource).
Repair missing live values before growing. A longer array cannot recover
them. Initialize previously unbacked spare rows before making them live.

### WESL calling conventions

Use `mopmesh::workgroup` for functions that compose inside a shader and
`mopmesh::kernels` for ready-made entry points. New whole-mesh operations
use a verb and `_mesh`. Pass storage pointers explicitly and put the
unchanged entry-point `ctx` last when required. Mesh indices identify
descriptors. Vertex, edge and face IDs are local to that mesh.

| Kind | Who calls it | Storage and synchronization |
|---|---|---|
| Local query such as `vertex_fan_next` | Any lane | Stable input, no barrier or shared scratch |
| Local write such as `flip_apply_one` | The lane assigned the selected quad | Disjoint writes, no barrier inside the call |
| Collective such as `summarize_mesh` or `flip_select` | Every lane in uniform control flow and the same order | Shared scratch or state as specified by the operation. Include lanes with no rows |

**Traversal.** Start a [vertex fan](shaders/workgroup/query.wesl) with
`vertex_fan_begin`. Call `vertex_fan_next` before consuming the first
edge. Consume a step only while `VERTEX_FAN_WALKING`. Check `face` before
indexing face data. The last edge of an open fan has `face == INVALID`.
Only `VERTEX_FAN_DONE` confirms completion. Handle `VERTEX_FAN_LIMIT` and `VERTEX_FAN_BROKEN`
separately and discard partial aggregates.

**Reduction.** Keep the descriptor and rows stable during a [summary](#summarize-a-mesh-in-wesl).
The collective synchronizes its workgroup scratch. To order other lanes'
writes to the mesh in the same dispatch, call `storageBarrier()` after
earlier writes and before any later overwrite. Scratch can be reused
after return. A recorded shortfall persists for the workgroup's lifetime.
Storage reads affect [WGSL uniformity analysis](https://www.w3.org/TR/WGSL/#uniformity)
even if every lane gets the same result. Before branching around further
collectives, use a uniform decision such as Nibe's `broadcast_u32` from
lane zero. The [shader tests](tests/niffer/flat_summary.test.wesl) exercise
that branch and reuse the entire scratch allocation.

**Flip.** Import [`mopmesh::workgroup::flip`](shaders/workgroup/flip.wesl)
for one pass with your own rule and attribute transfer. Give one group
exclusive write access to each edited mesh. Validate the layout and
topology first. For vertex and edge capacities V and E reserve
`V + ceil(V / 32)` atomic claim words, `16 + 6 * E` edit words and one
workgroup `FlipState`. The pass uses no Nibe reduction scratch. Check
attribute lengths, strides and disjointness separately. Order earlier
storage writes with `storageBarrier()`.

1. Call `flip_begin` to check the descriptor and scratch ranges, or
   `flip_begin_at` to also require an expected topology revision. Keep the
   returned batch unchanged. Visit each edge below `batch.desc.edge_count`
   once. Get a `flip_offer` and record a `flip_request`, even for a negative
   decision.
2. Call `flip_select`. It returns a candidate count after four rounds at
   most, with a fixed hash seed and full fan walks. Distribute the indices
   across lanes. Only a successful `flip_selected` authorizes a write.
   Snapshot the old attribute sources, call `flip_apply_one` exactly once
   per winner and transfer the values. Read only that quad's rows during
   transfer. Defer fan walks until after publication because another lane
   can change a neighboring face. The [UV example](examples/shaders/workgroup.wesl)
   checks both endpoints and gathers all six corners before writing.
3. Call `flip_end` to synchronize the transfers and publish a changed
   revision once. Every lane gets the same seven-word `FlipReport`.
   The mesh and scratch are ready for reuse by this workgroup. Use a
   later ordered dispatch for another workgroup.

All lanes call all three phases, including on refusal when both loops
are empty. Store a fresh report per dispatched mesh independently of
the descriptor. Decode with Rust's `workgroup::FlipReport::from_bytes`.

| WESL status | Rust outcome | Meaning |
|---|---|---|
| `FLIP_COMMITTED` | `Committed` | Each request flipped, conflicted with a winner, remained `undecided` or would have duplicated an existing edge (`joined`) |
| `FLIP_REFUSED_LAYOUT` | `RefusedLayout` | Bad descriptor or scratch range. No changes |
| `FLIP_STALE` | `Stale` | The expected revision no longer matches. No changes |

Rebuild offers after changes. **Stop if no edges flipped.** With the
same topology and offers, the same requests will remain undecided. On a
[tetrahedron](tests/niffer/flat_flip.test.wesl), four rounds reject four
duplicate edges and leave two requests undecided. Use `flip_select_with`
in place of `flip_select` to supply a round limit and hash seed before
the state and context arguments. Six rounds resolve all six requests in
this case. A limit of zero leaves every request undecided. Changing the seed
alone cannot guarantee progress.

For custom ranks, budgets or publication across multiple passes, use
[`workgroup::batch`](shaders/workgroup/batch.wesl) and
[`workgroup::select`](shaders/workgroup/select.wesl). These lower-level
functions require explicit descriptor checks, `flip_applied` after
individual writes, `flip_end` and caller-managed revision publication.
Keep the two calling sequences separate.

### Workgroup shaders

- [Validate topology](shaders/workgroup/validate.wesl) before editing meshes
  from another producer. Check the layout on the host first, including
  disjoint scratch ranges and the lengths and strides of caller arrays.
  The [read-only kernel](shaders/kernels/validate.wesl) takes one
  atomic claim word per live vertex at `claim_base` and writes one
  22-word report per workgroup. Only `VALIDATION_OK` allows editing.
  This checks connectivity. Geometric checks belong to the caller.
- [Test and commit edge contractions](docs/collapse.md) on a validated
  simplicial surface. For [multiple winners](examples/shaders/coarsen.wesl)
  choose a direction and a priority per edge. Check placement, seams and locks
  separately. [Handle tables](shaders/workgroup/retire.wesl) distinguish
  a retired ID from its later reuse.
- [Summarize a mesh](#summarize-a-mesh-in-wesl) from an application shader.
  The read-only example uses `mesh_read_only`. A [read-write application](examples/shaders/workgroup.wesl)
  can call the same operation between edits.
- [Flip edges with your own rule](tests/shaders/flat_consumer.wesl) uses
  the default read-write mode and transfers corner attributes. A flip
  needs three storage buffers for topology and edit scratch, plus the
  caller's data.

Import `workgroup::context` for lane configuration and `nibe_gpu::collectives`
for operations across lanes. For Rust pipeline setup, add `workgroup = "0.1"`
and use `workgroup::config::WorkgroupConfig::linear(lanes)` with
`pipeline_constants(&wesl::mangler::EscapeMangler)`. Keep workgroup
zero-initialization enabled for reductions. The [consumer test](tests/nibe_package.rs)
checks normal operation and scratch exhaustion.

## Development and references

Run the [verification suites](tools/check.py) from this checkout with
Python 3.9 or later. Supply one or more suite names in the desired order.

```sh
python3 tools/check.py rust shaders
python3 tools/check.py gpu
```

| Suite | Checks |
|---|---|
| `rust` | Formatting, debug library tests and the four Cargo feature sets in release mode, including Clippy, rustdoc, doctests and tests without a GPU |
| `shaders` | Niffer compilation and independent Tint validation of fresh exports for the packaged kernels, workgroup examples and shader tests |
| `gpu` | The native summary example, release tests including the ignored GPU cases, then Niffer execution |

The shader suite requires Niffer and the Tint CLI on `PATH`. The GPU
suite requires Niffer and a working adapter. Report the adapter and
backend printed by the example and by Niffer with each run. A
[fallback adapter](https://www.w3.org/TR/webgpu/#fallback-adapter)
can be selected by default. Software runs are useful correctness checks
and do not provide performance measurements on a second physical GPU.
Benchmarks and simulations have separate commands. The driver uses
[exact test names](https://doc.rust-lang.org/rustc/tests/index.html#filtering-tests)
to avoid excluding other cases with similar names. It compares the full
and filtered lists, so a missing or ambiguous benchmark name fails the check.

The [workgroup test harness](docs/workgroup_next.md#independent-workgroup-tests)
is available with the default features. The Rust suite checks that enabling
the patch runtime preserves the same workgroup cases. The shader suite
exports them without `patch-gpu`. Use `--all-features` to run comparisons
between both runtimes.

Check the documented API from four temporary, independent Cargo projects.
Run the first command with Python 3.9 or later, Git and Rust. The second
requires a GPU and the Tint command line validator.

```sh
python3 tools/check_consumer.py
python3 tools/check_consumer.py --gpu --require-tint
```

The [consumer check](tools/check_consumer.py) stages tracked sources in
Cargo's package file list. It reports the Git revision and any local
edits included in the build. It runs the README's CPU and shader examples,
links the standalone shader modules and compiles the Rust recording
snippets and programs. With `--gpu` it runs the summary and legalization
programs and checks their results.
The mixed project runs the shader-only project's WGSL against the Rust
operations. It also runs the [custom UV edit](examples/workgroup.rs) and
[split retry](examples/split.rs) with their own WESL sources.
The [borrowed storage check](tools/consumers/storage.rs) reuses the same
bindings for validation, legalization, summary and face queries. A bad
live count must produce fresh refusals for that mesh. After repair the
same passes must work again with neighboring meshes and padding intact.
The fourth project builds the [patch-only query](docs/patch_runtime.md#patch-only-rust-setup)
with the workgroup runtime disabled. Each project resolves its own
lockfile. Cargo metadata checks the source path
and exact features on this host, including build dependencies. Use
`CARGO_NET_OFFLINE=true` with a populated Cargo cache. This checks source
consumption. [Cargo packaging](https://doc.rust-lang.org/cargo/commands/cargo-package.html)
rewrites the manifest and needs a separate release check once the wgpu
Git dependency can be removed.

For a shorter hardware-independent check with Cargo alone, run

```sh
cargo test --locked --all-features --all-targets
cargo test --locked --all-features --doc
```

The GPU suite runs in release mode. A debug build makes the
[migration tests](ROADMAP.md#the-slow-cavity-migration-test) impractically slow.

Shader tests live in `tests/niffer/`. Install [Niffer](https://github.com/phayes/niffer)
from its checkout with `cargo install --path .`. Clone [Nibe](https://github.com/phayes/nibe)
and [workgroup](https://github.com/phayes/workgroup) alongside MOPMesh as
`../nibe` and `../workgroup`. Niffer reads those paths from [`wesl.toml`](wesl.toml)
and uses each checkout's shader root. Cargo builds still use the versions
in `Cargo.lock`, which can differ from local sources.

Each `test_*` function in a `*.test.wesl` file states its expected return value
with `@expects(...)`. [`niffer.toml`](niffer.toml) holds the test settings.
Use Niffer for shader behavior and Rust for host API checks such as
buffer binding and asynchronous readback.

```sh
niffer check   # compile the WESL tests without a GPU
niffer test    # run them on the GPU
```

See the [roadmap](ROADMAP.md) for priorities, the [technical design](MOPMesh_Technical_Design.md)
for architecture, the [refactor plan](docs/refactor_plan.md) for phase details
and the [benchmark notes](docs/approximate_benchmark.md) for timing methodology.

The [patch runtime](docs/patch_runtime.md) follows [RXMesh](https://github.com/owensgroup/RXMesh)'s patch/ribbon architecture and uses Alum as a
best-effort CPU reference in tests; results may differ from Alum's where our
operations do. [Reference setup](prior_art/REFERENCES.md) records upstream
sources and revisions. MOPMesh is licensed under [BSD-2-Clause](LICENSE);
upstream notices are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
