## NOTE: PRIVATE EXPLORATION PROJECT - NOT READY FOR EXTERNAL USE. 

# MOPMesh

MOPMesh is a WESL library for GPU triangle-mesh processing. It is a wesl / rust port of [RXMesh](https://github.com/owensgroup/RXMesh).

Import topology,
geometry, and parallel helpers into your own compute shaders to traverse
neighborhoods, calculate mesh properties, and flip edges. You choose the
application buffers, entry points, and output.

The accompanying Rust/wgpu runtime builds and uploads meshes, prepares
connectivity buffers, and provides ready-made queries. The WESL package
includes [optional workgroup kernels](shaders/kernels/). The patch runtime
keeps its entry points in [`runtime_shaders/`](runtime_shaders/).

**The workgroup tier is in development.** [One workgroup per mesh](#one-workgroup-per-mesh)
supports packing and validation in Rust and flips, traversal, reductions
and growth in WESL. The existing patch API remains available.
The [refactor plan](docs/refactor_plan.md)
describes how the future device tier will use the same flat layout across
many workgroups.

MOPMesh is experimental: public APIs and buffer layouts may change. It supports
oriented manifold triangle meshes, including boundaries and disconnected
components. The workgroup tier supports flips, interior face insertion and
interior or boundary edge splits.

## Start with a shader

You can use MOPMesh in two ways:

- **Read connectivity buffers.** Bind edge records or adjacency rows and compose
  value-based helpers with your own data. This is the easiest starting point.
- **Traverse patches inside your kernel.** Bind the mesh arena and masks, then
  use workgroup-local queries to find neighbors and edge diamonds without
  materializing global adjacency buffers.

For example, this complete shader computes a weighted boundary length and an
incident-face count for each edge:

```wesl
import mopmesh::topology::edge::{EdgeRecord, is_boundary_edge, edge_face_count};
import mopmesh::geometry::edge::edge_length;

@group(0) @binding(0) var<storage, read> edges: array<EdgeRecord>;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<vec2<f32>>;

@compute @workgroup_size(64)
fn weighted_boundary(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&weights)) { return; }
    let edge = edges[id.x];
    var contribution = 0.0;
    if (is_boundary_edge(edge.faces)) {
        contribution = weights[id.x] * edge_length(
            positions[edge.vertices.x].xyz, positions[edge.vertices.y].xyz);
    }
    output[id.x] = vec2(contribution, f32(edge_face_count(edge.faces)));
}
```

Bind one `EdgeRecord`, weight, and output element per mesh edge, and one
`vec4<f32>` position per mesh vertex (`w` is unused). An `EdgeRecord` contains
`vertices: vec2<u32>` and `faces: vec2<u32>`: mesh-wide IDs, with `0xffffffff`
for a missing boundary face. Dispatch `ceil(edge_count / 64)` workgroups;
skip the dispatch for an empty mesh.

The Rust runtime's `EdgeQuery` produces the edge buffer. Your shader can consume
it in the same command submission, with no CPU readback between the query and
your operator. The complete [shader](examples/shaders/weighted_boundary.wesl),
[host integration](examples/support/boundary.rs), and
[runnable example](examples/weighted_boundary.rs) are included:

```sh
cargo run --example weighted_boundary
```

This runs on a two-triangle unit square and reports five edges, four boundary
edges, and a weighted boundary length of four with unit weights. It requires a
GPU adapter.

## Import and compile WESL

Imports use the `mopmesh` package name:

```wesl
import mopmesh::geometry::triangle::{triangle_area, triangle_normal};
import mopmesh::topology::csr::{CsrRow, row_from_count, row_length};
import mopmesh::parallel::scan::exclusive_scan_64;
```

Most helpers take values and declare no resource bindings or entry points.
You can use them with your own buffer layouts. The patch readers and flip-pass
helpers also provide an opt-in binding layout, described below.

Cargo resolves [Nibe](https://github.com/phayes/nibe) 0.2 and
[workgroup](https://github.com/phayes/workgroup) 0.1 from crates.io.
A Rust consumer can link all three shader packages with these dependencies.

```toml
[dependencies]
mopmesh = { path = "../mopmesh" }
wesl = "0.6.0"
```

Save the first shader as `my_shaders/weighted_boundary.wesl`. Register the
packages together so that direct imports and imports through MOPMesh share
the same workgroup configuration and scratch memory.

```rust
let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
for package in mopmesh::shader_packages() {
    resolver.add_package(package);
}
let wgsl = wesl::Compiler::default()
    .with_resolver(resolver)
    .compile_module(&"package::weighted_boundary".parse().unwrap())?
    .to_string();
```

Pass the resulting string to your GPU API's shader-module creation function.
[`examples/support/boundary.rs`](examples/support/boundary.rs) shows the wgpu
pipeline, bindings, and dispatch. The package and example shaders are linked
and validated as WGSL by [`tests/wesl_package.rs`](tests/wesl_package.rs).

## One workgroup per mesh

The [flat modules](shaders/flat/) operate on a packed batch of independent
meshes. Each workgroup owns one mesh. Lanes process successive stripes of
its elements, so a mesh can have more elements than lanes. The caller owns
the bindings and supplies positions and other attributes separately.
The [layout](shaders/flat/layout.wesl) is at version 2.

The experimental [Rust API](src/flat.rs) builds a packed topology from
vertex counts and local triangle indices. Two meshes can use the same
indices and have different attributes. Plan first to inspect storage
requirements, or call `Batch::build(&meshes)` to pack immediately.

```rust
use mopmesh::ElementKind;
use mopmesh::flat::{AttributeBinding, BatchPlan, Counts, MeshInput};

let triangles = [[0, 1, 2]];
let meshes = [
    MeshInput::new(3, &triangles).with_spare(Counts { vertices: 1, edges: 3, faces: 2 }),
    MeshInput::new(4, &triangles), // one isolated vertex
];
let plan = BatchPlan::new(&meshes)?;
let sizes = plan.layout().sizes();
let second = plan.layout().meshes()[1];
assert_eq!(second.vertex_base, 4);
let corners = sizes.rows.faces.checked_mul(3).expect("corner count fits");
plan.layout().check_attributes(&[
    AttributeBinding { kind: ElementKind::Face, len: corners, stride: 3 },
])?;
let batch = plan.pack()?;
assert_eq!(batch.words().len(), sizes.mesh_words as usize);
```

Upload `batch.words()` as a storage array of `u32`. Scratch lengths are
also in words. For application arrays, supply the actual bound length in
shader elements and the number of entries per vertex, edge or face.
Capacities include spare rows. Descriptors describe the initial upload.
After GPU edits use the device's current topology, counts and revisions.

Use `Batch::from_words` to validate and adopt an existing buffer.
`check_layout` and `validate_packed` also work on borrowed data with
explicit claim and edit buffer lengths. See [consumer tests](tests/flat_batch.rs).

### Upload and validate with wgpu

Enable `flat-gpu` to record validation on the application's device.
Use `GpuBatch::check_limits(plan.layout(), &device.limits())` before
packing when the input size is uncertain. After packing, a typical
sequence is

```rust
use mopmesh::flat::gpu::{GpuBatch, Validator};

let buffers = GpuBatch::upload(&device, &batch)?;
let validator = Validator::new(&device, 128)?; // reuse per device
let check = validator.for_batch(&buffers)?;   // reuse per batch
check.encode(&mut encoder);
// Bind check.reports() in your next pass and require VALIDATION_OK.
```

Reuse the pipeline and bindings. Recording allocates no GPU buffers,
submits no work and performs no readback. The caller controls the queue.
Validation and edits may reuse the claims in successive passes. Avoid
concurrent writers. Every validation replaces all report slots. Consume
or copy each result before reusing the pass. For readback, decode each
slot with `mopmesh::flat::ValidationReport::from_words`.

To use your own storage, call `BatchLayout::from_words` to check disjoint
ranges and `validator.prepare(&layout, &mesh, &claims)` to bind whole
buffers. The topology rows can be untrusted. Keep the validated header,
offsets, bases and capacities fixed. Validate the layout again if a
producer can change them. The shader cannot check overlap between meshes.
See the [GPU integration tests](tests/flat_gpu.rs).

### Record a live summary

```rust
use mopmesh::flat::gpu::Summarizer;

let summarize = Summarizer::new(&device, 128)?;
let pass = summarize.for_batch(&buffers)?;
pass.encode(&mut encoder);
let results = pass.reports();
```

Use the summary on a validated mesh. One workgroup per mesh reads the
current counts and revision. It counts isolated vertices and boundary
edges with Nibe's workgroup reduction. For CPU readback, decode each
eight-word slot using `mopmesh::flat::SummaryReport::from_words`.
`Ready(summary)` includes the total live vertices in `summary.counts`.
`summary.euler_characteristic()` excludes isolated vertices.

Both operations have `prepare_into` variants for caller-owned result
buffers. Use distinct whole storage buffers with one slot per mesh
(one dummy slot for an empty batch). The pass writes the first
`pass.len()` slots. Copy only `pass.output_bytes()` after execution.
An empty dispatch and a larger buffer's tail retain their old contents.
Add `COPY_SRC` if you need to copy results. Use separate buffers or
record a copy between dispatches to preserve both snapshots.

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
| `mopmesh::kernels::validate` | `validate` | mesh (read), claims, reports | 20 |
| `mopmesh::kernels::summary` | `summarize` | mesh (read), reports | 8 |

Use one workgroup per mesh along X and supply pipeline constants from
`WorkgroupConfig::linear(lanes)` with WESL's `EscapeMangler`. Summary
needs at least two ordinary scratch words per lane and zero-initialized
workgroup memory. With `flat-gpu`, `Validator::WGSL` and `Summarizer::WGSL`
also expose the linked sources. The binding-free functions remain in
`mopmesh::flat` for custom kernels.

### Try a complete workgroup pipeline

```sh
cargo run --release --no-default-features --features flat-gpu --example workgroup
cargo test --release --no-default-features --features flat-gpu --example workgroup -- --ignored
```

The [host](examples/workgroup.rs) uploads two quads with separate positions
and corner UVs. The [application shader](examples/shaders/workgroup.wesl)
asks for Delaunay flips on a projected integer grid. The second
quad has a texture seam across its diagonal, so it keeps that edge.
The application records the following operations in one command encoder.

1. Validate topology and summarize each input. Skip the edit if validation
   fails or the reduction runs out of scratch.
2. Select and apply flips. Transfer the UVs and advance the mesh revision
   once if any flip committed.
3. Recheck connectivity, write a second summary, and check both summaries
   against the current revision on the GPU.

There is one submission and one final readback. Both quads still have
five edges. The old summary of the first mesh is stale. The second mesh
and its corner values are unchanged. The example also checks the output
with the CPU validator. It uses small, exactly representable coordinates
and exact UV equality. Choose predicates and a seam policy for your data.

The caller owns revision publication. After all storage updates synchronize,
one lane can call `set_mesh_revision` on a checked descriptor. Invalidate
cached versions before a revision wraps. A cache of geometry also needs
to track changes to positions independently of connectivity.

### Projected geometry

`mopmesh::flat::grid::delaunay_grid(a, b, c, d)` tests the current
diagonal `a-b` of triangles `a-b-c` and `b-a-d`. Pass projected `vec2i`
coordinates in either consistent winding. Elevation is independent. Use
one grid for the mesh and keep each axis span at most 2³¹ − 1. The
[Nibe predicates](shaders/flat/grid.wesl) are exact on that grid.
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
cargo run --release --no-default-features --features flat-gpu --example heightfield
cargo test --release --no-default-features --features flat-gpu --example heightfield -- --include-ignored
```

The [heightfield example](examples/heightfield.rs) recovers a breakline,
legalizes free diagonals and repeatedly inserts the sample with the
largest vertical error. It splits an edge when the sample lies on it.
Three tiles refine independently in one submission. An indirect dispatch
list skips completed tiles. Two tiles run out of room and resume after
a GPU copy into larger allocations. The example retains those meshes
and builds a finer level inside the coarse triangles. It preserves the
old edges as projected chains and inherits per-face materials. A combined
readback checks both levels and their individual stopping states.

The [shader](examples/shaders/heightfield.wesl) only reevaluates changed
triangles. [Tests](examples/support/heightfield_tests.rs) check each step
against a CPU rebuild and compare full and incremental GPU scans. The
error guarantee applies at the supplied samples. See the
[algorithm, limitations and measurements](docs/heightfield.md).

### Measure vertical error

[Heightfield helpers](shaders/flat/height.wesl) take three `vec3i`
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
cargo run --release --no-default-features --features flat-gpu --example recover
cargo test --release --no-default-features --features flat-gpu --example recover -- --ignored
```

The [recovery example](examples/recover.rs) inserts a missing segment
between existing vertices of a planar triangulation. A neighboring mesh
has a locked crossing and stays untouched. The [workgroup routine](shaders/flat/segment.wesl)
allows a bounded number of flips per dispatch, including intermediate
diagonals that still cross the target. A partial result can resume in the
same encoder. It preserves nonzero edge labels. Legalize other edges
separately. See the [requirements, statuses and termination proof](docs/segment_recovery.md).

### Attributes and protected edits

The [flip policy helpers](shaders/flat/policy.wesl) take values and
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
The [workgroup example](examples/shaders/workgroup.wesl) uses the last
of eight storage bindings for three lock columns indexed independently
by vertex, edge and face rows.

For edits that add elements, [ordered reservation](shaders/flat/growth.wesl)
assigns new rows in stable key order. It checks topology and application
room before the caller changes any existing rows. See the [reservation
contract](docs/workgroup_next.md#4-grow-by-one-fixed-cost-operation).

### Insert points in faces

```sh
cargo run --release --no-default-features --features flat-gpu --example insert
cargo test --release --no-default-features --features flat-gpu --example insert -- --include-ignored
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
placement test for another domain. The [topology operations](shaders/flat/insert.wesl)
do not read positions or impose an attribute format.

**Transaction.** Start with verified topology and a fixed descriptor.
A request is keyed by its original face ID. This host rejects duplicate
keys. Locks on the face or any corner prevent insertion. Old edges retain
their endpoints and locks. Eligible faces get ranks in increasing ID
order, limited by topology, application room and available provenance.
Read decisions only when `result.ok` is 1. Then the rank or `INVALID`
for each original face starts at `edit_base`. The decisions start at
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
cargo run --release --no-default-features --features flat-gpu --example split
cargo test --release --no-default-features --features flat-gpu --example split -- --ignored
```

The [host](examples/split.rs) supplies one point per requested edge.
The [shader](examples/shaders/split.wesl) runs one round per mesh.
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
  for the new point, keeping seams and materials separate.
- Clear the live vertex claims to `INVALID`. Eligible requests bid
  with their original edge IDs on all three or four vertices. The
  lowest ID wins each vertex. Only edges winning every vertex proceed
  to ordered reservation. This conservative round can leave room unused.
  A conflict may be retried against the next snapshot.
- Initialize all new rows before committing rewrites. The [library](shaders/flat/split.wesl)
  repairs the incident seeds, including when the only face runs the
  edge in reverse. Publish once per mesh. After success, read decisions
  at `edit_base + result.original_edges` by original edge ID. Read
  provenance on the parent only for `DONE` edges. The original edge
  keeps the first endpoint and the new edge keeps the second.
  `OTHER_ROUND`, `CONFLICT` and `NO_ROOM` require different follow-up.
  Resolve `BAD_POINT`, `LOCKED` and `BAD_SITE` before requesting again.

See the [split tests](examples/support/split_tests.rs) for reverse
boundary storage, a closed tetrahedron, all nine pairs of triangle
rotations, conflict retries and deterministic capacity cuts.

### Recompute only changed faces

The [dirty list](shaders/flat/dirty.wesl) holds each local face ID at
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

With `flat-gpu`, a caller can reserve more capacity for specific meshes
without reading counts back. Growth is explicit. It allocates new backing
buffers on the host and copies the live batch on the GPU.

1. Call `gpu.layout().grow_to(&capacities)` with one absolute
   `Counts` per mesh. Include all old capacity, even if it was spare at
   upload. Use the returned sizes to allocate new application arrays.
2. Pass `gpu.prepare_growth(device, &capacities, &copies)` one
   `AttributeCopy` per array to keep. Each copy needs a whole storage
   source with `COPY_SRC` and a distinct whole storage destination with
   `COPY_DST`. Use a positive four-byte-aligned row size. For corner UVs
   stored as three `vec2f` per face use 24 bytes per face. Pack each
   array by one element kind. Mixed-domain arrays need a custom transfer.
3. After recording the old writers, call `growth.encode(encoder)`.
   Use the returned `GpuBatch` and new attribute arrays to bind subsequent
   passes. Submit them in order. Keep both sets of buffers alive through
   their GPU use and budget for both allocations.

Counts, revisions and local IDs survive the move. Prepared passes, scratch
and cached absolute row indices belong to the old allocation. Imported
padding can disappear. Every old capacity row is copied. Initialize new
rows before publishing them. The CPU descriptors still show counts and
revisions at initial upload. See the [API](src/flat/gpu/growth.rs) and
[one-submission test](tests/flat_gpu.rs).

### Workgroup shaders

- [Validate topology](shaders/flat/validate.wesl) before editing meshes
  from another producer. Check the layout on the host first, including
  disjoint scratch ranges and the lengths and strides of caller arrays.
  The [read-only kernel](shaders/kernels/validate.wesl) takes one
  atomic claim word per live vertex at `claim_base` and writes one
  20-word report per workgroup. Only `VALIDATION_OK` allows editing.
  This checks connectivity. Geometric checks belong to the caller.
- [Count elements](examples/shaders/flat_counts.wesl) uses two storage
  buffers. Set `compiler.options.features.set("mesh_read_only", true)`
  before linking this example. Dispatch one group per mesh along x.
  Each result holds seven `u32` words in order — descriptor accepted,
  scratch words missing, vertices with edges, isolated vertices, edges,
  faces and boundary edges. Use the counts only when the first two words
  are `1, 0`. The descriptor check assumes a validated layout and topology.
- [Flip edges with your own rule](tests/shaders/flat_consumer.wesl) uses
  the default read-write mode and transfers corner attributes. A flip
  needs three storage buffers for topology and edit scratch, plus the
  caller's data.

These kernels need a WGSL compiler supporting `unrestricted_pointer_parameters`,
such as the fork under [Rust host setup](#rust-host-setup). Nibe 0.2
links with default WESL options. The old WESL flag is unnecessary.
Import `workgroup::context` for lane configuration and `nibe_gpu::collectives`
for operations across lanes. For Rust pipeline setup, add `workgroup = "0.1"`
and use `workgroup::config::WorkgroupConfig::linear(lanes)` with
`pipeline_constants(&wesl::mangler::EscapeMangler)`. Keep workgroup
zero-initialization enabled for reductions. The [consumer test](tests/nibe_package.rs)
checks normal operation and scratch exhaustion.

## Traverse a patch inside your kernel

MOPMesh divides a mesh into patches. Each patch contains owned elements plus
copies of nearby elements, called its *ribbon*, so neighborhoods of owned
elements are complete. Process only owned elements when writing one result per
mesh element.

A **local slot** addresses an element within a patch. A **global ID** addresses
its canonical mesh-wide attribute value. Convert local slots with
`global_vertex`, `global_edge`, or `global_face` before indexing attributes.
Ribbon copies share the same global IDs as their owners.

The following kernel counts each vertex's neighbors using workgroup-local
traversal:

```wesl
import mopmesh::topology::patch::{VERTEX, PATCH_LANES};
import mopmesh::topology::patch_arena::{
    patch_count, patch_record, slot_active, slot_owned, global_vertex,
};
import mopmesh::topology::patch_queries::{
    patch_slot_end, stage_vertex_neighbors, vv_begin, vv_valid, vv_next,
};
import mopmesh::parallel::grid::flat_group;

@group(0) @binding(0) var<storage, read_write> degree: array<u32>;

@compute @workgroup_size(PATCH_LANES)
fn vertex_degree(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let p = flat_group(group, groups);
    if (p >= patch_count()) { return; }
    let r = patch_record(p);
    let vertices = patch_slot_end(lane, r, VERTEX);
    var first = 0u;
    while (first < vertices) {
        let end = stage_vertex_neighbors(lane, r, first);
        for (var v = first + lane; v < end; v += PATCH_LANES) {
            if (!slot_active(r, VERTEX, v) || !slot_owned(r, VERTEX, v)) { continue; }
            var count = 0u;
            for (var it = vv_begin(r, first, v); vv_valid(it); it = vv_next(r, it)) {
                count++;
            }
            degree[global_vertex(r, v)] = count;
        }
        first = end;
    }
}
```

Bind your output at group 0, binding 0, with one `u32` per mesh vertex.
`patch_queries` imports `patch_arena`, which declares two read-only storage
bindings: the mesh's `arena()` at group 1, binding 0, and `masks()` at group 1,
binding 1. Dispatch one workgroup per patch, declared with
`@workgroup_size(PATCH_LANES)` from `topology::patch`. These readers work with
both static and editable meshes. The per-patch modules clear their own
workgroup memory, so pipelines can set `zero_initialize_workgroup_memory:
false` in `PipelineCompilationOptions` to skip wgpu's zero-fill.

Call `patch_slot_end` and `stage_vertex_neighbors` from every invocation in the
workgroup, in uniform control flow: they contain synchronization. The iterator
is valid until the next staging call. To read a neighbor's attribute, import
`vv_vertex` and use `global_vertex(r, vv_vertex(r, it))` as the attribute index.
Neighbor order is unspecified.

For edge diamonds, stage an edge chunk with
`topology::patch_edge_staging::stage_patch_edges`, then call
`topology::patch_queries::edge_diamond`. It returns two endpoints and two
opposite vertices as local slots; a missing boundary-side vertex is
`INVALID_VERTEX`. Check that sentinel before converting to a global ID.
The [local-query consumer](tests/shaders/local_query_consumer.wesl) demonstrates
both traversals in full.

If you need custom bindings, use the value-based layout helpers in
[`topology::patch`](shaders/topology/patch.wesl) and the staging primitives in
[`topology::local_query`](shaders/topology/local_query.wesl) and
[`topology::patch_staging`](shaders/topology/patch_staging.wesl).

## Flip edges with your own rule

Use `topology::flip_pass` to select edges in WESL while MOPMesh coordinates
competing edits. The [Delaunay shader](examples/shaders/delaunay.wesl) requests a
flip when the angles opposite an edge sum to more than 180 degrees:

```sh
cargo run --example delaunay_flips
```

A batch is one dispatch with one `PATCH_LANES` workgroup per patch, as in RXMesh's
cavity manager. The workgroup stages the patch's edges, offers each candidate
from `flip_candidate` to your rule, and passes your decision to
`flip_request`. Then `flip_finish` selects a maximal set of non-conflicting
flips and applies them.

Run your rule on every candidate for which `flip_has_corners(c)` is true; it
has not flipped yet. Its `corners` are mesh-wide vertex IDs `[a, b, c, d]`,
with current diagonal `a-b` and proposed diagonal `c-d`. Read them only for
such candidates. Follow the example's collective calls and synchronization
when adapting the kernel.

The dispatch flips requested edges whose four corners lie inside one patch,
selected in decreasing priority; those across patch borders report
`FLIP_NOT_INTERIOR` until the pass is finished. A flip that shares a vertex
with an already selected one reports `FLIP_LOST_CLAIM` and can be retried in
a later batch. A flip whose `c-d` edge already exists reports
`FLIP_CONNECTED` and blocks nothing. Flips inside a patch rewrite their own
edge and face slots, so they need no spare capacity.

`EdgeFlipQuery::finish_pass` then flips the requested edges across patch
borders, as RXMesh's cavity manager does: in up to eight rounds, the patches
around each flip agree on one acting patch, which takes over every face
around the flip's corners, copies the neighbors it needs, and flips the edge
inside itself; the other patches drop the copies they no longer need. Flips
inside patches win shared vertices. These flips need spare slots in the
acting patch (`EditCapacity`, default 2): one without room reports
`OutOfCapacity`, and one still waiting when the rounds end reports `Retry`.
At the default patch size of 512 a Delaunay settle completes; small patches
can run out of room.

On the host, create a `GpuEditableMesh` and an `EdgeFlipQuery`. Use your own
bindings at group 0 and `EdgeFlipQuery::pass_layout()` at group 1. For each batch,
call `begin_pass`, bind its `bind_group()`, dispatch `patch_grid()`
workgroups, then call `finish_pass` with the pass; it returns the batch's
statuses. `EdgeFlipQuery::encode` does all of this for a list of edge IDs.
Do not combine `flip_pass` with `patch_arena` in the same shader: both use group 1.
See the [host integration](examples/support/delaunay.rs).

Flips preserve global edge and face IDs. Attribute slots remain valid, but
values derived from connectivity need to be recomputed. Boundary edges,
existing replacement diagonals, and degenerate configurations are rejected
and reported per edge. Recompute query results
after edits and submit commands in recording order.

For lower-level control with your own bindings,
[`topology::flip`](shaders/topology/flip.wesl) exposes precondition and write-list
helpers. The [single-flip consumer](tests/shaders/flip_consumer.wesl) demonstrates
this path; its caller is responsible for validating and applying the complete
edit exactly once.

Each editable mesh also keeps per-patch maps from mesh-wide vertex, edge and
face IDs to the local slots that hold them (`GpuEditableMesh::maps`).
[`topology::patch_map`](shaders/topology/patch_map.wesl) binds them at group 1,
binding 7, and provides `map_find`, `map_set` and `map_erase`. A kernel that
moves an element to another slot must update its entry with `map_set`, as the
single-flip consumer does.

## More shader building blocks

- **Geometry:** [`geometry::triangle`](shaders/geometry/triangle.wesl) provides
  centroids, areas, area vectors, normals, and `normalize_or_zero`;
  [`geometry::edge`](shaders/geometry/edge.wesl) provides edge lengths.
- **Connectivity:** [`topology::face`](shaders/topology/face.wesl),
  [`topology::directed_edge`](shaders/topology/directed_edge.wesl), and
  [`topology::edge`](shaders/topology/edge.wesl) decode face vertices, edge
  orientation, and boundary information.
- **Adjacency rows:** [`topology::csr`](shaders/topology/csr.wesl) describes
  half-open row ranges for traversing connectivity buffers. The
  [neighborhood shader](examples/shaders/neighborhood.wesl) combines these with
  vertex weights and geometry helpers.
- **Parallel operations:** [`parallel::scan`](shaders/parallel/scan.wesl)
  provides `exclusive_scan_64(value, lane)`, returning an exclusive prefix and
  block total. All 64 invocations must call it uniformly with distinct
  `local_invocation_index` values; inactive lanes supply zero. Arithmetic wraps
  at `u32`. [`parallel::grid`](shaders/parallel/grid.wesl) flattens dispatch IDs.
- **Construction:** [`build/`](shaders/build/) provides exact position checks,
  edge-group validation, and Morton-code helpers.

Try the other application examples:

```sh
cargo run --example neighborhood
cargo run --example smoothing
```

The neighborhood example computes degrees, boundary-edge counts, and weighted
edge lengths. The smoothing example combines built-in smoothing and normal
queries with a [custom bending shader](examples/shaders/bending.wesl), then
reduces the results on the GPU.

## Rust host setup

The WESL package, CPU builders and report decoder are always available.
Choose the Cargo features for the part that uses wgpu.

| Features | Rust GPU API |
| --- | --- |
| Default (`patch-gpu`) | Existing `mopmesh::gpu` patch queries and edits |
| `--no-default-features` | No GPU runtime |
| `--no-default-features --features flat-gpu` | `mopmesh::flat::gpu` storage and validation |
| `--features flat-gpu` with defaults | Both runtimes |

Both runtimes re-export their wgpu version as `mopmesh::wgpu`.
The runtime uses the [`phayes/wgpu`](https://github.com/phayes/wgpu) fork of
wgpu 31, pinned by commit in `Cargo.toml`, and works with a device and queue
supplied by your application. Your application must use the same fork
commit. To build a mesh on the CPU and prepare edge connectivity:

```rust
use mopmesh::MeshBuilder;
use mopmesh::gpu::{EdgeQuery, GpuMesh};

let positions = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
let triangles = [[0, 1, 2]];
let mesh = MeshBuilder::new()
    .positions(&positions)
    .triangles(&triangles)
    .patch_size(512)
    .build()?;
let gpu_mesh = GpuMesh::upload(&device, &mesh)?;
let query = EdgeQuery::new(&device); // Cache query pipelines per device.
let mut encoder = device.create_command_encoder(&Default::default());
let edges = query.encode(&device, &mut encoder, &gpu_mesh)?;
// Bind edges.buffer() in your operator and record its dispatch here.
queue.submit([encoder.finish()]);
```

If positions and triangles already reside on the GPU, use `GpuMeshBuilder` with
`GpuMeshInput`. Positions use `[f32; 4]` and triangles use `[u32; 4]`, with the
fourth lane ignored. Building validates the input before producing a `GpuMesh`.

Typed vertex, edge, and face attributes store one value per global ID.
`GpuAttribute::from_buffer` wraps an existing GPU buffer, and
`GpuAttribute::new` uploads values. Query results remain on the GPU and expose
buffers and logical counts for downstream shaders. Use logical counts rather
than buffer sizes: empty results still have bindable placeholder storage.

Ready-made queries cover face vertices, edge connectivity, vertex/face
adjacency, centroids, normals, areas, boundary flags, reductions, and Laplacian
smoothing. Generate the Rust API reference with:

```sh
cargo doc --no-deps --open
```

Keep inputs on the same device and mesh. Built-in operations check mesh identity
for typed inputs; custom operators should compare `mesh_id()` themselves.
Connectivity-derived results from editable meshes carry a topology version and
must be refreshed after edits. If your own kernel edits an editable mesh, call
`GpuEditableMesh::mark_edited` so that older results are rejected.

## Supported inputs and limits

- Construction rejects non-finite positions, invalid indices, duplicate or
  degenerate triangles, inconsistent winding, non-manifold edges or vertices,
  and isolated vertices. Empty meshes are supported.
- Degeneracy checks reject coincident corners. Distinct collinear corners are
  accepted; geometric self-intersections are not checked.
- GPU data uses 32-bit `u32`, `i32`, and `f32` values. Geometry helpers expect
  finite, reasonably scaled inputs.
- Patch size limits owned faces, not ribbon size. High-valence vertices can
  substantially increase duplication. Full neighborhoods are guaranteed for
  owned elements; ribbon copies may have incomplete neighborhoods.
- Patch ownership and local slot order are implementation details. Handles are
  mesh-relative and must not be used with another mesh.
- The patch runtime only supports edge flips. The workgroup tier also
  supports edge splits and interior face insertion. Collapses are pending.
  Performance and portability beyond the tested Metal backend remain under
  evaluation.

## Development and references

Run the hardware-independent tests, including downstream WESL linking and WGSL
validation:

```sh
cargo test --locked --all-features --all-targets
cargo test --locked --all-features --doc
```

Include the GPU tests on a machine with a GPU adapter. Use a release build:
the suite has not finished in a debug build.

```sh
cargo test --locked --release --all-features --all-targets -- --include-ignored --skip _benchmark --skip _simulation --skip flat_export_wgsl
```

Tests of single WESL functions live in `tests/niffer/` and run with
[niffer](https://github.com/phayes/niffer), which is installed from its own
checkout with `cargo install --path .`. Use a build that supports Cargo
package lookup in `niffer.toml`. Each `test_*` function in a
`*.test.wesl` file states its expected return value with `@expects(...)`;
[`niffer.toml`](niffer.toml) holds the settings. Use these for functions that
take their buffers as arguments or use none. The tests of the Rust API, which
upload meshes and compare results with CPU models, stay in Rust.

```sh
niffer check   # compile the WESL tests; no GPU needed
```

```sh
niffer test    # run them on the GPU
```

See the [roadmap](ROADMAP.md) for implementation plans, the
[refactor plan](docs/refactor_plan.md) for where the design is heading, the
[technical design](MOPMesh_Technical_Design.md) for architecture, and the
[benchmark notes](docs/approximate_benchmark.md) for timing methodology.

MOPMesh follows RXMesh's patch/ribbon architecture and uses Alum as a
best-effort CPU reference in tests; results may differ from Alum's where our
operations do. [Reference setup](prior_art/REFERENCES.md) records upstream
sources and revisions. MOPMesh is licensed under [BSD-2-Clause](LICENSE);
upstream notices are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
