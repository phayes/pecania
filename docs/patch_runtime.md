# Patch runtime and shader guide

This is the original MOPMesh API for a mesh distributed over patches
with ribbons. Enable the `patch-gpu` feature. See [host setup](../README.md#rust-host-setup)
for the wgpu dependency. [Independent meshes](../README.md#one-workgroup-per-mesh)
use different buffers.

## Patch-only Rust setup

To use just the patch runtime from a sibling checkout, disable the default
workgroup runtime and enable `patch-gpu`.

```toml
[dependencies]
mopmesh = { path = "../mopmesh", default-features = false, features = ["patch-gpu"] }
```

An application can prepare a query once and record it against an uploaded mesh.

```rust
use mopmesh::{gpu::{FaceVertexQuery, FaceVertices, GpuError, GpuMesh}, wgpu};

pub fn record_faces(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    query: &FaceVertexQuery,
    mesh: &GpuMesh,
) -> Result<FaceVertices, GpuError> {
    query.encode(device, encoder, mesh)
}
```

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
your operator. The complete [shader](../examples/shaders/weighted_boundary.wesl),
[host integration](../examples/support/boundary.rs), and
[runnable example](../examples/weighted_boundary.rs) are included:

```sh
cargo run --features patch-gpu --example weighted_boundary
```

This runs on a two-triangle unit square and reports five edges, four boundary
edges, and a weighted boundary length of four with unit weights. It requires a
GPU adapter.

Use the [WESL setup](../README.md#import-and-compile-wesl) with the
module `package::weighted_boundary` and omit `mesh_read_only`. For
this example, copy `examples/shaders/weighted_boundary.wesl` under
`my_shaders/` or set the resolver directory to `examples/shaders`.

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
The [local-query consumer](../tests/shaders/local_query_consumer.wesl) demonstrates
both traversals in full.

If you need custom bindings, use the value-based layout helpers in
[`topology::patch`](../shaders/topology/patch.wesl) and the staging primitives in
[`topology::local_query`](../shaders/topology/local_query.wesl) and
[`topology::patch_staging`](../shaders/topology/patch_staging.wesl).

## Flip edges with your own rule

Use `topology::flip_pass` to select edges in WESL while MOPMesh coordinates
competing edits. The [Delaunay shader](../examples/shaders/delaunay.wesl) requests a
flip when the angles opposite an edge sum to more than 180 degrees:

```sh
cargo run --features patch-gpu --example delaunay_flips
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
See the [host integration](../examples/support/delaunay.rs).

Flips preserve global edge and face IDs. Attribute slots remain valid, but
values derived from connectivity need to be recomputed. Boundary edges,
existing replacement diagonals, and degenerate configurations are rejected
and reported per edge. Recompute query results
after edits and submit commands in recording order.

For lower-level control with your own bindings,
[`topology::flip`](../shaders/topology/flip.wesl) exposes precondition and write-list
helpers. The [single-flip consumer](../tests/shaders/flip_consumer.wesl) demonstrates
this path; its caller is responsible for validating and applying the complete
edit exactly once.

Each editable mesh also keeps per-patch maps from mesh-wide vertex, edge and
face IDs to the local slots that hold them (`GpuEditableMesh::maps`).
[`topology::patch_map`](../shaders/topology/patch_map.wesl) binds them at group 1,
binding 7, and provides `map_find`, `map_set` and `map_erase`. A kernel that
moves an element to another slot must update its entry with `map_set`, as the
single-flip consumer does.

## More shader building blocks

- **Geometry:** [`geometry::triangle`](../shaders/geometry/triangle.wesl) provides
  centroids, areas, area vectors, normals, and `normalize_or_zero`;
  [`geometry::edge`](../shaders/geometry/edge.wesl) provides edge lengths.
- **Connectivity:** [`topology::face`](../shaders/topology/face.wesl),
  [`topology::directed_edge`](../shaders/topology/directed_edge.wesl), and
  [`topology::edge`](../shaders/topology/edge.wesl) decode face vertices, edge
  orientation, and boundary information.
- **Adjacency rows:** [`topology::csr`](../shaders/topology/csr.wesl) describes
  half-open row ranges for traversing connectivity buffers. The
  [neighborhood shader](../examples/shaders/neighborhood.wesl) combines these with
  vertex weights and geometry helpers.
- **Parallel operations:** [`parallel::scan`](../shaders/parallel/scan.wesl)
  provides `exclusive_scan_64(value, lane)`, returning an exclusive prefix and
  block total. All 64 invocations must call it uniformly with distinct
  `local_invocation_index` values; inactive lanes supply zero. Arithmetic wraps
  at `u32`. [`parallel::grid`](../shaders/parallel/grid.wesl) flattens dispatch IDs.
- **Construction:** [`build/`](../shaders/build/) provides exact position checks,
  edge-group validation, and Morton-code helpers.

Try the other application examples:

```sh
cargo run --features patch-gpu --example neighborhood
cargo run --features patch-gpu --example smoothing
```

The neighborhood example computes degrees, boundary-edge counts, and weighted
edge lengths. The smoothing example combines built-in smoothing and normal
queries with a [custom bending shader](../examples/shaders/bending.wesl), then
reduces the results on the GPU.

## Rust host setup

To build a mesh on the CPU and prepare edge connectivity:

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
cargo doc --features patch-gpu --no-deps --open
```

Keep inputs on the same device and mesh. Built-in operations check mesh identity
for typed inputs; custom operators should compare `mesh_id()` themselves.
Connectivity-derived results from editable meshes carry a topology version and
must be refreshed after edits. If your own kernel edits an editable mesh, call
`GpuEditableMesh::mark_edited` so that older results are rejected.

## Supported inputs and limits

- Patch construction rejects non-finite positions, invalid indices, duplicate or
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
