# Designing the Rust and WESL APIs together

**Direction approved 12 December 2026.** MOPMesh is a WESL-native mesh
processing library with a first-class Rust runtime. A Rust user should be
able to solve an ordinary mesh problem without writing a shader. A WESL
user should be able to write a new algorithm without adopting our runtime,
binding numbers or application data formats.

> **All code on this page is aspirational.** The examples sketch the
> experience we want. They are not compiled examples or a commitment to
> these names, signatures, bindings or report layouts. We expect to change
> them as we implement the operations and discover what works in real
> applications. Use the [README](../README.md) for working code and the
> [roadmap](../ROADMAP.md#what-id-like-to-do-next) for the delivery order.

Start with a [summary](#1-read-a-live-summary), a [built-in edit](#2-legalize-two-projected-meshes)
or a [custom UV policy](#3-protect-a-seam-and-transfer-corner-uvs).
[Constrained smoothing](#4-smooth-a-surface-and-refresh-its-normals)
is the first working Phase 3.5 consumer. The
[conventions](#conventions-to-prove) and [consumer checks](#how-we-will-test-the-design)
explain how we will evaluate these designs.

## Three ways into the library

| I want to… | From Rust | From WESL |
|---|---|---|
| Run an operation | Build a batch, upload it and record a prepared pass | Call a whole-mesh function from my entry point or link a packaged kernel |
| Write an algorithm | Prepare buffers and pipelines, schedule passes and consume reports | Traverse connectivity, choose edits and transfer my attributes |
| Bring my own storage | Plan capacities, check existing buffers and relocate them when needed | Read descriptors, address rows and use individual relations |

Each level should work on the same data. A program can build in Rust,
run a packaged query, edit in its own WESL and draw from the result in
one submission. There should be no conversion to a second mesh format.
The packaged kernels should be thin callers of the same public WESL
functions available to a shader author.

## Ideal consumer examples

These are four independent uses of the workgroup tier. Each starts with
what the developer wants to do and ends with a result we can test. Rust
snippets assume an application-owned `device`, `queue` and command encoder.
Names under `app::` stand for application code. WESL snippets assume the
[shared package setup](../README.md#import-and-compile-wesl), zero-filled
workgroup memory and one workgroup per mesh along x.

### 1. Read a live summary

**Aspirational Rust.** Count boundary edges on a quad and on a triangle
with an isolated vertex. The ordinary path needs no lane count, scratch
calculation, pipeline construction or staging buffer.

```rust,ignore
use mopmesh::workgroup::{Batch, MeshInput};

let meshes = Batch::build(&[
    MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]),
    MeshInput::new(4, &[[0, 1, 2]]),
])?;
let gpu = meshes.upload(&device)?;
let summary = gpu.summarize()?;

summary.encode(&mut encoder);
app::draw_boundaries(&mut encoder, &gpu, summary.reports());
queue.submit([encoder.finish()]);
```

`reports()` exposes GPU storage. The drawing pass checks the outcome and
revision before using a slot. For a CPU assertion, replace the recording,
drawing and submission lines with the following. Prepare staging outside
the recording loop. On native targets the event loop drives device polling.

```rust,ignore
use mopmesh::workgroup::SummaryReport;

let mut copy = summary.prepare_readback()?;
summary.encode(&mut encoder);
copy.encode(&mut encoder)?;
queue.submit([encoder.finish()]).ok_or("native submission failed")?;
let reports = copy.readback().await?;
assert_eq!(reports.len(), 2);

for (i, report) in reports.iter().enumerate() {
    match report {
        SummaryReport::Ready(s) => {
            assert_eq!(s.boundary_edges, [4, 3][i]);
            assert_eq!(s.isolated_vertices, [0, 1][i]);
            assert_eq!(s.euler_characteristic(), 1);
        }
        SummaryReport::InsufficientScratch { missing_words } =>
            return Err(format!("mesh {i} needs {missing_words} more scratch words").into()),
        other => return Err(format!("mesh {i} cannot be summarized, {other:?}").into()),
    }
}
```

**Aspirational WESL.** The same summary belongs inside an application shader.
The application chooses the bindings, checks the output range and writes
the report. The library checks the descriptor, makes the decision uniform
across lanes, runs the reduction and reports scratch exhaustion.

```wgsl
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::summary::{SummaryReport, summarize_mesh};

@group(0) @binding(0) var<storage, read> meshes: array<u32>;
@group(0) @binding(1) var<storage, read_write> results: array<SummaryReport>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    if group.x >= arrayLength(&results) { return; }
    let summary = summarize_mesh(&meshes, group.x, ctx);
    if ctx.index == 0u { results[group.x] = summary; }
}
```

Link this read-only version with `mesh_read_only`. Each lane receives
the same logical result, so another collective could use it before lane
zero writes it out. Keep any subsequent barriers in uniform control flow.
The report address comes from the dispatch even when the descriptor is
bad. The descriptor check covers local ranges. Check disjointness across
the batch separately and validate connectivity after import or untrusted
writes before relying on the answer.

**Expected result.** The quad has four vertices, five edges and two faces.
The second mesh has four live vertices but only three on its surface. Both
give Euler characteristic one. The current WESL counts list used and
isolated vertices separately. Rust includes both in the live vertex count.
After a successful run, try a bad descriptor and then short scratch.
Neither failure may expose the previous success.

**Today** the [Rust example](../examples/summary.rs) uses `batch.upload(&device)`,
`gpu.summarize()` and a [typed report copy](../README.md#read-reports-on-the-cpu).
It waits on the device once and consumes the result with `try_readback()`.
The [custom shader](../examples/shaders/workgroup_counts.wesl)
and [packaged kernel](../shaders/kernels/summary.wesl) now call
[`summarize_mesh`](../shaders/workgroup/summary.wesl). See the
[working WESL example](../README.md#summarize-a-mesh-in-wesl) for
bindings, report status and scratch requirements.

### 2. Legalize two projected meshes

**Aspirational Rust.** Improve the diagonals of a planar triangulation on
an integer grid. Leave one diagonal protected. Keep the before and after
reports in distinct storage and let a later GPU pass inspect both.

```rust,ignore
use mopmesh::workgroup::{Batch, MeshInput, gpu::GridAttributes};

let quad = MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]);
let meshes = Batch::build(&[quad, quad])?;
let xy = [[0i32, 0], [2, 0], [3, 2], [0, 1]].repeat(2);
let positions = app::storage(&device, &xy);
let mut flags = meshes.layout().edge_values(0u32)?;
let diagonal = meshes.mesh(1)?.edge_between(0, 2)?;
flags.set(1, diagonal, 1)?;
let protected = app::storage(&device, flags.as_slice());

let gpu = meshes.upload(&device)?;
let attributes = GridAttributes::new(&positions).protected_edges(&protected);
let before = gpu.summarize()?;
let edit = gpu.legalize(attributes)?;
let after = gpu.summarize()?;

before.encode(&mut encoder);
edit.encode(&mut encoder);
after.encode(&mut encoder);
app::inspect(&mut encoder, before.reports(), edit.reports(), after.reports());
queue.submit([encoder.finish()]);
```

The two input meshes have no spare rows, so their position arrays happen
to be adjacent. With padding, use `vertex_values` or `vertex_row` on the layout.
The edge lookup uses local endpoints on **mesh 1**. When reusing flags,
`flags.as_slice_for(layout)?` also checks where each mesh stores its edges.
A caller should never
need to search the packed edge words just to mark a feature. For an
unconstrained mesh, the shorthand would be `gpu.legalize(&positions)?`.

**Aspirational Rust with explicit preparation.** A renderer should be able
to retain a pipeline across batches. Replace the `edit` setup above with
the following. The operation binds the same application buffers. Encode
the prepared pass as often as needed while those bindings remain valid.

```rust,ignore
use mopmesh::workgroup::gpu::{GridConfig, GridLegalizer};

let config = GridConfig::default().lanes(128).pass_limit(16);
let legalizer = GridLegalizer::new(&device, config)?;
let edit = legalizer.for_batch(&gpu, attributes)?;
```

**Aspirational WESL.** Use the complete algorithm in a larger compute
pipeline. Here the application writes a flag that its next dispatch uses
to decide whether to schedule another bounded pass. The shader owns its
bindings and workgroup state. The operation owns the synchronized phases.

```wgsl
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::legalize::{
    GridState, LegalizationReport, GRID_BUDGET, legalize_mesh,
};

struct TileResult {
    report: LegalizationReport,
    resume: u32,
}

@group(1) @binding(0) var<storage, read_write> meshes: array<u32>;
@group(1) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> edits: array<u32>;
@group(1) @binding(3) var<storage, read> xy: array<vec2i>;
@group(1) @binding(4) var<storage, read> protected_edges: array<u32>;
@group(1) @binding(5) var<storage, read_write> tiles: array<TileResult>;
var<workgroup> state: GridState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn update(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&tiles) { return; }
    let r = legalize_mesh(&meshes, &claims, &edits, &xy, &protected_edges,
                          m, 16u, &state, ctx);
    if ctx.index == 0u {
        tiles[m] = TileResult(r, select(0u, 1u, r.status == GRID_BUDGET));
    }
}
```

**Expected result.** The first diagonal changes from `0–2` to `1–3`. The
second stays `0–2`. Both finish with zero outstanding requests, unchanged
counts and only the first revision advanced. With a zero pass budget the
first mesh reports work remaining and keeps its original revision. A
blocked or refused mesh needs inspection. A blind retry would hide the
problem.

The caller supplies a valid planar embedding. Checks on winding, coordinate
span and triangle area cannot rule out overlapping triangles. This
operation preserves protected edges and vertex data. If an edge, face or
corner carries additional meaning, use a custom edit policy.

**Today** the [Rust example](../examples/legalize.rs) uses `edge_between`
and `edge_values` as shown, and passes `GridAttributes` by value to
`gpu.legalize`. The [packaged kernel](../shaders/kernels/legalize.wesl)
and a [custom shader](../examples/shaders/workgroup_legalize.wesl) both
call `workgroup::legalize::legalize_mesh`. The custom shader uses a
per-mesh budget and returns a summary after the edit. The local predicates
stay in `workgroup::grid` for shaders that only need geometry.

### 3. Protect a seam and transfer corner UVs

**Aspirational Rust.** Use the two quads and coordinates from example 2,
this time without edge locks. Give just one corner on the second mesh a
different UV at the shared vertex. Compose an application pipeline with
the runtime's ordinary summary pass over the same storage.

```rust,ignore
use mopmesh::workgroup::{Batch, MeshInput};

let quad = MeshInput::new(4, &[[0, 1, 2], [0, 2, 3]]);
let inputs = [quad, quad];
let plan = Batch::plan(&inputs)?;
let mut corners = plan.layout().corner_values([0.0f32; 2])?;
for m in 0..2 {
    corners.set_face(m, 0, [[0., 0.], [1., 0.], [1., 1.]])?;
    corners.set_face(m, 1, [[0., 0.], [1., 1.], [0., 1.]])?;
}
corners.set(1, 1, 0, [0.5, 0.])?; // mesh 1, face 1, corner 0

let gpu = plan.build()?.upload(&device)?;
let xy = [[0i32, 0], [2, 0], [3, 2], [0, 1]].repeat(2);
let positions = app::storage(&device, &xy);
let uv = app::storage(&device, corners.as_slice());
let rule = app::SeamFlip::new(&device, mopmesh::shader_packages())?;
let edit = rule.prepare(
    gpu.layout(), gpu.mesh(), gpu.claims(), gpu.edits(), &positions, &uv,
)?;
let summary = gpu.summarize()?;

edit.encode(&mut encoder);
summary.encode(&mut encoder);
app::draw(&mut encoder, gpu.mesh(), &uv, edit.reports(), summary.reports());
queue.submit([encoder.finish()]);
```

`app::SeamFlip` compiles the shader below. It checks the layout and bound
lengths, binds the five supplied buffers and provides one report slot per
mesh. With existing GPU storage, pass those same resources from the
application and skip the upload. Require validation after untrusted writes.
The example assumes a valid integer projection, including the predicate
span limits, and no additional constraints.

**Aspirational WESL.** Compare the two old UVs at **each** endpoint of the
diagonal. Here the app deliberately uses exact equality. Request a flip
only when both charts agree and the projected rule wants the new edge.
Snapshot all six source values in destination winding order before
overwriting either face.

```wgsl
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import mopmesh::workgroup::grid::delaunay_grid;
import mopmesh::workgroup::flip::{
    FlipState, FlipReport, flip_begin, flip_offer, flip_request, flip_select,
    flip_selected, flip_apply_one, flip_end, flip_corners,
};

@group(0) @binding(0) var<storage, read_write> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> claims: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> edits: array<u32>;
@group(0) @binding(3) var<storage, read> xy: array<vec2i>;
@group(0) @binding(4) var<storage, read_write> uv: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> reports: array<FlipReport>;
var<workgroup> state: FlipState;

@compute @workgroup_size(WORKGROUP_SIZE)
fn edit(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u) {
    let m = group.x;
    if m >= arrayLength(&reports) { return; }
    let batch = flip_begin(&mesh, &claims, &edits, m, &state, ctx);
    let d = batch.desc;

    for (var e = ctx.index; e < d.edge_count; e += WORKGROUP_SIZE) {
        let q = flip_offer(&mesh, batch, e);
        var want = false;
        if q.ok {
            let src = flip_corners(d, q);
            let seam = any(uv[src.a.x] != uv[src.a.y])
                    || any(uv[src.b.x] != uv[src.b.y]);
            let v = d.vertex_base + vec4u(q.a, q.b, q.c, q.d);
            want = !seam && delaunay_grid(xy[v.x], xy[v.y], xy[v.z], xy[v.w]).wanted;
        }
        flip_request(&edits, batch, q, want, &state);
    }

    let count = flip_select(&mesh, &claims, &edits, batch, &state, ctx);
    for (var i = ctx.index; i < count; i += WORKGROUP_SIZE) {
        let q = flip_selected(&mesh, &edits, batch, i);
        if !q.ok { continue; }
        let src = flip_corners(d, q);
        let a = array(uv[src.first.x], uv[src.first.y], uv[src.first.z]);
        let b = array(uv[src.second.x], uv[src.second.y], uv[src.second.z]);
        let delta = flip_apply_one(&mesh, &edits, batch, q);
        let dst = 3u * (d.face_base + delta.faces);
        for (var k = 0u; k < 3u; k++) {
            uv[dst.x + k] = a[k];
            uv[dst.y + k] = b[k];
        }
    }

    let result = flip_end(&mesh, &edits, batch, &state, ctx);
    if ctx.index == 0u { reports[m] = result; }
}
```

The `batch` holds values and offsets. Storage pointers stay in
function arguments. Every lane visits the same three collective phases.
On refusal, `flip_begin` supplies an empty range, selection returns zero
and `flip_end` produces a fresh refusal without touching descriptor-relative
storage. Lanes record one decision per edge, including false. Only a
selected owner writes the delta's rows. The call to `flip_end` synchronizes
those writes and publishes a changed revision once.

**Expected result.** Only mesh 0 flips. Check its two triangles and UVs
against an independent reconstruction. Mesh 1 keeps both distinct UVs at
vertex 0, its original diagonal and its revision. Then make only vertex 2
discontinuous, rotate both faces and repeat with nonzero bases. A test
that gives every corner of a vertex the same value cannot prove this.

**Today** [the runnable consumer](../examples/workgroup.rs) prepares
vertex and corner values before consuming the plan. It checks the
returned face winding and UVs with [checked CPU access](../src/workgroup/access.rs).
The [shader](../examples/shaders/workgroup.wesl) uses the [three flip phases](../shaders/workgroup/flip.wesl)
with locks, validation and the revision guard `flip_begin_at`. It also
[checks the bindings and records UV sources](../README.md#attributes-and-protected-edits)
for a [CPU reconstruction](../examples/support/flip_transfer_tests.rs). The
[Rust decoder](../src/workgroup/flip.rs) distinguishes a completed pass,
layout refusal and stale input. Use [the lower-level sequence](../shaders/workgroup/batch.wesl)
for custom ranks or grouped publication.

### 4. Smooth a surface and refresh its normals

**Implemented for Phase 3.5a.** The [Rust guide](../README.md#smooth-a-surface-and-refresh-vertex-normals)
and [application shader](../examples/shaders/workgroup_smooth.wesl)
show the working APIs. The [consumer tests](../tests/flat_smooth.rs)
exercise both defaults and a WESL variation that caps displacement.

**Input.** Upload two copies of a square with a raised center. Its corners
are `(-1,-1,0)`, `(1,-1,0)`, `(1,1,0)` and `(-1,1,0)`. Vertex 4 is at
`(0,0,0.25)`. Pin the boundary on both meshes and lock vertex 4 only on
the second. Move each free vertex halfway toward the average of its
neighbors. Derive area-weighted normals from the final positions.

**What changed during implementation.** Each position buffer owns one
report per mesh. A stale report from another prepared pass could otherwise
survive an overwrite. A failed row invalidates the entire mesh's output,
so individual readiness flags add no protection. After a successful write,
the GPU advances that field's generation for the mesh. A failure preserves
the counter and clears readiness. This prevents a successful retry from
reusing the last good stamp.

Rust attaches each buffer once and prepares both directions of the step.
Use two buffers to alternate or three to keep the original. WESL authors
can call `smooth_mesh` directly, passing `laplacian(0.5)` or
`tangential(0.5)`. To change the motion rule, call
`begin_step`, adjust each successful `smooth_vertex` result, and call
`finish_step` from every lane with its own failed row count. A subsequent
`vertex_normals` copies the source stamp on success. The draw pass checks
both reports against the live topology.

Test a failed interior walk after a successful run. The next step,
normals and drawing must reject that mesh. Repair the input and rerun
with the same bindings. Also try using previous normals after a position
change with unchanged topology.

**Expected result.** The free center reaches heights 0.125 and 0.0625.
The locked center and all boundary positions stay unchanged. The
boundary normals of the first mesh change even though its boundary
positions stayed fixed. Compare every normal with a CPU reconstruction
from the final triangles. Topology revisions stay unchanged. Keep the
position version separate so a cached normal cannot survive a move.

**Independent stopping.** The [bounded Rust API](../README.md#stop-each-mesh-independently)
keeps the original field and gathers every result into one destination.
The [WESL example](../examples/shaders/workgroup_relax.wesl) also lets
the application choose each mesh's damping. For heights 0, 0.125, 0.25,
0.5 and 1, halve the height until the residual is at most 0.0625, with
at most three steps. Expect convergence at steps 0, 1, 2 and 3, followed
by a budget stop at height 0.125 for the last mesh. The [test](../tests/flat_relax.rs)
checks all five outcomes, locked and isolated vertices, a failed walk
and the normals computed directly from the gathered result.

**Motion rules.** The [same consumer tests](../tests/flat_relax.rs)
compare a tilted boundary with a free center and a locked copy.
For the plane z = x, a center at (0.5, 0.25, 1) has the undamped
tangential displacement (−0.75, −0.25, −0.75) toward its neighbors.
The normal component stays fixed. Two half steps give
(−0.0625, 0.0625, 0.4375) and a residual of 0.1875. Reject a free
vertex without a usable tangent plane. Freezing the reference features
pins vertices touching an undefined face normal. Even when all face
normals exist, a vertex's area sum can cancel. Supply a lock for that
vertex to skip the projection.

[Taubin pairs](../README.md#reduce-shrinkage-with-complete-taubin-pairs)
use fixed work. On a square with a central bump, the first step halves
the height. The second multiplies the new height by 1.53. Each complete
pair leaves 76.5% of the previous height. Check that no half pair is
published even if a later dispatch is omitted.

**Choosing the stopping test.** [VTK](https://vtk.org/doc/nightly/html/classvtkSmoothPolyDataFilter.html)
scales its motion threshold by the bounding box diagonal. That scale is
useful for batches with different units. An application can pass a
per-mesh tolerance to WESL's `until` using the same scale. We measure
the undamped residual so that small damping alone cannot satisfy the
goal. [PETSc](https://petsc.org/release/manualpages/KSP/KSPConvergedReason/)
distinguishes requested iteration counts from residual tests. Keeping
those outcomes separate lets a caller draw a partial result or require
convergence explicitly.

**A second case catches two easy mistakes.** Use a 4 × 3 grid of vertices
with unit spacing. Connect each cell's lower left corner to its upper
right corner. Pin all boundary vertices at height zero. Give the two
interior vertices heights 1/2 and −1/4 from left to right. Both have six
neighbors. After step one expect 11/48 and −1/12. After step two expect
31/288 and −13/576. Updating either vertex in place before the other
reads it changes the result. The unequal areas also distinguish
area-weighted normals from a sum of unit normals.

## Conventions to prove

### Rust ownership and lifecycle

| Proposed verb | What the caller gets |
|---|---|
| `plan()` | Checked bases, capacities and storage requirements before a large allocation |
| `build()` | Validated CPU topology, either directly or from a plan |
| `upload()` | A GPU batch with private scratch by default |
| `prepare()` | A reusable operation with checked bindings, output storage and launch configuration |
| `encode()` | Commands recorded on the caller's encoder |
| `reports()` | GPU results suitable for another pass, with their valid range |
| `prepare_readback()` | Reusable staging for one in-flight snapshot |
| `readback()` | Explicit access to a copy after the caller submits it |

- The application owns the device, queue and submission. Preparation can
  allocate. Recording must not allocate GPU resources, compile pipelines,
  submit, wait or map. A separate report copy requests mapping on submission.
  A convenience like `gpu.legalize(&positions)?` should
  prepare the same operation as the explicit path, with safe defaults.
- Keep the reusable pipeline distinct from bindings for a particular batch.
  The [default operations](../src/workgroup/gpu/defaults.rs) retain a
  device handle. A [runtime](../README.md#reuse-pipelines-across-uploads)
  shares those pipelines across independent uploads, shared scratch and
  growth. The [resource tests](../tests/flat_defaults.rs) check repeated
  preparation and recording. One-off uploads have separate caches.
- Offer borrowed topology, scratch, attributes and report buffers. Check
  usages, aliasing, strides, exact bound lengths and device limits before
  encoding. Share scratch only across [ordered uses](../README.md#share-scratch-between-ordered-batches).
  Consume or copy reports before reusing a pass.
- A CPU layout describes an allocation. Its bases and capacities remain
  stable until relocation. Live counts and topology revisions belong to
  the GPU. Rebind after relocation. Track position changes separately
  and invalidate cached revisions before wrap.

### WESL execution and traversal

The [calling conventions](../README.md#wesl-calling-conventions) now cover
the existing fan walk, summary and flip phases. The proposed names below
remain provisional.

| Kind | Who calls it | Synchronization |
|---|---|---|
| Local query, e.g. `edge_vertices` | Any lane with valid input | No barrier. Reads require a stable snapshot |
| Local edit, e.g. `split_initialize` | The admitted owner of disjoint rows | No hidden collective. Finish all admitted work before publication |
| Collective, e.g. `flip_select` | All lanes, even those with no candidates | Same order in uniform control flow. Pass `ctx` last |

**Implemented boundary example.** A triangular band joins an outer
pentagon numbered 0 through 4 to an inner one numbered 5 through 9.
The [consumer test](../tests/flat_boundaries.rs) expects
`[0, 1, 2, 3, 4]` and `[5, 9, 8, 7, 6]`. A lane can follow the face
winding with `boundary_next` or a group can label every boundary vertex
using [`boundary_loops`](../shaders/workgroup/boundary.wesl). The
[application shader](../examples/shaders/workgroup_boundaries.wesl)
counts edges at each loop's first vertex. When comparing to a library
that walks [exterior halfedges](https://geometry-central.net/surface/surface_mesh/boundaries/),
reverse the traversal direction to follow our incident triangles.

**Implemented component example.** [Vertex labels](../README.md#label-connected-components)
describe paths along mesh edges. When a shader needs triangle counts,
it can use the common label of any triangle's three vertices. The
[custom consumer](../examples/shaders/workgroup_components.wesl)
counts triangles at that label. To split a surface at a marked crease,
a different operation would label faces across unconstrained edges, as
in [CGAL's face components](https://doc.cgal.org/latest/Polygon_mesh_processing/group__PMP__keep__connected__components__grp.html).
The two sides can share vertices, so a single label per vertex cannot
represent that split.

**Implemented manifold diagnostics.** The
[inspection pass](../README.md#inspect-surface-topology) validates a
snapshot and measures its topology in one dispatch. A
[custom shader](../examples/shaders/workgroup_inspection.wesl) admits
only the topology of one sphere. It rejects disconnected surfaces,
isolated vertices, boundaries, handles and two-face components. A pair
of triangles touching only at a vertex fails the vertex fan check before
the shader considers any counts. The count of handles is a mesh-wide
sum. Finding which component contains a handle needs more information.

**Implemented curvature example.** A [custom shader](../examples/shaders/workgroup_curvature.wesl)
uses the [same measurement](curvature.md) as `gpu.curvature(&positions)?`.
It uses one storage binding for an application lock mask by choosing
a walk limit in the shader. The [consumer](../tests/flat_curvature.rs)
uses this mask to move a free vertex on a flat disk while keeping
vertices with large angle defects fixed.

**Aspirational WESL.** Group related queries where a shader author can
find them. These two local queries operate on a validated mesh without
workgroup state.

```wgsl
import mopmesh::workgroup::query::{face_vertices, face_neighbors};
import mopmesh::workgroup::layout::{MeshDesc, INVALID};

fn touches_border(d: MeshDesc, face: u32) -> bool {
    let n = face_neighbors(&mesh, d, face);
    return any(n == vec3u(INVALID));
}

fn triangle_xy(d: MeshDesc, face: u32) -> array<vec2i, 3> {
    let v = d.vertex_base + face_vertices(&mesh, d, face);
    return array(xy[v.x], xy[v.y], xy[v.z]);
}
```

Here `mesh` and `xy` are application bindings and `face` is an in-range
local ID. Document trusted and checked access separately. A missing
neighbor denotes a boundary only under the stated validity contract.
A bounded vertex walk must distinguish completion, a step limit and broken
connectivity. Never use a partial walk as the full fan. Today's
[query module](../shaders/workgroup/query.wesl) has `face_neighbours`,
`face_corners` and the vertex fan states. The trusted `face_vertices`
accessor lives in [layout](../shaders/workgroup/layout.wesl).

Keep `workgroup::context`, its scratch configuration and
`nibe_gpu::collectives` shared with the application. Document storage
words, workgroup scratch per lane, zero-fill, barriers and failure behavior
for each public collective. Pay attention to cumulative scratch failures
when composing multiple reductions in one entry point.

### Attribute transfer and recovery

The library owns **addressing and edit facts**. Applications own **values
and policies**. Distinguish mesh-local IDs, absolute attribute rows and
long-lived handles. A corner is `3 * (face_base + face) + corner`. Two
corners can have the same geometric vertex and different UVs or normals.

| Operation | Library supplies | Application decides |
|---|---|---|
| Flip | Old and new triangles, corner map and changed edge | Reject a seam, transfer continuous UVs, preserve a material or invalidate a face cache |
| Split or insert | Parent IDs, new rows, orientation and dirty regions | Place the point, interpolate each side independently and inherit feature labels |
| Contract | Kept and retired IDs, moved rows and generations | Merge attributes, enforce constraints and rebuild affected simulation data |
| Relocate | Checked capacities and old-to-new ranges for each domain | Which arrays to copy and which derived data to recompute |

Before a growing edit writes anything, admit only complete records across
topology, attributes and provenance. A refusal preserves existing values.
Reserve, initialize, commit and publish in that order. A successful edit
can still leave other requests pending. Report the accepted set and the
limiting resource. Growth can move every base even when one mesh is short.
The [split example](../examples/shaders/split.wesl) uses `split_corners`
for both windings and [reports which arrays are short](../README.md#identify-the-limiting-split-resource).
The application supplies the sample on each side of a seam. The default
[relocation](../README.md#grow-a-batch-between-dispatches) requires full
capacity. When an array ends in spare rows, name it explicitly with
`prepare_growth_with_prefixes`. The caller must ensure every GPU edit
respected the bound array length. Growth cannot replace a lost live value.

Separate host setup errors from GPU outcomes. Each attempted mesh needs
a fresh slot at a trusted index. A refused descriptor, invalid topology,
insufficient scratch, stale revision, contention and exhausted capacity
call for different remedies. Never present a failed trial as a capacity
retry. A report from a previous dispatch may be well formed and stale.
The [split retry](../README.md#retry-only-splits-that-ran-out-of-room)
keeps decisions paired with their reports, checks the published revision
and retries only previous winners excluded by capacity. The application
chooses the new sizes and records both rounds before submitting.

## How we will test the design

The [independent consumer projects](../tools/check_consumer.py) exercise
these cases outside the library workspace with public dependencies,
fresh feature resolution and application-owned shaders. They use no
private shader imports, test harnesses or copies of library algorithms.
Repeat the [checks](../README.md#development-and-references) on each new backend.

| Exercise | Evidence on Metal |
|---|---|
| Rust only | Verified in the [summary](../examples/summary.rs) and [legalization](../examples/legalize.rs) programs. The default path and an explicit pipeline agree on typed reports and topology for two layouts with different protected meshes |
| WESL only | [Link](../tools/check_consumer.py) with both Rust GPU runtimes disabled. The [separate runner](../tools/consumers/shaders.rs) executes that WGSL and matches the packaged summaries, legalization reports and edited topology |
| Mixed pipeline | The [UV program](../examples/workgroup.rs) verifies per-corner transfer and seam protection. A GPU pass rejects the stale summary of the edited mesh and accepts the unchanged neighbor's summary in the same submission |
| Storage and failure | The [borrowed storage program](../tools/consumers/storage.rs) detects short and aliased bindings, reuses dirty scratch and checks four passes across success, a bad live count and repair. An empty neighbor, spare rows and guard words survive all three runs |
| Growing edit | The [split program](../examples/split.rs) exhausts face storage for an interior seam and a boundary edge in turn. After relocation, both retries match a sufficiently sized first attempt |

Move each working example into the [current guide](../README.md) with its
tests. If a consumer has to decode packed words for a routine operation
or duplicate synchronization logic, review the public interface first.

### Phase 3.5 consumer checks

**Planned for each new algorithm.** Start with one input and three
downstream uses. The [smoothing case](#4-smooth-a-surface-and-refresh-its-normals)
now passes these tests. Future interfaces remain aspirational.

| Consumer | What the application supplies | Smoothing case |
|---|---|---|
| Rust default | Mesh, positions, constraints and an encoder | Record two half steps and refresh normals without writing a shader |
| WESL default | Its own entry points and bindings | Call the same public operations, preserving step boundaries and reports |
| WESL variation | A new rule composed with public functions | Cap the length of each free vertex's proposed half step at 1/16, reusing the neighborhood walk, lock checks and normal calculation |

Use the square with a pinned boundary. For the variation, shorten a
displacement only if its Euclidean length exceeds the cap. Preserve its
direction. The off-axis case catches both per-coordinate clamping and
moving a vertex by the full cap when a shorter step would suffice.

| Initial free center | Policy | After one step | After two steps |
|---|---|---|---|
| (0, 0, 1/4) | Both defaults | (0, 0, 1/8) | (0, 0, 1/16) |
| (0, 0, 1/4) | Capped | (0, 0, 3/16) | (0, 0, 1/8) |
| (3/32, 0, 1/8) | Capped | (9/160, 0, 3/40) | (9/320, 0, 3/80) |

Check the unchanged locked copy and compare positions and normals with
a CPU reconstruction within a stated tolerance. Exercise refusal, recovery
and reuse with the same application bindings. A host may order multiple
dispatches. The shader author should need neither private imports nor a
copy of the library's synchronization code.

The [3.5c uniform pass](uniform_remeshing.md) accepts a target per mesh.
After its verification sweep, try a variation that assigns shorter target lengths in regions
of high curvature. The application supplies the length field. The public
split, collapse, flip and relaxation operations should still handle the
edits, constraints and reporting.

## Where the device tier fits

Use the same vocabulary in Rust and WESL. Keep the ownership models visible
and let each tier expose its own scheduling and storage rules.

| | `mopmesh::workgroup` today | `mopmesh::device` proposed |
|---|---|---|
| Edit ownership | One writer workgroup per mesh | Many patch owners for one surface |
| Identity | Mesh-local rows, optional stable handles | Global identity and patch-local replicas |
| Synchronization | Workgroup barriers within a round | Ordered dispatches and joint publication |
| Growth | Repack a batch between dispatches | Coordinate affected copies, retries and possible repartitioning |

Independent read-only work can already [span workgroups](face_queries.md)
without changing edit ownership. The frozen `mopmesh::gpu` patch runtime
is separate. The [junction experiment](workgroup_next.md#phase-40-experiment)
uses three request slots, 30-bit priorities, dense reference tables and
full trial copies. Keep those choices private. The [cost study](workgroup_next.md#e-measure-the-cost-before-defining-the-device-api)
and paired workgroup consumers establish a baseline. Test the conventions
on a device experiment before proposing a public device interface.

The [standalone junction example](workgroup_next.md#f2-resolve-the-published-midpoint)
now checks published split results in both languages. It also exercises
[capacity recovery](workgroup_next.md#f3-recover-from-a-capacity-refusal)
without exposing private patch masks. A caller can reserve before the
first attempt or use the reports to narrow the reservation by surface.
The example uses a temporary private dependency and a fixed grid.
For arbitrary meshes use the workgroup API.
