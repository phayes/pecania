# Prepared geometry

The [WESL test](../tests/niffer/spatial/query.test.wesl) captures two triangles,
builds an index, and compares indexed and linear queries.

Capture a surface once and let each consumer request the
capabilities it needs. A ray picker can use an open mesh. A Boolean
cutter needs solid classification. A smooth blend can ask for signed
distance at individual points. All three can reuse the same triangle
data and spatial index.

See [projection](projection.md) for an immutable reference surface,
[solid queries](solid_queries.md) for containment and signing, and
[mesh Booleans](mesh_booleans.md) for pairs of operands.

## Query a snapshot

A snapshot supports unsigned nearest points, two-sided
[ray picking and box overlap](#pick-a-face-or-list-box-candidates), and an
[inside test](#test-which-points-are-inside) for closed meshes. Use a
validated GPU batch and its positions. The example records a capture
and two queries in one submission. Supply a storage buffer of
`PointJob::words()` rows, one per query. Each job names the mesh slot
and a nonzero capture epoch. For example, `PointJob::new(0, 1, [1., 2., 3.])`
targets the first capture of mesh zero. Set `max_distance_squared` to
restrict the search. A point exactly at the limit qualifies.

**List the points in any order.** Searches run faster when nearby points go
together, so `nearest` sorts them on the GPU for large jobs: at least 32,768
points, in an indexed batch whose largest mesh has room for 400,000
triangles or more. In our benchmark, 262,144 random points on a million triangles took
101 ms instead of 143, including the sort. Results always follow the order
of your list.

```rust
use pecania::workgroup::gpu::Preparation;

let options = Preparation::new(4096).with_features().with_index();
let sizes = options.storage(gpu.layout());
let prepared = gpu.prepare_surface(&positions, options)?;
let nearest = prepared.nearest(&jobs, count)?;
let scan = prepared.nearest_scan(&jobs, count)?;

positions.mark_written(&mut encoder);
prepared.encode(&mut encoder);
nearest.encode(&mut encoder);
scan.encode(&mut encoder);
```

Record only the query on subsequent uses. Read `nearest.reports()` as
48-byte `QueryHit` rows, or use `nearest.prepare_readback()?`. Check
status before using a row. `Hit` gives the point, squared distance,
local face and barycentric weights. The smallest face ID wins a tie.
`feature_mask()` identifies the participating corners. `Empty` covers
both an empty mesh and a search miss. A stale epoch, invalid input,
missing resources or an exceeded face limit has a distinct status.
Retain the job and allocation identity alongside any saved results.

An edit to the source leaves the original snapshot intact. Each new
`prepared.encode` replaces the previous snapshot and advances all
epochs, even if a mesh fails. Never write these buffers externally.
To consume current data, order the capture after publication of both
topology and positions. Recreate the handle for a new allocation.
The [application shader](../examples/shaders/workgroup_prepared.wesl)
shows how to use the buffers without reading back. Compile with
[strict Metal math](numerical_contract.md).

### Refresh after moving vertices

`Preparation::with_index()` rebuilds every time. Use `with_refit()`
to build the same index and let each mesh reuse its branch plan.
Publish the updated positions and call `prepared.encode` again. The
GPU refreshes all triangles, features, leaf boxes and internal bounds.
The planning dispatch skips branch construction for an eligible mesh.
A refit keeps the triangle order of the last full build. Searches slow
down if the triangles then move far from their old neighbors. Rebuild
with a new `prepare_surface` after a large change of shape.
Both options reserve the same bytes and record the same dispatches.

The GPU checks for a successful nonempty index with matching
position field ID, topology revision, live vertex and face counts,
face base and leaf range. The revision covers edge changes.
A sparse tree also checks each compacted face ID against
the previous slot before overwriting it. This catches one triangle
collapsing while another becomes usable. Compare the restrictions
on active primitives in [Vulkan updates](https://docs.vulkan.org/spec/latest/chapters/accelstructures.html).
With a different mapping,
after a failed capture or when any other check fails, build a new
plan. `PreparedReport::refitted` records the decision. WESL callers
request `INDEX | REFIT` and can check `ready & REFIT` after success.

The Rust handle keeps the allocations together. **WESL callers must
retain the same descriptor, item and branch buffers across captures**
and prevent external writes. Shaders cannot check buffer identity
or detect a substituted plan of the correct size.

For current geometry, compare `report.matches(&live_desc, positions)`
or WESL `snapshot_matches` using the latest position report and live
descriptor **for the same mesh and allocation**. An old generation
fails even if the topology revision is unchanged. Check the requested
epoch separately.

### Pick a face or list box candidates

Use one job per lane with the same allocation and epoch rules as
nearest points. Pack each job with its `words()` method. These
queries also accept a scan-only snapshot. For a custom WESL caller the
[spatial functions](../shaders/spatial/query.wesl) take the
descriptor, triangle and node arrays directly.

| Call | Input row | Output row |
|---|---|---|
| `prepared.raycast(&jobs, count)?` | `RayJob`, 48 bytes | `RayHit`, 48 bytes |
| `prepared.overlaps(&jobs, count, capacity)?` | `BoxJob`, 32 bytes | `BoxReport`, 16 bytes, plus `capacity` u32 IDs |

`RayJob::new(mesh, epoch, origin, direction)` starts at zero and
searches forward. Override `t_min` and `t_max` for an inclusive
interval. The closest hit has the smallest parameter, including on a
negative interval. Inclusivity and ties use the computed f32
parameter. Equal parameters prefer the smaller face ID.
The parameter measures distance for a unit direction. Each nonzero
direction component must have magnitude in [2⁻³⁰, 2³⁰]. Supply
finite values, an ordered interval and a nonzero direction. Origins
and box coordinates use the capture range of ±2³⁰.

A ray skips boxes that start behind its best hit, with a small
[margin for rounding](numerical_contract.md#ray-searches), so
`raycast` and `raycast_scan` find the same hit. `RayHit::tested` counts
the triangles each one tested. Neither lists every crossing along a ray.

As with
[sheared ray tests](https://jcgt.org/published/0002/01/05/), rounding
near edges, interval endpoints and grazing directions can change a
hit. At extreme distance-to-size ratios even an interior hit can
be lost or a miss can appear to hit. Coplanar rays can miss.
Use this for picking. To find out whether a point is inside a mesh, use
the [inside test](#test-which-points-are-inside) instead.

Box queries include touching faces, edges and corners. Check each
report. On `Hit`, read `count` IDs from `pass.faces()` starting at
`job_index * capacity`. Use `report.face_range(job_index, capacity)`
to check the count. Expect local face IDs in unspecified order.
`Capacity` gives the required count. Ignore the entire range and retry
with more room. Use capacity zero for counts alone. `Empty` reports
no candidates. The test checks **triangle boxes**. A separate triangle
test must confirm intersections. For the whole indexed mesh, check
`prepared_status` with `INDEX` before calling `surface_bounds`.
It encloses usable triangles and includes projection padding.

### Test which points are inside

`winding` tells how many times a closed mesh wraps around each point. It works on a mesh of any
size, and takes the same `PointJob` rows as `nearest`:

```rust
let sides = surface.winding(&jobs, count)?;
sides.encode(&mut encoder);
```

Each result is a 16-byte `PointWinding`. `is_inside()` is true if the winding is not zero. A
point inside two overlapping shells has a winding of two, and a point in a cavity has zero if
the cavity's triangles face into it. For a signed distance, run `nearest` on the same jobs and
negate the distance of the inside points.

- **The mesh must be closed.** The search doesn't check. On an open mesh, the answer depends on which triangles happen to lie above the point.
- Points on the surface can count as either side. So can points that are closer to it than rounding can tell, about a millionth of the distance to the far end of the nearest triangle.
- Preparing a mesh leaves out triangles whose corners are three different points on one line. In rare cases, a point almost exactly below such a triangle gets a wrong answer, however far below it is.
- Preparing a mesh fails if a triangle is extremely thin but not collapsed. Every point then reports `BadInput`.

One pass takes up to 4,194,240 points with default device limits.

Unlike [`signed_distance`](solid_queries.md), this accepts meshes that intersect themselves and
doesn't need a solid check. Use `signed_distance` if you need an exact answer or a report of
points on the boundary.

## What to prepare

Choose the index and feature storage at capture time. Use
`Preparation::storage` to size the buffers. Changing the requested
storage calls for a new capture. A [solid check](#solid-diagnostics)
can reuse a capture with features and an index.

| Capability | Data to retain | Consumers |
|---|---|---|
| Surface snapshot | Original triangle positions, face IDs, source version and capture status | Projection and unsigned distance |
| Feature geometry | Source vertex IDs and directed edge IDs per corner | Closest-feature queries, cuts and attribute transfer |
| Spatial index | Mesh and triangle bounding boxes, Nibe BVH nodes and optional refit data | Nearest point, ray, box overlap and candidate pairs |
| Solid diagnostics | Component labels, boundary and orientation checks, degenerate faces, self-intersection reports and shell nesting | Containment, signed distance and solid Booleans |

Derive normals and areas from the captured triangle with
[`normal_area`](../shaders/spatial/prepared.wesl).
Save source identities before the working mesh can change. If a later
operation needs connectivity or attributes absent from the snapshot,
require matching source buffers or a new capture. Never look up an old
face ID in a newly compacted mesh.

## WESL storage and generation

One Rust handle groups the buffers and keeps them
alive. On the GPU a mesh slot selects a descriptor in a batch. Store
indices in that descriptor and pass the arrays as separate storage
pointers to library functions. Only the application or packaged kernel
declares bindings.

```wesl
import pecania::surface::capture::SurfaceReport;
import pecania::geom::source::SourceTriangle;
import nibe_gpu::spatial::bvh::{Bvh, BvhNode};

struct PreparedDesc {
    capture: SurfaceReport, // 44 bytes, copied at publication
    tree: Bvh,              // node offset and live leaf count
    epoch: u32,             // capture counter for this slot
    ready: u32,             // completed capabilities
    status: u32,            // overall preparation state
}

struct FaceFeatures {
    vertices: vec3u,        // source IDs in corner order
    reserved0: u32,
    edges: vec3u,           // packed face-edge words, including direction
    reserved1: u32,
}

struct PointJob {
    point: vec3f,
    mesh: u32,
    max_d2: f32,
    epoch: u32,
}

struct QueryHit {
    point: vec3f,
    distance_squared: f32,
    barycentric: vec3f,
    face: u32,
    status: u32,
    epoch: u32,
    tested: u32,
    visits: u32,
}
```

| GPU storage | Array stride | Address |
|---|---:|---|
| `PreparedDesc` | 64 B | Mesh slot |
| `SourceTriangle` | 64 B | `capture.base + local_face` |
| Nibe `BvhNode` | 64 B | `tree.offset + relative_node` |
| Optional `FaceFeatures` | 32 B | Same row as the triangle |
| `PointJob` and `QueryHit` | 32 B and 48 B | Query index |
| `PointWinding` | 16 B | Query index |
| `RayJob` and `RayHit` | 48 B each | Query index |
| `BoxJob` and `BoxReport` | 32 B and 16 B | Query index |
| Overlap face IDs | 4 B | `job_index * capacity + candidate` |

Use a typed array per binding across the batch. Address captured
features with the original local IDs. Keep the projection kernel's
scaled area vector distinct from a physical area or a unit normal.

### Generate on the GPU

The [preparation functions](../shaders/spatial/prepare.wesl) use a
linear group per mesh. Call `begin_snapshot`, `capture_surface`,
`gather_surface`, then for an index `sort_surface`, `plan_surface` and
`fit_surface` in separate dispatches. Sorting needs four scratch words
per lane. Capture, gather and fit need one. Keep all inputs unchanged
throughout. Zero descriptors initially. Reserve disjoint item, sorted
item and node ranges with a common start offset per mesh. The fit
publishes the index. An empty tree needs no fit. A [query](../shaders/spatial/prepared.wesl) uses one
independent lane. A failed or unfinished index prevents a scan on
that slot as well. Omit `.with_index()` for a scan-only snapshot.

1. **Reserve.** Rust or the application reserves disjoint ranges using
   known capacities. Bound leaf capacity by the smaller of face capacity
   and the capture limit. Reserve node capacity with `bvh_node_count`.
   Use checked sizes and validate binding limits. Live counts stay on
   the GPU. Dispatch to capacity with guards or use indirect dispatch.
2. **Invalidate and capture.** Before overwriting any prepared rows,
   advance the slot's epoch, clear readiness and mark preparation pending.
   Retire a slot on counter exhaustion. Order the existing
   [capture kernel](../shaders/kernels/surface/capture.wesl) next, with
   one workgroup per mesh. It writes source triangles and reports.
   Gather optional identities while the same topology is still available.
3. **Build.** Check the capture report and compact usable triangles
   into `BvhItem` rows in face order, keeping the original face ID as
   the leaf ID. Empty boxes violate the tree contract. Check the emitted
   count against `capture.usable`. Sort the rows into a second array by
   their position along a [Morton curve](https://en.wikipedia.org/wiki/Z-order_curve),
   so that nearby triangles share a branch whatever their order in the
   mesh. Equal positions keep face order. The sort can borrow the node
   storage, which the fit then fills. Keep the unsorted rows for a
   [refit](#refresh-after-moving-vertices). Build the plan and fit the
   bounds in separate dispatches. One fit dispatch covers every level of
   the tree. Skip empty trees.

   For a large mesh, `sort_surface_step`, `plan_surface_step` and
   `fit_surface_step` build the same tree with many workgroups. Rust uses
   them for a mesh with room for at least 8,192 triangles and an eighth of
   the batch. A million triangles then take 65 ms to prepare on an M1 Max
   instead of 549.
4. **Publish.** Check the capture stamp, epoch, output ranges and stage
   statuses. One lane per mesh publishes the descriptor. Set only the
   bits for complete capabilities. A failed recapture cannot authorize
   old nodes over new triangles. Keep the raw capture writer private to
   the prepared handle or require explicit invalidation on external writes.
5. **Query repeatedly.** Each lane checks the job's slot, epoch, status
   and required bits. Use `d.tree` to traverse and read
   `triangles[d.capture.base + q.id]` for each candidate. Return the
   winning leaf ID, since `project_triangle` alone reports face zero.
   No access to live positions or topology is needed for this query.

### Binding and memory budget

A nearest-point kernel binds descriptors, triangles, nodes, jobs and
results. The Rust kernel adds two more, for its settings and the order in
which to search. The custom picker binds features instead of both. The descriptor
embeds the report so this path does not bind the original report array.
Stage accelerated hits in a separate dispatch before [publishing a
whole mesh](projection.md#project-a-whole-mesh-in-wesl).

For Boolean pairs, put both operands in the same batch or [pack
captures together](mesh_booleans.md#record-the-passes). Check [binding
sizes and device limits](boolean_dispatch.md#storage-buffers) for the
chosen construction.

For 100,000 allocated faces with one usable triangle per slot, triangles
and nodes occupy about 12.2 MiB together. Features add 3.1 MiB. Items,
sorted items and plan add 7.6 MiB during construction. These estimates exclude
scratch, source buffers, reports and query output. For the storage and
query-time tradeoff, see the [snapshot layout comparison](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/prepared_benchmark.md#isolate-the-representation).

### Query contract

WESL callers can supply their own storage and consume results in a
subsequent dispatch. Keep per-query results separate from per-mesh
preparation status.

| Query | Result |
|---|---|
| Closest point and unsigned distance | Point, squared distance, source face, barycentric weights and closest vertex, edge or face |
| Raycast | Hit parameter, face, weights and facing within the requested interval |
| Box overlap | Candidate source IDs with conservative overlapping bounds |
| Surface intersection and self-intersection | Confirmed triangle pairs or a bounded any-hit result |
| Containment | Inside, outside, on the boundary or unresolved |
| Signed distance | Distance in local length units and classification status |

Distinguish bounding-box overlap, actual surface intersection and solid
overlap. A fully enclosed cutter can have zero crossing pairs and still
remove material. Keep two-mesh cuts and labels in a separate
[prepared pair](mesh_booleans.md#record-the-passes)
so a fixed operand is reusable with different cutters.

Bound traversal, pair counts and output storage. Report incomplete work
or a capacity requirement separately from a complete miss. Leave other
meshes usable and allow a retry with larger buffers.

For custom queries, preserve the inclusive limit and lower-ID tie rule
when using [Nibe's BVH](https://github.com/phayes/nibe/blob/db9e421b/docs/tutorial/bvh.md).
Compare indexed results with the bounded scan on the same capture,
especially at interval endpoints, grazing hits and ties. Nibe documents
an [unresolved Metal endpoint issue](https://github.com/phayes/nibe/blob/db9e421b/docs/known_issues.md#metal-bvh-endpoint-hits)
with constant hit values. Test endpoint-sensitive queries on the target
device and compiler. For containment,
use [`winding_at`](../shaders/spatial/winding.wesl). A nearest-hit
ray can discard crossings needed for parity.

## Solid diagnostics

The [solid preparation pass](solid_queries.md) combines topology
inspection, [triangle contacts](triangle_contact.md#check-a-whole-capture)
and per-face orientation checks in the context of all nested shells.

Record capture before validation. Use the checked handle to require
passing reports. Unchecked [Boolean inputs](mesh_booleans.md#record-the-passes)
must satisfy the same solid preconditions. A face skipped during
projection can invalidate a solid.

## On-demand signed distance

Use the [signed query](solid_queries.md#query-points) on a validated
solid. Distance is negative inside, positive outside and zero on the
boundary. A refusal supplies no distance. Keep unresolved results
distinct from boundary hits.

To blend a mesh with an analytic sphere, evaluate both distances in
the same local frame. [Compose the fields](field_composition.md#use)
and [extract the surface](field_extraction.md) on the common grid.

## Reuse and invalidation

An unchanged capture stays valid for queries about the original geometry.
A query about the **current** mesh must also match mesh identity, topology
revision, live counts and the [position buffer and generation](../examples/shaders/workgroup_smooth.wesl).
Associate every optional buffer and result with a capture generation.

| Change | Required action |
|---|---|
| Re-encode capture into the same storage | Invalidate earlier derived data and pair results, including on failed recapture |
| Move vertices without changing connectivity | Refresh triangle geometry, bounds, normals and solid checks. Refit only if the leaf mapping still matches |
| Change connectivity, reorder IDs or change usable faces | Rebuild affected identities, index and diagnostics |
| Relocate a live buffer | Rebind and verify identity and generation. A separately retained original snapshot stays usable |
| Change rigid instance placement | Transform queries to local space. Recompute a prepared pair if its relative placement changed |
| Change only UVs or materials | Keep geometry queries and refresh attribute sources before transfer |
