# Phase 3.6a. Prepared geometry

**BLUF.** Capture a surface once and let each consumer request the
capabilities it needs. A ray picker can use an open mesh. A Boolean
cutter needs solid classification. A smooth blend can ask for signed
distance at individual points. All three can reuse the same triangle
data and spatial index.

This guide covers [3.6a](../ROADMAP.md#phase-36-prepared-geometry-direct-mesh-booleans-and-sdfs)
and the [3.5c reference surface](projection.md). See the
[Metal measurements](prepared_benchmark.md) for when to add an index.
The [phase plan](roadmap_mopmesh_sdf.md) covers cutting and extraction.

## Query a snapshot

The first 3.6a queries cover unsigned nearest points, two-sided
[ray picking and box overlap](#pick-a-face-or-list-box-candidates). Use a
validated GPU batch and its positions. The example records a capture
and two queries in one submission. Supply a storage buffer of
`PointJob::words()` rows, one per query. Each job names the mesh slot
and a nonzero capture epoch. For example, `PointJob::new(0, 1, [1., 2., 3.])`
targets the first capture of mesh zero. Set `max_distance_squared` to
restrict the search. A point exactly at the limit qualifies.

```rust
use mopmesh::workgroup::gpu::Preparation;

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

The [GPU checks](../tests/flat_prepared.rs) compare the BVH with a
scan and a double-precision reference. They cover skipped faces, ties,
an exact limit, nonzero offsets, stale jobs and a failed recapture.
The index uses equal keys in face order. See [solid queries](solid_queries.md)
for containment and signing, and the [benchmark](prepared_benchmark.md)
for experimental build orders and snapshot layouts.

### Refresh after moving vertices

`Preparation::with_index()` rebuilds every time. Use `with_refit()`
to build the same index and let each mesh reuse its branch plan.
Publish the updated positions and call `prepared.encode` again. The
GPU refreshes all triangles, features, leaf boxes and internal bounds.
The planning dispatch skips branch construction for an eligible mesh.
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
epoch separately. [The GPU test](../tests/support/prepared_refit.rs)
compares node words with a full rebuild across ten captures and checks
that unrelated meshes in the batch can still refit.

### Pick a face or list box candidates

Use one job per lane with the same allocation and epoch rules as
nearest points. Pack each job with its `words()` method. All three
queries accept a scan-only snapshot. For a custom WESL caller the
[spatial functions](../shaders/workgroup/spatial.wesl) take the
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

The ray walk keeps the original interval, visits all candidate leaves
and selects a face using Nibe's triangle test. Both paths use the same
conservative leaf box test. `RayHit::tested` counts the subsequent
triangle tests. The picker moves the ray origin closer to distant
faces before subtracting it from the corners. A power-of-two scale
protects the area check on tiny faces. Compare `raycast_scan` on the
same jobs. As with
[sheared ray tests](https://jcgt.org/published/0002/01/05/), rounding
near edges, interval endpoints and grazing directions can change a
hit. At extreme distance-to-size ratios even an interior hit can
be lost or a miss can appear to hit. Coplanar rays can miss.
Use this for picking. Solid membership needs a separate
crossing rule and ambiguity handling.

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

## What to prepare

Extend the existing [Rust reference surface](projection.md#reuse-a-surface-from-rust)
and its WESL capture. Keep the 64-byte `SourceTriangle` rows and
[capture reports](../src/workgroup/surface.rs) usable by the bounded
scan. Put optional data in separate buffers. Plan and report their
storage costs before recording the work.

Choose the index and feature storage at capture time. Add contact
checks to an indexed snapshot with features, or prepare a checked
solid from the outset. Changing storage capabilities calls for a new
capture. Attaching an index later, hierarchical winding data and
persistent pseudonormal buffers remain possible extensions. Compare
[Warp's optional winding support and refit](https://nvidia.github.io/warp/latest/api_reference/_generated/warp.Mesh.html).

| Capability | Data to retain | Consumers |
|---|---|---|
| Surface snapshot | Original triangle positions, face IDs, source version and capture status | Projection and unsigned distance |
| Feature geometry | Source vertex, edge and corner IDs, oriented face normals and areas | Closest-feature queries, cuts and attribute transfer |
| Spatial index | Mesh and triangle bounding boxes, Nibe BVH nodes and optional refit data | Nearest point, ray, box overlap and candidate pairs |
| Solid diagnostics | Component labels, boundary and orientation checks, degenerate faces, self-intersection reports and shell nesting | Containment, signed distance and solid Booleans |
| Feature pseudonormals | Unit face normals, incident-face sums per edge and angle-weighted sums per vertex | Optional fast sign classification |

Derive normals and areas from the captured triangle data where practical.
Save source identities before the working mesh can change. If a later
operation needs connectivity or attributes absent from the snapshot,
require matching source buffers or a new capture. Never look up an old
face ID in a newly compacted mesh.

## Compare snapshot layouts

The public layout keeps expanded triangles. The [indexed trial](prepared_benchmark.md#isolate-the-representation)
uses a 16-byte row per face (three vertex IDs and flags) and shared
16-byte position rows copied at capture time. It saves space at
the cost of slower nearest queries. See the [three-mesh-bvh WebGPU accessors](https://github.com/gkjohnson/three-mesh-bvh/blob/master/WEBGPU_API.md).

At one million triangles and half a million vertices, expanded geometry
uses 64 MB and indexed geometry uses 24 MB before the BVH, optional
features or scratch. The benchmark compares closest queries, ray
hits and box candidates on smaller meshes.

## WESL storage and generation

**Current layout.** One Rust handle groups the buffers and keeps them
alive. On the GPU a mesh slot selects a descriptor in a batch. Store
indices in that descriptor and pass the arrays as separate storage
pointers to library functions. Only the application or packaged kernel
declares bindings. No change to the packed `MeshWords` topology is needed.

```wesl
import mopmesh::workgroup::surface::SurfaceReport;
import mopmesh::workgroup::projection::SourceTriangle;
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
| Existing `SourceTriangle` | 64 B | `capture.base + local_face` |
| Nibe `BvhNode` | 64 B | `tree.offset + relative_node` |
| Optional `FaceFeatures` | 32 B | Same row as the triangle |
| `PointJob` and `QueryHit` | 32 B and 48 B | Query index |
| `RayJob` and `RayHit` | 48 B each | Query index |
| `BoxJob` and `BoxReport` | 32 B and 16 B | Query index |
| Overlap face IDs | 4 B | `job_index * capacity + candidate` |

Use a typed array per binding across the batch. Keep full-mesh bounds,
allocation ranges, diagnostic counts and trusted-input flags in auxiliary
per-mesh tables. Give edge and vertex pseudonormals separate ranges of
`vec4f` rows (16 bytes each). Use original local IDs with the captured
edge and vertex bases. Keep the projection kernel's scaled area vector
distinct from a physical area or a unit normal.

### Generate on the GPU

The [preparation functions](../shaders/workgroup/prepare.wesl) use a
linear group per mesh. Call `begin_snapshot`, `capture_surface`,
`gather_surface`, then for an index `plan_surface` and `fit_surface`
in separate dispatches. Capture and gather each need one scratch
word per lane. Keep all inputs unchanged throughout. Zero descriptors
initially. Reserve disjoint item and node ranges with a common start
offset per mesh. The last fit publishes the index. An empty tree
needs no fit. A [query](../shaders/workgroup/prepared.wesl) uses one
independent lane. The full design below also covers future stages.
The initial build publishes the requested capabilities together.
A failed or unfinished index prevents a scan on that slot as well.
To use only the capture, omit `.with_index()` and build a scan-only
snapshot. The standalone 3.5c projection pass remains available.

1. **Reserve.** Rust or the application reserves disjoint ranges using
   known capacities. Bound leaf capacity by the smaller of face capacity
   and the capture limit. Reserve node capacity with `bvh_node_count`.
   Use checked sizes and validate binding limits. Live counts stay on
   the GPU. Dispatch to capacity with guards or use indirect dispatch.
2. **Invalidate and capture.** Before overwriting any prepared rows,
   advance the slot's epoch, clear readiness and mark preparation pending.
   Retire a slot on counter exhaustion. Order the existing
   [capture kernel](../shaders/kernels/surface_capture.wesl) next, with
   one workgroup per mesh. It writes source triangles and reports.
   Gather optional identities while the same topology is still available.
3. **Build.** Check the capture report and compact usable triangles
   into `BvhItem` rows in face order, keeping the original face ID as
   the leaf ID. Empty boxes violate the tree contract. Check the emitted
   count against `capture.usable`. Build the plan and fit the bounds in
   [ordered dispatches](#build-and-reuse). Skip empty trees. Guard each
   mesh's refit levels when the batch uses a common dispatch schedule.
4. **Enrich.** Run requested feature, diagnostic and sign passes over the
   same snapshot. Use separate dispatches for dependent stages. Only
   temporary reductions and scans need workgroup scratch. A query's
   traversal cursor lives in function-local state.
5. **Publish.** Check the capture stamp, epoch, output ranges and stage
   statuses. One lane per mesh publishes the descriptor. Set only the
   bits for complete capabilities. A failed recapture cannot authorize
   old nodes over new triangles. Keep the raw capture writer private to
   the prepared handle or require explicit invalidation on external writes.
6. **Query repeatedly.** Each lane checks the job's slot, epoch, status
   and required bits. Use `d.tree` to traverse and read
   `triangles[d.capture.base + q.id]` for each candidate. Return the
   winning leaf ID, since `project_triangle` alone reports face zero.
   No access to live positions or topology is needed for this query.

### Binding and memory budget

A nearest-point kernel binds descriptors, triangles, nodes, jobs and
results. The Rust kernel adds a sixth binding for mode and job count.
The custom picker uses that slot for features instead. The descriptor embeds the
report so this path does not bind the original report array. Leave the
existing eight-argument projection pass intact. Stage accelerated hits
in a separate dispatch before whole-mesh publication.

For Boolean pairs, put both operands in one batch where possible. Count
overlaps per source face, prefix-sum the counts, check required capacity
and emit pairs of local face IDs (8 bytes per pair). One overlap pass can
bind descriptors, source triangles, target nodes, pair jobs, offsets,
pair output and reports. If operands live in separate batches, split
the descriptor binding in two. Defer feature and attribute reads to the
cut pass. Check actual device limits for every pass.

For 100,000 allocated faces with one usable triangle per slot, triangles
and nodes occupy about 12.2 MiB together. Features add 3.1 MiB. Items
and plan add 4.6 MiB during construction. These estimates exclude
sorting, scratch, source buffers, reports and query output.

### Earlier prototype evidence

An isolated WESL consumer using MOPMesh `9d12535` and Nibe `97f8c66`
linked and passed Naga validation. The storage strides above match the
compiled layouts. A five-binding Metal smoke test generated triangles,
built and fitted a two-leaf tree, then selected face IDs. It checked
both faces, a tie, a stale epoch, a radius miss and an inclusive endpoint.
The host supplied the descriptor and leaf boxes. The current
implementation publishes them on the GPU. The small case left
Nibe's endpoint issue open.

### Query contract

Expose the same operations from binding-free WESL and Rust command
encoders. Rust plans buffers and dispatches. WESL callers can supply
their own storage and consume results in a subsequent dispatch. Keep
per-query results separate from per-mesh preparation status.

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
[prepared pair](roadmap_mopmesh_sdf.md#36d-region-classification-and-direct-mesh-booleans)
so a fixed operand is reusable with different cutters.

Bound traversal, pair counts and output storage. Report incomplete work
or a capacity requirement separately from a complete miss. Leave other
meshes usable and allow a retry with larger buffers.

### Optional preparation for tolerant cuts

For the [3.6d experiment](roadmap_mopmesh_sdf.md#tolerance-aware-direct-booleans),
compare on-demand refinement against preparing coarser meshes for repeated
cuts. Keep the full snapshot. Try separate buffers for coarse triangles,
their source patch IDs, conservative deviation bounds and local feature
separation. Measure build time and bytes before adding a public capability.

Keep exact queries on the original index. For coarse traversal, bound
the entire source patch and include the reach of permitted edits when
looking for nearby features. Test gaps between disjoint boxes against
an all-pairs reference. Descend to the original triangles wherever a
bound is insufficient. A BVH refit alone cannot refresh deviation or
separation bounds after a vertex moves.

Keep tolerances on the job. Key derived pair data by the settings and
resolution that affected it, including the operation for edits specific
to one result. Test a coarse union followed by an exact subtraction on
the same inputs. The original snapshots and exact pair must remain usable.

## Reuse Nibe's BVH

The [Nibe BVH guide](https://github.com/phayes/nibe/blob/97f8c66/docs/tutorial/bvh.md)
describes the builder and stackless queries in the checkout reviewed
at `97f8c66`. [Cargo.toml](../Cargo.toml) pins both build and runtime
dependencies to this Git revision. The registry package with the same
version lacks the BVH modules.

### Build and reuse

- Attach an optional index to the [3.5c reference surface](projection.md).
  Make a conservative box for each usable source triangle. Preserve the
  mesh-local face ID in each `BvhItem` even when sorting. Use separate
  item and node ranges and a `bvh_view` per mesh.
- Use equal keys in face order. The [benchmark](prepared_benchmark.md#separate-tree-construction-from-job-order)
  compares sorting on unsigned
  Morton keys from `bvh_item` using one scene box per mesh. MOPMesh
  supplies ordering, storage, dispatches and the mapping back to faces.
  Separately compare input, Morton and BVH leaf order for query dispatch.
  Count node visits and primitive tests, include sorting and scattering
  costs, and verify identical candidate sets. [NVIDIA's traversal study](https://developer.nvidia.com/blog/thinking-parallel-part-ii-tree-traversal-gpu/)
  motivates testing query order independently of tree construction.
- For moving points, test whether rechecking the previous winning
  triangle gives a useful initial search radius. Use its ID only on
  the same snapshot and recompute the distance at the new point.
  Include the lookup cost and retain the lower-ID tie rule. Compare
  [CGAL's distance query hints](https://doc.cgal.org/Manual/4.0/doc_html/cgal_manual/AABB_tree_ref/Class_AABB_tree.html).
- Run `bvh_build_plan` once, then `bvh_refit` in ascending level order,
  with distinct parameters per dispatch. Skip empty trees. Use level zero
  for a singleton. For larger trees use the first `ceil(log2(count))`
  levels for all-equal keys or levels 0–63 for arbitrary sorted keys.
  These passes write independent node rows. Multiple dispatches need
  no cross-patch topology coordination.
- Budget 32 bytes per item plus 16 bytes of plan and 64 bytes of nodes
  per `bvh_node_count(count)` entry. Queries retain nodes and source
  geometry. For position-only updates with unchanged leaf order and
  count, benchmark retaining the plan and refitting new boxes. Rebuild
  when that mapping changes. Invalidate prepared pairs on either change.

### Query and validate

- For Boolean candidates, use `bvh_overlap` and `bvh_overlap_next`.
  Touching boxes count. Test actual triangles before constructing cuts.
- For projection, use `bvh_nearest` with a conservative finite squared
  limit. Score candidates with `project_triangle` and pass the squared
  distance to `bvh_nearest_accept`. Use the winning source ID and its
  barycentric weights. Compare against the bounded scan, including equal
  distances. A skipped invalid row must never turn a refusal into success.
- For containment, enumerate all relevant ray candidates. A closest-hit
  query that tightens the upper bound would discard later crossings.
  MOPMesh owns triangle tests, shared-edge and vertex rules, cavity
  orientation and explicit on-surface or unresolved results.
  [Topology inspection](../README.md#inspect-surface-topology) alone
  cannot establish a nondegenerate, consistently oriented solid without
  self-intersections.
- Reproduce Nibe's [Metal endpoint cases](https://github.com/phayes/nibe/blob/97f8c66/docs/known_issues.md#metal-bvh-endpoint-hits)
  on each target compiler and GPU. With strict Metal math on the
  pinned fork, both constant-value controls still produced ID 0
  instead of 3, including with nodes read from storage. The [MOPMesh
  tests](../tests/flat_prepared.rs) compute distances from captured
  triangles and pass the inclusive-limit and tie checks. This does
  not resolve the constant-value issue. Check grazing rays, ties,
  empty trees and nonzero offsets.
  Keep the scan available until each accelerated query passes independently.

## Solid diagnostics

The [solid preparation pass](solid_queries.md) combines topology
inspection, [triangle contacts](triangle_contact.md#check-a-whole-capture)
and per-face orientation checks in the context of all nested shells.

1. Reuse [topology inspection](../README.md#inspect-surface-topology)
   and [component labels](../README.md#label-connected-components).
   Report boundaries and invalid fans. Require a closed, consistently
   wound manifold for solid queries.
2. Check nonfinite coordinates, repeated positions within a face,
   zero area and unsupported near-degeneracy. A face skipped during
   projection can invalidate the boundary of a solid.
3. Enumerate self-overlap candidates once per unordered pair. Exclude
   the expected shared vertex or edge from the contact test. Still
   detect adjacent triangles overlapping beyond that shared feature.
   Share triangle contact tests with [3.6b](roadmap_mopmesh_sdf.md#36b-robust-intersection-predicates-and-constructions).
4. Check component orientation against nesting, including shells around
   cavities. Return affected feature IDs and distinguish an unchecked
   property from one that passed. Allow explicitly trusted input, and
   record which properties the caller supplied.

The intersection tests use a small all-pairs CPU reference.
The GPU diagnostics need only contact decisions. Phase 3.6b adds
construction and ordering, then 3.6c builds the curves and splits faces.

## On-demand signed distance

The [current classifier](solid_queries.md#crossing-rule) uses exact
projected edge signs and symbolic tie breaking. Use the same call
for containment and signed distance. See the [pseudonormal
comparison](solid_queries.md#compare-nearest-feature-signs).

For a point, find the closest surface feature and distance. Return zero
on the boundary, negative inside and positive outside. Specify the
boundary tolerance and numerical range. Keep unresolved classification
distinct from zero. Do not infer a solid from an open surface.

Use ray parity with an explicit crossing rule as the initial classifier.
Compare an optional pseudonormal path on oriented solids. At a face use
its outward unit normal. At an edge sum the incident unit normals. At a
vertex weight each incident unit normal by its corner angle. Test the
sign of the dot product with the vector from the closest point to the
query. Shading normals have different weights. For ambiguous feature
ties or unsuitable normals, use a checked crossing test. If a ray meets
an edge or vertex ambiguously, retry with a bounded, deterministic set of
alternate directions. Return unresolved when exhausted. Compare
[CGAL's boundary retries](https://doc.cgal.org/5.6.3/Polygon_mesh_processing/classCGAL_1_1Side__of__triangle__mesh.html)
and [libigl's precomputed pseudonormals](https://github.com/libigl/libigl/blob/main/include/igl/signed_distance.h).
Direct cuts still need their own coplanar and contact rules.

**Example.** To blend a prepared mesh with an analytic sphere, evaluate
both distances at each requested point in a common coordinate frame.
Apply Nibe's smooth union and pass that value to the
[extractor](roadmap_mopmesh_sdf.md#36e-compare-surface-extractors).
Test batched queries and a custom WESL evaluator. Count the actual
samples and temporary storage. Extraction may visit every grid point,
but it need not retain a separate volume of distances for the mesh.
Persistent mesh-to-SDF baking remains unscheduled.

## Reuse and invalidation

An unchanged capture stays valid for queries about the original geometry.
A query about the **current** mesh must also match mesh identity, topology
revision, live counts and the [position buffer and generation](../README.md#smooth-a-surface-and-refresh-vertex-normals).
Associate every optional buffer and result with a capture generation.

| Change | Required action |
|---|---|
| Re-encode capture into the same storage | Invalidate earlier derived data and pair results, including on failed recapture |
| Move vertices without changing connectivity | Refresh triangle geometry, bounds, normals and solid checks. Refit only if the leaf mapping still matches |
| Change connectivity, reorder IDs or change usable faces | Rebuild affected identities, index and diagnostics |
| Relocate a live buffer | Rebind and verify identity and generation. A separately retained original snapshot stays usable |
| Change rigid instance placement | Transform queries to local space. Recompute a prepared pair if its relative placement changed |
| Change only UVs or materials | Keep geometry queries and refresh attribute sources before transfer |

## Acceptance checks

- **Surface queries.** Compare the indexed path to the 3.5c scan and its
  [independent reference](../tests/support/closest.rs). Cover empty and
  singleton trees, tied IDs, spare rows, invalid inputs and multiple
  meshes. Confirm that projection on an open sheet needs no solid data.
- **Solid queries.** Check a box against analytic distances, including
  face, edge and vertex regions. Compare concave solids, disjoint shells
  and a cavity with independent CPU classifications. Test reversed
  winding, an open seam, self-intersections and unresolved contacts.
- **Consumers.** Run a Rust batch and a downstream WESL consumer. Repeat
  after edits, growth and recapture. Compare refit with rebuild. Force a
  short buffer in one mesh and verify its neighbors and the retry.
  [The growth test](../tests/support/prepared_refit.rs) queries the
  original neighbor again after a reallocation and a larger face limit.
- **Cost.** [Measure preparation time](prepared_benchmark.md) and retained bytes by capability,
  peak scratch, cold and repeated query time, and the number of queries
  needed to recover the cost of indexing. Include Metal endpoint cases
  and the observed limits of each tested backend.
