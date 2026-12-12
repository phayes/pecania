# MOPMesh: Spatial Queries and Mesh-to-SDF Roadmap

**Proposed extension to MOPMesh, informed by Gale**

## 1. Scope and rationale

[MOPMesh](https://github.com/phayes/mopmesh) is a WESL/Rust GPU triangle-mesh processing library based on RXMesh's patch/ribbon architecture. Mesh-to-SDF conversion fits its scope because it is fundamentally a mesh-derived operation. Efficient closest-surface queries and reliable sign classification are useful for remeshing, projection, attribute transfer, containment, collision proxies and rendering as well as distance-volume construction.

This is a companion proposal, not a replacement for MOPMesh's existing [implementation roadmap](https://github.com/phayes/mopmesh/blob/master/ROADMAP.md). It does not imply that these features are implemented or committed to a particular release. Gale is a separate GPU visual physics project depending on Nibe; it accepts environmental SDFs, not raw collision meshes. MOPMesh can optionally generate those SDFs. Neither project needs a mandatory dependency on the other.

```mermaid
flowchart TD
    N[Nibe: general compute primitives] --> M[MOPMesh: mesh spatial queries and conversion]
    N --> G[Gale: SDF-based visual physics]
    M -. GPU distance field data .-> G
    A[Other SDF producers / application] -. GPU distance field data .-> G
```

Solid arrows indicate upstream functionality consumed downstream; dashed arrows indicate data exchange, not package dependencies.

## 2. Existing foundations and limitations

Based on the inspected [README](https://github.com/phayes/mopmesh/blob/master/README.md) and roadmap (the latter labels its last review November 27, 2026), MOPMesh already describes GPU-resident meshes, canonical vertex/edge/face IDs, oriented manifold topology with boundaries, adjacency queries, normals and areas, patch/ribbon traversal, editable topology and caller-owned wgpu resources. GPU-built mesh input and GPU-resident query outputs are documented. These capabilities support mesh-aware queries and pseudonormal preprocessing.

The existing area-weighted vertex normals are not the angle-weighted pseudonormals needed for closest-feature sign classification. Current validation does not establish that a mesh is closed, outward oriented, non-self-intersecting or free of all geometrically degenerate triangles. Those properties must be required or checked separately for signed solid queries. Patch topology versions do not by themselves detect position changes. Current spatial acceleration performance is unverified; patch partitioning is primarily topological. The repository's existing cross-patch editing roadmap and experimental APIs should not be disrupted by this extension.

## 3. Responsibility boundaries

| Nibe (upstream reusable primitives) | MOPMesh (mesh operations) | Gale (consumer) |
|---|---|---|
| Triangle closest-point, ray intersection, AABB math | Mesh-level closest-point, ray and overlap queries | SDF-based contacts |
| Morton keys, scans, sorts, generic BVH primitives | Mesh acceleration construction and lifetime management | Collider instance transforms and motion |
| Angle and vector math | Edge/vertex pseudonormal attributes and mesh sign classification | Contact correction, friction and restitution |
| Grid indexing, sampling, gradients, encoding | Mesh voxelization and signed/unsigned distance field generation | Sampling fields through a common SDF interface |
| Generic distance transforms or propagation, if justified | Dense and narrow-band mesh-derived fields | Simulation, constraints and fields |

General-purpose volume editing, sparse volume storage frameworks, volume Boolean pipelines and fluid solvers are outside the initial scope. Consider a separate volumetric project only if a concrete requirement justifies it. Volume-to-mesh extraction may be a later complementary MOPMesh operation, but is not necessary for Gale.

## 4. Spatial query architecture

Start with general GPU-resident mesh queries, independently useful before baking volumes. Proposed APIs (illustrative, uncompiled):

```wgsl
struct MeshClosestPoint {
    point: vec3f,
    distance_squared: f32,
    barycentric: vec3f,
    face_id: u32,
    feature: u32,
    valid: u32,
};
```

Provide closest-point, unsigned distance, ray hit, overlap-AABB, containment and signed-distance queries. Define empty-mesh results, tie breaking, feature classification, degeneracies, finite coordinate requirements, query limits and distance accuracy. Signed queries should have a separate validity contract. Barycentric coordinates and canonical face IDs allow downstream attribute queries. Ray and overlap queries should specify boundary and intersection semantics.

### Acceleration alternatives

- Baseline: a flat triangle BVH with canonical face IDs and GPU-resident bounds.
- Candidate: a top-level BVH over patch AABBs, with local triangle traversal or a second hierarchy per patch.
- For each approach, compare build/refit time, query throughput, memory, divergence and locality. Evaluate coherent grid samples and incoherent point queries, with regular and irregular meshes. Count owned faces only when enumerating patches; avoid ribbon duplicates, especially for parity classification.

Nibe currently exposes Morton/grid/LBVH node-search building blocks, not a complete generic BVH pipeline. Develop reusable missing stages upstream where their contracts can remain independent of MOPMesh; keep mesh-specific leaf mapping, versioning and scheduling in MOPMesh. Avoid mandatory device-wide dependencies for an initial brute-force reference implementation.

## 5. Signed distance construction

For a query point p and closest mesh point q, unsigned distance is length(p - q). Sign must be established independently or via a valid closest-feature pseudonormal.

| Sign method | Use and limitations |
|---|---|
| Angle-weighted pseudonormals | Preferred candidate for closed, consistently outward-oriented, non-self-intersecting manifold surfaces; depends on correct closest-feature classification |
| Ray parity | Alternative/reference for closed surfaces; needs robust shared-edge/vertex crossing and degeneracy rules |
| Generalized winding number | Potential later method for imperfect surfaces; interpretation and approximation need an explicit contract |
| Voxelization and exterior flood fill | Grid-based alternative; sensitive to discretization, thin features and leakage |

For closest-feature pseudonormals, use the face unit normal for face interior, the sum of incident face unit normals for an edge, and the sum of incident face unit normals weighted by corner angle for a vertex. For a valid closed oriented surface, the sign of dot(p - q, pseudonormal) distinguishes inside and outside (negative inside). Handle on-surface values, zero normals, ties, cavities and orientation conventions explicitly. A surface with inward orientation produces the opposite convention; nested shells need a consistent solid-boundary orientation. Do not silently claim reliable signed distances for open or self-intersecting meshes. Unsigned distance is a useful separate operation.

Precompute pseudonormals as canonical face/edge/vertex attributes using MOPMesh adjacency, or benchmark patch-local staging. Invalidate them on position or topology changes. Compare signed results against analytic solids and independent CPU references. Existing vertex normals should not be repurposed as pseudonormals without changing the weighting.

## 6. Mesh-to-field pipeline

1. Accept caller-owned positions, triangle topology and a valid mesh spatial-query representation. Validate the signed-solid preconditions or require an explicit trusted-input contract.
2. Define the sampling domain in mesh-local space, including padding, sample-centre convention, dimensions and voxel spacing.
3. Build/reuse acceleration and sign attributes.
4. Dispatch one invocation per sample, query closest geometry, determine sign, encode the distance and write the caller-provided output.
5. Publish a descriptor and status in the same GPU command stream; no routine CPU readback. Optional diagnostics may be read separately.

The first dense implementation should use direct distance evaluation as a reference. Brute-force O(VT) work for V samples and T triangles is acceptable only for small fixtures. Accelerated queries are needed for practical sizes. A sampled SDF is not an exact continuous SDF after interpolation; measure errors, particularly at thin features, edges and corners. An unsigned field can serve open surfaces, but Gale's signed collision contract needs explicit thickness or another valid sign representation.

### Sampled field interoperability contract

Propose a resource-independent descriptor agreed with consumers. The actual buffer layout and texture formats remain to be designed and tested.

| Field | Meaning |
|---|---|
| Dimensions / rank | 3D volume or explicitly defined 2D field |
| Origin and spacing | Local-space sample coordinates and cell-centre convention |
| Resource / offset / stride | Caller-owned texture or buffer reference and addressing |
| Encoding | Initially f32; later quantized formats only after error and portability evaluation |
| Distance units and sign | Local-space physical length; negative inside, positive outside |
| Valid bounds and band | Where samples are valid; explicit outside-domain and truncation behavior |
| Error / approximation metadata | Sampling resolution, known bounds where available, otherwise documented limitations |
| Geometry revision | Producer generation and invalidation information |

Rigid transforms and uniform scale can be handled by consumers without regenerating local-space fields. Nonuniform scale needs a distinct distance contract. A planar cross-section of a 3D SDF is not generally the exact 2D SDF of the cross-sectional shape; define 2D conversion separately if needed. MOPMesh's immediate target is 3D closed triangle meshes. Analytical 2D/3D SDFs and application-generated 2D fields are supported by Gale without MOPMesh conversion.

Gale should receive the descriptor and resource through an application adapter, not a MOPMesh-specific mesh handle. Optional runtime adapters may wrap caller-owned resources; the core WESL packages should remain independently usable.

## 7. Memory and scaling

Dense f32 fields cost 4 bytes per sample before metadata and intermediates: 64^3 = 1 MiB, 128^3 = 8 MiB, 256^3 = 64 MiB, 512^3 = 512 MiB. Device resource limits and total scratch/acceleration memory must be checked before allocation. These are arithmetic storage costs, not measured performance.

Start with dense output. Later investigate narrow-band generation (possibly dense truncated fields before sparse storage), conservative voxelization and distance propagation. Jump flooding is approximate and should not be assumed to yield exact triangle distances or correct signs. For collision use, refine distances near surfaces and document out-of-band behavior; a narrow band must not silently turn deep penetration into a valid exterior result. Sparse bricks, quantization and compression should be driven by measured demand rather than initial requirements. Respect MOPMesh's existing initial-release 32-bit numeric representation constraint.

## 8. Dynamic mesh updates

Track both topology and geometry revisions. A vertex displacement can invalidate bounds, pseudonormals and fields without changing connectivity. Start with full refit/rebuild and field regeneration. Later evaluate dirty patches, conservative old/new bounds, incremental pseudonormal updates and partial volume regeneration. Dirty regions must account for changed nearest features, sign and narrow-band extent; an edit's local bounding box alone is insufficient for globally correct distances. Compare incremental results against full rebuilds before claiming correctness. Rigid instance motion requires no local-space rebake.

## 9. Potential upstream additions to Nibe

Audit current implementations and roadmap first; these are candidate extensions rather than a confirmed missing-feature list.

| Area | Candidate capability | Priority |
|---|---|---|
| Geometry | Closest-point feature classification, robust ray/triangle and AABB queries, conservative bounds | Early |
| Spatial | BVH construction, traversal/refit and lower-bound distance pruning | Early / scaling |
| Math | Robust angle, normal and degeneracy helpers | Early |
| Collectives | Device-wide scan, sort, compaction and segmented reductions | Scaling; already on roadmap |
| Grid and sampling | Volume coordinate mapping, trilinear sampling, boundary policies and gradients | Field generation |
| Geometry / grid | Conservative triangle-voxel overlap and rasterization primitives | Later |
| Numerics / grid | Generic Euclidean distance transforms or approximate propagation with accuracy contracts | Later |

Use explicit caller-owned memory and synchronization contracts. Nibe's workgroup primitives and existing storage-pointer portability limitations should guide implementation; do not require nonportable features for the reference path unnecessarily. Keep mesh topology and full conversion orchestration downstream.

## 10. Proposed implementation phases and acceptance gates

| Phase | Deliverable | Acceptance evidence |
|---|---|---|
| 0 | Contracts and brute-force reference queries | Analytic test solids; feature and boundary cases; GPU vs CPU reference |
| 1 | Mesh bounds, flat BVH and closest-point/overlap/ray queries | Compare with brute force; memory/build/query benchmarks |
| 2 | Pseudonormal attributes and signed distance / containment | Convex, concave and disconnected closed solids; edge/vertex ties; reject or flag unsupported inputs |
| 3 | Dense f32 3D SDF generation | Known analytic fields, error measurements, resource limits, GPU-only downstream sampling |
| 4 | Optional Gale demonstration | MOPMesh field consumed by Gale alongside analytic capsules; no routine readback or hard package dependency |
| 5 | Narrow-band output and spatial optimization | Explicit truncation semantics; flat vs patch hierarchy comparison; measured memory and speed |
| 6 | Dynamic refits and regeneration | Geometry/topology revision tests and full-rebuild comparisons |

Tests should include cubes, tetrahedra, curved tessellated solids, concave meshes, thin features, disconnected components, cavities, boundaries and intentionally invalid inputs. Test rotated and uniformly scaled instances and compare multiple grid resolutions. Check storage bounds, empty inputs, finite values, invalid normal fallbacks, capacity errors, stale resources and cross-backend portability. Use Niffer where appropriate for shader primitives. No benchmark results or cross-vendor guarantees are claimed here.

## 11. Proposed package organization

```text
shaders/
  spatial/       # bounds, acceleration, closest point, ray and overlap
  distance/      # pseudonormals, unsigned/signed queries, containment
  conversion/    # voxelize, mesh_to_sdf
runtime_shaders/ # concrete dispatches and resource bindings
examples/        # downstream query and field generation demonstrations
```

Follow MOPMesh's existing distinction between importable WESL functions and optional Rust/wgpu runtime orchestration. This layout is illustrative; align it with ongoing MOPMesh architectural changes rather than introducing duplicate subsystems.

## References and status

- [MOPMesh README](https://github.com/phayes/mopmesh/blob/master/README.md)
- [MOPMesh implementation roadmap](https://github.com/phayes/mopmesh/blob/master/ROADMAP.md)
- [Nibe](https://github.com/phayes/nibe)
- [Nibe roadmap](https://github.com/phayes/nibe/blob/master/docs/dev/roadmap.md)
- Companion document: `roadmap_gale_physics.md`

Repository observations are based on inspection of the README and roadmap on December 9, 2026, and prior inspection of relevant Nibe modules. Proposed APIs, phases and acceleration choices have not been implemented or benchmarked for this extension. This document does not modify the MOPMesh repository or its maintained roadmap.
