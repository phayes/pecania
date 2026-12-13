# Cotangent weights and vertex curvature

[Run the query](../README.md#measure-cotangent-weights-and-curvature)
on published positions and validated, oriented triangle topology.
The [Rust pass](../src/workgroup/gpu/curvature.rs) and [standalone WESL](../examples/shaders/workgroup_curvature.wesl)
use the same [measurement functions](../shaders/workgroup/curvature.wesl).

## What the numbers mean

One edge gets half the sum of the cotangents of its opposite angles.
A boundary edge has one term. These weights are dimensionless. An
obtuse opposite angle contributes a negative value. A right angle
contributes zero. Preserve the sign when using these values for a
Laplacian. Treating them as probabilities or positive averaging weights
can give unexpected motion.

Each vertex receives a third of each incident triangle's area. These
choices match Geometry Central's [cotangent weights and vertex dual
areas](https://geometry-central.net/surface/geometry/quantities/#edge-cotan-weight).
For an interior vertex i at position pᵢ, let Aᵢ be this area, wᵢⱼ the
weight on edge ij and θ the incident corner angles.

| Quantity | Definition | Units |
|---|---|---|
| Angle defect δᵢ | 2π − Σθ | radians |
| Gaussian estimate | δᵢ / Aᵢ | inverse length squared |
| Mean curvature normal | Σⱼ wᵢⱼ (pᵢ − pⱼ) / (2 Aᵢ) | inverse length |

For a regular octahedron on a sphere of radius R the mean curvature
normal points outward and has magnitude 1/R. Reversing face winding
does not change it. On nearly flat regions the vector can be dominated
by rounding error. For lighting, use the [oriented normals](../README.md#smooth-a-surface-and-refresh-vertex-normals).

At a boundary vertex the integrated intrinsic turn is π − Σθ.
The edge sum includes a boundary contribution there, so the API omits
both pointwise estimates. A flat square has a turn of π/2 at each corner.
Its total turn is 2π even though the interior is flat. Isolated vertices
have no incident area. They contribute nothing to the surface totals.

These are discrete estimates. Sampling and triangulation matter for
[pointwise curvature from angle defects](https://www.sciencedirect.com/science/article/pii/S0167839603000773).
For instance, the angular defect of each vertex of the regular unit
octahedron is 2π/3. Dividing by its barycentric area gives π/√3, even
though the smooth unit sphere has Gaussian curvature 1.

## How a workgroup evaluates a mesh

1. Each lane processes a share of the faces. The three corners share
   one cross-product magnitude and one decision about whether the face
   is usable. The face row holds three cotangents in face order and
   the area. A zero area marks the entire row unusable.
2. After a storage barrier, lanes visit edges and gather the opposite
   corners of their incident faces. The face slot of the edge is the
   start corner, so the opposite corner is two slots ahead modulo three.
3. After another barrier, each lane walks the incident edges of its
   vertices. A fan crosses each incident triangle once. The last
   boundary edge contributes a weight and has no further face.
4. Nibe reductions count undefined edges and vertices, and the same
   [publication check](../shaders/workgroup/smooth.wesl) used by
   normals records the exact source version or a failure.

One group owns the mesh for all phases. A later group must wait for an
ordered dispatch. The default pass uses eight storage bindings, two
ordinary workgroup scratch words per lane, 16 temporary bytes per face,
8 output bytes per edge, 32 per vertex and 40 per mesh. The first three
costs for mesh elements apply to capacity, including spare rows.

The [application shader](../examples/shaders/workgroup_curvature.wesl)
chooses its walk limit in the shader and spends one binding on a lock
mask. It pins boundaries, undefined and isolated vertices, and interior
vertices with an absolute defect of at least 0.25 radians. This is an
example policy. The threshold applies to integrated angles and can
change behavior under refinement.

## Numerical limits and failures

Use finite f32 coordinates with finite edge differences. A triangle
must satisfy both conditions.

- Its largest absolute coordinate difference on any edge is between
  2⁻³⁰ and 2³⁰ inclusive. Rescale coordinates before publication if needed.
- Its shortest altitude exceeds 1/4096 of its longest edge. This limits
  extreme cotangents. Rounding near the threshold can change the result.
  In a tilted, thin triangle the cross product subtracts nearly equal
  products. Relative errors in area and large weights can be of order
  10⁻⁴ near the cutoff. The tests allow 2 × 10⁻⁴ for those cases.

The shader scales edge differences by a power of two and crosses the
two shorter edges. A failed check makes all three incident edges and
vertices undefined. Other neighborhoods in the mesh remain usable.
Inspect each row's variant. Zero-filled storage is never a valid result.

For each usable corner, the shader converts the angle to radians in
units of 2⁻²⁸ and adds those integer counts with Nibe's unsigned 64-bit
operations. It rounds a quarter turn once to 421,657,428 ticks, then
subtracts the sum from two or four such turns before returning to f32.
That makes two right angles at a straight boundary and four around
a flat interior vertex cancel exactly. This removes dependence on the order of addition
for fixed angle values. It does not make trigonometry exact. The
[WGSL accuracy rules](https://www.w3.org/TR/WGSL/#floating-point-accuracy)
allow variation in `atan2`. A zero or subnormal cotangent uses a
rounded right angle directly. Dividing a small, noisy defect by an
even smaller area can amplify errors.

A stale source, insufficient scratch, an undersized binding or an
incomplete fan walk invalidates every result for that mesh. Read live
reports and compare the topology and position stamp before reuse.

## Checks

[The tests](../tests/flat_curvature.rs) scatter contributions from
triangles in f64, computing angles by inverse cosine. They compare
each edge and vertex with the Rust pass and two application paths on
Metal. The fixtures include an irregular translated octahedron, reversed
winding, scales at and outside both limits, a negative interior weight,
a collinear neighbor, angles near the cutoff and long flat and folded fans.
Two small planar fans with exact right angles check zero turn and zero
Gaussian curvature directly at the lower scale limit.

For each mesh with complete measurements, interior defects plus boundary
turns should sum to 2π times the [surface Euler characteristic](../README.md#inspect-surface-topology).
The tests check this identity and exercise failure recovery after an
unpublished source, short walks, missing scratch, short buffers and
changes of topology or position generation.
