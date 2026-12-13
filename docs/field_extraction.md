# Extracting a mesh from samples

## Contract and comparison

Use x-fastest grids in one local frame. The origin is the position of
node (0,0,0). Dimensions count nodes. Cell size is isotropic and in the
same units as the field. Row and layer strides and the initial offset
are in f32 elements. Require a positive exterior band at least one
node wide on every side. A nonpositive value there means clipping.
Inputs and generation IDs stay immutable throughout extraction.
Treat the f32 residual after isovalue subtraction as the input to
trilinear interpolation. Accept zero and normal samples, isovalues
and residuals of magnitude at most 2³⁰. Use spacing between 2⁻³⁰
and 2³⁰ and coordinates in the geometry domain ±2³⁰. Refuse lost
steps, invalid samples and unresolved signs. Limit each job to
262,144 nodes and 65,536 output triangles.

If `report.validation_budget_exhausted()` is true, the final solid check
ran out of work. Retry the same grid with
`runtime.extract_with_budget(&values, &jobs, capacity, tests, visits)`.
The last two arguments are per-lane limits for each of the two checks.
Each accepts zero through `u32::MAX`. Zero permits no work of that kind.
Start with a bounded increase to limit the cost of each dispatch.
The default `extract` uses 8,192 triangle tests and 262,144 BVH visits.
The [validation width](boolean_validation.md) depends on output capacity,
the number of jobs and device limits. A different width can change
whether the per-lane budget is sufficient.
The [size probe](boolean_benchmarks.md#grid-and-topology-limits)
shows a successful retry. Raising the limits cannot repair invalid
geometry. Require a new `Valid` report before using the retry.

Inside means negative. To resolve exact node ties, take the limit as a
common positive infinitesimal is added to all residuals. This defines
a regularized target at a zero node. An exactly singular bilinear
saddle with nonzero corners gets a refusal. Use one linear crossing
per sign-changing edge, clamped 1/1024 of a cell from either endpoint
for geometry. A surface coincident with a sample thus moves at most
that much at the crossing, apart from arithmetic rounding. At large
coordinates even this offset can round away. Collapsed or overlapping triangles must then
fail the build or solid check. Prefer a well-scaled local frame.

Compare single-vertex Surface Nets with a conservative, topologically
checked Marching Cubes implementation. Use the same samples, clipping
test, edge interpolation and final mesh checks. For a sphere of radius
one, compare each output with the analytic sphere in both directions.
Require one component, genus zero and decreasing measured error under
refinement. Measure at vertices and face samples and in the other
direction with independent analytic surface points and nearest triangle
distances. Target errors below two cells. Test a torus, disconnected
spheres, empty and clipped cases, a missed thin feature, exact zeros,
face ambiguity, separated sheets and an interior tunnel. Score an
unresolved proof separately from geometric rejection by the mesh
builder or final solid check.

## Cell tests

Order the four corners of a grid face cyclically in global axis order.
Use the [asymptotic decider](https://cgl.ethz.ch/teaching/scivis_common/Literature/TheAsymptoticDecider.pdf)
on alternating signs, comparing the products on its two diagonals.
Compute both products exactly with Nibe's wide integer multiplication
on the mantissas and compare normalized exponents. Trace oriented
segments around each cell. The cell across a face sees the same
segments with opposite direction.

Use sufficient conditions for disk patches. If an entire face has
one sign, projection onto it meets the patch at most once per fiber.
The projected region is a sign region of the opposite bilinear face.
Similarly a parallel plane of one sign separates two such subcells.
Try the midplane first. Otherwise intersect the four intervals along
parallel edges that share a sign. Order the endpoints by comparing
products exactly. Equal endpoints count only for the exterior, which
expands under the declared positive perturbation.

If all four parallel differences along an axis have one strict sign,
the surface is a graph over the region between the signs of the
end faces (lower negative and upper positive for an increasing
field under the perturbation). No component of its complement can be
an interior island.
From any point on a bilinear face, move to the boundary along a
coordinate line without changing sign. Thus each loop bounds a disk.
The monotone test also admits equal endpoints on some edges. If any
parallel difference is strict, the derivative has that strict sign
throughout the open cell by bilinear interpolation. A boundary fiber
may be entirely zero, but all boundary crossings are regular after
the common perturbation and the face saddle test. A further sufficiently
small tilt raising only the higher end face makes every difference
strict. This keeps zero endpoints on the positive side.
Along this deformation the interior derivative stays strict, face
crossings stay regular, edge roots stay simple and vertex signs stay
fixed. Hence the same disk proof applies. If all differences vanish,
the cell just extrudes the checked bilinear end face.

Use these proofs even for a single loop. Do not assume a particular
filling merely from the boundary.

A separate symmetric case has two opposite corners of value −n and
the other six of value p (or all signs reversed), n,p positive.
Require bit-exact equality within both groups.
Reflect axes so the two corners are on the main diagonal. In cube
coordinates from −1 to 1 the equation is
`xy + yz + zx = (3p − n)/(p + n)`.
The quadratic form has one positive axis along the diagonal. For
n < 3p the surface is two disks. For n > 3p the neck is connected
and the surface is an annulus. The three crossings around each pole
enclose the main diagonal
in projection. The two triangular boundary loops wind once around the
one-sheet hyperboloid, so neither can bound a disk on that surface.
There is no additional closed interior component because a trilinear
function has no strict interior extremum.
At equality refuse the singular cone. This test guards against the
[interior ambiguity](https://www.sci.utah.edu/~etiene/pdf/mc33.pdf)
that face decisions alone miss. Refuse other unproved configurations.

## Use and failure behavior

[SampleGrid](../src/workgroup/field.rs) describes a view into a GPU
storage buffer. `SampleGrid::dense(size, origin, step)` sets x stride
one, row stride size.x, layer stride size.x × size.y, offset zero,
padding one, generation one and isovalue zero. Set individual fields
to use a subregion or a nonzero level. Strides cannot overlap. Values
in unused gaps are ignored. Generations are supplied by the caller and
echoed as a correlation ID. A write to the source requires a new
generation and a new extraction. The device cannot detect edits to
an arbitrary caller buffer.

[Runtime::extract](../src/workgroup/gpu/prepared/field.rs) takes a
slice of jobs and a shared maximum face count. A job can read the
same samples as another. The [WESL kernel](../shaders/kernels/prepared_extract.wesl)
takes one linear workgroup per job with one word of scratch per lane.
Use `FieldJob::words` for its Grid descriptors. Bind an array of vec2u
offsets with the same per-job stride (the largest sample count in the
batch). All jobs share the vertex and face capacity stride. Each job
has private ranges of vec4f positions, u32 index triples and a vec2u
count row. Use local indices. A caller implementing the same pipeline
must also build the triangles and check the stored mesh before use.
[The downstream shader test](../tests/shaders/flat_field.wesl) calls
the individual cell and face decisions directly.

1. Check all samples. Reject a clipped domain, including a zero on its
   positive padding. A surface completely missed between nodes cannot
   be detected from these data.
2. Count cells, contours and output sizes. Use a workgroup scan and
   two scratch words per node in storage to assign compact local IDs.
   Ordinary refusal needs no writes to live topology. Retry
   `Capacity` with at least the larger of the reported counts.
3. Marching Cubes shares one vertex per crossing edge. A triangular
   loop needs one triangle. For longer loops fan to the mean crossing
   position. For a certified symmetric tunnel connect the two triangular
   loops as an antiprism. Surface Nets takes the mean crossing position
   per active cell and emits a dual quad per crossing with a fixed
   upper-to-lower diagonal. Refuse multiple loops or four crossings
   on one face in this mode, since one vertex or one shared dual edge
   cannot carry those connections.
4. `Indexed` only describes intermediate triangles. Build topology
   using the indexed triangle builder and run the same simplicial,
   closure, intersection and orientation checks as direct Booleans.
   On a failed build or solid check the last pass retires that slot's
   rows. `NotSolid` means certification failed. Inspect the nested
   solid status for a resource limit, winding refusal or actual defect.
   Only consume `Valid`, including a valid empty result. A short raw
   binding with no source metadata can only return an undecodable
   resource sentinel. The runtime allocates the required metadata.

## Validation

[Strict Metal tests](../tests/flat_field.rs) compare all 256 corner
sign configurations with their complements under varying magnitudes
against independent CPU face graphs and interval tests. The sufficient
conditions certify 336 of 512. The remaining 176 give `Uncertain`.
The 256 equal-magnitude binary masks separately give 136 successes
and 120 refusals at singular face crossings.
This is a deliberate stress set. A different distribution of field
values changes the refusal rate. The face product tests include
underflow-scale normal inputs and differences of one mantissa product
unit. Symmetric tunnel tests separately verify two components, a
singular refusal and one component. The asymmetrical unproved test
returns no geometry. For each axis an ambiguous shared face switches
between one and two components, with exact equality refused.

Both methods passed the sphere, torus, disconnected spheres, empty
and clipped-domain tests. The torus had genus one and the spheres
genus zero. A sphere of radius 0.1 placed halfway between nodes at
spacing 0.25 vanished. Halving the spacing of an already sampled
field by interpolating cannot recover it. The tests also check a
strided grid, nonzero isovalue, wider padding, short raw bindings,
invalid neighbors, and growth after a capacity refusal.

## Matched measurements

**Choose Marching Cubes by default.** Both methods returned valid
solids in all six sphere settings below and improved in both directions
as the cells got smaller. Cubes kept the lower error and could represent
the disjoint disks, ambiguous faces and tunnel that single-vertex Nets
had to refuse. Choose Nets explicitly when its lower memory use, count
and completion time matter more. Neither method fills an unproved cell.
No sharp feature or attribute reconstruction is implied.

Apple M1 Max, Metal strict math, release Rust. Use a radius-one sphere
centered at (4,4,4) on 13³, 21³ or 33³ nodes. The shift is in cells
on each axis. The first error column samples mesh vertices, edge
midpoints and centroids against analytic distance. The second takes
512 Fibonacci sphere samples against the nearest output triangle in
f64. Both are measured maxima. No bound on arbitrary fields follows.

The two timing columns give median / p95 milliseconds over 21 runs
after two warmups. Timestamp just the GPU extraction dispatch and
check the intermediate counts on readback. Time the complete pass
separately from resident samples through allocation, extraction,
topology, validation and a single report readback. Size from a prior
capacity trial outside the timer. Bytes sum the requested GPU buffers
for the full job at peak, including the input, compact prefix, topology,
reports, preparation, scratch and report staging. Exclude backing-store
alignment, pipeline storage and timing instrumentation.

| Cells per radius | Shift | Method | Faces | Mesh → sphere | Sphere → mesh | Bytes | GPU extract | Full job |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | 0 | Nets | 300 | 0.07184 | 0.07195 | 147276 | 1.28 / 1.28 | 14.4 / 14.9 |
| 3 | 0 | Cubes | 484 | 0.03794 | 0.03750 | 220900 | 1.48 / 1.75 | 24.2 / 28.1 |
| 5 | 0 | Nets | 852 | 0.02403 | 0.02286 | 452916 | 4.44 / 4.72 | 38.3 / 38.9 |
| 5 | 0 | Cubes | 1544 | 0.01449 | 0.01443 | 729808 | 5.01 / 5.33 | 75.6 / 78.2 |
| 8 | 0 | Nets | 2316 | 0.00942 | 0.00913 | 1358820 | 13.78 / 14.03 | 103.3 / 104.6 |
| 8 | 0 | Cubes | 4008 | 0.00554 | 0.00554 | 2035832 | 15.50 / 15.92 | 198.5 / 203.3 |
| 3 | ½ | Nets | 384 | 0.07189 | 0.06687 | 180884 | 1.33 / 1.53 | 15.8 / 16.5 |
| 3 | ½ | Cubes | 608 | 0.04105 | 0.04093 | 270516 | 1.55 / 1.82 | 27.4 / 28.3 |
| 5 | ½ | Nets | 960 | 0.02484 | 0.02472 | 496128 | 4.61 / 4.89 | 38.4 / 39.0 |
| 5 | ½ | Cubes | 1728 | 0.01361 | 0.01377 | 803428 | 5.23 / 5.25 | 82.9 / 83.2 |
| 8 | ½ | Nets | 2496 | 0.00969 | 0.00949 | 1430840 | 14.75 / 15.10 | 106.6 / 111.4 |
| 8 | ½ | Cubes | 4160 | 0.00524 | 0.00534 | 2096652 | 16.50 / 16.82 | 205.6 / 209.0 |

The fine grid uses 143,748 bytes for samples and 287,496 for node
offsets in either method. Most of the full job time comes after or
outside the extraction kernel. Assigning each lane a consecutive range of
cells costs more in extraction alone but preserves locality in the
validation BVH. The 4008-face sphere fell from 341 to 199 ms end to
end. This change also avoided a work-budget refusal on a 12,888-face
pair of spheres without raising any validation limit. Increasing cell count affects node
storage cubically, while the builder and solid checks scale with
the actual surface and reserved capacity.

The [optional remeshing test](../tests/flat_field.rs) uses step 0.25,
15³ shifted samples, target length 0.25 and one round. Median additional
time over five runs after one warmup was 32.3 ms for Nets (624 faces
before and after) and 69.8 ms for Cubes (1040 to 1038). Both stopped
at the round budget with valid solids. This includes reference capture
and a new solid check. Remeshing remains a separate operation.

```sh
MOPMESH_BENCH=1 cargo test --locked --release --test flat_field -- --include-ignored --nocapture --test-threads=1
```
