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
steps, invalid samples and unresolved signs. The one-workgroup path handles
262,144 nodes. [Device-wide extraction](#device-wide-extraction) handles
up to 16,777,216. Both paths support up to 65,536 output triangles.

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
The [size probe](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_benchmarks.md#grid-and-topology-limits)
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

See the [WESL regression tests](../tests/niffer/flat_cells.test.wesl).

## Dual contouring

Choose `Extractor::DualContouring` when a crease or corner matters more
than the smoothing you get from the Surface Nets centroid. Given a
`Runtime`, a storage buffer of f32 samples and a command encoder, use

```rust
use pecania::workgroup::{Extractor, FieldJob, SampleGrid};

let grid = SampleGrid::dense([33; 3], [-1.6; 3], 0.1);
let job = FieldJob::new(grid, Extractor::DualContouring);
let mesh = runtime.extract(&values, &[job], 16384)?.encode(&mut encoder);
// Use the finish helper from examples/support/buffers.rs to submit and map.
let words = support::finish(&device, &queue, encoder, &[mesh.reports()])?;
let report = pecania::workgroup::FieldReport::from_bytes(bytemuck::cast_slice(&words[..16]))
    .ok_or("invalid field report")?;
if report.status == pecania::workgroup::FieldStatus::Valid {
    let points = mesh.positions().values();
    // Use the first report.vertices vec4f positions and report.faces index triples.
}
```

See the [readback helper](../examples/support/buffers.rs) and
[complete GPU test](../tests/gpu.rs).
Downstream exhaustive Rust matches on `Extractor` now need a `DualContouring` arm.
For WESL, pass `pecania::workgroup::contours::DUAL` (method 3) in `Grid`.
The counts, offsets, quad diagonals and topology refusals are the same as
Surface Nets. An ambiguous face or multiple loops need a richer topology.
Try Marching Cubes on the same grid for these cases.

At each crossing, evaluate the cell's trilinear gradient and normalize
it to give a plane normal. Fit the vertex in unit-cell coordinates, then
apply the grid transform once. For planes through points p with unit
normals n and centroid c, the quadratic error function (QEF) is

    mean(dot(n, x - p)²) + 0.01 * length(x - c)²

The small second term keeps the solution near the crossings along
underconstrained directions. On a flat patch it picks the centroid.
It also rounds sharp features. In a direction with eigenvalue λ of the
mean normal matrix, the unconstrained fit moves a fraction
0.01/(λ + 0.01) toward the centroid. This is about 2.9% for three
orthogonal planes and over half along the weak direction of two
planes with normals 10° apart.
If the stationary point leaves the inset box [1/1024, 1023/1024]³,
minimize again on its faces and edges, including corners. The inset
limits overshoot. It cannot guarantee a valid embedding or recover a
feature that the samples missed. For a folded quad or `NotSolid`
report, try Surface Nets or Marching Cubes and recheck the result.
The trilinear gradient can vary across
a voxel boundary even at a shared crossing.

For analytic gradients, call the [standalone fitter](../shaders/workgroup/dual.wesl)
inside your shader. Supply up to twelve unit-cell crossing positions
per cell (one per edge) and corresponding finite normals in the field domain.
Magnitudes need not match. The fitter skips zero and all-subnormal normals and returns
the cell center when none contribute.

```wesl
import pecania::workgroup::dual::{Qef, add_plane, fit};

fn crease() -> vec3f {
    var q: Qef;
    add_plane(&q, vec3f(0.2, 0.0, 0.4), vec3f(1, 0, 0));
    add_plane(&q, vec3f(0.0, 0.6, 0.8), vec3f(0, 1, 0));
    return fit(q);
}
```

For background, see Schaefer and Warren on the
[mass point](https://people.engr.tamu.edu/schaefer/research/techreport02408.pdf)
and Boris the Brave on [constrained QEFs and bias](https://www.boristhebrave.com/2018/04/15/dual-contouring-tutorial/).

## Device-wide extraction

Use `Runtime::extract_device` for one large grid. Use `Runtime::extract`
for a batch of small grids, which can share a dispatch. Both return a
`FieldPass` and use the same final solid checks. All three methods work
with either path. The device-wide path distributes a single grid across
many workgroups without reading intermediate counts back to the CPU.

```rust
use pecania::workgroup::{Extractor, FieldJob, SampleGrid};

let grid = SampleGrid::dense([129; 3], [-1.0; 3], 1.0 / 64.0);
let job = FieldJob::new(grid, Extractor::MarchingCubes);
let pass = runtime.extract_device(&values, job, 32768)?;
let mesh = pass.encode(&mut encoder);
```

`values` must be a storage buffer containing at least
`grid.device_required_values()` f32 samples when that returns `Some`.
For the dense example that is 2,146,689 samples. Submit and check the
[report](../src/workgroup/field.rs) as above. A capacity of 32,768 is an
allocation choice. Use `report.required_capacity()` on `Capacity` and
retry if it fits. `extract_device_with_budget` takes the same additional
validation arguments as `extract_with_budget`. Only consume `Valid`.

| Limit | One workgroup per grid | Device-wide |
| --- | ---: | ---: |
| Logical nodes per grid | 262,144 | 16,777,216 |
| Shared vertex and face capacity | 65,536 | 65,536 |
| Offset storage per node | 8 bytes | 8 bytes |
| Additional tile storage | none | 64 bytes per 1,024 nodes, rounded up |

The larger node budget is useful for a small surface in a large volume.
It does not enlarge the triangle builder or the validation budget.
Each new pass, including a capacity retry, allocates fresh offsets.
At 256³ nodes this binding alone needs 128 MiB. Device limits still
apply. `device_samples()` checks dimensions and logical node count.
`device_required_values()` also checks strides and address arithmetic.
The original `samples()` and `required_values()` keep their smaller limit.

### Record the kernel directly

Link [`prepared_extract_device`](../shaders/kernels/prepared_extract_device.wesl)
with a linear workgroup and one ordinary scratch word per lane. Keep
bindings disjoint. Use the same samples, descriptors, buffer ranges and
workgroup width throughout. Given N valid logical nodes, let T = ceil(N / 1024).
Bind the following storage buffers in group zero.

| Binding | Contents |
| ---: | --- |
| 0 | Read-only 80-byte record, `FieldJob::words(capacity, N)` followed by phase and three padding words |
| 1 | Read-only f32 sample array including any gaps |
| 2 | N vec2u node offsets |
| 3 | Capacity vec4f positions |
| 4 | Three u32 indices per face slot |
| 5 | One vec2u for live vertex and face counts |
| 6 | T temporary `FieldReport` rows |
| 7 | One `FieldReport` for the whole grid |

Record all six dispatches in this order, using a different immutable
binding 0 per phase. Each dispatch is linear with y and z equal to one.
The Rust [encoder](../src/workgroup/gpu/prepared/field.rs) supplies the
descriptors, dispatch boundaries and scratch allocations.

| Phase | Groups | Work |
| ---: | ---: | --- |
| 0 | T | Check every node and count exact ties |
| 1 | 1 | Select the first invalid node across tiles |
| 2 | T | Classify cells and assign tile-local vertex and face offsets |
| 3 | 1 | Scan tile totals in parallel, check capacity and publish counts |
| 4 | T | Add tile bases so neighbors can address owners across tiles |
| 5 | T | Emit positions and triangle indices |

Every cell belongs to the tile containing its lowest-addressed node.
A tile may span rows and layers. The two scans allocate IDs in x-fastest
order. Only the cube edge owner or dual cell owner writes a vertex.
Empty tiles skip the final two loops. Within occupied tiles the offset
table marks inactive cells so emission skips those samples as well.
For related approaches see [VTK Flying Edges](https://github.com/Kitware/VTK/blob/master/Filters/Core/vtkFlyingEdges3D.cxx)
and the [CUDA Marching Cubes sample](https://docs.nvidia.com/cuda/archive/10.0/cuda-samples/index.html).

Separate dispatches make cross-tile offsets visible without spin waits.
A sample refusal takes precedence over contour failures. Published mesh
counts (binding 5) stay zero on refusal. A `Capacity` report still returns
the required sizes. Consume the raw `Indexed` result only after phase 5,
then build and certify as for the single-workgroup kernel.

### Check a large sparse grid

For a reproducible check of the upper limit, fill a dense 256³ grid with
+1 and set just three nodes to −1 at (1,1,1), (127,127,127) and
(254,254,254). Use unit spacing, zero origin and level, dual contouring
and capacity 36. Each isolated negative node touches eight active cells.
Expect a `Valid` report with 16,777,216 samples, 24 vertices, 36 faces and
three components. The [smaller regression cases](../tests/gpu.rs) also
exercise all three methods, noncontiguous storage and capacity retries.
