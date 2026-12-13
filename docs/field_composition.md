# Field composition

## Semantics

Combine negative-inside values at **the same node**. Width and spacing
are independent lengths in the common local frame. The hard operation
applies at width zero. A positive width uses Nibe's
[polynomial operators](https://github.com/phayes/nibe/blob/97f8c66/shaders/sdf/operators.wesl).
The sign describes membership. Even hard composition can lose the
Euclidean distance magnitude.

| Operation | Hard residual | Smooth form |
|---|---|---|
| Union | min(a,b) | smooth union |
| Intersection | max(a,b) | smooth intersection |
| Difference | max(a,−b) | smooth subtraction |
| Reverse difference | max(b,−a) | swap the arguments |
| XOR | union of the two differences | smooth both differences and their union |

An exact zero sample is exterior under the extractor's tie rule.
Subtracting identical hard fields leaves no interior. For generic
sampled inputs, guarantees refer to the regularized sampled field and
the validated output mesh. An undersampled gap, tangent contact, thin
wall or crease can be lost. Neither analytic features nor source
attributes can be recovered from signs alone. Use [direct mesh
Booleans](mesh_booleans.md) for geometry and provenance on triangles.

## Fixtures

Compare the sampled values with an independent f64 calculation.
Use a maximum discrepancy of 0.00001 local units on these small
fixtures. For spheres check both directions of surface error against
analytic or independently solved boundaries, allowing two cells for
sampled curvature error. Check connected components, genus and signed
volume. For blended targets compare with integration of the independent
cross-sectional area.

For two radius-one spheres with a 0.2 gap the midpoint residual of
smooth union is 0.1 − width/4. Try widths 0, 0.2, 0.4, 0.5 and 1.9
on grids with and without a node at the midpoint. Treat 0.4 as a
singular contact. Below it the target has two components. Above it
the target has one. Record missed features and refusals separately.

## Use

Run the [two-sphere example](../examples/field_blend.rs) with
`cargo run --release --example field_blend`. Build a [BlendJob](../src/workgroup/compose.rs)
from a domain, two sources and an operation. Set a positive width
with `smooth`. A sphere has a center and positive radius. A grid
source supplies the matching size, origin, step and padding with
its own offset, strides and isovalue in the shared f32 binding.
A solid source names the slot and epoch in a prepared solid batch.
Reuse a pair with any of the five operations in the same submission.

```rust
let fields = runtime.compose(&jobs, Some(&samples), Some(&solid))?
    .encode(&mut encoder);
let meshes = fields.extract(Extractor::default(), 8192)?
    .encode(&mut encoder);
```

Pass `None` for unused bindings. The [WESL implementation](../shaders/workgroup/compose.wesl)
evaluates both inputs at the same point and writes the combined
residual once to a dense grid. Matching sign and magnitude are required
from the same snapshot. Use one linear workgroup and one scratch word
per lane per job, with one 272-byte job and one 32-byte report per
pair. Combined storage is four bytes per node, reserved at the largest
grid size in the batch. No per-node distance job, prepared-mesh distance
volume or intermediate pair of sample grids is needed. Only use
`BlendStatus::Ready` rows and check `FieldStatus::Valid` before
publication. On refusal the first available sample is marked invalid,
so extraction cannot build a stale partial result.

The [sample range](field_extraction.md) applies to values before and
after composition. Positive radii and widths must lie between 2⁻³⁰ and
2³⁰. The sphere-only filter refuses near singular analytic contacts.
For example, near a crossing of a and b, smooth XOR evaluates to
a × b / width and still has the crossing. Smooth subtraction can pinch
where the radii adjusted by −width/4 and +width/4 are internally
tangent. The filter only rejects, with a guard of 2⁻¹⁹ times the
largest of center distance, sum of radii and width. It never changes
a sample to repair a contact. It does not establish regularity of
arbitrary implicit inputs.

Mixed inputs rely on the extracted trilinear field and final checks.
For example, a sampled XOR may separate at the crossing. The
sphere-only filter can refuse a near contact conservatively. Invalid
sample grids, lost residuals, unresolved signs, stale epochs and
query budget exhaustion are failures. A finite value of 2³¹ marks
a refused slot outside the supported interval, including a raw
partial final slot with at least one accessible node. Retain the
original immutable samples and capture through the dispatch.

## Measurements

The [strict Metal sweep](../tests/support/blending.rs) uses a unit
sphere on either side of (4,4,4), with centers at x = 2.9 and 5.1.
Both grid alignments give two components at widths 0 and 0.2,
a contact refusal at 0.4, then one component at widths 0.5 and 1.9.
All published surfaces have genus zero. No manual welding or closing
is used. For a 0.5 blend the reference neck diameter is about 0.472
and the integrated volume is 8.45609 cubic units.

| Step | Shift in each axis | Faces | Volume | Vertex → target | Target → triangles |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 0 | 3080 | 8.28651 | 0.03295 | 0.02810 |
| 0.2 | ½ cell | 3232 | 8.29378 | 0.05643 | 0.06349 |
| 0.125 | 0 | 8072 | 8.39041 | 0.02145 | 0.01717 |
| 0.125 | ½ cell | 8320 | 8.39081 | 0.03180 | 0.02478 |
| 0.1 | 0 | 12920 | 8.41416 | 0.01317 | 0.01147 |
| 0.1 | ½ cell | 13024 | 8.41456 | 0.01615 | 0.01975 |

These are sampled maxima. The independent reference solves for
cross-section radii by bisection and integrates 1024 midpoint disks
per half. Compare up to 2048 mesh vertices to 385 circles per half
and 194 reference points to the nearest triangle. The comparison
separates surface distances from field residual. Width 1.9 gives a
neck diameter of 1.965 and volume 11.46989. A shifted step of 0.25
hid the gap even at width zero. At 0.4 spacing and a half-step shift
in the two transverse directions only, the 0.5 blend lost its neck.
Control sampling independently of the amount of blending.

The grid-plus-sphere test uses a strided caller grid with isovalue
one and reuses the pair for all five operations at widths 0 and 0.5.
Separate tests include identical, nested and tangent spheres. For
the prepared box and analytic sphere at width 0.6, 3549 on-demand
queries produced 14,196 bytes of combined values. The sampling pass
uses 64 shared scratch words with 64 lanes and no per-point scratch
buffer. Extraction adds 28,392 bytes of offsets before topology and
validation. The sample comparison with analytic box distance reached
0.00000012 maximum error. The 1024-face output had one component,
genus zero and measured volume 3.80214. Vertex-to-surface witnesses
from coordinate-line roots reached 0.06711, and 256 independently
bracketed boundary points were within 0.08571 of a triangle. The test
also forces a stale epoch, an unresolved sign and an exhausted budget
beside successful work. Only verified meshes have live counts.
