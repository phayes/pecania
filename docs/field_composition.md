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
`cargo run --release --features workgroup-gpu --example field_blend`. Build a [BlendJob](../src/workgroup/compose.rs)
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
