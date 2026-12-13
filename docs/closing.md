# Draping a sampled solid

[Closing](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.isotropic_closing)
can fill recesses **after** the inputs have become a single field. Choose
the ball radius in the local units of the model. [Smooth union](field_composition.md)
uses both original operands and can preserve subcell detail on the outer lobes.
Their two controls have different meanings. Neither is a mesh Boolean.

```rust
let job = ClosingJob::new(fields.grids()[0], 0.5);
let closed = runtime.close_grid(fields.samples(), &[job])?.encode(&mut encoder);
let output = closed.extract(Extractor::default(), 10_000)?.encode(&mut encoder);
```

Here `fields` is the result of a hard union. Any sampled input with a
[valid grid](field_extraction.md) works. Read each upstream report,
require `ClosingStatus::Ready` and finally `FieldStatus::Valid`.
Closing can create singular checkerboards. Extraction still refuses them.

## Discrete operation

A node belongs to the solid if its value is strictly below the isovalue.
Keep all integer offsets whose squared distance in cells is at most
`floor((radius / step)²)`. The [Rust job](../src/workgroup/closing.rs)
computes this threshold from integer significands. Use zero or a positive
normal f32 radius up to 16 steps. A ball reaching no neighbors preserves
even the input scalar values and isovalue. At one or more steps the
output is binary, ±half a step with isovalue zero. Its magnitude no longer
measures distance. Extraction now places crossings halfway along edges.

The [WESL pass](../shaders/workgroup/closing.wesl) computes a squared
distance transform to the occupied nodes. Take everything within the ball,
then transform again from the **complement of that dilation**. Keep
only nodes farther than the radius from this complement. As in [separable distance transforms](https://cs.brown.edu/people/pfelzens/papers/dt-final.pdf),
minimize over one axis at a time with the other two fixed. Discard
distances beyond the threshold by saturating at threshold + 1.
All such integers and the trial sums are exact in f32.
The bounded scans cost at most six traversals with 32 neighbors each
per node. Use strided input and dense output, one workgroup per job
and one scratch word per lane. Each 64-byte Grid descriptor places
the squared threshold in `capacity` and the common output stride in
`slots`. Allocate four bytes per reserved node for each of the output
and temporary buffers plus a 16-byte report per job. One dry layer
must remain after dilation, in addition to checking the original
positive padding. The pass refuses insufficient space or invalid samples
and poisons the first reachable output node on failure.

An out-of-grid point cannot be closer than its coordinate-wise projection
onto that dry border, so erosion needs no further samples. Closing also
preserves the original exterior layers. Along any axis, dilation extends
the occupied range by at most the integer ball extent on either side.
Erosion requires both extreme axial neighbors, contracting the range by
at least that extent. No occupied node can move beyond the original range.

## Comparison

Run `cargo test --release --test flat_field closing:: -- --ignored --nocapture --test-threads=1`.
The [independent CPU check](../tests/support/closing.rs) explicitly stamps a
ball around each occupied input node, then tests containment of the entire
translated ball at each candidate output. Every GPU sample agreed on
Apple M1 Max with strict Metal math. A radius-0.75 isolated sphere at
spacing 0.125 had maximum absolute vertex error 0.00734 at radius zero
and 0.0625 after closing at radius 0.625. A radius of 0.0625 preserved
the samples with a nonzero isovalue and padded row strides.

For the [0.2-gap spheres](field_composition.md), use a 55 × 37 × 37
grid at spacing 0.125 with the midpoint at a node. Measure the neck
diameter on the central y line and the maximum absolute radial vertex
error on the outer halves, beyond the centers. Count newly occupied
nodes compared with the hard union. All meshes passed validation.
Only the zero row had two components.

| Method | Width or radius | Neck | Outer error | Added nodes | Volume |
|---|---:|---:|---:|---:|---:|
| Hard union or identity closing | 0 | 0 | 0.00571 | 0 | 8.299 |
| Smooth union | 0.5 | 0.464 | 0.00571 | 33 | 8.390 |
| Smooth union | 1 | 1.183 | 0.00571 | 293 | 8.923 |
| Smooth union | 1.9 | 1.964 | 0.03090 | 1641 | 11.405 |
| Closing | 0.125 | 0.125 | 0.06217 | 1 | 8.216 |
| Closing | 0.25 | 0.625 | 0.06217 | 53 | 8.324 |
| Closing | 0.5 | 0.875 | 0.06217 | 165 | 8.546 |
| Closing | 0.75 | 1.125 | 0.06217 | 261 | 8.735 |
| Closing | 1 | 1.375 | 0.06217 | 305 | 8.821 |

The smallest bridge is one node thick. A change of sampling can lose it.
Even though closing never removes an occupied node, binary interpolation
can **reduce mesh volume** relative to the original continuous samples.
The outer error stays fixed across nontrivial radii on this fixture.

A second test cuts an open-ended groove three nodes wide, seven high and
thirteen long into a single block. At the same spacing, closing fills
179 of 273 channel nodes at radius 0.25 and 198 at 0.5. Smooth union of
the two shoulders fills 65 at width 0.5 and all 273 at width 1.
Use closing when the combined shape is all that remains and this detail
loss is acceptable. Prefer smooth union for continuous control of the neck.
