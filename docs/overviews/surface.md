# Surface measurements and smoothing

Surface measurements describe how a mesh faces and bends in space.
A [normal](https://en.wikipedia.org/wiki/Surface_normal) gives a direction perpendicular to
the surface. Curvature describes how the surface bends near a vertex.
Smoothing moves vertices while keeping the same triangles connected.

Suppose a small terrain tile has a noisy slope next to a sharp ridge.
[Laplacian smoothing](https://en.wikipedia.org/wiki/Laplacian_smoothing) moves vertices toward
their neighbours. Marking the ridge and tile boundary first lets you
smooth the slope while keeping those vertices fixed.

For one large mesh, `fan_fields` computes normals, smoothing and curvature from a plain list
of triangle indices. See the
[guide](https://github.com/phayes/pecania/blob/master/docs/index_lists.md#compute-normals-smoothing-and-curvature)
for the Rust calls. The other
modules process a batch with one workgroup per mesh. Projection
onto a saved surface searches its triangles for each free vertex, so it
is most useful for small meshes.

## Modules

- smooth
- analysis
- relax
- curvature
- capture
- fan_fields
- area_samples

## Smooth a tile without rounding a ridge

With `workgroup-gpu` enabled, `source` and `destination` are distinct
position fields of the same validated batch, `gpu`. This example holds boundary
vertices and creases sharper than 45 degrees in place for one step.

```rust
use pecania::workgroup::gpu::{Analysis, Smoothing};

let features = gpu.analyze(&source, Analysis::crease_angle_degrees(45.0))?;
let rule = Smoothing::laplacian(0.5).freeze_features(&features);
let smooth = gpu.smooth(&source, &destination, rule)?;

source.mark_written(&mut encoder);
features.encode(&mut encoder);
smooth.encode(&mut encoder);
```

The new positions go to `destination`. The original positions remain
available in `source`.
