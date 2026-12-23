# Uniform remeshing

Uniform remeshing reshapes the triangles of a
[triangle mesh](https://en.wikipedia.org/wiki/Triangle_mesh) so their edges
are closer to a common length. The aim is to space vertices more evenly
while preserving the shape of the surface.

Suppose a player digs into a tile of terrain. The triangles around the hole
stretch, while others are squeezed together. Remeshing the tile evens them
out again, and its border stays in place so it still meets the tiles around it.

Pecania remeshes many small meshes at once, and changes each one a little at a
time. It is not suited to one large mesh, such as a 3D scan. If you want
fewer triangles, use [simplification](simplification.md) instead.

## Modules

- run
- select
- trial
- motion

## Remesh a batch from Rust

With the `workgroup-gpu` feature enabled, start with a
[`GpuBatch`](https://github.com/phayes/pecania/blob/master/docs/host.md#build-a-mesh-on-the-gpu)
named `gpu` and its vertex positions in `points`. This example captures
the original surface of each mesh, up to 4,096 faces per mesh. It sets a
target edge length of one model unit and allows up to 12 rounds. A round adds
at most one vertex to each mesh and removes at most one, so a mesh that is far
from the target needs more.

```rust
use pecania::workgroup::gpu::Remeshing;

let source = gpu.positions(&points)?;
let original = gpu.capture_surface(&source, 4096)?;
let plan = Remeshing::uniform(&original, 1.0, 12);
let pass = gpu.remesh(&source, plan)?;

source.mark_written(&mut encoder);
original.encode(&mut encoder);
pass.encode(&mut encoder);
```

The pass leaves the source intact. The remeshed batch is available through
`pass.output()` and its vertex positions through `pass.positions()`.

To control the rounds in your own shaders, see the
[WESL dispatch sequence](https://github.com/phayes/pecania/blob/master/docs/uniform_remeshing.md#drive-the-rounds-in-wesl).
