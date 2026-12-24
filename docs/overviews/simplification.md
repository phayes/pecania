# Mesh simplification

Simplification reduces the number of triangles in a surface while
trying to preserve its shape. Pecania merges vertices along edges.
The remaining triangles use the original vertex positions and attributes.

For example, a distant rock may cover only a few pixels. A coarser
version can cost less to draw. If several rocks share an index buffer,
each can have its own triangle target and error limit.

One workgroup handles each index range and can merge many vertices per
round. A single mesh above about 5,000 triangles runs faster when
[cut into patches](https://github.com/phayes/pecania/blob/master/docs/surface_simplification.md#simplify-one-large-mesh)
that run at the same time. For a large model that needs different
[levels of detail](https://en.wikipedia.org/wiki/Level_of_detail_%28computer_graphics%29)
in different places, see [meshlets](meshlets.md).

## Modules

- simplify
- patches
- quadric
- attributes
- kinds
- qem

## Reduce a 512-triangle mesh from Rust

This `workgroup-gpu` example targets 256 triangles. The input `mesh`
is a [`SimplificationInput`](https://github.com/phayes/pecania/blob/master/docs/surface_simplification.md#simplify-from-rust)
with `vertex_count` vertices, in metres. An estimated error limit of
one centimetre or the budget of 16 rounds can stop the job early.

```rust
use pecania::workgroup::SimplificationJob;

let job = SimplificationJob {
    first_index: 0,
    index_count: 3 * 512,
    vertices: vertex_count,
    goal: 256,
    max_error: 0.01,
    permissive: false,
};
let pass = runtime.simplify(mesh, &[job], 16)?;
pass.encode(&mut encoder);
```

The simplified triangles occupy the start of the original index range.
Use the resulting triangle count for the draw.
