# Meshlets

A meshlet is a small group of triangles that a renderer can draw or
skip as a unit. Each triangle indexes a short list of vertices local to
the meshlet. The list points back to the original mesh, so adjacent
meshlets can share vertex data.

Imagine a camera looking down a long bridge. The bridge is in view,
but some spans may lie entirely outside the camera’s
[view frustum](https://en.wikipedia.org/wiki/Viewing_frustum).
A renderer can skip those meshlets. With several
[levels of detail](https://en.wikipedia.org/wiki/Level_of_detail_%28computer_graphics%29),
it can also draw distant spans with fewer triangles while keeping the
nearby railings detailed.

## Modules

- build
- cull
- draw
- indices
- bounds
- select
- layout
- partition
- optimize
- encode
- decode

## Build meshlets from indexed triangles

With the `workgroup-gpu` feature enabled, `Runtime::build_meshlets` groups
the original triangles into meshlets at a single level of detail.

```rust
use pecania::workgroup::{MeshletOptions, gpu::MeshletInput};

let mesh = MeshletInput {
    positions: &positions,
    indices: &indices,
};
let pass = runtime.build_meshlets(mesh, triangle_count, MeshletOptions::default())?;
pass.encode(&mut encoder);
```

The draw shader below uses `pass.meshlets()`, `pass.vertices()` and
`pass.triangles()` alongside the original positions. The
[build report](https://github.com/phayes/pecania/blob/master/docs/meshlets.md#split-a-mesh)
gives the meshlet count for the draw.

## Draw one meshlet per instance

In a non-indexed draw, the instance index selects a `Meshlet` and the
vertex index selects a triangle corner. The `draw` module’s `corner_vertex`
looks up that corner in the meshlet and returns the original vertex index.

```wesl
import pecania::meshlets::layout::Meshlet;
import pecania::meshlets::draw::{corner_vertex, NO_VERTEX, NO_POSITION};

@group(0) @binding(0) var<storage, read> meshlets: array<Meshlet>;
@group(0) @binding(1) var<storage, read> vertices: array<u32>;
@group(0) @binding(2) var<storage, read> triangles: array<u32>;
@group(0) @binding(3) var<storage, read> positions: array<vec4f>;
@group(0) @binding(4) var<uniform> clip_from_mesh: mat4x4f;

@vertex
fn project(@builtin(instance_index) instance: u32,
           @builtin(vertex_index) corner: u32) -> @builtin(position) vec4f {
    let vertex = corner_vertex(&vertices, &triangles, meshlets[instance], corner);
    if vertex == NO_VERTEX { return NO_POSITION; }
    return clip_from_mesh * vec4f(positions[vertex].xyz, 1.0);
}
```

Draw a triangle list starting at vertex zero, with three vertices per
triangle in the largest meshlet. For smaller meshlets, `NO_POSITION`
puts the unused triangles outside the view.

This runs the vertex shader for every corner of every triangle. For scenes with
thousands of visible meshlets, the `indices` module writes an index buffer first,
so that triangles can share vertices.
