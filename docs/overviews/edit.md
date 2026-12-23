# Editing a triangle mesh

A mesh edit changes how a few triangles connect. Flipping an edge
replaces the diagonal shared by two triangles. Splitting an edge adds a
vertex, and collapsing an edge merges its endpoints.

Suppose a terrain tile has a new height sample. A sample inside a
triangle calls for a face insertion. A sample on a shared edge calls
for a split so both triangles use the new vertex.

After adding samples, Pecania can flip edges toward a
[Delaunay triangulation](https://en.wikipedia.org/wiki/Delaunay_triangulation)
in the map view, with one workgroup per tile. The general editing functions let a shader
choose its own edits and transfer attributes to the changed triangles.

## Modules

- split
- insert
- flip
- collapse
- contract
- legalize
- segment
- policy
- face
- batch
- select
- order
- dirty
- compact
- retire

## Keep road edges in a terrain tile

Start with a validated `GpuBatch` and a planar projection of each tile
onto an integer grid. In this Rust example, `points` holds the projected
coordinates and `roads` marks existing road edges. The `workgroup-gpu`
pass can change the other diagonals without moving any vertices.

```rust
use pecania::workgroup::gpu::GridAttributes;

let grid = GridAttributes::new(&points).protected_edges(&roads);
let pass = gpu.legalize(grid)?;
pass.encode(&mut encoder);
```

The default allows up to 16 passes that change the mesh. A tile may
still have edges to flip after that.
