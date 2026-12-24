# Mesh topology

Topology describes how the vertices, edges and faces of a mesh connect,
regardless of their positions. Vertices joined by paths of edges form
[connected components](https://en.wikipedia.org/wiki/Connected_component_%28graph_theory%29).
Edges with a face on only one side form boundary loops on a valid surface.

Suppose a model imported as one mesh contains several loose parts.
Component labels let you colour each part separately. To divide a
connected surface into paint regions, mark the edges that paint must
not cross and label the faces between them.

The whole-mesh queries use one workgroup per mesh. An inspection checks
connectivity and counts components and loops together. To check whether
triangles cross in space, see [spatial](spatial.md).

## Modules

- inspection
- validate
- components
- boundary
- regions
- edge
- face
- directed_edge
- edge_group
- csr
- groups
- edge_ring
- face_components
- orient_triangles
- vertex_corners
- vertex_fans

## Connect the faces of an index list

`edge_ring`, `face_components`, `orient_triangles`, `vertex_corners` and `vertex_fans` work on a
plain list of triangle indices and share one large list between all workgroups. The list can have
any fault, such as three faces on one edge. See the
[guide](https://github.com/phayes/pecania/blob/master/docs/index_lists.md) for the Rust calls.

## Inspect a batch from Rust

For a `GpuBatch` with newly edited connectivity, the `workgroup-gpu`
inspection pass runs validation before it counts mesh elements, boundary
loops and connected components.

```rust
let inspection = gpu.inspect_topology()?;
inspection.encode(&mut encoder);
```

The counts exclude isolated vertices from the surface and component
totals. For the label of each vertex, use `gpu.connected_components()`
on a validated mesh.
