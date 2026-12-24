# Triangle meshes

A Pecania [triangle mesh](https://en.wikipedia.org/wiki/Triangle_mesh)
stores the connections between vertices, edges and triangular faces.
Each face lists its three edges in winding order.
Each edge records its endpoints and up to two adjacent faces. Each
vertex points to one of its edges unless it stands alone.
Vertex positions and other attributes live separately.

Suppose you want to highlight the triangles that share an edge with a
selected face. A shader can look up those neighbours directly. To draw
the outline of a hole in the mesh, it can follow the boundary from one
vertex to the next.

## Modules

- build
- query
- summary
- weld
- clean
- draw
- layout
- positions
- quad
- fan
- reduce
- growth

## Find the neighbours of each triangle

If you already have indexed triangles, `build` turns their vertex indices
into mesh connectivity. If you have a separate position for every triangle
corner, as in an [STL file](https://en.wikipedia.org/wiki/STL_%28file_format%29),
`weld` can first give matching positions a shared vertex index. Its remap
then serves as the triangle index list for `build`.

The `layout` module supplies a descriptor for the first mesh in a validated
batch. The `query` module uses it to find the face across each edge.
Link with `mesh_read_only` enabled and dispatch one thread per face along X.

```wesl
import pecania::mesh::layout::mesh_desc;
import pecania::mesh::query::face_neighbours;

@group(0) @binding(0) var<storage, read> mesh: array<u32>;
@group(0) @binding(1) var<storage, read_write> neighbours: array<vec3u>;

@compute @workgroup_size(64)
fn find_neighbours(@builtin(global_invocation_id) id: vec3u) {
    let d = mesh_desc(&mesh, 0u);
    if id.x >= d.face_count { return; }
    neighbours[id.x] = face_neighbours(&mesh, d, id.x);
}
```

The three face IDs follow the triangle’s winding order. A boundary edge
has no face on the other side, so its entry is `INVALID`.
