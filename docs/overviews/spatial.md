# Spatial queries

A spatial query finds triangles by their position. A snapshot of the
surface can include a [bounding volume hierarchy](https://en.wikipedia.org/wiki/Bounding_volume_hierarchy),
a tree of boxes that lets a search skip whole groups of triangles.

For example, [ray casting](https://en.wikipedia.org/wiki/Ray_casting)
from the camera through a pixel finds the first face under the pointer,
even on an open sheet. To place markers on a model, use a nearest-point
query for each marker. A [winding number](https://en.wikipedia.org/wiki/Winding_number)
tells whether a point is inside a closed mesh. A [signed distance](https://en.wikipedia.org/wiki/Signed_distance_function)
gives both the side and the distance, and requires a validated solid.

One workgroup prepares each mesh, and many build the index of a large
one. Queries run one lane per point, ray or box. A direct scan can serve a few queries on a small mesh. An index
can be reused for many queries on the same snapshot.

## Modules

- prepared
- query
- prepare
- winding
- signed_distance
- solid
- self_contact
- surface_distance
- box_tree
- morton

## Find the closest points from Rust

Start with a validated `GpuBatch` named `gpu` and its vertex positions.
This `workgroup-gpu` example prepares an index for meshes with up to
4,096 faces each.
The `jobs` buffer holds one [`PointJob`](https://github.com/phayes/pecania/blob/master/docs/prepared_geometry.md#query-a-snapshot)
per marker, naming the mesh and snapshot to search.

```rust
use pecania::workgroup::gpu::Preparation;

let options = Preparation::new(4096).with_index();
let surface = gpu.prepare_surface(&positions, options)?;
let nearest = surface.nearest(&jobs, count)?;

positions.mark_written(&mut encoder);
surface.encode(&mut encoder);
nearest.encode(&mut encoder);
```

Each hit gives the closest point, its face, its barycentric coordinates
and the squared distance from the marker.
