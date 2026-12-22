# Meshlets

A meshlet is a small piece of a surface, with up to 128 triangles by default. A
renderer can skip the meshlets that are out of view or face away, instead of
drawing the whole mesh.

Pecania builds meshlets on the GPU. It can also build coarser versions of them,
level after level. A renderer then picks the right amount of detail for each part
of a surface, and the parts always fit together without gaps.

The methods are ports of [meshoptimizer](https://github.com/zeux/meshoptimizer/tree/67a14bf4845963b35b67f857234ab3baf62260d9),
changed to run many small jobs at once.

| To | Use |
| --- | --- |
| Split a mesh into meshlets | [`Runtime::build_meshlets`](#split-a-mesh) |
| Build all levels of detail | [`Runtime::build_meshlet_lod`](#build-levels-of-detail) |
| Choose what to draw | [`pecania::meshlets::select`](#choose-what-to-draw) |
| Store or stream meshlets | [`Runtime::encode_meshlets`](#compress-meshlets) |

The Rust functions need the Cargo feature `workgroup-gpu`.

## The buffers

Every level uses the vertex buffer of the original mesh. Nothing is copied from it,
and no new vertices are made.

| Buffer | Contents |
| --- | --- |
| Meshlets | One [`Meshlet`](../src/workgroup/meshlets.rs) per meshlet: where its two lists start, and how long they are |
| Vertices | The vertex lists. Each u32 is a vertex number in the mesh. |
| Triangles | One u32 per triangle, with three 8-bit positions in the vertex list of the meshlet, lowest first |
| Bounds | One [`MeshletBounds`](../src/workgroup/meshlets.rs) per meshlet: a sphere, a box and a cone for skipping it |

To draw triangle `t` of a meshlet, look up its three vertex numbers like this:

```wgsl
import pecania::meshlets::layout::unpack_triangle;

let corners = unpack_triangle(triangles[meshlet.first_triangle + t]);
let vertex = vertices[meshlet.first_vertex + corners[k]]; // k is 0, 1 or 2
```

To skip a meshlet that faces away from the camera, call
[`faces_away`](../shaders/meshlets/bounds.wesl) with its bounds.

## Split a mesh

```rust
use pecania::workgroup::{MeshletOptions, gpu::{MeshletInput, Runtime}};

let mesh = MeshletInput {
    positions: &positions, // four f32 per vertex, the fourth is ignored
    indices: &indices,     // three u32 per triangle
};
let pass = runtime.build_meshlets(mesh, triangle_count, MeshletOptions::default())?;
pass.encode(&mut encoder);
```

The input buffers need STORAGE usage. The pass owns the output buffers:
`pass.meshlets()`, `vertices()`, `triangles()` and `bounds()`.

Read the report with `pass.prepare_readback()` before you use them. It says whether the
build succeeded and how many meshlets there are. The buffers have room for the largest
possible result.

With wgpu's default limits, one build can handle about 1.1 million triangles. For more,
raise `max_storage_buffer_binding_size` when you request the device. Building
[all levels](#build-levels-of-detail) works in batches and goes further.

Triangles are only seen as connected if they use the same vertex numbers. If every
triangle has its own three vertices, [weld](welding.md) them first.

## Build levels of detail

```rust
use pecania::workgroup::{MeshletLodOptions, gpu::{MeshletLodInput, VertexAttributes}};

let source = MeshletLodInput {
    mesh,
    attributes: Some(VertexAttributes {
        values: &normals,          // three f32 per vertex, without padding
        weights: &[0.5, 0.5, 0.5], // how much each value matters
    }),
    locks: None,
};
let lod = runtime.build_meshlet_lod(&queue, source, triangle_count, MeshletLodOptions::default())?;
```

This call submits work to the queue many times and waits for results, so use it when
you prepare assets, not while you draw a frame. It does not work in a browser. Submit
the commands that fill your buffers before you call it.

Each level puts about 16 meshlets in a group, simplifies the group to half its
triangles and splits the result into new meshlets. Vertices between two groups do
not move, which is why the groups still fit together. The next level uses different
groups, so vertices that had to stay can move then.

The result has the same tables on the CPU, in `lod.hierarchy`, and in storage buffers:

| Table | Contents |
| --- | --- |
| Meshlets and bounds | All levels in one list, ordered by group |
| Groups | Meshlets that are replaced together, with a sphere and an error |
| Nodes | A tree over the groups, for finding the ones to draw quickly |

Coarse levels can have a few small folds, where two triangles lie back to back.
meshoptimizer produces about as many. They leave no gaps, but expect them if a later
step needs a clean surface.

### Normals, UVs and other attributes

Without attributes, only the shape counts, and coarse levels can be shaded wrongly.
Normals with a weight of 0.5 are a good start. You can pass up to 16 values per
vertex.

A hard edge or a UV seam has two vertices at one position. They move together. Where
a group cannot be simplified otherwise, seams may be broken. UV coordinates can then
jump or stretch, but no gaps open. To prevent it, turn `permissive` off, or protect
some of the vertices.

### Lock vertices

`locks` holds one u32 per vertex: 1 keeps the vertex in place, 2 keeps the seams there
from breaking, 3 does both and 0 does nothing. Lock the border of a mesh, for example,
if another mesh has to fit against it at every level.

### When parts of a surface stop simplifying

Some surfaces cannot get much coarser, such as many small loose pieces. Their groups
end as [`Stalled`](../src/workgroup/lod.rs), and their meshlets stay in the coarsest
version. If a surface has to be far away, look for these groups and consider another
representation for them, such as voxels.

## Choose what to draw

Every group has an error: about how far its replacement is from the original
surface. Draw a meshlet if the error of the group it was made from is small enough to
accept, and the error of its own group is not.

```wgsl
import pecania::meshlets::layout::Meshlet;
import pecania::meshlets::select::{NO_ERROR, draws, seen_error, view_scale};

// One row of the group table, 48 bytes.
struct Group {
    sphere: vec4f,
    error: f32,
    first_meshlet: u32,
    meshlet_count: u32,
    level: u32,
    kept: f32,
    status: u32,
    padding: vec2u,
}
```

Then, for each `meshlet`:

```wgsl
let scale = view_scale(image_height, tan(0.5 * vertical_field_of_view));
let own = groups[meshlet.group];
let own_error = seen_error(own.sphere, own.error, eye, near, scale);
var finer_error = NO_ERROR;
if meshlet.source != 0xffffffffu {
    let finer = groups[meshlet.source];
    finer_error = seen_error(finer.sphere, finer.error, eye, near, scale);
}
if draws(finer_error, own_error, 1.0) { /* draw it: the error is about a pixel or less */ }
```

This works for perspective views. `eye` is the camera position in the space of the
mesh, and `near` the distance to the near plane in the same units, so convert both if
the mesh is moved or scaled. The seen error is an estimate for the middle of the image.
Towards the corners of a wide view, an error covers more pixels, so use a lower
threshold if that matters.

Each meshlet can be tested on its own, in any order. Use the same `eye`, `near`,
`scale` and threshold for all of them, or gaps can open. Meshlets from
`build_meshlets` have no group, so draw all of those.

To test fewer meshlets, start at node 0 of the tree. Skip a node when its own seen
error is at most the threshold, because everything below it is finer than needed.
Otherwise go on with its children, or test the meshlets of its group if it has none.
[`MeshletNode`](../src/workgroup/lod.rs) describes the 32 bytes of a node. An
empty mesh has no nodes, and its buffers hold one unused row.

## Compress meshlets

```rust
use pecania::workgroup::gpu::MeshletLists;

let lists = MeshletLists {
    meshlets: &lod.meshlets,
    vertices: &lod.vertices,
    triangles: &lod.triangles,
};
let count = lod.hierarchy.meshlets.len() as u32;
let encoded = runtime.encode_meshlets(&queue, lists, count)?;
```

This packs the vertex lists and triangles. In a [test](../src/workgroup/gpu/codec.rs)
with all levels of a torus, they take 28% of their original size, plus a table with 16
bytes per meshlet. The bytes of each meshlet are the same as those of meshoptimizer, so
its decoders can read them too.
Positions, bounds and the other tables are not compressed. This call also waits for
the GPU and does not work in a browser.

Store the two buffers in `encoded` together with the meshlet table. To restore the
lists, prepare a pass with `Runtime::decode_meshlets`, using the meshlet table and two
buffers for the results:

```rust
let pass = runtime.decode_meshlets(&encoded, restored_lists, count)?;
pass.encode(&mut encoder);
```

The pass writes a [`DecodeStatus`](../src/workgroup/codec.rs) for each meshlet, so check
those before you draw. Triangles keep their winding but may start at another corner.
Damaged data is safe to decode, but not all damage is noticed. If the data comes from
outside, compare a checksum of your own, or check that all vertex numbers are in range.

To decode in your own shader, call [`decode_meshlet`](../shaders/meshlets/decode.wesl).

## How it compares

These numbers are for a wavy torus of 20,736 triangles without attributes. The
[reference tool](../tools/meshopt_reference/README.md) gives meshoptimizer's side.

| | Pecania | meshoptimizer |
| --- | --- | --- |
| Triangles per meshlet | 122.7 | 127.2 |
| Length of the borders between meshlets | 113% | 100% |
| Levels | 9 | 9 |
| Largest error on the first level | 0.0136 | 0.0127 |
| Largest error on the last level that was simplified | 0.168 | 0.159 |

Pecania cuts a mesh into chunks of up to 4,096 triangles and builds the meshlets of
all chunks at once. Meshlets cannot cross from one chunk to another, which costs some
quality. Results do not depend on the number of lanes.

### Speed

Median times on an M1 Max with 64 GB, in milliseconds. meshoptimizer runs on one CPU
thread. Its own functions can also be spread over several threads, which was not
measured.

| Task | Triangles | Pecania | meshoptimizer |
| --- | --- | --- | --- |
| One level | 20,736 | 26 | 9 |
| One level | 1,002,000 | 80 | 469 |
| All levels, with normals | 20,736 | 158 | 28 |
| All levels, with normals | 1,002,000 | 826 | 1,408 |

Large meshes gain the most, because a small one does not fill the GPU. The coarse
levels are always small, and each has to wait for the one before. If you have many
small meshes and free CPU cores, meshoptimizer is the better choice.

The first call of a program takes about 1.2 seconds longer, because it compiles the
shaders. A later call can also compile some, if the size of the mesh is very different.

Building all levels of the larger mesh took 1,111 dispatches in 70 submissions. The
process used at most 480 MB, including the mesh itself, against 142 MB with
meshoptimizer.

To repeat the measurements, run the [example](../examples/meshlet_performance.rs) below
and the `time` and `time-levels` commands of the
[reference tool](../tools/meshopt_reference/README.md).

```sh
cargo run --release --features workgroup-gpu --example meshlet_performance
```
