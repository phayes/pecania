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
| Choose what to draw | [`pecania::meshlets::cull`](#choose-what-to-draw) |
| Draw meshlets | [`pecania::meshlets::draw`](#draw-them) |
| Draw thousands of meshlets faster | [`pecania::meshlets::indices`](#draw-large-scenes-faster) |
| Skip what is behind something else | [`pecania::meshlets::cull`](#skip-hidden-meshlets) |
| Store or stream meshlets | [`Runtime::encode_meshlets`](#compress-meshlets) |

The Rust functions need the Cargo feature `workgroup-gpu`.

## The buffers

Every level uses the vertex buffer of the original mesh. Nothing is copied from it, and
no new vertices are made unless you ask to [keep the area of leaves](#keep-leaves-and-needles-full).

| Buffer | Contents |
| --- | --- |
| Meshlets | One [`Meshlet`](../src/meshlets.rs) per meshlet: where its two lists start, and how long they are |
| Vertices | The vertex lists. Each u32 is a vertex number in the mesh. |
| Triangles | One u32 per triangle, with three 8-bit positions in the vertex list of the meshlet, lowest first |
| Bounds | One [`MeshletBounds`](../src/meshlets.rs) per meshlet: a sphere, a box and a cone for skipping it, and its surface area |

[Draw them](#draw-them) shows how to find the vertices of a triangle in a shader.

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

To keep drawing while you build, run `build_meshlet_lod` on a worker thread. If both
threads use the same GPU queue, set `share_queue` to `true`. The builder submits each
batch of meshlets in small parts and waits for each to finish. The GPU can draw frames
between parts, though a long part can still delay a frame. The hierarchy stays the
same, but the build can [take longer](#speed). Leave `share_queue` off for offline builds.

Each level puts about 16 meshlets in a group, simplifies the group to half its
triangles and splits the result into new meshlets. Vertices between two groups do
not move, which is why the groups still fit together. The next level uses different
groups, so vertices that had to stay can move then.

The result has the same tables on the CPU, in `lod.hierarchy`, and in storage buffers:

| Table | Contents |
| --- | --- |
| Meshlets and bounds | All levels in one list, ordered by group |
| Groups | Meshlets that are replaced together, with a sphere, an error and the share of the surface that is left |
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

### Keep leaves and needles full

A tree crown can lose thousands of small, separate leaves as the mesh gets coarser. The
crown then looks bare from afar. Set `keep_area` to enlarge the leaves that remain:

```rust
let options = MeshletLodOptions {
    keep_area: 0.9, // aim for 90% of the original surface area at every level
    ..Default::default()
};
let lod = runtime.build_meshlet_lod(&queue, source, triangle_count, options)?;
```

Use this only for meshes made entirely of small separate pieces, such as leaves, needles
or grass:

- **Build trunks and branches as a separate mesh, without this option.** In a shared mesh,
  their area hides the loss, so the leaves still disappear. The trunk itself can grow too.
- **Pieces that share a vertex position grow as one.** A tuft of blades joined at the base
  is stretched as a whole, which moves its vertices much farther than separate blades.
- **Pieces that only touch can drift apart or overlap.** A leaf grows in all directions, so
  its base may no longer meet the twig exactly. [Lock vertices](#lock-vertices) that must
  stay in place. The whole piece then keeps its size.

Enlarged pieces need new vertices. `lod.grown` has a row of 16 bytes for each: the new
position as three f32, then the number of the original vertex as a u32. Append
`lod.grown_count` vertices to your vertex buffer in the same order. Use the position in
the row, and copy the normal, UV and everything else from the original vertex. The
position, attribute and lock buffers that you pass in also need COPY_SRC usage.

This table shows a pine shoot with 190 needles, each 28 mm long, and 50,160 triangles.
Coverage is how much of an image the shoot fills, compared with the original, on average
over six directions:

| Level | Triangles | Coverage | Largest error | Coverage with `keep_area` | Largest error with `keep_area` |
| --- | --- | --- | --- | --- | --- |
| 3 | 6,256 | 0.87 | 0.6 mm | 0.94 | 0.7 mm |
| 5 | 1,564 | 0.62 | 2.0 mm | 0.95 | 2.7 mm |
| 7 | 390 | 0.24 | 2.3 mm | 1.00 | 5.1 mm |
| 9 | 96 | 0.07 | 2.3 mm | 1.06 | 12.3 mm |

The error includes how far vertices moved, so it keeps rising where it would otherwise
level off. A renderer that only looks at the error therefore switches to coarse levels later
and draws more triangles than without `keep_area`. The gain comes when you also refuse
levels that lost too much area, as described [below](#when-to-switch-to-another-representation).

`growth_limit` sets how far vertices may move in one step. The default rarely stops a piece
before it reaches the area you asked for.

Broad leaves still fill less of the image at the coarsest levels, because a few large
leaves overlap more. For 17,510 flat leaves, coverage was 0.93 at level 5 and 0.64 at
level 8. Without `keep_area`, it was 0.45 and 0.07. Their error reached 0.4 m at level 8,
so these levels only suit a tree that is very far away.

Very coarse levels show a few oversized leaves instead of many small ones, so look at them
at the distance where they appear. If crowns look too heavy, use a lower value. Growing
added 31% more vertices to the shoot and 56% to the leaves. It took 0.14 seconds longer to
build the levels of the leaves, which have 262,650 triangles.

### When to switch to another representation

Meshlets work best for connected surfaces. Two values on each
[group](../src/meshlets.rs) can help you decide when to switch the whole mesh
to another representation, such as voxels.

- **`area_left`** tells you how much of the original surface area the replacement
  keeps. It compares the replacement with the part of the input mesh the group
  represents. If there is no replacement, it measures the group's own meshlets.
- **`status()`** returns `Stalled` if the group or its level could not remove enough
  triangles. The group's meshlets stay in the coarsest version.

Removing a whole leaf adds little error, so a tree crown can look bare even when the
error is low. As the leaves disappear, `area_left` drops towards 0. To avoid that, first
try to [keep the area](#keep-leaves-and-needles-full). A smooth, connected surface
usually keeps most of its area. A rough surface can lose area as it flattens.

For example, to switch before any group loses more than 20% of its original area,
look for groups with `area_left` below 0.8. Switch as soon as any of their
replacements meets your error limit. With a perspective camera, the distance to
each group matters. Switch if `view_error(view, group.sphere, group.error)` is at
or below your limit in pixels for any of those groups. If no group falls below
0.8, you never need to switch under this rule.

Switch the whole mesh at once. Keeping individual groups at a finer level can leave
holes or draw the same surface twice at coarser levels. The group average can also
hide a small bare patch in an otherwise dense surface.

## Choose what to draw

Every group has an error: about how far its replacement is from the original
surface. Draw a meshlet if the error of the group it was made from is small enough to
accept, and the error of its own group is not.

[`meshlets::cull`](../shaders/meshlets/cull.wesl) does this in a compute shader. First
work out the camera for each place where the mesh is drawn:

```wgsl
import pecania::meshlets::cull::{meshlet_view, picks_meshlet, sees_meshlet};

let view = meshlet_view(view_from_mesh, clip_from_view, image_size, near, 1.0);
```

The last argument is the error to accept, here one pixel. It holds in the middle of the
image. Towards the corners of a wide view, an error covers more pixels, so pass less if
that matters.

Store it in a buffer, here `views`. Then test each meshlet:

```wgsl
if picks_meshlet(views[i], &groups, meshlets[m]) && sees_meshlet(views[i], bounds[m]) {
    /* draw it */
}
```

The first test chooses the level of detail and the second skips meshlets that are out
of view or face away. Test them in any order, but use the same view for the whole
mesh, or gaps can open. The mesh can be moved, turned, scaled, stretched or mirrored,
and the camera can be perspective or orthographic.

Pass `views[i]` straight to each call, as above. Copying the view to a variable first can
make the tests slower. A workgroup size of 32 can also be faster than 64 if each workgroup
tests the meshlets of one group, because groups usually have about 16.

If you draw both sides of the triangles, or front faces are clockwise in your mesh, call
`in_view` instead of `sees_meshlet`. Otherwise you skip meshlets that should be visible.
Mirroring an instance turns its triangles inside out, so draw it with the other front
face.

To test fewer meshlets, start at node 0 of the tree and call `visits_node`. If it
returns true, go on with the node's children, or test the meshlets of its group if it
has none. An empty mesh has no nodes, and its buffers hold one unused row.

If you only need the level of detail, [`meshlets::select`](../shaders/meshlets/select.wesl)
has the parts of the first test.

## Draw them

Collect the meshlets that pass in a list, and draw it with one indirect draw. Each
instance of the draw is one meshlet, and no index buffer is needed:

```wgsl
import pecania::meshlets::draw::{NO_POSITION, NO_VERTEX, corner_vertex};

let vertex = corner_vertex(&vertices, &triangles, meshlet, vertex_index);
if vertex == NO_VERTEX { return NO_POSITION; }
return clip_from_mesh * vec4f(positions[vertex].xyz, 1.0);
```

You can shade right away, or store which triangle covers each pixel and shade later.
[`meshlets::draw`](../shaders/meshlets/draw.wesl) can pack that into 32 bits. To
interpolate values in the later pass, use `nibe_gpu::geom::screen_barycentric`.

## Draw large scenes faster

The draw above runs the vertex shader for each corner of each triangle, and also for the
unused corners of small meshlets. With an index buffer, the triangles of a meshlet share
their vertices, and nothing is wasted.
[`meshlets::indices`](../shaders/meshlets/indices.wesl) writes that buffer on the GPU
every frame, for just the meshlets that passed the tests.

After you list the visible meshlets, run one workgroup for each. This one handles a
meshlet at place `slot` in the list:

```wgsl
import pecania::meshlets::indices::{IndexedDraw, NO_ROOM, reserve_triangles, triangle_indices};

@group(0) @binding(0) var<storage, read_write> draw: IndexedDraw;
@group(0) @binding(1) var<storage, read_write> indices: array<u32>;
var<workgroup> reserved: u32;

// In a compute shader with 64 threads:
if thread == 0u {
    reserved = reserve_triangles(&draw, meshlet.triangle_count);
    if reserved == NO_ROOM { /* add the slot to a second list */ }
}
let start = workgroupUniformLoad(&reserved); // all threads must get here
if start == NO_ROOM { return; }
for (var t = thread; t < meshlet.triangle_count; t += 64u) {
    let corners = triangle_indices(&triangles, meshlet, t, slot);
    let first = draw.first_index + 3u * (start + t);
    for (var k = 0u; k < 3u; k++) { indices[first + k] = corners[k]; }
}
```

Then call `draw_indexed_indirect` with the `draw` buffer. The vertex shader gets the slot
and the vertex back from its index:

```wgsl
import pecania::meshlets::indices::unpack_index;

let corner = unpack_index(vertex_index);
let meshlet = meshlets[visible[corner.slot]];
let vertex = vertices[meshlet.first_vertex + corner.vertex];
```

- **Plan for a full buffer.** Each triangle takes 12 bytes. Draw the meshlets on the second
  list as [above](#draw-them), or they will be missing from the image.
- **Fill many buffers with one dispatch.** If you draw several meshes, give each its own
  `IndexedDraw` and its own part of the index buffer. In a test with 64 meshes and few
  meshlets, 64 small dispatches took about 0.3 ms and one shared dispatch 0.02 ms.
- **Get the triangle from `primitive_index`.** The vertex shader no longer knows which
  triangle it works on. If you shade later, store `start` for each slot and subtract it from
  `primitive_index` in the fragment shader. This needs the device feature `PRIMITIVE_INDEX`
  and `enable primitive_index;` in the shader.

These are GPU times in milliseconds at 1600 × 900 on an M1 Max, from a separate test program
whose vertex shader also reads normals and texture coordinates:

| Visible meshlets | Without | Write the indices | Draw with them |
| --- | --- | --- | --- |
| 69,088 | 5.88 | 0.23 | 1.85 |
| 8,325 | 1.10 | 0.04 | 0.37 |
| 690 | 0.12 | 0.01 | 0.05 |

The gain is smaller if the triangles cover many pixels. With fewer than about a thousand
meshlets, frames did not finish sooner, because starting the extra passes takes time too.

## Skip hidden meshlets

A meshlet can be in view and still lie behind something else. `hides_meshlet` finds
these by comparing the meshlet's box with a depth pyramid, which is a depth buffer with
its smaller versions. `nibe_gpu::sampling::depth_pyramid` shows how to make one.

You need depth before you can skip anything, so draw in two rounds:

1. Test each meshlet against the previous frame's pyramid, with the matrix that its
   instance had in that frame. Draw the ones that were not hidden, and list the others.
2. Make a new pyramid from the depth of the first round.
3. Test the listed meshlets against the new pyramid, with this frame's matrix. Draw the
   ones that are not hidden.

Keep the new pyramid for the next frame. It lacks what the second round drew, so the next
frame may draw a few hidden meshlets. Make it again after the second round if that
matters. The previous frame only decides what is drawn first. If it is outdated, more
meshlets need the second round, but nothing goes missing.

Use the test that matches your depth buffer: `hides_meshlet_reversed` if depth is 1 at
the near plane, and `hides_meshlet` if it is 0 there. To make sure that no visible
meshlet is skipped:

- In the vertex shader, multiply by the same matrix that you pass to the test.
- Make the pyramid from exactly the part of the texture that you draw to.
- With multisampling, store the farthest sample of each pixel.
- If the depth buffer is not `depth32float`, pass the step between its values.

## See it all together

A [small renderer](../examples/support/meshlets.rs) and its
[shader](../examples/shaders/draw_meshlets.wesl) show all steps. This example draws 400
rings with it and saves an image:

```sh
cargo run --release --features workgroup-gpu --example draw_meshlets -- meshlets.ppm
```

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

Other tools also [keep the area of leaves](#keep-leaves-and-needles-full):

| Tool | What grows | Added to the error |
| --- | --- | --- |
| Pecania | Separate pieces, open or closed. Pieces with a locked vertex don't grow. | Yes |
| [meshoptimizer](https://github.com/zeux/meshoptimizer/pull/1093) | Open borders move outward, also on pieces that cross groups. Closed needles don't grow. | No |
| [NVIDIA vk_lod_clusters](https://github.com/nvpro-samples/vk_lod_clusters/tree/5da505b45074243de8656f8f05ae63b64cec2211) | The same as meshoptimizer, by default only for two-sided materials | No |
| [Unreal Engine](https://dev.epicgames.com/documentation/unreal-engine/working-with-naniteenabled-content) | Open borders, for meshes marked as foliage | Not stated |
| [Bevy](https://github.com/bevyengine/bevy/tree/5c485c424a0834de2a701c85af364ec72367bb22/crates/bevy_pbr/src/meshlet) | Nothing | |

### Speed

Median times on an M1 Max with 64 GB, in milliseconds. meshoptimizer runs on one CPU
thread. Its own functions can also be spread over several threads, which was not
measured.

| Task | Triangles | Pecania | meshoptimizer |
| --- | --- | --- | --- |
| One level | 20,736 | 26 | 9 |
| One level | 1,002,000 | 80 | 469 |
| All levels, with normals | 20,736 | 152 | 28 |
| All levels, with normals | 1,002,000 | 641 | 1,408 |

With `share_queue` enabled, the median time to build all levels with normals rose to
166 ms for the smaller mesh and 673 ms for the larger mesh. These builds took about
10% and 5% longer, respectively.

Large meshes gain the most, because a small one does not fill the GPU. The coarse
levels are always small, and each has to wait for the one before. If you have many
small meshes and free CPU cores, meshoptimizer is the better choice.

The first call of a program takes about 1.2 seconds longer, because it compiles the
shaders. A later call can also compile some, if the size of the mesh is very different.

Building all levels of the larger mesh used at most 520 MB, including the mesh itself,
against 142 MB with meshoptimizer.

To repeat the measurements, run the [example](../examples/meshlet_performance.rs) below
and the `time` and `time-levels` commands of the
[reference tool](../tools/meshopt_reference/README.md).

```sh
cargo run --release --features workgroup-gpu --example meshlet_performance
```
