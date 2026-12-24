# Surface simplification

Simplification reduces the number of triangles in a surface while keeping its
shape. Pecania does this by merging vertices along edges. A merged vertex always
moves onto an existing one, so the result uses a subset of the original vertices.
Positions, normals and UVs stay where they are, and only the index list changes.

The input does not need to be a clean mesh. Open borders, repeated triangles and
edges shared by many triangles are accepted. Vertices stay in place where the
surface is too irregular to edit safely, unless you [allow it](#break-seams-where-needed).

To build many levels of detail for a renderer, use [meshlets](meshlets.md) instead.
They call this simplifier for you.

The method is a port of [meshoptimizer's simplifier](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/simplifier.cpp).

## Simplify from Rust

A job is one range of an index list. Each job runs in its own workgroup, so a
batch of jobs runs in parallel. The Rust functions need the Cargo feature
`workgroup-gpu`.

```rust
use pecania::workgroup::{SimplificationJob, gpu::{Runtime, SimplificationInput}};

let source = SimplificationInput {
    positions: &positions, // four f32 per vertex, the fourth is ignored
    tags: &tags,           // two u32 per vertex, see below
    indices: &indices,     // replaced by the result
    attributes: None,      // or normals and other values to preserve
};
let job = SimplificationJob {
    first_index: 0,
    index_count,
    vertices: vertex_count,
    goal: index_count / 3 / 2,     // half the triangles
    max_error: 0.01,               // in the units of the positions
    permissive: false,
};
let pass = runtime.simplify(source, &[job], 16)?;
pass.encode(&mut encoder);
```

Read the [report](../src/workgroup/simplify.rs) of each job before using its
indices. It says why the job stopped, how many triangles are left and how far the
surface moved. A refused job leaves its indices unchanged.

## Simplify one large mesh

`simplify` gives each job one workgroup, so a single large mesh leaves most of the GPU
idle. From about 5,000 triangles, use `simplify_in_patches` instead. It cuts the mesh into
patches of about 1,000 triangles, simplifies them all at once and repeats with new cuts:

```rust
let pass = runtime.simplify_in_patches(source, job, 16)?;
pass.encode(&mut encoder);
```

On an M1 Max, it reduces 99,856 triangles to a quarter in about 30 ms instead of 360.
Closed surfaces stay closed. A few things differ:

- **The worst point is further off.** On that mesh, the result was 8% further from the original on average and 63% further at the worst point, which was 0.3% of the mesh's width.
- **The reported error adds up over all passes**, so it is usually higher. `max_error` limits the same sum, so a tight limit stops earlier than in `simplify`.
- **Triangles come out in a new order** that keeps neighbors together.
- **Small meshes and very low goals can stop early**, because vertices on a cut stay in place.
- **Position numbers and indices** must be below the number of vertices in both buffers.

To simplify many small meshes, keep using `simplify` with one job each.

## Tag the vertices

The first word of a tag names the position. Give two vertices the same number
exactly when their positions are equal. This tells the simplifier that the two
sides of a UV seam or hard edge belong together, so it moves them together and
opens no gap. [Welding](welding.md) by position gives you these numbers.

The second word is 1 to keep a vertex in place, or 0. It can also
[protect a seam](#break-seams-where-needed). If several vertices in a job
share a position, locking one of them holds them all. A job only sees the locks
on its own vertices. Where two jobs meet, lock every vertex along the shared
border, on both sides, so that their results still fit together. A locked vertex
can still disappear together with all its triangles, for example when a small loose
piece collapses.

## Preserve normals and other attributes

Without attributes, only the shape counts. A surface can then keep its outline and
still be shaded wrongly. Pass up to 16 values per vertex, with a weight for each:

```rust
use pecania::workgroup::gpu::VertexAttributes;

let attributes = Some(VertexAttributes {
    values: &normals,          // three f32 per vertex, without padding
    weights: &[0.5, 0.5, 0.5],
});
```

With a weight of 1, changing a value by 1 over some distance is as bad as moving the
surface by that distance. A weight of 0.5 suits normals. Keep the values times their
weights within a range of about 100, or the error gets inaccurate.

## What can move

| Vertex | Where it can go |
| --- | --- |
| Inside a smooth area | Along any of its edges |
| On an open border | Along that border |
| On a seam between two sides | Along that seam, on both sides at once |
| Anywhere else, such as a corner where seams meet | Nowhere |

An edit is also refused if it would turn a triangle by more than about 75
degrees, or if the triangle is or becomes so thin that rounding decides which way it
faces.

A closed surface stays closed. Two separate parts can still end up touching at a
vertex or an edge, for example when a thin tube shrinks. Check the result with
[validation](calling.md) if a later step needs a clean manifold.

### Break seams where needed

Set `permissive` to also simplify where the surface is irregular or several seams
meet. Seams can break there, so UV coordinates may jump or stretch, but no gaps
open. To keep the seams at some vertices, put 2 in the second word of their tags, or 3
to also keep the vertices in place.

## The reported error

The error estimates the largest distance between the old and new surface, in the
units of the positions. It comes from the planes of the merged triangles, plus
extra terms that hold borders in place. If you pass attributes, their changes count
too. It is not a measured distance. A flat surface reports a small error even though
it did not move.

`max_error` limits the same estimate.

## Simplify from WESL

[`pecania::simplification::simplify`](../shaders/simplification/simplify.wesl)
has the same operation without any bindings. Call `begin_simplify` once,
`advance_simplify` until the job stops, then `finish_simplify` once. The
[kernels](../shaders/kernels/simplification/start.wesl) show the bindings.

`simplify_words` and `simplify_claims` return the temporary storage that a job
needs. The result does not depend on the workgroup size.

## How it compares

The [tests](../tests/niffer/simplification/simplify.test.wesl) run 36 simplifications
and compare them with meshoptimizer. Triangle count, distance from the original,
area and border length must fall in or near the range that meshoptimizer itself
covers when its input triangles are reordered. For some surfaces, the distance range
also covers copies with a slightly different shape. The
[fixture notes](../tests/fixtures/README.md) describe each case. The reported error
may be up to a quarter higher, because many edits are chosen at once instead of one
by one.
