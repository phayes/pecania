# Surface simplification

Simplification reduces the number of triangles in a surface while keeping its
shape. Pecania does this by merging vertices along edges. A merged vertex always
moves onto an existing one, so the result uses a subset of the original vertices.
Positions, normals and UVs stay where they are, and only the index list changes.

The input does not need to be a clean mesh. Open borders, repeated triangles and
edges shared by many triangles are accepted. Vertices stay in place where the
surface is too irregular to edit safely.

The method is a port of [meshoptimizer's simplifier](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/simplifier.cpp).

## Simplify from Rust

A job is one range of an index list. Each job runs in its own workgroup, so a
batch of jobs runs in parallel.

```rust
use pecania::workgroup::{SimplificationJob, gpu::{Runtime, SimplificationInput}};

let source = SimplificationInput {
    positions: &positions, // four f32 per vertex, the fourth is ignored
    tags: &tags,           // two u32 per vertex, see below
    indices: &indices,     // replaced by the result
};
let job = SimplificationJob {
    first_index: 0,
    index_count,
    vertices: vertex_count,
    goal: index_count / 3 / 2,     // half the triangles
    max_error: 0.01,               // in the units of the positions
};
let pass = runtime.simplify(source, &[job], 16)?;
pass.encode(&mut encoder);
```

Read the [report](../src/workgroup/simplify.rs) of each job before using its
indices. It says why the job stopped, how many triangles are left and how far the
surface moved. A refused job leaves its indices unchanged.

## Tag the vertices

The first word of a tag names the position. Give two vertices the same number
exactly when their positions are equal. This tells the simplifier that the two
sides of a UV seam or hard edge belong together, so it moves them together and
opens no gap. [Welding](welding.md) by position gives you these numbers.

The second word is 1 to keep a vertex in place, or 0. If several vertices in a job
share a position, locking one of them holds them all. A job only sees the locks
on its own vertices. Where two jobs meet, lock every vertex along the shared
border, on both sides, so that their results still fit together.

## What can move

| Vertex | Where it can go |
| --- | --- |
| Inside a smooth area | Along any of its edges |
| On an open border | Along that border |
| On a seam between two sides | Along that seam, on both sides at once |
| Anywhere else, such as a corner where seams meet | Nowhere |

An edit is also refused if it would turn a triangle by more than about 75
degrees.

A closed surface stays closed. Two separate parts can still end up touching at a
vertex or an edge, for example when a thin tube shrinks. Check the result with
[validation](calling.md) if a later step needs a clean manifold.

## The reported error

The error estimates the largest distance between the old and new surface, in the
units of the positions. It comes from the planes of the merged triangles, plus
extra terms that hold borders in place. It is not a measured distance. A flat
surface reports a small error even though it did not move.

`max_error` limits the same estimate.

## Simplify from WESL

[`pecania::simplification::simplify`](../shaders/simplification/simplify.wesl)
has the same operation without any bindings. Call `begin_simplify` once,
`advance_simplify` until the job stops, then `finish_simplify` once. The
[kernels](../shaders/kernels/simplification/start.wesl) show the bindings.

`simplify_words` and `simplify_claims` return the temporary storage that a job
needs. The result does not depend on the workgroup size.

## How it compares

The [tests](../tests/niffer/simplification/simplify.test.wesl) run 22 simplifications
and compare them with meshoptimizer. Triangle count, distance from the original,
area and border length must fall in the range that meshoptimizer itself covers
when its input triangles are reordered. For one surface, the distance range also
covers copies with a slightly different shape. The reported error may be up to a
quarter higher, because many edits are chosen at once instead of one by one.
