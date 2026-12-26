# Surface simplification

Simplification reduces the number of triangles in a surface while keeping its
shape. Pecania does this by merging vertices along edges. A merged vertex always
moves onto an existing one, so the result uses a subset of the original vertices.
Positions, normals and UVs stay where they are, and only the index list changes.
If you want a closer match, a last step can [move the remaining vertices](#move-vertices-for-a-closer-fit).

The input does not need to be a clean mesh. Open borders, repeated triangles and
edges shared by many triangles are accepted. Vertices stay in place where the
surface is too irregular to edit safely, unless you [allow it](#break-seams-where-needed).

To build many levels of detail for a renderer, use [meshlets](meshlets.md) instead.
They call this simplifier for you.

The method is a port of [meshoptimizer's simplifier](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/simplifier.cpp).

## Simplify from Rust

A job is one range of an index list. Use one job for a large mesh, or many jobs
for many small ones. All jobs in a call run together, and each gives the same result as
it would alone. The Rust functions need the Cargo feature `workgroup-gpu`.

```rust
use pecania::workgroup::{SimplificationJob, gpu::{Runtime, SimplificationInput}};

let source = SimplificationInput {
    positions: &positions, // four f32 per vertex, the fourth is ignored
    tags: &tags,           // two u32 per vertex, see below
    indices: &indices,     // replaced by the result
    attributes: None,      // or normals and other values to preserve
    fitted_positions: None, // or a buffer for moved vertices
};
let job = SimplificationJob {
    first_index: 0,
    index_count,
    vertices: vertex_count,
    goal: index_count / 3 / 2,     // half the triangles
    max_error: 0.01,               // in the units of the positions
    permissive: false,
    avoid_contacts: true,          // keep separate parts from touching
};
let pass = runtime.simplify(source, &[job], 16)?;
pass.encode(&mut encoder);
```

Read the [report](../src/workgroup/simplify.rs) of each job before using its
indices. It says why the job stopped, how many triangles are left and how far the
surface moved. A refused job leaves its indices unchanged.

The last argument limits the number of rounds. Each round merges vertices all over the
surface. Removing half the triangles usually takes 4 to 8 rounds, and removing three
quarters takes 8 to 12. A higher limit is safer but costs a little time for each unused
round. If the report says that a job ran out of its budget, raise the limit, up to 1,024.

On an M1 Max, one mesh of 99,856 triangles shrinks to a quarter in about 10 ms, and 64
meshes of 4,900 triangles take about 22 ms together.

## Move vertices for a closer fit

Simplified surfaces tend to cut corners, because every remaining vertex is an original
one. Pass `fitted_positions` to move the remaining vertices closer to the original
surface at the end. The buffer needs a copy of the positions, so create it with the same
contents or copy them first:

```rust
encoder.copy_buffer_to_buffer(&positions, 0, &fitted, 0, positions.size());
let source = SimplificationInput { fitted_positions: Some(&fitted), ..source };
```

Draw the result with `fitted` instead of `positions`. On five test meshes, the surfaces
were 10 to 28% closer to the original on average, for 5 to 7% more time. The worst point
improved less, and on one mesh it got 6% worse.

- Fixed vertices stay in place. If two jobs share vertices, fix those, or each job moves them somewhere else.
- Normals and other attributes keep their values, so recompute normals if you need them to match.
- The error in the report does not count this step.
- You can pass `positions` itself to change them in place.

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
vertex or an edge, for example when a thin tube shrinks. Set `avoid_contacts` to refuse
such edits. A closed manifold mesh then stays a manifold. Its separate pieces can no longer
disappear, so a very low goal can be out of reach. The option looks at which triangles share
vertices. It does not stop surfaces from passing through each other.

Vertices with more than 4,096 triangles stay in place. Those with more than 256 wait until
their neighbors have merged. Where hundreds of triangles or vertices share a position, the
search for an allowed edit can also end early.

### Break seams where needed

Set `permissive` to also simplify where the surface is irregular or several seams
meet. Seams can break there, so UV coordinates may jump or stretch, but no gaps
open. To keep the seams at some vertices, put 2 in the second word of their tags, or 3
to also keep the vertices in place. Positions that more than 256 vertices share keep the
usual rules.

## The reported error

The error estimates the largest distance between the old and new surface, in the
units of the positions. It comes from the planes of the merged triangles, plus
extra terms that hold borders in place. If you pass attributes, their changes count
too. It is not a measured distance. A flat surface reports a small error even though
it did not move.

`max_error` limits the same estimate.

## Simplify from WESL

To simplify a small mesh inside one workgroup of your own shader, use
[`pecania::simplification::simplify`](../shaders/simplification/simplify.wesl). Call
`begin_simplify` once, `advance_simplify` until the job stops, then `finish_simplify`
once. `simplify_words` and `simplify_claims` return the temporary storage that a job
needs. It has no option to avoid contacts or move vertices.

[`pecania::simplification::batch`](../shaders/simplification/batch.wesl) spreads any number
of jobs over the whole GPU, as the Rust function does. It needs many ordered dispatches,
which its documentation lists. Some of the steps, the settings for a dispatch and the
buffer sizes are in its [internal modules](../shaders/simplification/internal/batch_tables.wesl).
The [kernels](../shaders/kernels/simplification/batch_prepare.wesl)
show the bindings.

The two choose different merges, so their results differ slightly. Neither result depends
on the workgroup size.

## How it compares

The tests of the [batch](../src/workgroup/gpu/simplify/tests.rs) and of the
[version for one workgroup](../tests/niffer/simplification/simplify.test.wesl) each run the
same 36 simplifications and compare them with meshoptimizer. Triangle count, distance from the original,
area and border length must fall in or near the range that meshoptimizer itself
covers when its input triangles are reordered. For some surfaces, the distance range
also covers copies with a slightly different shape. The
[fixture notes](../tests/fixtures/README.md) describe each case. The reported error
may be up to a quarter higher, because many edits are chosen at once instead of one
by one.
