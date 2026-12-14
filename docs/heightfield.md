# Adaptive heightfield refinement

The [heightfield shader](../examples/shaders/heightfield.wesl) starts each tile with two triangles. It uses an existing
sample at each corner and recovers a protected diagonal as a breakline.
It repeatedly adds a point of greatest vertical error until every supplied
sample is within tolerance. The error bound applies to the finite sample
set. The example makes no claim about the surface between samples.

## Input and ownership

The input is a closed square in integer XY, with unique sample positions,
including all four corners. Each sample has one signed integer elevation.
The integer tolerance is in the same units. The small example limits tiles
to 4,096 samples each and a batch to 256 tiles. Check those
conditions when building a scene. Order sample IDs by coordinates so
the storage order of samples has no influence on ties.

[Connectivity](../src/workgroup.rs) stays separate from application arrays.

- Each vertex carries a sample and its creation stencil. A face insertion
  records three parent vertex IDs. A split records two. Initial vertices
  have level zero. Every created vertex is one level beyond its deepest
  parent. These references remain meaningful across flips.
- Boundary edges have label 1, the breakline has label 42, and free edges
  have label 0. A split copies the label to both halves. A flip may change
  only a free diagonal.
- A face caches its worst remaining sample, or an explicit empty result.
  When a face changes, enqueue its local ID in a [dirty list](../shaders/workgroup/dirty.wesl).
  More edits to the same face need no additional list slots.

## One submission

The host records an initial validation, segment recovery and another
validation. Each tile starts with every face marked dirty. A refusal
prevents that tile from entering the active set.

The host groups up to 16 rounds under one active list.

1. A small scheduling dispatch appends active mesh IDs to a list and
   counts them. The host records a 12-byte GPU copy into a separate
   indirect argument buffer. List order is immaterial because mesh
   ranges are disjoint. The list stays fixed for this group of rounds.
2. One workgroup per active mesh runs a [parallel flip batch](../shaders/workgroup/batch.wesl).
   Free edges use the [projected Delaunay test](../shaders/workgroup/grid.wesl).
   A changing mesh waits for the next round with the affected faces marked dirty.
   A failed offer or a batch unable to make progress cannot certify convergence.
3. For each settled mesh, recompute the worst sample on every dirty
   triangle. Compare the cached winners of **all** live faces. Use
   [exact fractions](../shaders/workgroup/height.wesl), then XY order, then
   local face ID. A shared-edge sample has the same error on both sides.
   A workgroup reduction selects a single winner. At or below tolerance,
   finish. Otherwise, insert into a face or split an edge, update labels
   and provenance, and publish the counts and revision. The next batch
   legalizes the changed mesh. Repeat steps 2 and 3 within this compute
   pass until the next list refresh or the phase ends.

Within a phase, tiles can leave the active set and none can join. The
list can therefore contain extra IDs. Only lane zero reads the tile
status, then broadcasts it before either dispatch changes any data.
Legalization runs only on `RUN`. Measurement runs only on `MEASURE`,
an intermediate state that must be cleared by the end of that round.
Every other group exits without changing counters or buffers. Growth
and child promotion can activate more tiles, so each starts a fresh
phase. A final scheduling pass recounts unfinished work after any
partial group of rounds. The readback checks every active ID exactly
once and rejects a leftover intermediate state.

A previously selected sample becomes an exact vertex. It cannot be chosen
again. The maximum error need not decrease on every step, since a flip
changes the interpolation surface. With sufficient capacity, at most one
insertion per noncorner sample is necessary. Legalization can take multiple
batches between insertions. A finite recording budget can leave work pending.

After each dispatch, inspect the individual states even when the active count is zero.

Counters are per level. Growth and list refreshes preserve them.
Promotion saves the parent snapshot and resets the child's passes,
edits, evaluation counts and pauses. A refused promotion has zero
child work. Each successful split or insertion adds one vertex.

| Final status | Interpretation |
|---|---|
| `RUN` | More iterations required. The last peak can predate an edit. |
| `DONE` | All samples are within tolerance. An empty winner means no remaining samples. |
| `FULL` | No space for the next complete edit. The cached winner survives. |
| `BAD_INPUT` | Input, recovery or binding check failed. |
| `BAD_FLIP` | A geometry or topology check failed, or a requested flip batch made no progress. |
| `BAD_CACHE` | Invalid cache inputs or a conflicting sample at a vertex. |
| `PARENT_NOT_READY` | The parent did not converge, its checks failed or the requested tolerance increased. |

## Nested refinement

The example keeps the settled parent buffers and creates a second level
without reading back the parent. A copy with the same capacities duplicates
live counts, topology and attributes. For a child with a tighter tolerance,
`begin_child` on that copy does three things.

1. Keep all existing feature labels. Protect every other coarse edge
   with the high bit and its local edge ID. This encoding is reserved in
   this example. A split preserves the support on both pieces.
2. Give each coarse face its own local ID as parent and assign a material
   from the highest corner relative to the supplied elevation cutoff.
   Initialize child triangles with that parent's ID and material. A split
   uses the correct side's values independently on each side of a shared
   edge. A free diagonal has both faces in the same parent, so flips
   preserve both tags.
3. Reuse the cached sample winners. The geometry, samples and interpolation
   rule remain fixed at promotion. The cache includes winners below the
   old tolerance. Reevaluate changed faces after each later edit.

A missing or unfinished parent cannot seed a child. Child completion
requires a new error check. Every coarse vertex remains unchanged. In XY
each parent triangle is exactly tiled by its children. Coarse edges become
collinear chains with shared vertices on both sides. Elevations at new
vertices come from the samples, so the two levels can differ in 3D along
the same projected edge. Rendering different levels side by side would
need a separate transition policy.
