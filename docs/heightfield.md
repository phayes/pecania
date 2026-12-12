# Adaptive heightfield refinement

[Host](../examples/heightfield.rs) · [Shader](../examples/shaders/heightfield.wesl) · [CPU reference and integration tests](../examples/support/heightfield_tests.rs)

```sh
cargo run --release --no-default-features --features flat-gpu --example heightfield
cargo test --release --no-default-features --features flat-gpu --example heightfield -- --ignored
```

This example starts each tile with two triangles. It uses an existing
sample at each corner and recovers a protected diagonal as a breakline.
It repeatedly adds a point of greatest vertical error until every supplied
sample is within tolerance. The error bound applies to the finite sample
set. The example makes no claim about the surface between samples.

## Input and ownership

The input is a closed square in integer XY, with unique sample positions,
including all four corners. Each sample has one signed integer elevation.
The integer tolerance is in the same units. The small example limits tiles
to 4,096 samples each and a batch to 256 tiles. The host checks those
conditions when building a scene. It orders sample IDs by coordinates, so
the storage order of samples has no influence on ties.

[Connectivity](../src/flat.rs) stays separate from application arrays.

- Each vertex carries a sample and its creation stencil. A face insertion
  records three parent vertex IDs. A split records two. Initial vertices
  have level zero. Every created vertex is one level beyond its deepest
  parent. These references remain meaningful across flips.
- Boundary edges have label 1, the breakline has label 42, and free edges
  have label 0. A split copies the label to both halves. A flip may change
  only a free diagonal.
- A face caches its worst remaining sample, or an explicit empty result.
  When a face changes, enqueue its local ID in a [dirty list](../shaders/flat/dirty.wesl).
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
2. One workgroup per active mesh runs a [parallel flip batch](../shaders/flat/batch.wesl).
   Free edges use the [projected Delaunay test](../shaders/flat/grid.wesl).
   A changing mesh waits for the next round with the affected faces marked dirty.
   A failed offer or a batch unable to make progress cannot certify convergence.
3. For each settled mesh, recompute the worst sample on every dirty
   triangle. Compare the cached winners of **all** live faces. Use
   [exact fractions](../shaders/flat/height.wesl), then XY order, then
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

At an explicit host-planned point between iterations, the example
[grows storage](../src/flat/gpu/growth.rs), including cached errors,
vertices and edge labels. The dirty lists already have room for the final
capacities. The example rebinds the larger buffers, retries tiles waiting
for capacity, and leaves completed tiles alone. It needs no intermediate
count readback, map or queue submission.

After each level, the GPU reports the final active count and validates
the results. The host makes one combined readback for both levels and
checks connectivity again on the CPU. A failed parent validation blocks
only that tile on the GPU. The example then requires a valid topology
for every tile before constructing the host `Batch`. A corrupt mesh
fails this final check even if the shader isolated it successfully.
Inspect the individual states even when the active count is zero.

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

## Verification

The CPU replay starts at the recovered square. After each new point it
rebuilds the triangle list, legalizes free edges in a separate order and
reevaluates every sample. It checks the chosen point, its parents and
level, the final error, all triangles, positive winding, area, Euler
count and coverage of the breakline and perimeter. A second GPU mode
recomputes every face. Tests compare live rows across shuffled samples,
different initial capacities and workgroup sizes 1, 3, 64, 128 and 256.

Example run on Apple M1 Max, Metal, with one initial spare vertex per tile.
These are counts of face evaluations across measurements. They do not
measure elapsed time.

| Tile | Final vertices | Peak error | Tolerance | Incremental | Full rescan | Capacity pauses |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 23 | 2 | 2 | 74 | 328 | 1 |
| 1 | 12 | 2.5 | 4 | 26 | 75 | 1 |
| 2 | 4 | 15⅔ | 32 | 2 | 2 | 0 |

The test suite also checks each final triangle against every vertex in
its closed half of the square. The constrained empty-circle condition
holds independently of which free diagonal the CPU reference considers
first. A small cocircular lattice checks every initial capacity and
growth on both sides of a capacity pause.

For a fixed set of vertices, a strict free Delaunay flip decreases the
integral of the piecewise-linear interpolant of x²+y². A cocircular
flip leaves that surface unchanged. In a tie, the replacement diagonal
contains the smallest of the four points, so the sum over edges of the
rank of the smaller endpoint decreases. Together these two quantities
decrease lexicographically. A disjoint batch is equivalent to a sequence
of these flips. There are finitely many triangulations of the fixed
point set. This argument applies between successive insertions.

The example still scans all edges during legalization and all cached
winners during selection. Each reevaluated triangle tests every sample
in its tile. An application with many samples per tile could use a spatial
index.

The nested run refined 32, 13 and 2 coarse faces into 37, 21 and 14
child faces, respectively. The final peak errors were 1, 1 and 1 against
tolerances 1, 1 and 2. Tests check positive area, vertex containment and
the sum of child areas per parent. For each coarse edge they reconstruct
the exact sequence of child segments and check both incident owners and
the inherited label. They also check vertex permanence, each child's
material, an independent final error scan and equivalence with a full
GPU rescan. They directly reject edge crossings and T-junctions, compare
the coarse snapshot against an independent run and split a breakline
with a different material on each side. This is a two-level example with one shared sample set per
tile. It does not implement a general multiresolution renderer.

## Timing independent tiles

Run the [benchmark](../examples/support/heightfield_bench.rs) on an
adapter with timestamp queries. Save stdout to retain individual trials
in microseconds. The normal example does not need timestamps.

```sh
MOPMESH_BENCH=1 cargo test --locked --release --no-default-features --features flat-gpu \
    --example heightfield growing_tiles_benchmark -- --ignored --nocapture
```

The baseline at `aefdb14` used Apple M1 Max through Metal, 64 lanes, six
warmups and 24 timed repetitions per variant. Each group of four tiles
uses rows 0, 1, 2 and 0 from the table above. The singleton uses row 0.
Trials interleave the six variants, balancing positions and neighboring
pairs over each six repetitions to limit drift. This follows the rationale
in the [Google Benchmark guide](https://google.github.io/benchmark/user_guide.html#random-interleaving).
The batches run in increasing size order. Compare variants **within**
each size. These measurements describe one run on one device.

GPU timestamps span the start of breakline recovery through the last
scheduling pass. This includes a validation after recovery, queue
construction, indirect dispatches and any relocation copies. It excludes
the first and last validation, host allocation and readback. Setup measures
host time through recording the timestamp resolve. Total wall time runs
from batch upload through CPU decoding and validation of the result. It
excludes adapter and shader module creation, input construction and the
separate CPU replay. Each timed result must match the replay-checked GPU
reference in live topology, revision, vertices, labels, flip counts and
final error.

| Tiles | Full scan | Dirty faces | Dirty + growth | Dirty, 34 rounds | No edits, 64 rounds | No edits, 2 rounds |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.43 | 12.14 | 12.70 | 8.98 | 8.40 | 0.56 |
| 8 | 14.40 | 12.63 | 14.56 | 10.70 | 8.50 | 0.56 |
| 64 | 15.61 | 13.27 | 14.38 | 8.87 | 8.54 | 0.63 |
| 256 | 17.57 | 13.55 | 14.83 | 9.01 | 9.07 | 0.84 |

Values are median GPU milliseconds. The first three variants record 64
rounds. Growth starts with room for one new vertex per tile, then expands
to the same final capacities as the preallocated batches after round four.
The 34-round diagnostic uses the slowest tile's measured convergence
from the reference run. It assumes advance knowledge of the result.
The idle controls raise the tolerance so every tile finishes on its first
pass after recovery. Empty indirect passes and scheduling still cost time.
Their costs can overlap other work, so do not subtract the control.

- At 256 tiles, caching reduced face evaluations from 46,144 to 11,264.
  The paired median GPU saving was 3.21 ms (middle half 0.69–6.60 ms,
  19 of 24 faster). As in [Garland and Heckbert's terrain refinement](https://www.cs.cmu.edu/~garland/scape/scape.pdf),
  local edits limit the region that needs new error evaluations. Here
  each triangle caches a winner and selection still visits all faces.
- With growth, 192 tiles paused for space. The paired GPU difference
  from preallocation was +0.07 ms (middle half −1.52 to +3.42 ms,
  12 of 24 slower). This run cannot resolve a small migration penalty.
- Removing the 30 known idle rounds saved a paired median of 5.15 ms
  on active input (22 of 24 faster). On idle input 64 rounds exceeded
  two rounds in every trial, by a paired median of 8.29 ms. A shorter
  schedule must still surface unfinished work.
- With pipeline creation in each run, setup alone took 21.76 ms
  for 256 preallocated dirty tiles, out of 40.95 ms median wall time.
  Measure reuse before changing the cache or the mesh layout.

## Pipeline reuse

The example prepares all seven pipelines once for a chosen workgroup size.
Retain the value from `app.prepare(lanes)` across workloads. Each run
binds its own buffers, including fresh bindings after growth and at the
parent-to-child transition. No work list, counter, cache or mesh from a
previous run is part of the prepared operation.

The [example helper](../examples/support/workgroup.rs) keeps the device,
pipeline and its inferred layout together. A bound pass keeps the pipeline
and its own bind group. Rebinding cannot change a previously prepared pass.
The [regression test](../examples/support/heightfield_tests.rs) records
two workloads of different lengths in A, B, A order and checks both
queues, untouched sentinel words and input states. This follows
[Apple's advice on persistent pipeline objects](https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/PersistentObjects.html).
[WebGPU's default layout rule](https://www.w3.org/TR/webgpu/#default-pipeline-layout)
also rules out borrowing another pipeline's automatically inferred bind
group, even if the binding numbers match.

At `f8fd1b5` the benchmark finished with a paired comparison on 256 dirty
tiles at 64 rounds on the same M1 Max. Each trial uses the same shader modules,
allocates new buffers and runs the same GPU commands. The control recreates
the seven pipelines once per batch. Both variants warm up six times, then
run 24 times in alternating order. Values are milliseconds.

| Interval | Recreate median | Reuse median | Paired saving, median [middle half] |
|---|---:|---:|---:|
| Setup and recording | 14.74 | 0.49 | 14.25 [13.95, 14.55] |
| GPU span | 11.14 | 10.75 | 0.43 [−0.53, 1.55] |
| Total wall | 31.05 | 16.32 | 14.91 [13.87, 15.82] |

Reusing pipelines reduced setup and wall time in all 24 pairs. GPU changes
are too variable to infer a speedup. The remaining wall time includes
submission, validation outside the timed GPU span, waiting and readback.
These are warm costs. The initial synchronous preparation took 21 ms in
this process and 672 ms in an earlier launch. The first reference call
also took 58 ms in this process. Driver caches and work deferred to first
use can affect both numbers. Neither is a cold-start guarantee.

## Refreshing the active list

[Wald's study of active thread compaction](https://www.sci.utah.edu/~wald/Publications/2011/PathCompaction/compact.pdf)
shows why fewer active GPU threads alone do not predict the benefit of
compaction. Here a job owns a whole workgroup. The relevant tradeoff
is the cost of dispatching a group that immediately exits against the
cost of rebuilding and copying the list. The sweep includes early exits,
one long-running job and capacity pauses. [WebGPU usage scopes](https://www.w3.org/TR/webgpu/#synchronization)
allow each indirect compute dispatch to use its own bindings within
a pass. List generation and the copy to indirect arguments still take
place outside the pass containing the edit rounds.

The benchmark varies only the maximum rounds per list. Each phase starts
with a fresh list. With budgets of 4 and 60 rounds, a limit of 16 builds
five lists before the common final recount. A limit of 64 builds two.
All variants record both indirect dispatches for each of the 64 rounds.
The table gives median GPU milliseconds on the M1 Max with Metal.
Each row uses six interleaved warmups and 24 measured trials per column.

| Input | 1 | 2 | 4 | 8 | 16 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| One tile | 7.79 | 5.77 | 4.48 | 4.02 | 3.86 | 3.89 |
| 256 mixed | 8.65 | 6.69 | 5.54 | 5.00 | 4.85 | 4.89 |
| 256 with growth | 9.08 | 7.11 | 5.78 | 5.43 | 5.30 | 5.25 |
| 256 done in one round | 7.03 | 3.80 | 2.32 | 1.68 | 1.55 | 1.44 |
| One busy, 255 done in one round | 7.97 | 5.88 | 4.75 | 4.39 | 4.14 | 4.12 |

The example uses **16 rounds**. It came close to one list per phase
while limiting stale IDs to 15 more rounds. On 256 mixed tiles it saved
a paired median of 3.81 ms over refreshing every round (middle half
3.70–3.98 ms, 24 of 24 faster). Wall medians were 13.34 and 7.02 ms.
With the 16-round policy in place, tightening the budget to the known
convergence point saved just 0.36 ms in the separate paired comparison.
The example still reports unfinished tiles when a budget is too small.

Every trial checks the entire output against a fresh list per round.
The [tests](../examples/support/heightfield_tests.rs) also exercise
all-paused lists with no remaining dispatches, stale IDs after failure,
zero budget after growth, a list longer than the remaining budget, and
child promotion. A schedule that can wake jobs inside a phase needs a
different refresh rule.
