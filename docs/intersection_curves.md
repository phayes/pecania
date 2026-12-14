# Intersect two prepared solids

Use [checked solids](solid_queries.md) in the same immutable batch
and coordinate frame. A job can compare any two slots, including
the same solid twice. Supply their capture epochs in operand order.
The example requests the first captures of slots 0 and 1.

```rust
use mopmesh::workgroup::{PairJob, gpu::Preparation};

let job = PairJob::new(0, 1, 1, 1);
let jobs = storage(&device, "ordered pairs", &[job.words()]);
let geometry = gpu.prepare_geometry(&positions, Preparation::new(4096))?;
let solid = geometry.validate_solid()?;
let cuts = solid.intersections(&jobs, 1, 1024)?;

positions.mark_written(&mut encoder);
geometry.encode_capture(&mut encoder);
solid.encode_validation(&mut encoder);
cuts.encode(&mut encoder);
```

Here `storage` [uploads](../examples/support/buffers.rs) a storage
buffer. The third argument of `intersections` is the maximum number of
triangle box candidates **per job**. Use zero for a count pass, then
retry with the largest required count, retaining the same snapshots.
Call `cuts.prepare_readback()` for optional diagnostics. The
[Rust implementation](../src/workgroup/gpu/prepared/pair.rs)
records two dispatches, each with one workgroup per job.

## Results

Read `cuts.reports()` as 64-byte `PairReport` rows. Only
`PairStatus::Intersections` authorizes reading the geometry. Check
`pair_current` in WESL or `matches` on the full array of live descriptors
from the same allocation. A recapture invalidates the result, including
a failed recapture. Reusing an intersection handle replaces its buffers.
Keep the input buffers fixed across both passes. Never substitute
another allocation with equal epochs or modify the output externally.

For each successful job use rows `base..base + count` of both arrays.

- `cuts.faces()` contains 8-byte `vec2u` local face IDs, A then B.
- `cuts.cuts()` contains 496-byte [TriangleCut](cut_constructions.md)
  records. A box candidate can have kind `NO_CUT`. Keep points,
  segments and coplanar areas distinct. The counts in the report
  count face pairs, so several rows can describe one physical edge.
  A zero count says nothing about containment.
- A successful empty operand has a checked empty topology and capture.
  It contributes no candidates. Open, reversed and unchecked inputs
  fail. Different jobs can succeed or fail independently.

| Status | Action |
|---|---|
| `Capacity` | Allocate at least `count` candidate rows and retry |
| `VisitLimit` | Increase the per-lane visit budget via `intersections_with_budget` |
| `Range` | The common exact frame or a construction failed. Inspect `first_unresolved` if present |
| `Stale` | Submit jobs for the current captures |
| `NotSolid` | Examine the two topology, contact and orientation reports |
| `Resource` | Check slots, storage, scratch and data integrity |
| `Candidates` | Intermediate result only. Run the construction pass |

## Shared curves

The two words in `CutVertex.key` identify the smallest source feature
containing the point on each operand. The upper two bits tag a vertex
(0), edge (1) or face (2). The low 30 bits give its local ID. The
undirected edge ID removes the reversal bit. Standalone triangle cuts
without source IDs leave both words at `INVALID`.

For one ordered pair of embedded simplicial solids, a key identifies
one point. A vertex fixes its position. Two edge interiors give a
proper crossing. A pierce of a face interior by an edge is unique.
Collinear overlaps, and edges contained in a face plane, end on
smaller features. This is why an endpoint on several incident faces
has the same key. No position welding or rounding is involved.

The [WESL consumer](../examples/shaders/workgroup_curves.wesl)
emits one link for a segment and a closed perimeter for a coplanar
area. Each link is a `vec4u` holding the two keys. Reserve six links
per candidate slot. When the output range fits, unused links in it contain four `INVALID`
words. An undersized output binding skips the whole range.
Pass one workgroup per job. Merge duplicate undirected links by their
keys when assembling a graph. Keep the exact positions and source
IDs alongside the graph. Generic transverse intersections form closed
loops. Point contacts and coplanar patches have different connectivity.

## Implementation and limits

The [candidate pass](../shaders/workgroup/candidates.wesl) reduces
the common lossless grid units and traverses B's Nibe tree for every
triangle box in A. Filter the padded leaf boxes against the actual
bounds, including touching. Never drop a candidate based on relative
face IDs. Each lane counts its strided faces, then a Nibe inclusive
scan reserves its output interval. While counting, each lane retains
up to 64 hits in traversal order as two local 16-bit IDs per word.
The input limit of 65,536 faces makes this lossless. Only after the
total fits may the lane emit. A longer walk replays the full lane
against the same immutable inputs, with the same visit limit. Neither
an empty lane nor a short list needs a second traversal. This keeps
byte-for-byte candidate order without per-face offsets. Compare the
use of prefix sums in
[Collision-Streams](https://gamma.cs.unc.edu/CSTREAMS/i3d.pdf).

The Rust runtime chooses 256, 128 or 64 lanes within device limits.
At the two larger widths, subdivide each of the 64 original sequences
into adjacent intervals before the prefix sum. This keeps candidate
IDs stable. The same partition preserves vertex IDs in indexing.
The visit limit applies to each physical lane, so wider groups can
complete some walks that previously exhausted the budget.

The [solid certificate](solid_queries.md) allows up to 65,536 faces
per operand. A lane gets 262,144 visits per walk by default. Clamp to
`u32::MAX / WORKGROUP_SIZE` before counting so neither total wraps.
Each emitted pair costs at least one visit. Validate that all corners
fit the common frame before authorizing the second pass. Each
candidate must also pass the combined signed span check. The
[construction pass](../shaders/workgroup/cuts.wesl) resolves each
candidate once, attaches feature IDs and reports any refusal.
Pass only the candidate report into construction. A final success
report supplied as input produces a resource error. Replaying a
refusal does not preserve construction diagnostics such as the first
unresolved index.
Both passes require a free scratch word per lane. Each uses eight
storage bindings. An allocation with N jobs of capacity C costs
504 bytes per candidate slot plus two 64-byte reports per job,
a 16-byte job and eight shared parameter bytes. Zero-length bindings
reserve one dummy row. This is a bounded reference layout. The
large exact records warrant a compaction experiment on sparse cuts.

[The integration test](../tests/support/prepared_pairs.rs) compares
every candidate with Cartesian box tests and all intersections with
the independent halfspace reference. It checks original feature IDs,
one and four transverse loops, overlap with different diagonals,
coincident faces, point contact, disconnected components, containment,
empty operands, stale jobs, budget exhaustion and retry.
