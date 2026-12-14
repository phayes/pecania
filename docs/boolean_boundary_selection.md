# Direct boundary construction for one Fast selection

[The Rust methods](mesh_booleans.md#select-the-boundary-directly)
implement five ideas from the [BoolMesh study](boolean_boolmesh_study.md)
using MopMesh's own intersection records, grid predicates and workgroup
collectives. They share the production candidate walk and cut construction.
For a single ranked Fast selection at zero tolerance, `encode_one`
constructs the boundary with attribute donors when one dispatch is
available. `encode_geometry` omits those donors. Verified and the
reusable `encode_pair` retain complete construction.

## From cuts to output

1. [Classify source vertices](../shaders/workgroup/boundary_vertices.wesl).
   Pick a representative corner for each incident vertex. An original
   vertex outside the other solid's bounding box is outside. For the
   remaining vertices, compact the queries and trace independent rays
   through its BVH toward the nearest side of the box. The distance
   estimate only chooses a direction. Map each ray to positive Z and
   evaluate the edge signs on the pair's lossless integer grid. A
   symbolic XY shift by (ε, ε²) breaks ties at projected edges and
   vertices. Only proper transverse cuts are eligible, so this shift
   cannot move a vertex across the other surface.
2. Assign vertex IDs before triangulation. One prefix scan compacts the
   nonempty cut records. Each outgoing segment owns one crossing vertex.
   A second scan numbers the retained originals, followed by the crossing
   vertices. Each incoming endpoint finds its outgoing partner by key in
   a shared incident face. The face builder checks exact point equality
   even when denominators differ.
3. [Construct the retained edges](../shaders/workgroup/boundary_rows.wesl).
   Keep or discard whole uncut faces. Queue only faces with segments.
   Orient each segment using the cut vote and operation. Walk the hits on
   each original edge in order, alternating the retained intervals.
   Each retained corner must have one successor. Walk cycles starting
   on original intervals first. Every remaining cycle must lie entirely
   inside the face. A retained island has parent winding. A hole has
   the opposite winding and requires a local triangulation of the
   enclosing face.
4. [Triangulate the cycles](../shaders/workgroup/cut_paths.wesl).
   Emit a triangle after its turn check. For a quad, rank both diagonals
   by the weaker child and check both turns before accepting a split.
   Longer rings fitting a regular row use ranked ear clipping. Each lane
   scans up to 32 scores in eight four-component vectors. The first matching
   component of the first matching vector gives the same tip as the
   ascending scalar scan on tied scores. If a child fails its frame
   or stored turn check, [search for another triangulation](../shaders/workgroup/boundary_repair.wesl)
   of that source row. Leave the vertices, constraints and other rows
   untouched.
5. [Emit the indexed result](../shaders/workgroup/direct_boundary.wesl).
   Scan the piece counts and write the preassigned IDs directly. Geometry
   calls omit barycentric projection for cut corners. On uncut faces
   they retain the original positions for the stitch check and skip
   writing donor keys and identity weights. Attribute calls
   keep the donor weights. Both check stored positions, turns, seam
   agreement and closed, marked vertex fans before returning success.

## Local repair and projection quality

A subchain from corner i to corner j can be triangulated if it is a
single edge or has a pivot k with two triangulable subchains and a
valid triangle (i, k, j). Try chains in increasing endpoint order, with
the start moving backward for each endpoint. Check the exact turn,
the f32 frame and the turn after rounding in the same cyclic order used
for emission. Two arrays of bit masks store the reachable starts and
ends. Recompute each pivot on the way out. The search takes cubic time
in the ring size in the worst case, bounded by 24 or 32 corners, and
uses linear private storage. No new workgroup scratch is needed.

Commit the new pieces only after all rings on the row succeed. When
a strong triangulation fails, both public paths can retain the ranked
pieces with weak frames, provided each stored triangle passes the
range and projected orientation tests of complete Fast. If a child
reverses or collapses, search alternate diagonals with the frame
check deferred. Never accept a wrong stored orientation.

Attribute transfer uses the validated **input** triangle. For a point
on a known source edge, [project it onto the segment](../shaders/workgroup/split_face.wesl)
using distances along the edge from both endpoints. The opposite
weight is exactly zero. Projecting onto the whole triangle first and
then masking the opposite weight can move an attribute along a thin
face. That approach missed the independent UV reference by 0.000101
in the corpus, beyond the 0.0001 tolerance. Interior points use the
full parent projection. The output's ability to serve as a future
projection target is a separate property. Request `Checks::QUALITY`
before projecting, including after a complete retry. It is separate
from the six `Checks::SOLID` checks.

## Holes and large faces

When a retained loop cannot be filled independently, [triangulate
the constrained face](../shaders/workgroup/boundary_holes.wesl) with
the existing exact arrangement and repair its unconstrained diagonals.
Start from every directed retained edge, including the clockwise edges
around holes. Consume an incident triangle on the material side, cancel
its edges already on the frontier and expose the reverse of its other
edges. A cut can only be consumed. Require an empty frontier and check
the stored turns of all retained triangles. Other rows in the job keep
their direct results.

A [sparse overflow path](../shaders/workgroup/boundary_overflow.wesl)
handles transverse rows with up to 128 corners, including the three
original corners. The source face capacity minus the combined input
face count is the page pool for that job. Only oversized rows draw on
it. Count unique keys by incidence, prefix-sum the page requests and
check the entire reservation before writing any pages. An insufficient
pool sends the job through complete Fast with the original cuts. If
the regular construction also exceeds its width it declines the job.

Each page repeats the three parent corners for the crossing check.
The remaining slots hold three donor corners per triangle, giving
seven triangles per compact page or nine per wide page. Reserve for
at most `2n - 5` triangles for an n-corner source. Use
`layout.boundary_overflow_rows(n)` for this bound, or
`layout.boundary_face_capacity(source_faces, widths)` for a whole job.
The corresponding
unused neighbor slots hold the directed vertex lists, preview grid
and endpoint references. The original rational points stay in the cut
records. Every new diagonal must preserve exact and stored orientation.
If ear clipping stalls with multiple rings, join two visible vertices
in different rings. A bridge duplicates list nodes only. Reject
ambiguous visibility. If the ear walk fails, search alternate diagonals
of simple rings using two 128-bit reachability masks per vertex in
the page scratch. Retain the original winding checks. Check all seams
and marked fans after emission.

### Parallel clipping

With full 32-lane subgroups, each subgroup takes one oversized face.
A lane owns up to four corners. Each corner caches its score until
a neighbor changes. Choose the best proposal with the lowest corner
index as a tie break. Distribute blocker tests over all lanes and
combine the votes. The graph in storage stays immutable until the
next workgroup barrier. Only lane zero writes provisional donor pages.
All workgroups use the same per-job bound of twice the maximum row
width for this search. Inactive lanes still run every collective.

The portable path caches the scores and blocking corner for each
ear. It also handles other subgroup widths, holes requiring bridges,
exhausted proposal budgets and rows where the first triangulation
would leave a thin child. Exact recovery reconstructs from the
original graph after all subgroup reads finish. It can use alternate
diagonals and the deferred frame check. Both paths use the existing
neighbor buffer, with no additional binding or workgroup memory.

Across all four operations on the M1 Max, 32-lane groups completed
268 of 420 compact rows and 94 of 160 wide rows on the sparse path.
The remaining rows used the local search. These are counts of row
constructions, including the same source face across operations.
They measure coverage of the parallel code. These placements are
outside the matched performance comparison.

### Donor compatibility

Ordinary origins retain their original values for the same source,
piece and winding. For direct result origins, bits 0–5 index a triangle
in its donor row, 6–22 identify the original face across both inputs,
23–30 hold a one-based page number or zero for an ordinary row,
and bit 31 reverses
winding. WESL `piece_face` returns the logical source face. Use
`boolean::corner` to read donor corners. For manual decoding,
a nonzero page selects `source + faces[source].pieces[0].x + page - 1`
where `source = report.source_base + piece_face(origin)`. For readback,
[`BooleanOrigin`](../src/workgroup/boolean.rs) decodes
the source, page, local piece and reversal. Its `corners` method takes
one job's full slice of donor words and returns positions, construction
keys and weights in output order. The
[analytic page test](../tests/support/seam/batch/corpus/boundary_selection.rs)
checks donor weights, winding, position, volume and pool exhaustion on
a 35-corner face with four holes between two unrelated jobs. It also
executes the [example WESL transfer](../examples/shaders/workgroup_boolean.wesl)
and compares the resulting material IDs and UVs with the analytic map.

## Scope and recovery

Use the [one-shot settings and allocations](boolean_dispatch.md#when-a-single-operation-is-known).
For a caller-owned WESL kernel, use `fusion::mesh_boolean_one`
with the usual `one_shot` features for weights. To choose at runtime,
call `fusion::mesh_boolean_boundary` with an extra `weights: bool`
immediately before `ctx`. Use the same value for the whole workgroup.
When false, consume only the indexed output. Both modes defer child
frame quality. The Rust runtime enables `optional_weights` and appends
one u32 flag to the usual four words in binding 18. The original
four-word entry point still supplies weights. Binding count and
workgroup storage requirements stay the same.

The direct path reuses the complete attempt's label, temporary and side
buffers. It needs room for three labels per source triangle plus four
words per candidate. The side buffer holds the common grid and
ray queue until all rays finish, then the corner IDs. Point or coplanar
events, unsupported cycles, tied stored edge coordinates, exhausted
budgets and failed checks route to complete Fast using the original
cuts in the same dispatch. The fallback rebuilds its own rows.
`is_single_dispatch()` reports the schedule and includes successful
retries. Fast still omits independent contact verification. Use
Verified for that check.

## Direct coverage

The [corpus test](../tests/support/seam/batch/corpus/production.rs)
runs four selections on 134 real placements, plus 128 box controls.
Portable and subgroup workgroups gave the same counts. The table
excludes the controls, all of which ran directly. The last column
includes projection quality. The reference is the former Fast cell
construction, available through the `workgroup-bench` feature. Both boundary variants use the same triangulation.

| Rows | Method | Indexed of 536 | Direct boundary | Passed all seven |
| --- | --- | ---: | ---: | ---: |
| Compact | Cells | 364 | — | 251 |
| Compact | Boundary with donors | 536 | 536 | 319 |
| Compact | Geometry only | 536 | 536 | 319 |
| Wide | Cells | 452 | — | 286 |
| Wide | Boundary with donors | 536 | 536 | 319 |
| Wide | Geometry only | 536 | 536 | 319 |

On the original **452 successful wide requests**, the first boundary
implementation ran 205 directly. A diagnostic replay grouped the
247 retries by first failure. An early guard caught 28 with a cut face
that had no cut endpoint on a parent edge. Another 12 had an unvisited
interior cycle. All remaining 207 had a weak projection frame and four
also had a wrong turn.

| Change applied in order | Additional direct | Direct of 452 | Retries |
| --- | ---: | ---: | ---: |
| Try another triangulation of a failed row | 59 | 264 | 188 |
| Retain interior islands in parent winding | 13 | 277 | 175 |
| Defer projection quality for geometry only | 153 | 430 | 22 |
| Preserve holes in the selected face | 20 | 450 | 2 |
| Search alternate diagonals again with quality deferred | 2 | 452 | 0 |

The last two rows removed all remaining retries for geometry on
this cohort. With donors the same work left 164 retries. Each had
a weak output frame. Computing the weights independently on the
source triangle removed all 164 retries.

### Previously refused requests

Of the [84 wide refusals](boolean_one_shot_study.md#why-wide-fast-declined-21-pairs),
eight came from Teapot and Blub. The complete pair included a reversed
child after rounding. Selecting only the required cells and allowing
another diagonal produced all eight results. Two have usable projection
frames. The new donor path recovers the other six as well.

The remaining 76 requests are four operations on 19 pairs with
oversized rows. The largest row had 107 corners. All 76 reports,
positions, triangle indices and origins matched byte for byte between
the two boundary modes. Of these, 29 passed projection quality and
the other 47 needed deferred quality for at least one triangle.
Together with the six precision cases, that accounts for the
53 refusals of the previous donor implementation. No previously
successful request lost an indexed result or a validation flag.

The [page tests](../tests/support/seam/batch/corpus/boundary_selection.rs)
used independent incidence counts to compute the exact reservation
for each wide pair. One page less returned `NoPair` with zero faces
and vertices for every selection. Four holes in one source triangle
also exercised both layouts, all operations and two neighboring jobs.
In the wide layout, just 40 source triangles across 19 pairs used
pages. The median affected pair needed 12 pages and the maximum
was 63. Compact rows spilled on 105 triangles, with a median of
15 pages per affected pair and a maximum of 98. The corpus sweeps
reserved 64 extra rows per wide job and 100 per compact job.
Including neighbor and temporary arrays, the extra storage for these
budgets is 227.25 KiB per wide job and 261.33 KiB per compact job.
The caller can use existing spare rows or opt out by keeping exactly
the source face count.

With compact rows, 41 placements exceeded 24 corners. Both paths
recovered all 164 selections and the same eight precision refusals.

## Output checks

Every indexed boundary result passed `Checks::SOLID`. An
[independent audit](../tests/support/audit.rs) checked the stored
triangles for topology, contacts and shell orientation. It found no
disagreements at the sampled distant probes. The test also checked
every donor corner against the original input attributes with an
absolute UV tolerance of 0.0001. On each layout, 217 results lacked
usable projection frames in both modes.

A second test fed every wide donor output through GPU preparation and
solid validation. All 319 results with usable frames became valid solid
inputs, including every one of the previous 286. None of the 217 thin
meshes was eligible. Each completed the topology build but returned
`NO_CAPTURE` from solid validation. Use
`mesh.prepare_geometry()?.validate_solid()?.encode(&mut encoder)`
and check the resulting report before reuse.

During development a portable compact validation report failed to decode
in a run overlapping another test. The isolated suite passed. Eight
additional runs of that batch across all four operations produced the
same terminal reports and validation flags on all 256 job selections.
The failing raw words were unavailable. The replay now prints the
validation row, layout, operation, batch and job on decode failure.

For each newly recovered wide result, the audit also probed both
sides of **every** face in both inputs and the output, including
discarded faces. Each probe starts at the face centroid and moves
along the dominant axis. One corpus grid step is 2⁻²¹.

| Newly indexed wide cases | Disagreements at 16 steps | Disagreements at ⅓ step | Ambiguous |
| --- | ---: | ---: | ---: |
| Eight precision refusals | 0 / 63,488 | 2,458 / 63,488 (3.87%) | 0 |
| 76 capacity refusals | 0 / 442,080 | 12,946 / 442,080 (2.93%) | 0 |

The near-surface disagreement measures sensitivity to rounding.
Finite probes do not prove exact membership. The construction still
uses the Fast contact policy.

The [five analytic subtraction sequences](../tests/support/seam/batch/corpus/recovery_chains.rs)
recaptured the actual wide donor output after each call. They completed
9, 9, 6, 9 and 9 steps respectively with each choice of collectives.
Of 42 successful cuts, 26 ran directly and 16 used complete recovery.
The third sequence encountered the [known refusal](repeated_booleans.md#precision-refusals)
at step seven. Every completed step passed all seven checks and the
analytic topology, membership, volume and attribute checks. The
distance from a transferred point to its original donor plane was
zero on the slab and below 1.32 × 10⁻⁶ on the carved shapes.

## Measured cost

### Matched requests

The performance comparison includes **only selections accepted by both
the previous Fast path and the new one**. The test forms the common
set before batching, using independently counted face widths and
the two known precision refusals. It checks the indexed count of
each method and compares each subsequent report with its first one.
The wide comparison uses 113 placements and 452 selections. The
compact comparison uses 91 placements and 364 selections. They
overlap. Neither includes any timing from the newly recovered jobs.

The [benchmark](../tests/support/seam/batch/corpus/boundary_selection.rs)
runs on prepared f32 operands on an Apple M1 Max with strict Metal
settings. Each batch holds up to eight pairs. All methods receive
the same candidates, outputs and original face capacity with **no
extra rows**. Each of the four operations runs independently.
Each timed call includes planning, submission, any recovery and
a blocking report read. Preparation and separate validation are
outside the timer. Portable workgroups and eight 32-lane subgroups
use 256 lanes per job.

After two warmups, six rounds cover all method orders. Each cell is
the median sum of blocking wall times in milliseconds, with the
range across rounds. Wide sums 60 calls, compact 48. The savings
compare the two paths that provide donor weights.

| Rows | Collectives | Previous cells | `encode_one` | `encode_geometry` | Time saved with donors |
| --- | --- | ---: | ---: | ---: | ---: |
| Wide | Portable | 1,411.7 (1,397.6–1,424.6) | 751.8 (744.6–774.8) | 736.9 (733.8–753.6) | 46.7% |
| Wide | Subgroups | 1,409.2 (1,398.0–1,427.9) | 743.0 (740.3–747.0) | 736.1 (731.6–766.4) | 47.3% |
| Compact | Portable | 963.0 (955.3–965.0) | 542.8 (536.8–553.7) | 541.3 (525.1–555.7) | 43.6% |
| Compact | Subgroups | 948.7 (940.3–963.5) | 532.5 (528.9–546.2) | 522.2 (519.3–533.2) | 43.9% |

Both variants beat the cell baseline in every round. The median
per batch and operation also improved for all 60 wide and 48
compact combinations with either choice of collectives. The previous
donor algorithm saved about 10% on the same wide placements while
retrying 164 requests. Removing those retries brings the donor path
close to the cost of geometry alone. Oversized faces are outside
these cohorts. This comparison cannot measure the effect of
cooperative clipping on those faces.

### Single subtraction

On the prepared bunny and teapot, the same timer covers one A minus
B operation with wide rows. Three independent runs warm each method
twice and measure 24 calls per method in rotating order. Values
are milliseconds, with the minimum and maximum in parentheses.

| Run | Collectives | Previous cells | `encode_one` | `encode_geometry` |
| --- | --- | ---: | ---: | ---: |
| 1 | Portable | 5.576 (5.36–6.27) | 5.578 (5.40–6.44) | 5.463 (5.27–6.08) |
| 2 | Portable | 5.599 (5.43–6.17) | 5.575 (5.42–6.20) | 5.421 (5.32–6.32) |
| 3 | Portable | 5.638 (5.46–6.25) | 5.638 (5.45–6.37) | 5.506 (5.27–6.14) |
| 1 | Subgroups | 5.853 (5.40–6.44) | 5.694 (5.38–6.13) | 5.566 (5.24–6.29) |
| 2 | Subgroups | 5.666 (5.38–6.72) | 5.739 (5.45–6.88) | 5.851 (5.33–6.54) |
| 3 | Subgroups | 5.934 (5.53–6.33) | 5.672 (5.42–6.30) | 5.433 (5.27–6.29) |

Across 72 calls per method the portable medians were 5.603, 5.609
and 5.466 ms. The subgroup medians were 5.834, 5.684 and 5.543 ms.
With donors the portable result was effectively tied and the
subgroup median improved 2.6%. The donor call won 38 of 72 portable
comparisons and 42 of 72 with subgroups. The overlapping ranges
and variation between runs make the single-call gain less certain
than the batch improvement. The earlier
[BoolMesh f32 measurement](boolean_boolmesh_study.md) was 2.22 ms
on four Rayon threads with a different output contract.

All methods produced 781 vertices and 1,562 triangles on this pair,
passed all seven GPU checks and passed the independent contact audit.
There were zero distant and three near-surface disagreements in 194
probes at each distance for each method. The donor call ran directly.
Its indexed geometry and origins matched the geometry-only call byte
for byte.

### Confirmation after promotion

The preceding timings informed the decision. A second run used the
promoted public `encode_one` and `encode_geometry` calls against the
former implementation behind `workgroup-bench`. It used the same
shared placements, capacities and six orders. The table shows
median total milliseconds with the observed range.

| Rows | Collectives | Previous cells | `encode_one` | `encode_geometry` | Time saved with donors |
| --- | --- | ---: | ---: | ---: | ---: |
| Wide | Portable | 1,414.9 (1,403.2–1,427.4) | 751.8 (747.9–763.7) | 742.7 (736.1–759.5) | 46.9% |
| Wide | Subgroups | 1,398.7 (1,396.9–1,423.7) | 751.0 (738.3–763.5) | 736.6 (727.1–753.3) | 46.3% |
| Compact | Portable | 967.0 (961.5–1,022.3) | 541.1 (540.0–574.1) | 529.8 (527.0–538.1) | 44.0% |
| Compact | Subgroups | 949.6 (946.2–964.0) | 530.5 (527.6–535.4) | 521.1 (520.3–540.0) | 44.1% |

For the single prepared subtraction these are the medians and ranges
across three more runs of 24 calls per method, in milliseconds.

| Collectives | Previous cells | `encode_one` | `encode_geometry` |
| --- | ---: | ---: | ---: |
| Portable | 5.660 (5.40–6.51) | 5.624 (5.42–6.58) | 5.462 (5.26–6.22) |
| Subgroups | 5.771 (5.42–62.34) | 5.781 (5.36–8.37) | 5.574 (5.24–13.16) |

Every median over a batch and operation improved again. The
subtraction alone is effectively tied with donors. The subgroup
median was 0.010 ms slower in the confirmation, reversing the small
advantage in the first comparison. One 62.34 ms observation on the
previous implementation remains in the sample. Geometry-only calls
saved about 3.5% on this pair with either choice of collectives.

### First use

One separate initial run, including lazy pipeline creation, took
8.80 s for the previous implementation and 22.98 s for the new one
on portable workgroups. With subgroups the times were 8.92 s and
27.69 s. These are single observations that depend on the driver
and shader cache. The geometry call used the same pipeline as the
donor call. Applications with a latency-sensitive first frame should
warm the required pipeline before that frame.

## Promotion decision

Use direct boundary construction for eligible one-shot Fast calls
with the existing `encode_one` API. The decision rests on reproducible
gains on the shared requests with donors, unchanged allocation for
those requests and preservation of validation and recapture successes.
The additional coverage is separate. The optional geometry call can
skip interpolation. The old cell path is available for comparison only
under `workgroup-bench`. Verified, cleanup, XOR, lexicographic selection,
unsupported devices and [reusable pairs](mesh_booleans.md#record-the-passes)
keep their previous schedules.

The cold pipeline cost and limited single-call improvement are the
main performance concerns. This test measures wall time on one Mac.
It does not measure sustained queue throughput, individual GPU stage
times or behavior on other architectures. Keep near-surface differences,
the known analytic refusal and device coverage visible in future comparisons.

## One-shot storage and ear selection

The Rust one-shot kernels now [share the atomic arena](boolean_dispatch.md#share-workgroup-memory-with-the-caller).
With 256 lanes and subgroups the linked workgroup footprint fell
from 13,696 to 5,536 bytes. Global buffers still reserve the full
recovery path. A fresh one-shot plan skips the separate candidate
and intersection pipelines, their bind groups and intermediate
reports. Staged consumers create those resources on first use.

During development, a Metal timestamp comparison on the M1 Max
isolated the shader changes from allocation and readback costs.
All variants used the shared arena, 256 lanes, 32-lane subgroups
and wide rows. The comparison checked reports, live positions,
indices and origins against the scalar implementation on the
prepared bunny subtraction and the same 452 operations as the
wide timing cohort. Times are GPU milliseconds, with 28 readings
per subtraction and four sums of 60 dispatches for the cohort.

| Variant | Subtraction with donors | Subtraction geometry | Cohort with donors | Cohort geometry |
| --- | ---: | ---: | ---: | ---: |
| Scalar scan, full uncut rows | 4.684 | 4.527 | 571.57 | 559.62 |
| Scalar scan, skip unused donor fields | 4.686 | 4.532 | 569.97 | 557.45 |
| Vector scan, full uncut rows | 4.586 | 4.422 | 568.38 | 557.12 |
| Vector scan, skip unused donor fields | 4.586 | 4.428 | 567.63 | 552.69 |

The vector scan saved about 0.10 ms on the single subtraction.
Skipping unused donor fields reduces writes on geometry calls.
Small differences in the cohort totals need confirmation on other
hardware. A separate trial of caching the full grid during candidate
generation saved less than 0.5% across the donor cohort. Retaining
one best ear per eight tips also had little effect. Both experiments
were removed. The public timing test below includes host overhead.

### Prepared subtraction with a reusable workspace

The public `workspace_cost` comparison used three runs of 24 warm
calls per method on the same M1 Max. These are the pooled median
milliseconds for one prepared bunny minus teapot operation, including
recording, submission and a blocking report read. Each job had 1,024
candidate slots, wide source rows and room for 4,096 output faces.

| Collectives | Fresh donors | Workspace donors | Fresh geometry | Workspace geometry |
| --- | ---: | ---: | ---: | ---: |
| Portable | 5.540 | 5.321 | 5.371 | 5.107 |
| Subgroups | 5.440 | 5.208 | 5.274 | 5.004 |

On the warm call the backend reported 15 additional live buffers
for either fresh plan, eight for workspace donors and seven for
workspace geometry. All four paths returned 781 vertices and 1,562
triangles, with zero distant and three near-surface disagreements
in 194 samples of each kind. The 3.5 ms latency goal remains open.

The separate `boundary_common_cost` sweep uses fresh plans for
all 452 matched operations. With subgroups, the six-round median
fell from 774.09 to 741.78 ms with donors and from 760.55 to
724.79 ms for geometry. These before and after runs were separate.
The original cell control moved from 1,419.99 to 1,426.49 ms.

## Reproduce on Metal

Use the existing [corpus setup](boolean_boolmesh_study.md) and opt in to
the Stanford research inputs. Run correctness separately from timing.

```sh
MOPMESH_CORPUS=prior_art/boolean-corpus MOPMESH_STANFORD_RESEARCH=1 \
cargo test --locked --release --features workgroup-bench --test flat_cuts \
  -- --ignored --nocapture --test-threads=1 cell_guards fusion::one_shot_arena \
     production_guards production::production_batches production::boundary_replay \
     production::cell_batches production::geometry_batches \
     boundary_selection::boundary_pages boundary_selection::overflow_placements \
     recovery::history::boundary_history

MOPMESH_CORPUS=prior_art/boolean-corpus MOPMESH_STANFORD_RESEARCH=1 \
cargo test --locked --release --features workgroup-bench --test flat_cuts \
  -- --ignored --nocapture --test-threads=1 boundary_selection::boundary_cost \
     boundary_selection::workspace_cost \
     boundary_selection::boundary_common_cost boundary_selection::boundary_compact_cost
```

The [timing test](../tests/support/seam/batch/corpus/boundary_selection.rs)
prints `BOUNDARY_MS` followed by subgroup enablement, method, round and
elapsed milliseconds. Method 0 is `benchmark_cells`, 1 is `encode_one`
and 2 is `encode_geometry`. The untimed `BOUNDARY_AUDIT` lines record
the vertex and triangle counts, then the disagreement and sample counts
for distant and near-surface probes. `BOUNDARY_SWEEP_MS` reports the
six sums for each method and choice of collectives.

`workspace_cost` rotates four methods on the same prepared subtraction.
Methods 1 and 2 start with fresh storage. Methods 3 and 4 repeat them
with one [workspace](mesh_booleans.md#reuse-temporary-storage). All
four recompute the intersections. `WORKSPACE_MS` includes recording,
submission and a blocking report read. `WORKSPACE_BUFFERS` measures
the change in live backend buffers while recording a warm call, before
allocating readback storage.
