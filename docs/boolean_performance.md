# Direct Boolean performance log

The [3.8 plan](roadmap_boolean_corefinement.md) defines the goal. Each
comparison starts with two prepared meshes at the same placement.
The [3.7 study](boolean_corefinement_study.md) records the original costs.
The [BoolMesh f32 comparison](boolean_boolmesh_study.md) reruns
one-shot and staged Fast alongside the fourth CPU reference.

## Prepared Boolean results

See the [matched Fast comparison](boolean_boundary_selection.md#measured-cost)
for the current single-subtraction latency and batches of requests
accepted by both one-shot algorithms. The [original one-shot timings](#production-one-shot-fast)
below predate direct boundary construction.
The staged rows below remain the reference for reusable selections.

`BooleanOptions` now defaults to `BooleanTriangulation::Ranked`.
For the [same prepared M1 Max benchmark](#cpu-controls), use wide
storage and choose Fast or Verified explicitly. The default effort
selects Verified with **compact** storage. Each result below includes
planning, submission and a blocking report read. Mesh buffers stay on
the GPU. Times are medians and ranges in milliseconds for the placed
bunny and teapot, two blocks of 5 warmups and 21 measurements.

| Rust, staged | A minus B | Four from one pair | Four independent |
|---|---:|---:|---:|
| Fast | **8.15** (7.88–8.99) | **9.51** (9.25–10.03) | 32.62 (32.12–53.91) |
| Verified | **13.43** (13.12–14.00) | **14.84** (14.48–37.00) | 53.99 (53.53–57.34) |

Run `profile::prepared_totals` with the locked research corpus.
Both modes produced identical active outputs. All four passed the
seven mesh checks and the independent triangle-contact test. The
region probes found no far mismatches and **14 of 780 near**. The
[original order](#try-quality-ranked-ears-on-a-complete-pair) had
16 near. These are sampled checks, not a containment guarantee.
The 8.15 ms Fast subtraction is still 4.38 ms above CGAL.
See the [local span guard](#use-the-local-span-guard-for-wide-contact-verification)
and [boundary ordering results](#ship-boundary-ranks-on-the-first-walk)
for the equivalent WESL features and coverage.

## CPU controls

On the M1 Max the fastest CGAL difference was **3.77 ms**. These runs
use the native drivers from the [three-library study](boolean_trueform_study.md),
the same placed OFF inputs and both [CGAL revisions](boolean_corefinement_study.md#what-cgal-actually-did).
Two blocks in opposite order, five warmups per configuration and
21 measurements per block. Medians and ranges are in milliseconds.
CPU timings include indexed host arrays. The GPU returns indexed device
buffers and a host report. The numerical and validation policies differ.

| Prepared operands | Difference | Four materialized results |
|---|---:|---:|
| CGAL 6.1.1 double constructions | 3.77 (3.62–4.12) | 4.69 (4.52–5.11) |
| CGAL 6.1.1 exact constructions | 3.88 (3.78–4.22) | 5.38 (5.14–5.83) |
| CGAL 172aae39f218 double | 4.02 (3.85–4.39) | — |
| CGAL 172aae39f218 exact | 5.44 (5.18–5.77) | — |
| Manifold 4.0.0 TBB, unique face IDs | 1.28 (1.19–1.51) | 5.10 (4.79–5.62) |
| Trueform 0.10.11, one thread | 1.96 (1.88–2.20) | 2.10 (2.02–2.26) |
| Trueform 0.10.11, ten threads | 2.62 (2.17–4.35) | 2.82 (2.44–4.31) |

The two CGAL 6.1.1 double block medians were 3.75 and 3.80 ms.
Starting from resident arrays, Manifold with face IDs took 2.21 and
5.68 ms. Single-thread Trueform took 2.21 and 2.36 ms. Separate input
preparation cost 0.84 and 0.35 ms respectively. The CPU harness checked
the exported meshes for manifoldness, closure, self-contact and bounding
a volume. It did not export every timed result.

## 3.8a. Label only live pieces

The original and changed paths build the same graph and keep the same
representative IDs. A temporary list in existing storage distributes
live pieces across lanes during [contraction](classification.md).
Membership tests reject a disjoint box before constructing its triangle
frame. Fast checks the partner span and reads positions and keys without
constructing a projection frame. Crossing order uses grid predicates. Each owner
still checks its own validity. Verified retains independent contacts.

### Results

Milliseconds for one prepared difference with wide rows. The control
uses dense labeling, builds frames before ray culling and reads both
frames during linking. The second and third rows separate label and ray costs.

| Variant | Wall median (range) | Split | Links and contacts | Classify |
|---|---:|---:|---:|---:|
| Fast control | 189.89 (188.31–203.86) | 122.45 | 35.43 | 25.38 |
| Fast live labels | 169.96 (169.30–172.14) | 122.55 | 35.53 | 5.52 |
| Fast live labels and ray boxes | 169.16 (167.87–170.04) | 122.39 | 35.41 | 4.80 |
| Fast with lean link reads | 165.35 (164.77–166.74) | 122.32 | 32.00 | 4.80 |
| Verified control | 251.08 (249.56–253.64) | 122.33 | 96.97 | 25.42 |
| Verified live labels and ray boxes | 230.83 (229.87–232.20) | 122.31 | 97.34 | 4.80 |

Fast took 165.30 and 165.35 ms in the two blocks. Candidate traversal
took 1.84 ms, exact cuts 1.26, selection 0.21 and indexing 1.71.
The median paired difference between wall and GPU time was 1.26 ms.
The masked plan took 0.98 ms in total. On separated inputs Fast fell
from 47.72 to 26.49 ms and Verified from 81.15 to 62.00 ms.
Compact boxes took 2.91 versus 2.80 ms Fast and 5.24 versus 5.15 ms
Verified. Those small differences overlap noise. Splitting still
dominates the real cut. These changes leave capacity, retry and
precision rules unchanged.

### Reproduce

With the [research corpus](boolean_corpus.md) prepared locally, run

```sh
MOPMESH_CORPUS=prior_art/boolean-corpus MOPMESH_STANFORD_RESEARCH=1 \
cargo test --locked --release --features workgroup-bench --test flat_cuts \
  -- --ignored --nocapture --test-threads=1 corpus::design::profile::stages
```

Without those inputs this runs compact and wide box pairs. The
[driver](../tests/support/seam/batch/corpus/profile.rs) loads a separate
runtime for each variant, warms it with all four operations and then
rotates single differences in two blocks of six with reversed order.
`PHASE` records fixture, variant, policy, round, wall, candidates, cuts,
split, verifier, classifier, selection, indexing and wall minus the GPU
sum for that trial. Wall starts before allocating a fresh plan and stops
at blocking report readback. Timestamp resolution, buffer inspection,
poisoning, region probes and all seven validation flags are outside
the timer. `MASKED` uses the same plan and a stale epoch so the GPU skips
geometry. Both numbers include scheduling and driver variability.

`COUNTS` records layout, construction status, source rows, rows with
extra corners, maximum corners, live pieces, maximum pieces per original
64-lane row schedule, tree visits, candidates, segments, directed comparisons, inferred
independent tests, rays, ray tests and live and reserved bytes for split
faces, links and classification. The independent test count assumes
the successful exhaustive schedule, no source reuse and one evaluation
per non-twin pair. It excludes crossing order. The byte counts exclude
inputs, output, cut storage and reports.

### Correctness

The bunny and teapot had 989 candidate pairs, 223 intersection
segments and 187 rows with additional corners. The busiest row had
31 corners. The busiest split lane produced 89 pieces. For 3,042 live
pieces the measured tables held 396,056 bytes of live data in 7,817,400
reserved bytes. The verifier found 75,772 directed box survivors.
Verified evaluated 37,886 independent contacts. Eight rays needed 76
exact tests.

The control compares all active corners, weights, triangles, links,
labels, sides, output coordinates, indices and origins bit for bit.
It also poisons padding, labels and sides and replays verification and classification.
A corrupted box partner produced identical failure witnesses in both layouts.
The four overlapping outputs passed the seven requested checks. Across
the four outputs, 780 far membership probes had zero misses. Within
one third of a grid unit of the surface, 16 of 780 probes disagreed
with the input operation, identically on the control and changed paths.
The separated intersection was empty with orientation and quality
unresolved as [specified](mesh_validation.md). No automatic motion
was requested or introduced by this change.

## 3.8e. Filter turns on the full arrangement

The [integer filter](boolean_turn_filter.md) uses the error bounds on
the existing rounded previews. It leaves all output positions alone.
Run the same driver with `corpus::design::profile::turns`. Two blocks
of five, in milliseconds. Compare variants within each run because
absolute timings varied between runs.

| Variant | Difference, median (range) | Split | Links and contacts |
|---|---:|---:|---:|
| Fast, original graph and exact signs | 172.89 (170.79–185.84) | 128.08 | 33.29 |
| Fast, bitset intervals and exact signs | 170.13 (168.62–175.64) | 125.79 | 33.24 |
| Fast, filtered | 87.12 (84.80–99.28) | 41.68 | 33.62 |
| Verified, original graph and exact signs | 237.47 (235.76–245.30) | 128.23 | 98.52 |
| Verified, filtered | 151.30 (150.25–154.76) | 41.45 | 98.51 |

The two Fast block medians were 87.26 and 86.63 ms. Classification
cost 4.74 ms and the median paired wall overhead was 1.38 ms. On
separated operands Fast took 28.36 and 28.52 ms respectively. Compact
boxes took 2.88 and 2.68 ms. All live records, including indexed
outputs for four operations, agreed across every variant. A separate
audit checked every shortened comparison against its exact counterpart.
Fast had no cleanup pass, so the audit read the counters directly from
the original split rows.

## 3.8c. Link by shared corner

Run the driver with `corpus::design::profile::links`. The
[workgroup index](corefinement.md#index-for-topology) keeps the same
triangle rows and selection API. Times are medians in ms, in two
blocks of three differences each.

| Mode | Difference (range) | Verify stage | Directed pairs |
|---|---:|---:|---:|
| Fast scan | 85.20 (84.78–86.47) | 32.97 | 75,772 |
| Fast indexed | 58.47 (58.23–59.36) | 6.07 | 49,782 |
| Verified | 151.55 (150.57–153.15) | 98.90 | 75,772 |

Fast took 58.47 and 58.48 ms in the two blocks. The scan's count
excludes box misses, including most of the 9,250,722 directed
visits. The index counts pairs with matching keys. Indexed linking
preserved the scan's live records through all four operations and
the poisoned replay. Compact boxes took 2.69 ms with the scan and
2.30 with the index. The next cost to address is splitting at 41.37 ms.

The compact and wide controls corrupt span, position, key, barrier
and winding in turn, then restore the original data. The scan and
index agreed on all five failure reports. A CPU set union independently
counted the incident pairs on the box suite. Run
`corpus::design::profile::incident_limits` to force all keys into one
bucket on 64 lanes. This also checks whole-job scan recovery for no
spare rows, exhausted visits and exhausted comparison budgets.

## 3.8d. Schedule only affected faces

Use `corpus::design::profile::schedule` for the single-job comparison.
The split stage keeps the same geometry and only changes which rows
each [lane processes](boolean_lookup.md#scheduling-the-affected-faces).
In two blocks of six differences the old schedule cost 59.40 ms Fast,
including 41.98 ms splitting. A compact queue took 34.23 ms with
64 lanes, 32.73 at 128 and 32.05 at 256. The corresponding split
medians were 16.83, 15.53 and 14.50 ms. The 256-lane wall range
extended to 59.58 ms. Separated operands took 11.00 ms on the old
schedule and 7.04 ms with 128 lanes, including 0.20 ms for splitting.

Use `corpus::design::profile::parallel::widths` for the 134 placements,
in 16 batches of eight and one of six. Each warmup compares reports
and every live split, link, label and side with the original schedule.
Each measured run checks the terminal reports. Rotate the order per
batch, then reverse it. Sum the two-run means for the 17 batches.
These totals include refusal times, so they measure load on the
pipeline. Only correct completed differences qualify for a speed target.

| Schedule | Compact wall / split (ms) | Wide wall / split (ms) | 32 box pairs, wide wall (ms) |
|---|---:|---:|---:|
| Original, 64 lanes | 1261 / 833 | 1474 / 991 | 4.24 |
| Queued, 64 | 828 / 401 | 1002 / 520 | 4.13 |
| Queued, 128 | 732 / 306 | 911 / 428 | 4.31 |
| Queued, 256 | 735 / 308 | 906 / 422 | 5.60 |

Use 128 lanes where supported. The two larger widths were close on
the full matrix. A 256-lane group slowed the 32-pair box control.
Every pair still uses one workgroup per stage. The small control also
runs without the research corpus.

The production 128-lane rerun measured 32.98 ms Fast (32.31–34.62)
and 126.92 ms Verified (123.85–132.44). The same run measured 60.06
and 152.31 ms for the original schedule. The earlier `stages`, `turns`
and `links` tests keep the 64-lane row split as their baseline.

## Width and ray sharing

Run `corpus::design::profile::lanes` with the same prepared inputs.
Hold split, verification and selection widths fixed. Widen candidate
traversal, cutting, classification and indexing together. Two blocks
of seven differences measured these medians in milliseconds.

| Fast | Wall | Traverse | Cut | Classify | Index |
|---|---:|---:|---:|---:|---:|
| 64 lanes, one lane per ray | 32.74 | 1.84 | 1.27 | 4.77 | 1.67 |
| 256 lanes, one lane per ray | 28.21 | 0.96 | 0.52 | 3.19 | 0.49 |
| 64 lanes, shared rays | 31.02 | 1.83 | 1.27 | 3.07 | 1.69 |
| 128 lanes, shared rays | 28.04 | 1.45 | 0.77 | 1.71 | 0.88 |
| 256 lanes, shared rays | 26.15 | 0.97 | 0.53 | 1.11 | 0.49 |

At 256 lanes, eight rays each had 32 lanes. Classifying separated
operands took 0.49 ms, down from 2.66. Verified wall time on the
intersecting pair fell from 125.38 to 117.92 ms. Independent contact
checks still dominate Verified. Fast spent 15.49 ms splitting and
5.98 linking. Both policies still trail the CPU controls.

Use `profile::parallel::lanes_batched` for the same 134 placements
as the split experiment. All four configurations matched reports
and live records. Summing two-run means gave 735 / 916 ms in
compact / wide with the original 64 lanes, 624 / 798 at 128 and
596 / 774 at 256. For 32 small box jobs, the medians of 20 trials
were 4.09 / 4.32, 4.02 / 4.08 and 4.24 / 4.41 ms respectively.
The current runtime favors 256 lanes for the large jobs. This costs
0.09–0.15 ms on those small batches compared with the old width.
One box pair (12 faces each) took 2.24 / 2.30 ms at 256, close
to 2.24 / 2.32 ms at the old width.

Run `corpus::design::profile::prepared_totals` for one difference,
four selections from one shared split and classification, and four
independently planned operations on the same prepared solids. Each
independent operation includes its own submission and blocking
report readback. The shared case reads all four reports together.
Use two blocks of five warmups and 21 trials, rotating and reversing
order. Inspect all four results before timing. Check terminal reports
on every trial.

| Policy | One, ms (range) | Four shared | Four independent |
|---|---:|---:|---:|
| Fast | 26.18 (25.49–30.32) | 28.84 (28.02–48.08) | 104.65 (102.77–122.66) |
| Verified | 118.83 (117.19–134.95) | 121.09 (119.64–134.95) | 475.17 (470.48–497.06) |

## 3.8d. Open paths and local repair

Run `profile::split_cost` on a disposable plan. Its diagnostic shader
always returns a resource failure with zero pieces. Change the stop
code in the input visit counter after the cuts are complete. Within
one compiled kernel, nine warm GPU medians for the table splitter
were 1.67 ms through collection, 2.44 through rounding and weights,
7.51 through the turn table, 8.26 through the constraints, 10.72
through the diagonals, 12.15 through emission and 15.02 including
child checks and possible repair. The partial kernels omit some
stores. Use these cumulative times to locate costs, and measure
full construction separately.

In `profile::paths`, rebuilding the graph when a rounded triangle
failed cost **more** than the original arrangement. Of the 187 cut
faces, 175 succeeded directly. None of those had more than 12 corners.
[Reusing incident triangles](boolean_cut_paths.md) for repair kept
the reference diagonal choices and avoided that second construction.
Two blocks of seven differences gave these medians in milliseconds.

| Split schedule | Fast wall | Fast split | Verified wall |
|---|---:|---:|---:|
| Table, 128 | 26.19 | 15.36 | 118.71 |
| Walk, rebuild on retry, 128 | 31.16 | 20.52 | — |
| Walk, local repair, 64 | 25.69 | 15.10 | — |
| Walk, local repair, 128 | 24.35 | 13.77 | 117.30 |
| Walk, local repair, 256 | 23.20 | 12.57 | — |

The `profile::parallel::paths_batched` run matched the original
candidate, cut, split, link, label, side and indexed output records
for all 134 placements in each layout. The compact / wide batch
totals were 600 / 781 ms with the table, 536 / 650 with local
repair and 128 lanes, and 553 / 663 at 256. For 32 small boxes,
20-trial medians were 4.31 / 4.61, 4.36 / 4.68 and 5.54 / 6.09 ms
respectively. Keep the 128-lane split for both layouts.

The production rerun measured 24.16 ms Fast (23.82–25.72) and
116.38 ms Verified (115.60–118.99). The diagnostic walk handled
all 187 cut faces including the 31-corner face when allowed to
repair against the recorded incident triangles.

## One dispatch in a caller's shader

Run `profile::fusion::fused_profile` on strict Metal. The
[workgroup entry point](boolean_dispatch.md) builds its first
indexed result in one dispatch. For four results, make three
additional selection dispatches against the retained pair, each
with separate output storage. Use one submission. Compare the
staged Rust pipeline with its independent stage widths. Include
fresh plans and blocking readbacks, 272 bytes per fused output
including all stage reports and a sampled vertex versus the
64-byte terminal report per staged output. The staged harness
also records timestamps, resolved outside the wall timer.

Before timing, compare active split rows, links, labels, sides,
candidate IDs, classification, origins, indices, positions,
vertex and triangle counts and terminal reports for all four
operations. Require the staged meshes to pass the independent
checks. Then run two rotating blocks with two warmups and seven
measurements per configuration, reversing the second block.
Medians in milliseconds on bunny and teapot follow.

| Schedule | Fast one | Fast four | Verified one | Verified four |
|---|---:|---:|---:|---:|
| Staged | 24.24 | 26.68 | 117.24 | 119.57 |
| Fused, 64 lanes | 48.34 | 54.31 | 331.64 | 332.57 |
| Fused, 128 lanes | 33.27 | 36.46 | 201.78 | 201.89 |
| Fused, 256 lanes | 24.61 | 26.55 | 132.71 | 134.63 |

The staged Fast difference ranged from 23.73 to 24.84 ms and
the fused 256-lane version from 24.22 to 55.19 ms. Both block
medians favored staged on one. Fast four was close. Fusion costs
more for Verified. For compact boxes, one Fast difference took
2.44 ms staged and 2.14–2.20 across the fused widths. Preparing
both fused pipelines, including WESL linking, took 4.66–5.56
seconds on the initial run. Precompile and reuse the pipelines.

Run `profile::fusion::fused_batches` to compare 256-lane Fast
against the staged reference on 134 placements. The sum of the
17 two-run means was 535 versus 552 ms compact and 647 versus
684 ms wide (staged then fused). For 32 box jobs, medians of 12
runs were 4.66 versus 5.87 ms compact and 4.66 versus 6.31 wide.
Fused and staged matched all reports and live records at both
layouts, including refusals. Offer fusion for composition. Keep
the staged Rust defaults.

### Selecting again

The first comparison above retained neighbors. The final single-slot
entry point releases them after classification. The
`profile::fusion::retained_selection` test destroys the candidate,
cut, job, label, neighbor and temporary buffers. For 2,150 wide face
slots, the example keeps 4,773,272 bytes of faces, sides and first
report in addition to the immutable descriptors. This saves
2,029,600 bytes of neighbors. In an isolated repeat at 256 lanes,
with a Fast pair, each additional operation gets fresh storage, a
submission and blocking report readback. Rotate all four, warm up
five times, then measure 21 times each.

| Additional selection | Median ms | Range ms |
|---|---:|---:|
| A minus B | 1.02 | 0.95–1.22 |
| B minus A | 0.97 | 0.93–1.40 |
| Union | 1.29 | 1.22–1.42 |
| Intersection | 0.74 | 0.68–0.84 |

These are incremental costs. The initial operation still pays for
preparing the pair. The final entry points passed the same output
and batch comparisons. `fused_boxes` covers refusals, slot identity,
stale captures and reuse after scratch poisoning at all three widths
and both layouts in both modes.

## 3.8c. Queue seam order tests

The [neighbor pass](corefinement.md#index-for-topology) combines
the incident-face search from the Trueform study with the explicit
edge direction used by CGAL and Manifold. Handle ordinary matches
during the corner walk. Collect cross-operand order predicates and
run them once per pair on the whole workgroup. Use the existing
8 KiB index and unused neighbor rows. Keep the scan for recovery.

Run `profile::edges` for two blocks of three Fast differences on the
same 128-lane subdivision and 256-lane linker. Times below are
milliseconds on the bunny and teapot.

| Verifier | Wall median (range) | Link median | Directed tests |
|---|---:|---:|---:|
| Full scan | 50.86 (50.29–51.40) | 32.81 | 75,772 |
| Immediate checks | 24.17 (23.99–25.02) | 6.03 | 49,782 |
| Queued checks | 19.74 (19.25–20.28) | 1.41 | 49,782 |

The queued block medians were 19.30 and 20.09 ms. Subdivision took
13.53 ms. The three variants matched live output records for all four
Boolean operations.
This changes only Fast. The `incident_limits` cases force
zero and one queue slot. `edge_witness` compares both witnesses and the full
report on a rounded crossing that no longer has the correct order,
including both forced overflow cases.

In the first version, a 41-child row in compact batch 14 left
524 queue slots. Replaying a full scan kept the mesh but changed
43,128 checks to 83,586. Checking excess crossings in place restored
the original count. The final `profile::parallel::edges_batched`
comparison matched all active records and reports on 134 placements
in both layouts. The sums of two-run batch means fell from 539 to
421 ms compact and 663 to 510 wide. Medians for 32 small box jobs
fell from 4.33 to 3.52 ms compact and 4.76 to 3.81 wide.

## 3.8d. Revisit only affected diagonals

The [path walker](boolean_cut_paths.md) keeps exact comparisons.
Exclude provably disjoint edges from visibility tests. After a flip
recheck only edges of the two replacement triangles. Keep ring
positions and ranks in parallel masks and group output pieces by
their lowest corner. The latter two changes bound the cost of
choosing the next pivot and sorting the triangles of a dense face.

Before adding rank masks, two seven-trial blocks measured 19.55 ms
Fast with the original path walk, 19.20 with only the box and rank
test, 17.64 with only the local updates and 17.10 with both. After
adding rank masks the corresponding medians were 18.17, 18.09,
16.48 and 16.09 ms in two nine-trial blocks. Bucketing output
triangles cut that last time to 15.55 ms. With 256 splitter lanes,
the final two variants took 14.90 and 14.53 ms.

The production repeat in `profile::diagonal_cost` used two rotating
blocks of eight. All four operations agreed on active geometry,
classification and indexed output.

| Schedule | Fast median (range) | Split | Verified median (range) |
|---|---:|---:|---:|
| Rank masks, full sweeps | 18.43 (17.82–19.01) | 12.38 | 117.68 (116.52–119.69) |
| Local, bucketed, 128 | 15.46 (14.86–17.19) | 9.41 | 115.15 (113.39–116.99) |
| Local, bucketed, 256 | 14.73 (14.14–15.59) | 8.60 | — |

`profile::parallel::diagonal_batches` matched the complete graph
for all 134 placements in compact and wide layouts. For the same
three schedules the sums of two-run batch means were 403, 383 and
397 ms compact and 479, 450 and 455 ms wide. For 32 boxes, medians
of 20 trials were 4.03, 3.82 and 5.92 ms compact and 4.05, 4.00 and
5.34 wide. Keep 128 lanes for batches. A separate single-pair width
remains worth testing in the Rust planner.

In `profile::split_cost`, the walker handled all 187 changed rows.
The cumulative stage medians through collection, materialization,
the path walk, first emission and final checks with repairs were
1.66, 2.44, 5.51, 6.25 and 9.25 ms. Independent checks on Verified
still take about 100 ms.

## Verified contact sweep

CGAL separates box candidates from adjacency-aware intersection
tests. Manifold groups overlapping leaves and Trueform enumerates
potentially intersecting face pairs. The [workgroup sweep](corefinement.md#independent-contacts-for-verified)
operates directly on the stored children. Reuse the topology index's
8 KiB and the neighbor output before publishing links. This saves an
independent hierarchy build and covers faces moved since capture.

`profile::contacts` compared the directed scan with the sweep in two
rotating blocks of three, the second in reverse. On the wide fixture
both counted 75,772 directed comparisons. The full live outputs agreed
for all four operations. Medians in milliseconds include planning,
allocation and blocking report readback.

| Verified difference | Scan | Sweep | Verification alone, scan → sweep |
|---|---:|---:|---:|
| Bunny and teapot | 112.94 (112.54–117.58) | 28.34 (27.94–29.07) | 98.93 → 14.06 |
| Separated | 56.10 | 8.77 | 53.72 → 6.36 |
| Compact boxes | 6.16 | 2.80 | 3.94 → 0.55 |
| Wide boxes | 6.36 | 2.97 | 3.78 → 0.56 |

`profile::parallel::contact_batches` matched reports and active rows
on all 134 placements. The sums of two-run batch means fell from
3,063 to 1,512 ms compact and 3,739 to 1,974 ms wide. Recovery still
costs extra on some jobs. For instance wide batch 5 took about 450 ms
with the sweep versus 393 with the scan. For 32 small pairs the
20-run medians were 15.04 → 14.67 ms compact and 15.30 → 14.64 ms
wide. `profile::contact_witness` covers unrelated contact after motion,
a one-ULP gap and penetration, exhausted pair and comparison space,
one bin and a rejected scatter.

One early compact batch 9 measurement during simultaneous GPU runs
had missing job IDs on six terminal refusal reports. No successful
mesh was published for those slots. The cause is unresolved. Isolated
runs agreed with the reference, including 32 fresh allocations per
layout in `profile::parallel::contact_replay`. Check every terminal
job identity and retain the stage reports on any recurrence.

A repeat recorded the refinement status of every control slot before
timing the batches. Scan and sweep agreed on 91 Verified and 43 Failed
compact, 112 Verified and 22 Failed wide. Fourteen compact batches
with failures took 2,625 → 1,400 ms in aggregate. Eight such wide
batches took 1,739 → 1,321 ms. Two batches in each layout slowed
down. Keep the sweep as the deferred default on devices with room.
The WESL caller can leave `local_links` off to select the scan.

The fused caller matched the new staged results at 64, 128 and 256
lanes. In two blocks of seven trials the 256-lane Fast caller took
14.98 ms (14.55–15.27) for one and 17.06 (16.53–17.74) for four,
versus 15.80 and 18.47 staged. Verified took 28.51 (28.08–32.32)
and 30.67 (29.75–68.10) versus 28.40 and 30.99 staged. At 64
lanes Verified took 336.07 for one. The per-lane degree bound can
force scan recovery at smaller widths even when the geometry fits.

Finally, `profile::prepared_totals` used five warmups and 21 samples
per block in opposite orders, matching the CPU run above.

| Staged | One subtraction | Four from one pair | Four independent |
|---|---:|---:|---:|
| Fast | 15.40 (15.08–16.34) | 17.91 (17.48–18.84) | 61.32 (59.97–76.58) |
| Verified | 28.01 (27.52–42.65) | 30.42 (29.92–31.67) | 112.24 (110.71–119.15) |

## Dense face collection and launch width

CGAL connects new nodes to incident faces, Manifold identifies edge
events before output construction and Trueform groups candidates by
carrier before exact parameter checks. In MopMesh the stable event key
is already available. Use 16 masks per lane to find previous corners
with the same hash. Verify the full key, mask and exact point before
reusing a corner. With identical denominators compare all numerator
words directly. Otherwise retain the full rational comparison. A
two-endpoint segment always contributes one required edge. Read those
two vertices directly and keep the general loop for other contacts.

In the first 16-trial comparison at 128 lanes, the split took 9.56 ms
with general collection, 9.37 with direct segment reads, 9.18 with
the equality test and 9.04 with both. Replacing the child projection
frame with a shape check and a single projected grid orientation took
9.61 on its own. Keep the existing child checks. A repeat with 14
samples measured 9.32, 9.19, 9.16 and 8.69 for general, direct,
direct plus equality, and the additional corner index. At 256 lanes
general took 8.34 and the indexed prototype took 7.92.

`profile::dense_face` replays the actual cuts. The subset control
always returns a refusal. It can run every row, only bunny face 571,
all remaining rows, or just the queue and reporting work. Read back
the live slot and check which other slots were written. Face 571 has
31 corners and 53 children. The 187 affected faces have 5–6, 7–12,
13–16 and 17–32 corners in groups of 136, 45, 3 and 3 respectively.
The isolated times overlap in the full workgroup. These are GPU
medians of two rotating blocks with eight measured trials each.

| Lanes | Whole split | Only 571 | Exclude 571 | Empty |
|---|---:|---:|---:|---:|
| 128 | 8.96 | 4.36 | 6.82 | 0.17 |
| 256 | 7.79 | 4.37 | 5.92 | 0.19 |

The staged planner uses the larger width for a single deferred job
with more than 128 combined source face slots and enough device storage.
Capacity is an upper bound known on the host. No count readback is
required. Keep 128 lanes when several jobs run together or capacity is
small. Width changes can admit more work under the per-lane limits in
[corefinement](corefinement.md). Controls that override only the
verifier or classifier now inherit this schedule. Re-run both sides
of a comparison together.

In the isolated `profile::events` repeat, two blocks of eight measured
Fast at 15.31 ms (14.89–16.47) for general collection at 128 lanes,
14.78 for indexed collection at 128, 14.72 for general at 256 and
13.79 (13.54–14.52) in production. The two production block medians
were 13.85 and 13.77. Verified fell from 27.85 (27.55–28.50) to
26.49 (26.32–27.29). Production split medians were 7.83 and 7.89 ms.
The whole-split replay without other passes measured 8.59 at 128
and 7.71 at 256. The earlier measurements included concurrent builds,
with 14.41 and 26.71 ms production wall medians and noisy small jobs.

`profile::parallel::event_batches` agreed on reports and live rows
for all 134 placements. The sums of two-run batch means for general
128, indexed 128 and indexed 256 were 382, 365 and 370 ms compact,
455, 429 and 439 wide. For 32 boxes the 20-run medians were 3.37,
3.31 and 4.36 compact and 3.53, 3.54 and 4.76 wide.

## Certifying the rounded significand

CGAL filters approximate decisions before using exact work. Manifold
accounts for construction rounding and Trueform converts an integer
lattice back to floating coordinates. Retain the existing rational
points and grid. The [significand filter](cut_constructions.md#output-boundary)
estimates a 24-bit integer, then proves the rounding decision with a
wide product and exact remainder. The ordinary 23-step division stays
available in the same invocation.

`rounding_midpoints_and_full_division` compared the estimate, forced
poor estimates, deterministic errors of one to three steps in either
direction and long division. The expanded comparison checks 25,394
signed coordinates against host integer division and range refusals.
Include points one numerator unit from a midpoint on either side and
ties, carry out of the top significand, the minimum normal, the largest
finite value, overflow ties and limb boundaries. The existing wide product test also checks
range failures, random denominators and ordered collisions.

In `profile::rounding`, the control and production code agreed on
all four outputs. Two rotating blocks of six gave these medians.

| Difference | Long division | Certified | Split, long → certified |
|---|---:|---:|---:|
| Fast, 256 | 14.01 (13.56–15.11) | 13.61 (13.40–14.49) | 7.91 → 7.65 |
| Fast, 128 | 14.94 (14.37–15.48) | 14.68 (14.13–15.51) | 9.02 → 8.59 |
| Verified, 256 | 26.76 (26.15–27.06) | 26.46 (26.15–27.20) | 8.14 → 7.67 |

The two Fast production blocks took 13.59 and 13.61 ms. In
`profile::parallel::rounding_batches` both variants agreed on all
reports and live rows for the 134 placements. Sums of batch means
changed from 371 to 368 ms compact and 427 to 422 ms wide. Twenty
trials of 32 boxes gave medians of 3.22 → 3.20 and 3.49 → 3.40
respectively. The improvement is small compared with subdivision.

In a repeat with both controls compiled through the same fixed-width
path, two blocks of eight took 13.92 (13.57–14.55) versus 13.50
(13.35–14.04) ms Fast at 256 lanes. The split fell from 7.90 to
7.60. At 128 lanes wall time fell from 15.00 to 14.54. Verified
at 256 was tied at 26.51 versus 26.50. The separate staged runtime
measured 13.80 Fast and 26.43 Verified.

## Subgroup baseline

Manifold uses parallel scans for offsets. CGAL distributes independent
intersection candidates and Trueform groups carrier ranges before
writing them. Keep those schedules fixed here and vary just Nibe's
collectives. With the `subgroups` feature Nibe can reduce within each
hardware subgroup and check that its prefixes are in workgroup index
order. The Metal probe observed two, four and eight ordered 32-lane
subgroups at widths 64, 128 and 256. The benchmark requires that
layout on its probe before timing. This does not guarantee the
mapping in a different kernel. `profile::fusion::collective_guards`
covers stale epochs, refusals and selection retries at all three widths.

Run `profile::collectives` and `profile::fusion::fused_collectives` on
the same adapter with subgroup support requested for both variants.
Both use fresh output storage and blocking readback. Times below are
wall medians of two rotating blocks of eight on bunny and teapot, in
ms. Width applies to subdivision in the staged path and to the whole
workgroup in the fused path. The four outputs share one classification.

| Mode | Width | Staged one, portable → subgroup | Fused one | Fused four |
|---|---:|---:|---:|---:|
| Fast | 128 | 14.48 → 14.69 | 18.41 → 18.34 | 21.51 → 21.43 |
| Fast | 256 | 13.87 → 13.79 | 14.30 → 14.31 | 16.36 → 16.21 |
| Verified | 128 | 27.18 → 27.26 | 39.93 → 40.46 | 43.86 → 43.46 |
| Verified | 256 | 26.42 → 26.50 | 27.90 → 27.87 | 30.42 → 29.72 |

At 256 the staged Fast blocks took 13.85 and 13.90 ms portable,
13.79 and 13.73 ms with subgroups. Fused Verified four had substantial
variation (29.76 and 30.82 vs 29.44 and 31.99). Leave the portable
Rust default in place. Callers can enable [Nibe collectives](boolean_dispatch.md#sizes-and-limits)
in WESL. Sharing one dense polygon among lanes is a separate experiment.

In `profile::parallel::collective_batches` both layouts and both
verification policies agreed on reports and live rows for 134 placements.
With 128 split lanes, sums of two-run batch means changed from 363 to
359 ms compact and 443 to 427 wide in Fast. Verified took 1,513 → 1,510
and 1,988 → 1,982. For 32 boxes the 20-run medians were 3.24 → 3.16
and 3.59 → 3.51 Fast, 14.72 → 14.95 and 14.97 → 15.25 Verified.

## Capture, validation and selection

CGAL requires volume-bounding inputs without self-intersections.
Manifold pairs directed edges on import. Trueform builds missing face
membership, links and search trees. The [MopMesh capture API](mesh_validation.md#prepare-indexed-geometry-for-another-operation)
builds adjacency and an index once and separates the caller's input
assumptions from optional validation. Choosing Verified changes the
fragment checks independently.

Run `profile::preparation::starting_points` and
`profile::preparation::changing_cutters` with the locked corpus.
The former uses resident indexed arrays with two slots, each allowing
625 vertices and 1,250 faces. Only initial upload is excluded for the
resident rows. For each starting point include fresh planning,
allocation, submission and blocking terminal report readback, leaving
indexed outputs on the GPU. The four operations share one classification.
The one-output column measures time to first result when requesting
just a difference. Wall medians in ms use two rotating blocks of
eight after two warmups per block. Check all live output bits, indices,
face origins and reports across starts, plus the independent surface
audit and seven validation flags, outside timing.

| Start | Fast one | Fast four | Verified one | Verified four |
|---|---:|---:|---:|---:|
| Indexed arrays | 16.69 | 19.12 | 28.78 | 31.57 |
| Indexed arrays, validate both | 44.32 | 46.93 | 55.87 | 58.75 |
| Prepared, unchecked | 14.32 | 16.89 | 26.81 | 29.13 |
| Prepared, both validated | 14.34 | 16.83 | 26.94 | 29.09 |
| Classified pair | 1.41 | 3.23 | 1.43 | 3.03 |

Fast one from arrays had block medians 15.80 and 16.85. For prepared
unchecked inputs they were 14.17 and 14.73. Timestamp medians from
arrays were 0.50 ms for adjacency including pairing and fan checks,
0.16 for position publication, capture and gathering, and 0.54 for
BVH planning and fitting. Explicit validation added 0.40 for topology
inspection, 21.53 for self-contact and 5.63 for orientation. The
individual checks overlap neither each other nor subdivision in
this schedule. The preparation rows without validation issued none
of these three passes.

The five operand buffers bound for the pair total 400,128 bytes.
This excludes input arrays, editable topology, preparation and
validation scratch and any other data kept for recapture. A wide
staged pair reserves another 7,817,528 bytes including the retained
classification bindings and refinement report, excluding descriptors.
The [fused caller](boolean_dispatch.md#sizes-and-limits) can release
neighbors and temporary labels. Staged Fast selections on the retained
pair took 1.41 ms for A minus B, 1.30 for B minus A, 1.47 for union
and 0.95 for intersection. These times exclude preparing the pair.

For changing cutters prepare the two batches independently and include
`pack_with` in every run. Alternate the original teapot with a copy
shifted four units in X. Keep the bunny fixed. Fast one, in milliseconds.

| Work on each cut | Original | Separated |
|---|---:|---:|
| Prepare both | 17.91 | 6.92 |
| Reuse A, prepare B | 16.14 | 5.16 |
| Prepare and validate both | 69.99 | 59.18 |
| Reuse checked A, prepare and validate B | 43.36 | 32.50 |

The single-bunny pair bindings total 144,032 bytes. Reusing them saved
about 1.76 ms unchecked or 26.6 ms with validation. The two independent
captures use separate dispatches, unlike the two-slot batch above.

## Small cut cells and incident scores

Manifold handles small loops directly. CGAL treats diagonals as local
to a constrained face and Trueform reuses subdivisions across outputs.
Keep the same chords and rank order in the [path walker](boolean_cut_paths.md).
Test direct triangles, quadrilaterals, immediate emission of triangular
children, score caching through flips and checking the requested stored
axis once after grid admission.

An exploratory run on the prepared bunny and teapot used
256 split lanes and 14 timed runs. Fast split medians in ms were 7.99
for the prior stack, 7.66 with direct cells alone, 7.61 with incident
score reuse and early rejection alone, 7.70 with the single-axis check
alone and 7.78 together. Fast one fell from 13.95 to 13.83 and Verified
from 26.59 to 26.35. The block ranges overlap. These reductions in
arithmetic did not give a clear end-to-end win.

The combined experiment compared reports and live rows on all
134 placements under Fast. Both layouts agreed. Sums of two-run
batch means were 370 → 369 ms compact and 436 → 433 ms wide. With
32 boxes the corresponding medians were 3.43 → 3.56 and 3.62 → 3.69 ms.

Drop the score cache and immediate emission of triangular children.
Keep the simpler stored turn test. In a separate ten-sample run of
`profile::parallel::ear_cost`, triangles and quads alone changed Fast
from 14.75 to 14.83 ms at fixed width. The same specializations
through the runtime measured 14.57 Fast and 27.77 Verified, with
27.47 Verified for the general stack. `profile::parallel::ear_batches`
matched on all 134 placements. Batch sums were 362 → 362 ms compact
and 435 → 435 ms wide. Leave direct cells opt-in for benchmarks.
The default keeps the general stack.

## Exact triangle contact without six segment tests

CGAL distinguishes shared edges and vertices during self-intersection
checks. Manifold's diagnostic can skip nearby corners, which would miss
some contacts required here. Trueform uses signs to resolve incidence
before more expensive construction. For MopMesh use a common-ray test
at a shared vertex and compare closed section endpoints by orientation
on unrelated triangles. [Derivation and degeneracies](triangle_contact.md#shared-rays).
Retain all coordinate-range, feature-identity and nonzero-area checks.

`profile::intervals` on the bunny and teapot, eight warm differences
in two rotating blocks. The same sweep and links with the earlier
segment test took 26.52 ms wall (26.09–27.34), including 14.21 ms
verification. Replacing only the predicate gave 20.09 (19.53–20.50)
and 7.51. Verified through the runtime gave 19.87 (19.58–20.46)
and 7.72. Fast took 13.89. At fixed settings the change moved
Verified from 2.25 to 2.11 on compact boxes, 2.33 to 2.22 on wide
boxes and 8.81 to 5.85 on the separated pair.

`profile::parallel::interval_batches` matched live rows and reports
on all 134 placements in both layouts. Verified sums of batch means
fell from 1,490 to 926 ms compact and 1,966 to 1,170 ms wide.
Verification alone accounted for 1,164 → 596 and 1,580 → 789 ms.
With 32 boxes, median end-to-end times dropped from 14.31 to 8.31 ms
and 14.61 to 8.57 ms.

With 16 samples in `profile::preparation::starting_points`, the contact
check on both indexed inputs cost 12.04 ms (previously 21.53).
Validating the inputs and making one Fast difference took 34.09 ms.
With prepared inputs, Fast took 13.83 / 16.30 ms for one / four, and
Verified took 19.77 / 22.38 ms.

## Private repair index experiments

CGAL's triangulation tracks the neighbor across a local edge, Manifold
changes the incident halfedges on a swap and Trueform updates incidence
while flipping. Compare [five smaller tables](boolean_cut_paths.md#repair-index-experiments)
on the same directed edges. Keep the full general arrangement for
unsupported cells in `profile::repair::layouts`. Fast medians from
16 prepared differences include the fallback code. The last two
columns use the separate paths-only kernel in `profile::repair::dense`,
16 split timestamps each, with 256 lanes. Times in ms.

| Width or representation | Logical index bytes | Fast wall | Split | Paths only split | Paths only face 571 |
|---|---:|---:|---:|---:|---:|
| One word per directed edge | 4,096 | 13.71 | 7.67 | 7.58 | 4.25 |
| Two masks per vertex | 256 | 14.26 | 8.27 | 8.07 | 4.34 |
| Byte triangle IDs | 1,024 | 14.25 | 8.22 | 8.24 | 4.28 |
| Two packed records per word | 2,048 | 13.64 | 7.65 | 7.71 | 4.09 |
| Native u16 | 2,048 | 13.71 | 7.55 | 7.67 | 4.04 |
| Native f16 | 2,048 | 13.54 | 7.52 | 7.70 | 4.25 |

With general fallback linked, face 571 alone took 4.10 ms in the control
and 4.47 with masks. Verified one changed from 19.90 to 20.42.
All five audits saw 12 faces enter repair and 224 flips, 46 on
face 571. Injecting a contradictory triangle after the first flip
forced 12 reference rebuilds per layout for masks and byte IDs.
Every recovered row matched the control.

The production index reuses the 4,096-byte sign table. The other
integrated variants declare the trial bytes **in addition** to that
table. These are logical private sizes. We have no measurements of
physical registers, spills or occupancy. No workgroup memory changed.

`profile::repair::batches` matched reports and live rows on 134
placements in each layout. In table order, sums of two-run batch
means were 360, 365, 377, 360, 359 and 359 ms compact, and
422, 427, 427, 421, 421 and 420 ms wide. The 32-box medians were
3.21–3.29 and 3.43–3.45 ms. Keep the production table. The smaller
representations remain useful controls for sharing among lanes.

`profile::repair::access_times` runs 32 private copies of face 571's
53 final children. The following are incremental microseconds per
round for the entire group. Subtract a common loop control from the
median GPU time of 16 samples per mode and divide by 16 rounds.
Build clears and inserts all children. Lookup checks all 159 directed
sides. Update erases and reinstalls each child in cyclically rotated
order. This isolates index accesses from predicates and selection.
It does not simulate the frequency of flips. Compare checksums in
each mode and use the full repair audit for correctness.

| Representation | Build | Lookup | Update |
|---|---:|---:|---:|
| One word | 8.0 | 17.7 | 12.2 |
| Masks | 21.6 | 171.6 | 50.3 |
| Byte IDs | 23.7 | 136.3 | 35.4 |
| Packed records | 26.3 | 18.6 | 42.9 |
| Native u16 | 6.3 | 16.7 | 12.2 |
| Native f16 | 6.4 | 18.5 | 12.5 |

## Packed previews and coarse boxes

CGAL and Trueform filter orientation tests before using exact arithmetic.
Manifold's polygon clipping checks visibility and winding at local
vertices. Here [coarse rejection](boolean_turn_filter.md#packed-cells-and-coarse-rejection)
uses a gap large enough to prove the full box test would also reject.
Both the integer and half-precision filters rejected 1,013 of 2,556
visited boundary edges on the bunny and teapot, including 443 of 664
on face 571. Counts include partial walks before fallback and edges
the rank and endpoint tests also remove. These are opportunities to skip a box check, not a count of
avoided exact predicates.

`profile::preview::previews` and `profile::preview::dense` use two
blocks and 16 samples per variant, 256 lanes and fixed wide rows.
The face column uses the isolated split replay. Medians in ms.

| Variant | Fast one | Fast split | Face 571 | Verified one |
|---|---:|---:|---:|---:|
| Control | 13.75 | 7.83 | 4.23 | 20.06 |
| Packed cells | 13.88 | 7.87 | 4.18 | 20.04 |
| Integer boxes | 13.84 | 7.72 | 4.05 | — |
| Half boxes | 13.77 | 7.83 | 4.06 | 19.90 |
| Packed and half boxes | 13.94 | 7.70 | 4.07 | — |

Keep the portable full cells and original box test. The filters had
no repeatable end-to-end gain. Packing saved 128 logical bytes per
wide face but required recomputing the initial truncated coordinates.

At fixed width 128, `profile::preview::batches` matched all active
records and refusals on both layouts across 134 placements. In table
order, sums of two-run batch means for the split were 185.1, 185.5,
185.8, 186.2 and 185.4 ms compact and 224.4, 224.3, 223.8, 225.1
and 224.6 ms wide. Both audit variants checked every early rejection
against the closed boxes. `profile::preview::limits` checks all
32,768 coordinates and injects a wrong rejection at the inclusive
two-unit boundary to test the detector.

## Finer integer previews

CGAL and Trueform both distinguish an uncertain sign from a zero.
Manifold uses local orientation at polygon vertices. Test the
[unshifted integer filter](boolean_turn_filter.md#before-coarsening)
on the decisions requested by the path walker and local repairs.
`profile::fine::compare` used two blocks of six timed runs. The
isolated face used 16 trials of `profile::fine::dense`. Medians
in ms for a single pair at 256 lanes with wide rows.

| Integer filter | Fast wall | Fast split | Face 571 | Verified wall | Wide evaluations |
|---|---:|---:|---:|---:|---:|
| 15-bit | 13.97 | 7.84 | 4.11 | 19.98 | 173 |
| Before shifting | 13.92 | 7.91 | 4.20 | 20.11 | 169 |
| Both in sequence | 13.84 | 7.83 | 4.31 | 20.07 | 169 |

Fast block medians changed from 14.12 to 13.69 in the control and
from 13.79 to 14.14 with both filters. Keep the 15-bit filter.
At 128 lanes the two-run batch means summed to 185.3, 183.7 and
184.9 ms compact and 224.6, 222.0 and 225.4 ms wide for the split.
Both audits recomputed the accepted signs on the original rational
points. All live records and refusals agreed on 134 placements in
both layouts. The standalone sign tests also agreed with the CPU
expansion and Niffer checked both signs at B and one unit either side.

## Scaled integer determinants

CGAL's filtered orientation and Trueform's separation of rounded
and exact data both motivate going back to the unrounded rows.
Manifold handles degenerate ears during clipping. Count exact zeros
before estimating the remaining benefit of a sign filter. The
[scaled homogeneous experiment](boolean_turn_filter.md#filter-on-the-original-homogeneous-rows)
uses signed 192-bit arithmetic from the pinned Nibe revision.
It applies only to open paths and their repairs. The general graph
retains the current terminal predicate. In `profile::fine::dense`,
`zeros` and `remaining` give the number of calls, exact zeros and
full evaluations. The zeros include only those actually computed
by the 384-bit predicate.

Of 173 wide evaluations in the control only 11 were zeros. The new
filter certified 135 and left 38 wide evaluations with all 11 zeros.
Face 571 used five wide evaluations in place of 30 and had no exact
zeros in either run. In 16 trials, isolated face time went from 4.17
to 4.07 ms. In the first rotating comparison of two blocks of eight,
Fast fell from 13.96 to 13.66 ms (split 7.93 to 7.64), Verified
from 19.98 to 19.78 ms (split 7.63 to 7.42). Another 16 trials
measured 13.85 vs 13.48 ms Fast (ranges 13.20–14.35 and
13.07–14.66), 20.01 vs 19.78 ms Verified (ranges 19.43–20.91
and 19.34–20.53).

At 128 lanes with 134 placements in batches, the two-run means
summed to 365.1 vs 376.4 ms compact (split 183.1 vs 198.0) and
428.3 vs 448.9 ms wide (split 226.1 vs 244.0). Both layouts matched
all active records and refusals with and without a second exact
evaluation of each accepted sign. The 32-box batches took 3.34 vs
3.50 ms compact and 3.94 vs 4.02 ms wide.

The `profile::fine::single_jobs` test checked each placement in
isolation at 256 lanes, then timed it four times with alternating
order. Every live record and refusal agreed. Both layouts gave a
regression even with one job per dispatch. Sums of per-job medians
in ms on 134 placements follow.

| Layout | Direct wall | Scaled wall | Direct split | Scaled split | Faster splits |
|---|---:|---:|---:|---:|---:|
| Compact | 1,164.25 | 1,209.33 | 597.81 | 643.10 | 28 |
| Wide | 1,344.71 | 1,380.35 | 702.51 | 743.80 | 44 |

Keep the 15-bit grid with direct escalation. The 192-bit trial
requires no additional persistent storage, but adds work on uncertain
turns and a larger kernel. A second floating expansion would need
to justify both the extra arithmetic and its compiler contract.
There is no case here for a new Nibe floating-point API.

## Classifying from verified seam crossings

CGAL classifies patches at the intersection when possible. Manifold
uses crossings and component winding before triangulation. Trueform
keeps classification available for multiple selections. The fused
experiment [reuses signed order checks](classification.md#crossing-evidence-in-a-single-dispatch)
on the stored triangles, with a symbolic ray for each unresolved
noncoincident region.

In `profile::fusion::crossing_seeds` all eight regions received strict
evidence. Exact ray tests fell from 76 to zero. The 3,042 labels and
sides, all four meshes and the remaining report fields matched the
staged ray path. The inline-only queue control recovered the original
test counts. Injecting contradictory votes refused classification
without publishing a mesh. The first prototype still assigned lanes to
resolved roots. Medians in ms of two rotating blocks of eight, wide
layout, 256 lanes, first result in one dispatch.

| Mode | Rays one | Seeds one | Rays four | Seeds four |
|---|---:|---:|---:|---:|
| Fast | 14.04 | 13.84 | 15.93 | 16.02 |
| Verified | 20.83 | 20.64 | 22.87 | 22.77 |

Compacting the queue to roots that still need rays gave the following
16-trial medians. The equal-side control forced the opposite vote to
agree with the local vote, as on a touch, and recovered all ray tests.

| Mode | Rays one | Seeds one | Rays four | Seeds four |
|---|---:|---:|---:|---:|
| Fast | 14.04 | 13.75 | 16.02 | 15.72 |
| Verified | 20.86 | 20.62 | 22.88 | 22.71 |

Fast single-result ranges were 13.54–14.88 and 13.12–14.54 ms.
The seeded four-result trials included a 35.87 ms outlier.
`profile::fusion::seed_batches` compared 134 placements plus 32 box
pairs with the staged control. Both the all-ray audit and actual
skipping matched active records and refusal statuses. For the
inspected batches the optimization saved 9,077 exact ray tests
compact and 12,029 wide.

Keep the ray policy in production. The timing improvement on the
target is small and skipping unresolved rays can change refusal
behavior. The experiment is available to measure discovery and
propagation costs, with no extra workgroup allocation.

## Smaller retained pair

Trueform indexes replacements by original face. Manifold preserves
source IDs across selection. CGAL separates patch classification
from output construction. The optional
[sparse snapshot](boolean_dispatch.md#retain-only-changed-rows)
keeps unchanged faces in their prepared operands and assigns each
vertex key a reusable identity. Only 187 of 2,150 source rows need
explicit geometry. Retain 57,944 bytes of directory and payload plus
an 80-byte report, compared with 4,773,272 bytes for the dense example.
Both need descriptors. The sparse version also keeps 137,600 bytes of
captured triangles and 68,800 bytes of features. Even charging both
to retention, the comparison is 264,424 vs 4,773,272 bytes excluding
descriptors. Output-independent packing needs the dense pair to stay
live during the handoff.

`profile::fusion::sparse::archive_cost` uses a separate submission
for each operation after classification. The sizing pass is outside
timing and the test allocates the reported size. With these buffers
allocated, packing including readback took 0.55 ms (0.53–0.74).
Both selectors allocate fresh output and indexing scratch and wait
for a report. Scratch is 65,536 bytes dense and 83,744 sparse.
Two blocks of nine measured samples per variant, rotating order
then reversed, 256 lanes and 4,096 output slots per operation.

| Additional selection | Dense ms | Sparse ms | Sparse range |
|---|---:|---:|---:|
| A minus B | 1.00 | 0.61 | 0.56–0.78 |
| B minus A | 0.95 | 0.61 | 0.53–0.79 |
| Union | 1.25 | 0.65 | 0.59–0.96 |
| Intersection | 0.71 | 0.58 | 0.53–0.92 |

The `archive_batches` test compared all four dense and sparse
selections on both layouts, including every live position, index,
origin and the eight words of each emitted corner donor. Of 134
placements, 91 compact and 112 wide classifications succeeded. All
other slots remained refused. The 32 box pairs also passed.
`archive_guards` covers stale and swapped jobs, exact and undersized
buffers, a failed neighbor slot, poisoned reuse, empty intersection
and inadequate output capacity. A deliberately corrupted position
at a shared off-seam vertex caused a stitch mismatch with empty
output counts in both layouts.

### Building a retained pair inside the first dispatch

`profile::fusion::sparse::archive_first` includes all construction
starting with the prepared operands. The caller reserves 16,384
directory words, 4,096 output faces and one workgroup of 256 lanes.
The first dispatch builds the pair and produces A minus B. For four
operations, three further dispatches use the saved pair in the same
submission. Times include fresh buffers, encoding and blocking report
readback. The sparse test also allocates the harness's separate
packing scratch buffer, though the shader reuses classification
storage. Each further selection uses 65,536 bytes of dense scratch
or 91,336 bytes for the sparse test. No sizing readback is needed.
Check all active positions,
indices, origins, donors, sizes, classification and selection
reports against the dense path before timing.

| Fused, ms | Dense one | Sparse one | Dense four | Sparse four |
|---|---:|---:|---:|---:|
| Fast | 14.08 (13.74–15.34) | 14.10 (13.64–14.71) | 16.15 (15.54–16.78) | 14.82 (14.48–15.46) |
| Verified | 21.23 (20.63–22.33) | 21.26 (20.77–21.75) | 23.23 (22.76–23.77) | 22.26 (21.60–23.58) |

Medians and ranges in an isolated test, two blocks of eight
measured samples, rotating and reversing order after two warmups
per block. The one-operation differences are small. For four
operations the Fast block medians fell from 16.15/16.02 to
15.04/14.71 ms and Verified from 23.10/23.32 to 22.32/22.20 ms.
The combined test suite had longer outliers (up to 71.45 ms),
with four-operation medians of 16.08 vs 14.68 Fast and 22.84
vs 21.81 Verified. Retention stays opt-in. The first dispatch's
reports and live mesh buffers also matched on the complete
`archive_batches` comparison.

### Index one representative per vertex

For the output stage I revisited CGAL's source vertex maps, Manifold's
per-vertex inclusion counts and Trueform's distinction between original
vertices and arrangement vertices. `profile::vertex_tables` compares
the previous chained lookup with two options. One assigns direct
slots to original IDs from unused capacity in the output scratch
range, chaining seam and sparse IDs. The other uses one open table
for both types of key. This keeps generated identities cheap even
when every output face slot is occupied.

| Prepared subtraction, ms | Fast index | Fast wall | Verified index | Verified wall |
|---|---:|---:|---:|---:|
| Chained | 0.483 | 13.55 | 0.482 | 19.71 |
| Direct where space permits | 0.254 | 13.33 | 0.255 | 19.46 |
| Linear probes with recovery | 0.115 | 13.12 | 0.116 | 19.31 |

Twelve samples per cell, two rotating blocks in opposite order,
wide layout with a 256-lane splitter. The new Fast wall range was
12.87–13.60 ms, with block medians of 13.03 and 13.20 ms. The
corresponding Verified values were 19.05–20.38, 19.31 and 19.32.
The controls compared every active row for the four results,
including the disjoint and box controls.

Use the [probe table](mesh_booleans.md#stitching-and-attributes)
on both staged and fused paths. Every match checks the key and
stored position against a prior occurrence. Each such comparison
connects a new corner to the existing set, so a mismatch cannot
hide behind a change in the least representative. Check even
single-use keys for nonfinite positions. There are at most three
keys per live face and four slots per face. A long probe, a series
of failed weak claims or aggregate exhaustion retries all corners
in the old layout. The reduction before this branch uses Nibe's
uniform publication. A scratch failure reports a shortfall before
the mapping can be consumed.

In `profile::vertex_batches` the controls use a 128-lane splitter.
All active words and refusals agreed on 134 placements per layout.
Summed Fast subtraction wall time, averaging the two orders, fell
from 361.91 to 349.51 ms compact and 434.41 to 412.96 ms wide.
The direct option measured 352.99 and 418.08 ms. On 32 box pairs
the chained and probe medians were 3.18 and 3.16 ms compact,
3.40 and 3.36 ms wide.

`profile::fusion::vertex_guards` forces all 36 distinct emitted
keys of a deliberately disconnected test mesh to start in the
last slot. That forces table wrap and exhaustion of the 32-probe
limit. The result matched the chained control. A forced single
failed insertion also recovered. Exhaustion of both budgets,
invalid duplicate positions and a single nonfinite occurrence all
cleared the affected slot's output counts.

In the production `profile::prepared_totals` run, two blocks of
five warmups and 21 samples in reverse test order gave these
medians and ranges, including planning and blocking readback.

| Staged, ms | A minus B | Four shared | Four independent |
|---|---:|---:|---:|
| Fast | 13.43 (13.01–32.48) | 14.80 (14.24–15.62) | 53.27 (52.40–65.13) |
| Verified | 19.42 (18.92–20.55) | 20.85 (20.48–39.36) | 77.93 (77.18–86.48) |

All output checks and distant probes passed. As in the baseline,
16 of 780 nearby probes disagreed. The isolated `archive_first`
rerun changes the time comparison for retained storage. The new
dense indexer takes 13.57 ms for one and 14.51 ms for four Fast
results, compared with 13.80 and 14.68 ms sparse. In Verified the
figures are 20.68 and 21.72 dense, 20.93 and 21.77 sparse. Dense
storage is competitive for repeated selections now. Choose the
sparse snapshot to free the much larger face and side buffers.

### Select cut cells before triangulation

Manifold uses the direction of each crossing to select surviving
boundaries. CGAL's patched faces and Trueform's changed-face slots
suggest a way to test this separately on each cut source triangle.
Use the existing exact segment endpoints in lexicographic order.
The original plane tests already give signs for every triangle
vertex against the opposite plane. For a transverse endpoint, one
input edge pierces one opposing face interior. Follow that edge
in face winding to the endpoint and turn along the segment into
the face. The side of this cell is the sign at the preceding
vertex of the edge. Reversing the segment switches sides.
Interchanging operands switches sides as well, since the cross
product of their normals reverses. Require both endpoints to
predict opposite signs, then store one direction outside the two
live endpoint records.

Label each cell during the existing boundary walk. Every incident
cut edge must vote the same way. Skip the triangulation of rejected
cells, counting their ring sizes minus two against the expected
triangle count. Do not assume every retained cell includes an
original vertex. Keep both the rounded child-turn check and
quality repair. Reject missing or conflicting votes and route
nontransverse or unsupported geometry away from this trial.
The isolated kernel always returns a resource refusal with no live
split. It cannot be mistaken for a complete subdivision. Each timed
attempt must also echo a tagged operation in the reserved report
word. An untagged request or earlier failure cannot pass as a
completed measurement.

The isolated `profile::survivors::selected_cells` run used two
blocks of eight measured samples after two warmups, cycling then
reversing test order. Wide rows, 256 lanes. Each GPU time includes
only the indicated stage. Computing the directed votes cost little
on this case, with 0.507 ms for ordinary cuts and 0.512 ms for
directed cuts. Both split variants use the transverse walker only.
An earlier run before the completion marker measured 0.509 and
0.525 ms respectively for
cuts and 7.50 vs 5.44 ms for the A minus B split. These timings
exclude untouched-face membership and all subsequent output work.

| Subdivision | Child triangles | On face 571 | Median GPU ms | Range |
|---|---:|---:|---:|---:|
| All cells | 1,079 | 53 | 7.55 | 7.46–8.42 |
| A minus B | 554 | 29 | 5.43 | 5.37–5.96 |
| B minus A | 525 | 24 | 5.06 | 4.92–5.59 |
| Union | 564 | 29 | 5.42 | 5.36–5.95 |
| Intersection | 515 | 24 | 4.95 | 4.90–5.26 |

All 187 changed rows agreed with the ray classification on every
directed boundary edge, barrier bit, corner key, position and
weight. The full splitter retries quality repair for a whole face,
even if the triggering child would be omitted here. The resulting
diagonals differed on rows 194, 578 and 790 for A minus B and union,
and on 398, 506, 515, 586 and 787 for intersection and B minus A.
Matching boundaries alone does not certify the output embedding.

`survivor_batches` compares each operation wherever both the
isolated trial and Fast classification finish. This covered 86 of
91 admitted compact and 102 of 112 admitted wide jobs on the 134
placements, plus all 32 box pairs. All compared boundaries agreed.
The isolated kernel also reached the end of subdivision for one
otherwise refused compact job and one or two refused wide jobs
depending on the operation. There is no evidence that those jobs
could safely publish. `survivor_guards` checks reversed operands,
reordered faces, rotated corners, missing and conflicting votes,
unsupported operations and coplanar overlaps.

### Connect original vertices for one operation

In `profile::fusion::early::original_components` a caller asks for one
result in one dispatch. Manifold's uncut edge components, CGAL's
patch membership and Trueform's incidence-based classification
motivated this experiment. It is private to the benchmark.

Every original corner on a changed face belongs to one cell. Mark
its keep or discard decision when that cell is walked, including
decisions for cells skipped by the triangulator. Join the three
vertices of each untouched face. Each link uses a compare-exchange
on the larger root, so parent IDs always decrease. After a barrier
reduce the votes at their roots. Reject contradictory votes and
unseeded components. This deliberately declines nested or disjoint
shells that would require a containment query. A selected cell with
no original vertex still emits its triangles.

The component pass uses six temporary words per source face inside
the ordinary classification allocation. It reserves separate ID
ranges for A and B and rejects sparse IDs outside those ranges. It
limits a root walk to 128 reads and a join to 32 attempts. Reuse
the original output selector and indexer, then invalidate the
operation-specific classification. A failed job must restart on
the full path. There is no automatic retry or reusable arrangement
in this experiment.

The 256-lane wide benchmark allocates the same buffers for both
paths and blocks for the result report. The selective path omits
full linking, embedding checks and ray classification. The table
shows medians in ms with two blocks of eight measured samples after
two warmups per block, rotating and reversing order.

| Operation | Fused Fast | Selected cells | Selected range |
|---|---:|---:|---:|
| A minus B | 13.72 | 8.21 | 7.87–8.71 |
| B minus A | 13.70 | 7.91 | 7.50–8.33 |
| Union | 13.75 | 8.30 | 7.92–8.91 |
| Intersection | 13.62 | 7.83 | 7.52–8.45 |

Outside timing all four passed all seven output checks, the
independent contact test and all distant membership probes. The
selected outputs had 15 near-boundary disagreements out of 780,
one fewer on B minus A than the dense result. This does not
establish better precision. All position multisets and per-face
boundaries matched, including the directions before reversing the
subtracted surface.

In `early_batches` the full Fast path accepted 91 compact and 112
wide placements. Both paths finished 75 compact and 91 wide jobs
for each operation. All four selections matched on every emitted
position multiset, uncut side, changed-face corner and directed
boundary. No positive check on the dense output became negative
or unresolved. All 32 additional box pairs passed both layouts.

| 134 placements, each with four operations | Compact | Wide |
|---|---:|---:|
| Early outputs, including jobs declined by Fast | 302 | 368 |
| Passed all seven checks | 202 | 228 |
| Failed quality only | 100 | 140 |
| Failed any of the six solid checks | 0 | 0 |
| Unresolved checks | 0 | 0 |

Two compact and four wide early outputs came from jobs the full
path declined. Each failed quality. These checks do not establish
the intended region on arbitrary inputs. Keep the prototype out
of the production API. `early_limits` covers mixed slot failures,
stale epochs, too little output space, attempts at pair reuse,
poisoned buffers, coincident faces, disjoint and nested shells
and a disconnected component without a seed.

## Keep short candidate walks

[Trueform](boolean_trueform_study.md) keeps pairs from its spatial
search. [Manifold](boolean_manifold_study.md) compacts hits before
assembly and [CGAL](boolean_corefinement_study.md) separates box
filtering from construction. Keep MopMesh's complete closed-box test
and its two face IDs. Save up to 64 ordered pairs per physical lane
during the first walk. Both IDs are local and below 65,536. Each pair
therefore costs one private word. Use the existing prefix sum and
capacity checks before any emission, and replay overflowing lanes in
full. All scratch and output bindings keep their original sizes. The
new array adds 256 logical private bytes per invocation. These numbers
do not measure registers or spills.

On bunny and teapot `profile::candidate_balance` counted 989 pairs
and the following per-lane distribution. The rows account for the
adjacent stripes used to preserve the 64-lane ordering.

| Width | Nonempty | Maximum | Over 8 | Over 16 | Over 32 | Over 64 |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 48 | 81 | 34 | 22 | 11 | 2 |
| 128 | 62 | 66 | 37 | 22 | 8 | 1 |
| 256 | 70 | 60 | 38 | 22 | 6 | 0 |

In the first `profile::candidate_storage` run, 16 rotating samples at
256 lanes, Fast search took 0.97 ms with replay, 0.96 with 8, 0.97
with 16, 0.85 with 32 and 0.57 with 64. Verified search also fell
from 0.97 to 0.57 ms. Wall medians fell from 13.66 to 12.98 and
19.79 to 19.51 ms respectively. With 256 search and 128 split lanes,
the 17 batches of 134 placements totaled 363 to 349 ms compact and 438 to 409 ms wide
(average of the forward and reverse schedules).

A second run added an empty-list control and 18 samples per staged
variant. Empty-list suppression alone took 0.97 ms search. With 64
entries it took 0.57 ms in both modes. Complete timings below include
fresh allocations and readback. For fused operations, use
`profile::fusion::candidate_tables` with two sets of eight timed
observations in opposite orders, after two warmups in each.

| Mode, layout and outputs | Replay (ms) | Keep 64 (ms) |
|---|---:|---:|
| Fast staged, one | 13.20 (12.98–15.59) | 12.76 (12.43–13.29) |
| Verified staged, one | 19.49 (19.03–27.98) | 18.97 (18.72–19.37) |
| Fast fused, one | 13.66 (13.20–18.28) | 13.24 (12.74–13.79) |
| Fast fused, four | 14.21 (13.98–14.78) | 13.84 (13.67–14.43) |
| Verified fused, one | 20.56 (20.40–21.29) | 20.24 (20.06–21.17) |
| Verified fused, four | 21.53 (21.26–22.71) | 21.10 (20.92–21.66) |

The repeat of `profile::candidate_batches` took 361 to 348 ms compact
and 434 to 408 ms wide. The 32-box batch was noisy (3.3–6.0 ms
replay medians across runs and layouts). Its first-run compact median
changed from 3.29 to 3.35 ms, wide from 3.58 to 3.44 ms. No consistent
small-box improvement. Controls matched all active rows, including
ordered face IDs, cuts, reports, and the emitted positions, indices
and origins, across both layouts, all 134 placements and 32 box jobs.

The initial overflow fixture exercised long lists but missed a short
nonempty list. `profile::candidate_limits` now puts the last crossbar
through the end of A and varies the length of disjoint slabs. Test
both exact table boundaries, overflow mixed with hits from several
faces in one stripe, sizing, exact capacity, one short and the two
adjacent visit budgets at the success threshold. Check unpublished
ranges and compare the complete arrays with replay at 64, 128 and
256 lanes.

Promote the 64-entry version. The default `profile::prepared_totals`
measurement (two blocks of 21) returned Fast 13.01 ms (12.53–14.71)
for one difference and 14.31 (13.80–14.89) for four. Verified took
19.02 (18.63–33.81) and 20.40 (19.85–22.74). Building each operation
independently cost 51.53 and 76.32 ms respectively. All seven checks
and all distant probes passed on the locked pair. The earlier
near-boundary disagreement remains. Fast is 3.45 times the fastest
CGAL difference on this run. The 7.60 ms split alone exceeds the
entire CPU target.

## Ear order for the first operation

Follow the [Manifold study](boolean_manifold_study.md#what-went-wrong-with-the-first-triangulation)
on positive ears. Use the local projected domain of the [CGAL
study](boolean_corefinement_study.md) and, as in the [Trueform
study](boolean_trueform_study.md), change only the local region after
each edit. Keep this comparison inside the single-selection experiment.
The diagonals can differ. These are no longer the canonical stored rows
for a reusable pair.

A tip must be strictly convex. Reject it if any other live vertex
is in or on the proposed triangle. Exclude vertices outside the
preview box expanded by two cells. Resolve every remaining sign with
the existing certified filter and exact fallback. Track tips by
ring position in a bit mask. Only the two neighbors can change shape
after a clip. If another vertex blocks the ear, remember the tip in
that vertex's mask. Wake it on removal of the blocker. A stale entry
can only cause another test. Each outer iteration removes a corner or
refuses. Each attempt within it clears one bit.

Compare the lowest available ring index, maximum signed double area
divided by longest squared edge, and the same priority with the last
quadrilateral scored by its worse child. Use the two independently
scaled preview axes in the score. No score certifies an orientation.
Keep the original stored-coordinate checks and repair failed patches.
With repair disabled, A minus B failed precision at row 515 in the
original order and 415 in priority order. `ear_no_repair` pins both
refusals and checks that no counts were published.

`profile::fusion::early` times one fresh wide operation at 256 lanes.
Use two blocks of eight after two warmups each, alternating with the
dense Fast control, then reversing the order. No preparation,
independent checks or retries in the interval. Millisecond medians
from the second run, with subtraction ranges.

| Order | A minus B | B minus A | Intersection | Union |
|---|---:|---:|---:|---:|
| Original early selection | 7.95 (7.46–9.20) | 7.39 | 7.43 | 7.88 |
| First available | 7.31 (6.80–8.08) | 6.48 | 6.71 | 7.10 |
| Priority | 6.81 (6.48–7.40) | 5.94 | 5.93 | 6.77 |
| Priority and both final children | 5.89 (5.54–6.58) | 5.63 | 5.56 | 6.01 |

First-run A minus B medians for the three ear orders were 7.04,
6.57 and 5.82 ms. The priority-only intersection had one 54.60 ms
outlier in the second run. All four outputs on each path passed
the seven checks, independent contact tests and distant probes.
Near-boundary disagreements were 12, 11 and 14 of 780 respectively
against 15 for the original early selection. Do not infer a change
in precision guarantees.

Across the 134 placements, priority alone emitted 304 compact and
370 wide results, of which 203 and 231 passed all seven checks. All
240 other outputs failed quality alone. Of the 12 outputs the dense
Fast path refused, every one failed quality. Compared with the earlier
single-operation experiment, two additional wide refusals in batch
15 job 0 were precision failures on row 1020, for union and B minus A.

Scoring both final children repeated at 5.85 ms and produced the same
aggregate results and refusal set on both layouts. The two additional
failures came from `holder,grille,3,y`. Test a bounded local retry
on each failed stored-coordinate check after repair. Reuse immutable
corners, projection and directed constraints. Clear the three-corner
votes, graph and triangles, rebuild using the original order and allow
the usual repair on those diagonals. A second failure ends the attempt.
This does not recover unsupported cell types.

The retry recovered both holder–grille outputs. Their frame quality
still failed. Among the cases the complete Fast path accepted, the
148 (layout, placement, operation) refusals now matched the original
early path individually. Of 676 emitted meshes, 434 passed all checks
and 242 failed quality alone. There were no unresolved checks. All 32
small box jobs passed separately. First retry timings were 6.19 ms
for A minus B (5.87–6.63), 5.90 for B minus A, 5.77 for intersection
and 6.41 for union. The `ear_recovery_batches` and `ear_quad_batches`
tests compare against the complete selection and pin the precision
witness with and without the retry.

Keep this path experimental. It still needs every component seeded,
only supports transverse cuts, and neither verifies the resulting
links nor proves embedding. The full Fast and Verified paths keep
their original diagonals.

For the recovery comparison, run the earlier selection on the same
slot first and assert its success bit individually wherever full Fast
succeeds. A forced bad stored turn on each of the four attempts on the
31-corner face must leave a precision refusal on face 571, an empty
row and two zero output counts.

## Group cut faces by work within one workgroup

The [CGAL study](boolean_corefinement_study.md) identifies the local
work on one dense triangle. [Manifold](boolean_manifold_study.md)
separates simple and complex contours and [Trueform](boolean_trueform_study.md)
groups local replacements. Measure grouping the live rows before
assigning lanes. This experiment still assigns one face per lane at
a time. The separate question of cooperating on one face remains.

The existing 512-word active set has room for three additional masks
up to 4,096 faces. Estimate work either by counting occupied ranges
in each row's bucket, including aliases, or by looking up actual
nonempty cuts. Group rows with 13 or more, 7–12, 3–6 and 0–2,
in that order. Derive the first group as the complement of the
remaining three within the original active set. Above 4,096 rows
keep the old schedule. Reordering rows requires continuing after a
refusal to reduce the smallest source witness across **all** groups.

The portable path sets bits by atomic OR. The subgroup version
adds one workgroup scalar for uniform iteration bounds, with no
other new workgroup arrays. When every subgroup is full and has
32 lanes, use active rank from `subgroupExclusiveAdd`, as in Nibe,
and one `subgroupBallot` per small group of rows. Rank zero publishes
three words per block. Do not infer a subgroup lane from the local
invocation index. See the [WGSL subgroup built-ins](https://www.w3.org/TR/WGSL/#subgroup-builtin-functions).
Use the portable path on other layouts.

`profile::bands_dense` reconstructed the hit counts and schedules
from the ordered candidate and cut buffers. The locked pair had
187 active rows in six blocks of 32, with 27 in the last block.
At width 256 the measured device had eight full 32-lane subgroups
in local invocation order. All three faces with 17–32 corners
already occupied the same subgroup. The range estimate put all
three in the second subgroup. The actual cut count placed all
three in the first. The ordinal of face 571 changed from 29 to
55 and 2 respectively, counting from zero. The four group sizes
were 0/0/32/155 by range and 3/5/38/141 by cut count.

| Schedule at 256 lanes, GPU ms | Whole split | Only 571 | Exclude 571 | Empty |
|---|---:|---:|---:|---:|
| Source order | 7.86 | 4.17 | 6.00 | 0.19 |
| By range | 7.74 | 4.38 | 6.00 | 0.36 |
| By cuts | 8.67 | 4.62 | 6.54 | 0.61 |
| Source order with Nibe subgroups | 7.66 | 4.18 | 5.88 | 0.18 |
| By range with ballots | 7.59 | 4.34 | 5.87 | 0.36 |
| By cuts with ballots | 8.15 | 4.54 | 6.49 | 0.60 |

Medians over two rotating blocks of eight. Every complete split
matched the reference rows. `profile::parallel::bands_limit` checks
the two bitmap transitions, including stale bytes and a partial
last word. At 4,096 faces it also forces 128 expensive failures to
precede the cheaper failure on row zero. Both schedules reported
row zero.

At 256 lanes the locked pair tests co-location only. No invocation
gets a second affected row. Test queueing at 128 with the corpus.
The following are the initial profile medians at width 256, in ms,
with sums of the batch wall times at 128 averaged over two orders.
Use 12 rotating samples for `profile::bands_profile`, two blocks of
eight for `profile::fusion::bands_fused` and the usual 134 placements
for `profile::bands_batches`. The first staged experiment passed the
splitter flags through to the verifier and failed shader creation.
Limit them to the packed splitter.

| Schedule | Staged Fast | Fused Fast 1 / 4 | Fused Verified 1 / 4 | Compact batch | Wide batch |
|---|---:|---:|---:|---:|---:|
| Source order | 12.75 | 13.40 / 14.23 | 20.25 / 21.13 | 345 | 421 |
| By range | 12.87 | 13.27 / 14.28 | 20.18 / 21.09 | 343 | 409 |
| By cuts | 13.80 | 14.01 / 14.80 | 20.96 / 21.71 | 373 | 438 |
| Source order with Nibe subgroups | 12.78 | 13.22 / 14.30 | 20.14 / 21.26 | 340 | 403 |
| By range with ballots | 12.88 | 13.32 / 14.34 | 20.13 / 21.05 | 341 | 407 |
| By cuts with ballots | 13.46 | 14.06 / 15.00 | 20.89 / 21.77 | 372 | 441 |

All staged schedules matched active rows and refusals on the corpus
and the additional 32 boxes. The latter took 3.14–3.40 ms compact
and 3.34–3.51 wide across the six medians. Fused controls compared
all four selections against the staged reference. The cost of
grouping by cut count was consistent and the small differences with
range estimates did not transfer reliably between configurations.
Keep source order.

In `profile::fusion::early::bands_selected`, A minus B took 6.22,
6.19, 6.48, 6.35, 6.01 and 6.47 ms respectively over 16 timed runs
per schedule. This isolated result for the single-operation experiment
does not justify switching the full pipeline.

The final diagnostic also checks the subgroup mapping against local
indices, following Nibe. A mismatch anywhere, including the forced
mismatch on one lane, takes the portable path. The ballot version
uses one atomic word in place of the original scalar. For a count
pass reserve half the 262,144 candidate reads per lane for the actual
split. If twice the product of row count per lane (rounded up) and
candidate count would exceed that budget, skip counting and leave
the three additional masks empty. The range estimate does not scan
any candidate rows.

The guarded repeat matched the corpus and the forced fallback
controls. Full split medians in the same order were 7.46, 7.54,
8.20, 7.49, 7.61 and 8.10 ms. Thus even the small initial change
from assigning ranges did not repeat on this pair.

## Test a diagonal across one subgroup

[CGAL](boolean_corefinement_study.md) uses projected signs to walk
constraints, [Manifold](boolean_manifold_study.md) filters potential
ear blockers and [Trueform](boolean_trueform_study.md) treats exact
crossings separately from approximate work. Freeze the diagonal
visibility requests from the real transverse splitter before changing
their schedule. The trace records the preview and exact points, ranks,
masks and the live ring for every query. It also records the walker's
decision. No replay result goes back into the split.

`profile::chords::visibility` captured 596 queries across 187 affected
faces. Face 571 alone had 59. Replay the sequence in one workgroup of
32. For one candidate, each active ring position owns a boundary
edge, reads its neighbors and endpoints with `subgroupShuffle` and
votes for rejection with `subgroupBallot`. A full subgroup supplies
32 active invocation IDs. Inactive ring positions stay in every
collective and contribute no geometry. The shader uses the portable
serial loop on other subgroup layouts. The CPU checks the masks,
indices, ranks and preview ranges before replay. Capture checks each
piece against the production triangulation. See the
[WGSL subgroup built-ins](https://www.w3.org/TR/WGSL/#subgroup-builtin-functions).

The queue packs the uncertain signs of up to four turns per edge.
Build four ballot masks and assign one sign per worker by population
count. Shuffle operands to the workers, then shuffle results back.
Resolve before voting. On overflow, use inline exact evaluation for
the whole query. No global queue or atomic reservations. This strategy
can resolve two extra signs when either of the first two was uncertain.
The serial control stops on the first blocker. A second serial pass
visits every eligible edge for direct mask comparisons.

| Visibility only, GPU ms | Face 571 | All queries |
|---|---:|---:|
| Serial, stop on first blocker | 0.450 | 2.057 |
| Serial, all blockers | 0.545 | 2.218 |
| Subgroup, inline | 0.132 | 1.026 |
| Subgroup, bounded queue | 0.148 | 1.421 |

Medians of two rotating blocks of eight. The 596 queries used
3,899 of 19,072 possible ring positions. 251 were quadrilaterals.
Only 356 edges survived the endpoint, rank and box tests. The
exhaustive schedules identified the same 61 blockers. Of 95 tested
edges on 571, 28 blocked. The ordinary serial walk stopped after 18
blocking edges on that face. No exact sign was needed for its
visibility decisions. Across all queries, the inline version needed
three exact signs, the queue six. Forcing exact turns exhausted the
32-entry queue once. Zero capacity with forced exact work triggered
167 inline replays including 29 on face 571.

The trace occupies 19,076 words per face including space for 512
queries. The test checks for overflow. It measures a fixed request
stream, excluding capture, candidate generation, ear emission and
repair. In particular the serial control here does **not** process
multiple faces simultaneously. These timings cannot be subtracted
from the full split. Test the inline idea in a live schedule before
drawing conclusions about end-to-end performance.

## Share atomic scratch

The [CGAL](boolean_corefinement_study.md) intersection builder sizes
face work separately from coplanar nodes. [Manifold](boolean_manifold_study.md)
sizes parallel event arrays together in `boolean3.cpp`.
[Trueform](boolean_trueform_study.md) uses caller scratch for a block
of plane keys and retires graph temporaries during reseating. The
common opportunity in the fused workgroup is the lifetime of the
temporary indexes. Only the reports, links and classified geometry
are needed after verification.

See [the calling convention](boolean_dispatch.md#share-workgroup-memory-with-the-caller).
The optional arena holds range hints and the active set until all
splitting and retry work has finished. Release them collectively.
Verification requests a new region, counts contacts in three W-word
ranges and reinitializes the complete region before building incident
chains. One word remains reserved for the task count. Above the
contact table's lane limit, fall back to the ordinary scan.
The smaller table changes the hash prefix from 11 bits to 10.
The same two-word corner key and original 32-bit link check remain.

`profile::fusion::arena_cost`, strict Metal, bunny and teapot,
256 lanes. Median wall milliseconds of 16 measured calls per column
in two rotating orders. All variants share one classification across
four selections. Workgroup sizes below include headers and handoffs.
Naga specializes the linked entry point at 64, 128 and 256 lanes
and checks the bytes of every live workgroup variable, rounded
individually to 16. These counts exclude private variables and
compiler spills. This test cannot measure register allocation.

| Atomic storage | Workgroup bytes | Fast one | Fast four | Verified one | Verified four |
|---|---:|---:|---:|---:|---:|
| Static, subgroups | 13,664 | 13.19 | 14.28 | 20.25 | 21.14 |
| Shared 2,048 words, subgroups | 9,600 | 13.30 | 14.14 | 20.24 | 21.11 |
| Shared 1,024 words, subgroups | 5,504 | 13.54 | 14.65 | 20.42 | 21.26 |
| Shared 1,024 words, portable | 5,456 | 13.80 | 14.43 | 20.46 | 21.48 |

The smaller footprint leaves more memory for a composing shader.
Keep both sizes optional. These timings show no clear latency win.

On a repeat the subgroup Fast one-operation medians were 13.00
(12.79–14.06), 13.19 (12.97–14.09) and 13.68 (13.13–14.67) ms
respectively. The 2,047 heads occupied 1,054 buckets and required
99,230 visits of which 29,412 had another key. The 1,023 heads
occupied 798 buckets for 133,694 visits and 63,876 mismatched keys.
Both peak chain lengths were 50. Each owner visits every entry in
each corner bucket. Sum the squared bucket sizes on the CPU and
subtract the squared star sizes to count collisions. Both Fast
reports had exactly the directed incident count, so neither replayed
the reference scan.

`arena_batches` matched live records and refusals across all 134
placements and the 32-box batch in both modes and layouts. The two
rotated passes over 17 wide batches averaged 411 and 421 ms for the
two shared sizes in Fast and 1,241 and 1,255 ms in Verified. Matched
staged runs averaged 402–403 and 1,151–1,152 ms. For the wide boxes
the median over 12 repetitions was 4.79 and 4.68 ms in Fast and
11.11 and 10.96 ms in Verified. Keep the staged Rust path as default.

`arena_limits` calls the fused operation twice in one dispatch while
holding seven atomic and five ordinary words, with garbage in the
remaining atomic storage. Compare with the unmodified shader and
verify both prefixes and the reported shortages when either arena
is one word short. Refusals publish zero counts.

## Keep two incident heads per atomic word

[CGAL](boolean_corefinement_study.md) follows incident halfedges.
[Manifold](boolean_manifold_study.md) uses small integer handles
to follow paired edges. [Trueform](boolean_trueform_study.md)
connects edge paths through a contiguous index. Here only the head
needs a new handle. Leave the rest of the chain at full width.

`bench_packed_heads` uses `compact_link_heads` and pairs 2,046 heads
in 1,023 words. Word 1,023 remains a full-width task counter.
A half contains the dense fragment ordinal shifted left two bits
and a corner number 0–2. The last real handle is 0xfffe. The empty
value is 0xffff. Expand ordinals with the existing spare-row mapping.
Above 16,384 fragments use 1,023 full-width heads. No change to the
contact sweep, tail storage or caller allocation.

The update preserves the other half of the atomic word. Weak
compare-exchange has a finite attempt budget, one per workgroup lane
at supported widths. Exhaustion by any lane triggers a full scan
even if only one write failed. There is no scheduling fairness
assumption. In `packed_limits` give every insertion a zero budget
in one run and give just the third corner of the first ordinal
a zero budget in another. Compare the scan witness, counts and live links in both.
`packed_boundaries` walks every chain for 16,383, 16,384 and 16,385
inserts. `packed_offsets` uses a caller-held prefix.

On the bunny and teapot the two larger bucket counts gave identical
work totals of 99,230 visits and 29,412 false hits. All 41 Fast calls
per variant including warmups had 49,782 directed checks on 3,042
pieces. No replay. The first trial with a 32-attempt ceiling took
13.45/14.11 ms Fast and 20.36/21.23 Verified for one/four selections.

Final `packed_cost` medians in ms, 256 lanes, two rotating blocks
of eight measured calls per column. Subtraction ranges in parentheses.

| Heads | Fast one | Fast four | Verified one | Verified four |
|---|---:|---:|---:|---:|
| 2,047 | 13.28 (12.85–13.88) | 14.18 | 20.28 (19.99–21.70) | 21.23 |
| 1,023 | 13.63 (13.32–14.16) | 14.61 | 20.37 (20.20–22.66) | 21.41 |
| 2,046 packed | 13.41 (12.93–14.44) | 14.32 | 20.51 (19.99–22.31) | 21.22 |

`packed_batches` matched staged records on all 134 placements and
32 boxes in both layouts and modes. Two passes over wide batches
averaged 417 ms Fast and 1,256 ms Verified, versus 403 and 1,162
staged. Wide boxes took 4.73 and 11.07 ms versus 3.54 and 8.62.
Keep packing experimental. The smaller table saved the same memory
and packing did not consistently improve both verification modes.

## Reserve crossing checks by subgroup

In the [CGAL](boolean_corefinement_study.md) intersection builder the
pair of faces identifies the work. [Manifold](boolean_manifold_study.md)
counts and scans face contributions before filling output edges and
[Trueform](boolean_trueform_study.md) separates offsets from parallel
emission. For the seam proof queue in `pair_edge`, ownership stays
with the directed edge. Only the ticket allocation can change order.

The experimental `bench_group_requests` schedule gathers up to two
requests per fragment in two private four-word records. Each lane
enters a uniform loop including the padded final round. Synchronize
after the incident walks. Take a ballot for each request position.
Only complete 32-lane groups use the low mask word. The first active
invocation reserves the combined count, as in Nibe's allocation
collective. Each participant counts earlier set bits. Place the
second set after the first. Individual requests beyond two per
fragment use ordinary atomic adds. Other subgroup widths keep
individual reservations throughout.

Recheck participation on every round before authorizing a store.
Broadcast a one-based reservation after a second barrier. A zero
broadcast cannot authorize any staged write. Every request outside
the queue's capacity receives the same inline order check as before.
Compare the workgroup sum of issued requests with the ticket counter
and reduce all lane failures before draining the queue. Dropped
reservations may leave holes even when the totals agree. A missing
lane, counter mismatch or bad crossing invalidates the entire pass
and invokes reference recovery. This affects temporary work order
only. Deterministic failure witnesses come from the original scan.

The first prototype sampled the active set once before the loop.
On the measured device it issued 892 requests using 123 atomic
reservations instead of 892. Zero and single-entry queues preserved
these counts. The timings for that prototype excluded the additional
participation and ticket checks. Only the guarded version is retained.

In the guarded run the counts held, including with packed heads and with
crossing seeds. Mixing individual requests and ballots took 533 reservations.
Forced rejection and a lost broadcast each reproduced the complete reference
report, including 75,772 checks after box filtering. Corruption tests
preserved the first witness in both layouts.

| Fused, 256 lanes, median ms | Fast one | Fast four | Verified one | Verified four |
|---|---:|---:|---:|---:|
| Portable | 13.41 | 14.04 | 20.28 | 21.32 |
| Nibe subgroups | 13.10 | 14.08 | 20.22 | 21.17 |
| Add request ballots | 13.63 | 14.77 | 22.27 | 23.24 |
| Ballots with packed, shared heads | 13.95 | 14.50 | 20.98 | 21.89 |

Two blocks of eight timed samples per entry. Both guarded variants matched
staged results on the 134 placements in both layouts and the 32-box batch
in both verification modes. With ballots alone, the summed two-run mean
over 17 compact batches was 352 ms fused vs 342 ms staged in Fast, and
1,021 vs 903 ms in Verified. The corresponding wide totals were 420 vs
402 and 1,341 vs 1,164 ms. Reducing atomic traffic this way costs more
than it saves on this device. Keep individual reservations by default.

## One repair index per subgroup

Manifold's clipped neighbors, CGAL's local edge flips and Trueform's
queued cavity updates suggest keeping a small amount of mutable
incidence next to the triangles. Here we isolate its placement and
encoding from geometry and diagonal choice.

`profile::chords::repair_owners` captures the actual directed
requests and accepted flips after the path walk. The 187 affected
faces must match the production split. Twelve repair traces contain
1,006 queries and 224 flips. Face 571 contributes 202 queries and
46 flips. A CPU walk reconstructs each answer from current triangle
incidence, checks both orientations and the complete pair of mask
words, and compares the final triangles with production up to cyclic
rotation and order. Every measured pass writes every directed result and
triangle into poisoned output. An untimed audit also checks all pair and
final vertex masks. Unused output must stay poisoned.

One private control assigns one face per invocation. In the subgroup
variants each of 32 lanes owns either a row of 32 directed records
or two membership words, plus two triangle slots. Lanes fetch the
two endpoint rows or masks by shuffle, or publish masks in ordinary
workgroup scratch with barriers before and after publishing. Each
flip is broadcast before the next query. Rank comes from a subgroup scan.
The harness requires eight 32-lane subgroups. Padded subgroups stay
in the loop and never access a missing slot. Longest traces go first.
One, three and eight slots take 12, four and two rounds respectively
for all faces. Including padding and inactive subgroups, they execute
8,048, 3,216 and 2,032 subgroup query iterations for 1,006 live queries.
No reservations, retries or exact signs are needed during replay.

The logical shared index per face is 4,096 bytes for full rows or
256 bytes for masks. The latter use 64 ordinary scratch words per
slot in the scratch variant. Its configured arena sizes are 256, 256
and 512 words including the 256-word minimum. With only 511 words for
eight slots the entire output remains poisoned. No compiler allocation,
spill or occupancy counters are available through the timing harness.

The initial prototype derived the diagnostic masks in every timed trial
and published all scratch words before each query. GPU timestamp medians
in ms follow. Each cell shows two independent runs, each with 16
measurements after warmup in rotating and reversed orders.
Absolute times varied substantially. Compare layouts within a column
and run.

| Incidence | Face 571 | All 12 repairs |
|---|---:|---:|
| Private table | 1.275 / 0.513 | 0.842 / 0.472 |
| Private masks | 0.734 / 0.232 | 0.620 / 0.302 |
| Shared table, one slot | 0.579 / 0.184 | 1.730 / 0.882 |
| Shared table, three | 0.578 / 0.184 | 0.759 / 0.361 |
| Shared table, eight | 0.578 / 0.184 | 0.471 / 0.236 |
| Mask shuffle, one | 0.650 / 0.203 | 2.007 / 0.986 |
| Mask shuffle, three | 0.648 / 0.203 | 0.797 / 0.405 |
| Mask shuffle, eight | 0.650 / 0.203 | 0.518 / 0.261 |
| Mask scratch, one | 0.701 / 0.220 | 2.475 / 1.056 |
| Mask scratch, three | 0.701 / 0.221 | 0.865 / 0.440 |
| Mask scratch, eight | 0.705 / 0.222 | 0.574 / 0.293 |

The full shared table with eight slots led both runs. The final
diagnostic mask costs an extra 32 entries per vertex for tables,
so private and shared table controls include a serial or distributed
scan respectively. This cost favored sharing. Remove mask conversion from
the timed path, retaining it in the audit. For scratch, precompute a
uniform publication schedule from the frozen decisions. Publish before
the first query and whenever any slot has a new mask to read. One bit
per query controls the barriers for all eight groups. A barrier and
uniform load synchronize the schedule every 32 queries. This gives scratch
the benefit of knowing the flips in advance, unavailable in a live walk.

| Revised replay | Face 571 | All 12 repairs |
|---|---:|---:|
| Private table | 0.411 / 0.422 | 0.268 / 0.166 |
| Private masks | 0.695 / 0.695 | 0.473 / 0.328 |
| Shared table, one | 0.553 / 0.553 | 1.322 / 0.811 |
| Shared table, three | 0.554 / 0.554 | 0.546 / 0.432 |
| Shared table, eight | 0.554 / 0.553 | 0.363 / 0.254 |
| Mask shuffle, one | 0.637 / 0.636 | 1.630 / 1.133 |
| Mask shuffle, three | 0.636 / 0.636 | 0.654 / 0.520 |
| Mask shuffle, eight | 0.636 / 0.635 | 0.426 / 0.299 |
| Mask scratch, one | 0.653 / 0.653 | 1.676 / 1.306 |
| Mask scratch, three | 0.654 / 0.655 | 0.687 / 0.545 |
| Mask scratch, eight | 0.661 / 0.661 | 0.477 / 0.334 |

The private table led both revised runs in both workloads. Timings
include transcript writes and skip the geometric decision itself.
These isolated results do not establish a wall-time gain for a complete
Boolean. Keep production repair unchanged.

## Reuse endpoint conversions across both source faces

CGAL retains the constructed node independently of conversion to an
output coordinate. Manifold associates positions with crossing events.
Trueform emits created points from the same frame as the source points.
The fused experiment `bench_cache_rounding` rounds the two endpoints
of a segment when the candidate is constructed. An optional
`bench_cache_projection` also computes the two source projections.
Both use inactive vertex slots 3 and 4, disjoint from the direction
in slot 2. No wider cut, extra binding or workgroup allocation.
The patch holds one additional private word per possible corner.

Only the row installing the exact rational can supply that corner's
cached value. An earlier prototype updated the reference on every
matching key. Although two constructions may represent the same point,
their denominator sizes can differ. Preserve the first representation
even on a range refusal. A point installed by general collection keeps
the ordinary conversion. Original vertices, incidence, duplicate
checks, accepted status and weight normalization all use the original
rules. The existing storage barrier before splitting orders all reads.
Cache-enabled tests build and consume these cuts inside the same
dispatch. The cache has no meaning for a subsequent selection.

`profile::fusion::endpoint_batches` audits both variants separately
by recomputing consumed values at the point of use, including statuses
and bit patterns. A mismatch refuses the patch. The timed kernels omit
the extra computation. Both audit and timed variants matched the live records
and reports from the staged control on 134 placements per layout and
the 32-box batch, for Fast and Verified. This bit comparison is specific
to the strict Metal build and the inputs that reached these checks.
Neither variant depends on a floating point estimate to authorize a cut.

Summed mean ms for two passes over the 17 corpus batches per layout.
Each cell pairs the staged reference with the fused trial. The staged
runs use their own launch widths, so the table measures the full cost
difference including fusion.

| Mode | Rounding, compact | Rounding, wide | Both, compact | Both, wide |
|---|---:|---:|---:|---:|
| Fast | 343 / 345 | 406 / 414 | 344 / 352 | 404 / 416 |
| Verified | 907 / 977 | 1,149 / 1,259 | 910 / 980 | 1,151 / 1,259 |

Two runs of `profile::fusion::endpoint_cost`, median wall ms at 256
lanes with subgroups, 16 trials per entry per run.

| Fused | Fast one | Fast four | Verified one | Verified four |
|---|---:|---:|---:|---:|
| Per face | 13.00 / 13.24 | 14.26 / 14.25 | 20.43 / 20.45 | 21.43 / 21.32 |
| Round per segment | 12.96 / 13.10 | 13.82 / 14.06 | 20.25 / 20.32 | 21.07 / 21.14 |
| Also project | 12.92 / 13.16 | 14.20 / 14.32 | 20.26 / 20.32 | 21.27 / 21.26 |

`profile::fusion::early::endpoint_selection` with ear recovery measured
6.20 / 6.03 ms per subtraction, 5.95 / 5.99 with rounding and 6.02 /
6.04 with projection too. All four selections passed the seven checks,
independent contacts and distant membership tests. The 14 near-boundary
disagreements in 780 probes persisted. The projection variant included
one 54.4 ms intersection. Timings overlap. Keep both experiments off
by default. They leave the sparse retained format unchanged.

## Visit individual candidates within marked ranges

CGAL's per-face records, Manifold's ordered crossing lists and
Trueform's offset blocks suggest a tighter index after the broad
phase. Reuse the unused tail of the exact bitmap to refine the
candidate blocks for small pairs. See the [bank layout and order
argument](boolean_lookup.md#finer-rows-in-the-unused-bitmap-tail).
This requires no additional scratch and never relaxes the work limit.

On the original placement, replaying the marks from the actual cuts
predicts 10,321 candidate ID reads across the affected rows using
the coarse blocks. The extra masks reduce this to 1,058 including
446 nonempty matches. For face 571 the counts are 59, 27 and 26.
The 223 segments add 446 atomic ORs in the marker. Every retained
ID still requires a full comparison. The complete split and the
31-corner row were compared byte for byte. The isolated 256-lane GPU
split took 7.53 vs 7.16 ms in the first run. Face 571 alone took
4.16 vs 4.11, the rest 5.82 vs 5.46 and the empty control 0.187 vs
0.189 ms.

The boundary test includes 0, 1, 31–33, 63–65, 991–993 and
1,023–1,025 candidates, at 4,095, 4,096 and 4,097 faces. It puts
the earliest failing source face at the end of the candidate list
with other failures aliasing its coarse bucket and one aliasing its
fine bank too. It also exercises the original 16,384-face boundary,
empty records after unresolved ones and a partial last word. WESL
and Naga reject the incompatible band layout and missing packed split.

A second dense run gave 7.99 vs 7.44 ms for all rows, 4.25 vs
4.32 for face 571, 5.90 vs 5.62 for the rest and 0.186 vs 0.191
for the empty dispatch. The savings come mostly from the other
rows. The early one-operation experiment measured 6.14 vs 5.72
and 6.10 vs 5.91 ms for subtraction.

Fused wall medians on the bunny and teapot. Each cell shows two runs
with 16 samples per run, rotating order and reversing in the second
half. The first Fast run had substantial drift, including a 35.79 ms
four-operation outlier.

| Fused 256, ms | Fast one | Fast four | Verified one | Verified four |
|---|---:|---:|---:|---:|
| Portable ranges | 13.49 / 13.34 | 14.40 / 14.20 | 20.18 / 20.33 | 21.25 / 21.48 |
| Portable fine | 13.44 / 13.03 | 14.24 / 14.04 | 19.95 / 20.21 | 20.85 / 21.01 |
| Subgroup ranges | 13.63 / 13.38 | 14.55 / 14.10 | 20.22 / 20.19 | 21.19 / 21.29 |
| Subgroup fine | 13.30 / 12.86 | 14.18 / 13.86 | 19.87 / 20.17 | 20.74 / 20.99 |

The first staged comparison used eight measured trials per variant.
Fast subtraction took 12.91 ms (12.77–13.11) vs 12.56 (12.34–12.95)
and Verified 19.05 (18.59–19.64) vs 18.73 (18.43–19.27). GPU split
medians went from 7.70 to 7.36 and 7.72 to 7.42 ms respectively. Wide
box Fast took 2.14 vs 2.11 ms and compact 2.01 vs 2.09. Separated
operands took 2.67 vs 2.66. Across 17 batches at 128 split lanes,
mean total times with compact rows were 345 vs 341 ms Fast and
912 vs 909 Verified. Wide rows gave 415 vs 401 and 1,165 vs 1,152.
The 32-box batch was within 0.1 ms for every comparison.

The staged repeat measured 12.98 ms (12.75–14.22) vs 12.55
(12.35–12.93) in Fast and 19.15 (18.93–19.43) vs 18.69 (18.49–19.16)
in Verified. The isolated split medians were 7.75 vs 7.41 and 7.73
vs 7.37. The compact box change reversed on repeat, at 2.02 vs 1.95
in Fast and 2.09 vs 2.14 in Verified. Keep the fine index in the
deferred Rust pipelines and make it available to both WESL callers
as `fine_cut_ranges`. It uses the original workgroup allocation.
Direct face calls, compact-first retry and the general splitter
remain independent of this index.

In both layouts and modes the eligibility counter found 81 of 134
placements with nonzero candidates within the mask limits, plus all
32 boxes. Live rows and reports matched the coarse control. Caller
tests repeated the split in a single dispatch after filling scratch
with stale bits. Both arena sizes preserved the nonzero caller prefix.
Shortening either allocation by one word refused the result without
leaving live counts. The package matrix covers both feature settings.
The shader inventory initially missed the packed-head and repair-owner
test entries. Exporting both brought the Tint check to 166 flat
shaders and 25 function modules.

Over the second 17-batch comparison, Fast compact totals were
346 vs 343 ms and wide 419 vs 404. Verified gave 922 vs 918
and 1,176 vs 1,156. The 32-box batch had a small cost in this run.
Fast compact took 3.20 vs 3.22 ms and wide 3.40 vs 3.50.
Verified took 8.46 vs 8.52 and 8.71 vs 8.93.

The production rerun on the M1 Max used two blocks of 21 trials.
Each trial starts fresh from prepared operands on the original placement.

| Mode | Difference, ms | One pair, four outputs, ms | Four independent builds, ms |
|---|---:|---:|---:|
| Fast | 12.68 (12.26–30.84) | 14.15 (13.62–15.40) | 50.98 (49.80–55.77) |
| Verified | 18.94 (18.47–24.10) | 20.24 (19.67–21.13) | 75.61 (74.52–84.24) |

Subtraction block medians were 12.66 and 12.70 ms Fast, 19.13 and
18.76 Verified. All four outputs passed the mesh checks and independent
contact audit. For each mode, the 780 far probes agreed and 16 of
780 near-boundary probes disagreed as before. In the fused comparison
of dense vs sparse retention (16 measurements), Fast one / four cost
13.40 / 14.29 vs 13.32 / 14.22 ms. Verified cost 20.42 / 21.40
vs 20.39 / 21.21 ms. The primary reason to use sparse retention
remains the smaller footprint.

## Delay interior ranks during a single selection

CGAL orders the nodes of a source edge for successive splits.
Manifold orders events on partly retained edges and chooses ears
by a separate priority. Trueform's sparse arrangement keeps stream
order separate from the lookup of replacement faces. In our
transverse experiment, a cell boundary depends on the order along
the three source edges. The priority queue needs no global ranks.
Try sorting only the source corners and the extra boundary points.
Keep their relative 3D lexicographic order, including exact tie
breaks. The stored-position check already rejects coincident points.
Before any diagonal repair or retry, restore the full order from
the original records.

The audit independently rebuilds all three boundary walks from the
full order. The unaudited variant must also match, since the audit
itself leaves full ranks in the graph. Compare the live corners,
weights, indices, origins, per-piece labels, reports and counts
for every operation. Reuse the same storage across successive
operations. Force failure of all four attempts on face 571 and
check the refusal witness and zero output counts.

Two runs of `profile::fusion::early::boundary_selection` at
256 lanes with subgroups. Each run uses two blocks with the usual
reversal and 16 measured trials per operation, including fresh
allocation. Medians in milliseconds with ranges for A minus B.

| Sort and cache | A minus B | B minus A | Intersection | Union |
|---|---:|---:|---:|---:|
| Full order | 5.95 (5.88–6.15) / 6.13 (5.95–6.35) | 5.86 / 5.75 | 5.79 / 5.63 | 6.04 / 6.23 |
| Boundary | 5.64 (5.52–6.07) / 5.61 (5.54–6.34) | 5.59 / 5.52 | 5.49 / 5.38 | 5.68 / 5.68 |
| Boundary and cached rounding | 5.81 (5.45–6.09) / 5.58 (5.45–62.56) | 5.19 / 5.43 | 5.18 / 5.44 | 5.83 / 5.65 |
| Both with fine ranges | 5.33 (5.15–5.69) / 5.55 (5.23–5.77) | 5.14 / 5.20 | 5.15 / 5.12 | 5.43 / 5.52 |

In `boundary_batches`, all four variants including the two audits
matched the control. Among 536 operations per layout, compact
produced 304 meshes and 232 refusals. Wide produced 372 and 164.
All 128 box operations succeeded in each layout. These are comparisons
with the experimental one-shot control, whose coverage and validation
differ from Fast. The dense exhaustion test now checks the complete
inverse permutation before entering repair as well as the final refusal.

The untimed `boundary_repairs` comparison tags the successful attempt
in two bits above the original votes. Count only first repairs with
a demonstrably interior corner, using the three nonzero interpolation
weights. There were 324 such row selections in compact and 448 in
wide across the four operations. The successful attempt, triangles,
weights and side choices all matched the full sort. No tag is present
in the timed build.

## Store a single choice per original row

The CGAL intersection pass reserves space for local records.
Manifold sizes temporary crossing arrays for the work discovered
and Trueform separates output streams from their index maps.
Measure the memory for the single-operation variant independently
of reusable pairs. This experiment has already discarded unselected
children of a cut row. An untouched row has a single triangle.
In both cases one side label gives the same keep and reverse
decisions for all surviving children. Count the whole row and
expand the same local piece IDs only in the emitting pass.

Bind just one placeholder element apiece for unused links and dense
component IDs. Keep six atomic words per original face for parents
and votes and one word per face for its side. Slots remain disjoint.
The shader refuses if either live range is short. The returned
classification is consumed and cannot be used for another selection.
Keep the full per-piece representation for all reusable pairs.

On the bunny and teapot the pair buffers in bindings 6–12 shrink
from 8,333,496 to 4,842,844 bytes. This excludes the prepared
operands, jobs, argument buffers, selection and final output.
The first 16-sample run used the cached endpoints, fine ranges,
boundary order and 256 lanes with subgroups. Fresh subtraction
took 5.26 ms (5.11–5.70) with the per-piece layout, 5.09
(5.03–5.57) with one side but the old allocations, and 5.04
(4.91–5.58) with the smaller buffers. Reusing the large and small
allocations gave 5.03 and 4.88 ms. These warm runs still recompute
every cut, allocate new output buffers, submit and read the report.

In the follow-up store the piece count next to the side in bits
2–7. Both passes can then read a dense word instead of loading a
count from each wide face record. A private tag in the unused
round count identifies the operation and layout until selection.
Remove it and invalidate the status before returning. Exercise
the second selector in isolation with a synthetic report, an
incompatible layout, a different operation and a truncated side
buffer. During first construction, shorten each of the two live
ranges by one word, check the previous slot's result and ensure
the refused slot leaves the sentinel values intact.

In two initial comparisons with all seven variants, fresh per-piece
subtraction took 5.59 and 5.33 ms, a single label in the smaller
workspace took 5.42 and 5.21, and packing the count too took 5.28
and 5.01. For a better balance, vary both the starting point and
the stride across all seven variants. After two warmups, run all
42 combinations once per operation. These are millisecond medians
with ranges for subtraction. Deferred buffer release can still
affect the next measurement.

| Allocation and side storage | A minus B | B minus A | Intersection | Union |
|---|---:|---:|---:|---:|
| Fresh, per piece | 5.24 (5.09–7.59) | 5.08 | 4.85 | 5.32 |
| Fresh, one side, full allocation | 5.16 (5.01–7.49) | 4.89 | 4.74 | 5.27 |
| Fresh, one side, small | 4.99 (4.88–6.07) | 4.76 | 4.68 | 5.15 |
| Fresh, side and count, small | 5.00 (4.85–5.66) | 4.82 | 4.70 | 5.07 |
| Reuse, per piece | 4.96 (4.84–6.42) | 4.77 | 4.58 | 5.11 |
| Reuse, one side, small | 4.93 (4.74–5.75) | 4.66 | 4.51 | 4.93 |
| Reuse, side and count, small | 4.90 (4.75–7.16) | 4.75 | 4.56 | 5.05 |

In `profile::fusion::early::row_side_batches`, all live output,
attributes, expanded labels and reports matched on 134 placements
and 32 boxes in both layouts, including refusals. The guard test
`row_side_limits` also rejects the untouched consumed report.
Use the smaller buffers with one side for single-selection experiments.
The count optimization did not give a consistent gain. Keep the
production selectors and reusable-pair formats unchanged.

## Try quality-ranked ears on a complete pair

CGAL builds a constrained triangulation for each intersected face.
Manifold tries a local choice of diagonal and then ranks ears.
Trueform retains a shared arrangement and repairs local constraints.
Test a full reusable subdivision with new interior diagonals,
independently of the earlier one-shot selection. Walk both sides
of every supported transverse path, even for one requested output.
Rank by the same projected quality estimate as in the early test.
An estimated score never certifies a turn.

A changed row can go straight to linking only if every stored
triangle has a usable frame and agrees with the source orientation.
Otherwise discard the tentative graph and pieces and run the ordinary
walk, repair and general arrangement as needed. Keep shared coplanar
cells on the original path. The Fast link checks, Verified contact
pass, propagation, membership queries, selection, interpolation and
indexing are unchanged.

On the M1 Max, `profile::fusion::complete::complete_cost` builds a
fresh 256-lane portable pair with fine candidate ranges and local
links. Time one subtraction or materialize all four outputs, including
blocking report readback. Use two runs, each with 16 measured samples
and the second block in reverse order. Medians in milliseconds with
subtraction ranges.

| Fused | A minus B | All four |
|---|---:|---:|
| Fast original | 12.61 (12.31–13.17) / 13.04 (12.66–13.41) | 13.60 / 13.93 |
| Fast ranked | 8.80 (8.54–9.08) / 9.05 (8.77–9.60) | 9.73 / 9.87 |
| Verified original | 19.85 (19.66–20.34) / 20.14 (19.72–20.57) | 20.83 / 20.97 |
| Verified ranked | 15.78 (15.61–16.04) / 15.91 (15.56–16.25) | 16.68 / 16.86 |

The bunny and teapot have 187 affected faces. In both modes 126
rows changed triangulation or local piece labeling. Their corner
keys, positions and interpolation weights stayed exact. The comparator
cancels only opposite, unmarked edges with identical side labels.
The directed boundaries, flags, output position sets and counts
matched. All four meshes passed all seven checks, independent
integer contact tests and 780 far probes. Near the boundary the
original missed 16 of 780 probes and the alternative missed 14.

The same checks on the directed boundaries and position sets ran
on all common successes in `complete_batches`. The 134 placements
gave 364 successful compact and 448 successful wide outputs on the
reference. Both modes kept all of them and lost no passing check.
The compact layout passed all seven checks on 251 outputs and
failed quality alone on 113. Wide passed all seven on 284. Its
new total of 452 successes includes 168 quality-only failures.
No solid check failed and no checks were unresolved. Each of the
32 additional box pairs passed all checks for all operations.

The four extra wide selections came from `teapot,roller,3,y`.
The reference reported a precision failure on row 1445. Both
alternatives passed the solid checks, independent contact audit
and 780 far probes. All four failed quality. Near misses were
10 for difference, 5 for intersection, 7 for union and 4 for
reverse difference out of 780 probes across all four. Preserve
this witness and refuse a change in the set of accepted cases
without another audit.

The timing table above includes an extra walk on structural
declines. Only a failed ear fill or a rejected stored triangle
can benefit from changing the order. In the final version, route
a structurally unsupported face directly to the general graph.
Clear the graph and tentative pieces before either fallback.
The rerun measured 12.77 vs 8.96 ms Fast and 20.15 vs 15.90
Verified for a fused subtraction. Four took 13.77 vs 9.74 and
21.11 vs 16.93 ms. On the target, 186 faces passed the ranked
walk and strict tests, including face 571. One face failed a
stored check and recovered on the original path.

Force rejection even after the last successful stored check.
The original and recovered live records matched in both modes
for the original placement, all four operations. On both layouts,
all 134 placements and 32 boxes matched the original staged
subtraction after forcing the fallback. With the new order enabled,
staged and fused matched each other as well. These checks include
links, labels, donor data, reports, output positions and indices.

Staged Rust runs with 16 measured samples per configuration.
The second run includes the structural shortcut. GPU columns
are split-pass medians. All entries are milliseconds.

| Staged | A minus B | Four outputs | GPU split |
|---|---:|---:|---:|
| Fast original | 12.84 (12.33–13.43) / 12.52 (12.19–12.94) | 14.23 / 14.04 | 7.70 / 7.35 |
| Fast ranked | 8.78 (8.34–9.16) / 8.60 (8.17–9.02) | 10.02 / 9.82 | 3.32 / 3.29 |
| Verified original | 19.39 (18.50–40.18) / 18.87 (18.41–20.16) | 20.53 / 20.32 | 7.60 / 7.42 |
| Verified ranked | 14.91 (14.34–21.68) / 14.59 (14.34–14.80) | 16.34 / 15.98 | 3.34 / 3.30 |

Single box subtraction on the repeat took 2.12 vs 1.97 in Fast
and 2.25 vs 2.13 in Verified. The first ranked Fast box run had
a 42 ms outlier. Separated inputs took 2.63 vs 2.59 and 5.53 vs
5.45. In each batch run use 128 lanes, two opposite-order timings
of each of 17 real batches and 20 timings for 32 boxes together.

| Staged | Mean 134-case total, original | Ranked | 32 boxes original | Ranked |
|---|---:|---:|---:|---:|
| Fast compact | 343 / 342 | 319 / 317 | 3.19 / 3.44 | 2.87 / 3.04 |
| Fast wide | 404 / 403 | 372 / 372 | 3.38 / 3.43 | 2.99 / 3.01 |
| Verified compact | 915 / 903 | 803 / 797 | 8.39 / 8.54 | 8.21 / 8.25 |
| Verified wide | 1,156 / 1,150 | 1,100 / 1,102 | 8.82 / 8.48 | 8.79 / 8.35 |

The new diagonals can affect the cost of independent contacts.
The Verified compact contact total alone dropped from 593 to
505 ms on the repeat while the 32-box compact median increased
from 5.20 to 5.36. There is no additional binding or allocation.
The first uncached fused Fast compile took 5.61 vs 7.67 seconds.
Do not include pipeline compilation in these warm comparisons.

A separate failure-injection run bypassed the walk on all
88 five-corner rows and failed the ear fill on face 571.
Of the remaining rows one failed the strict stored check and 97
were forced to retry at the end. Both modes reproduced all live
records from the original algorithm, including the four selections.

## Make ranked diagonals the default

Choose `BooleanOptions.triangulation` once for a reusable pair.
In WESL enable `ranked_ears` together with `path_split` and
`deferred_quality`. The shipped Rust pipelines also use
`packed_split` and `fine_cut_ranges`. Subsequent builds also use
[`boundary_order`](#order-points-on-individual-source-edges). Keep
`BooleanTriangulation::Lexicographic` for repeatable comparisons
with older builds. The lower-level strict and selection refinement
entry points retain that order. Historical starting-point controls
pin it explicitly. The [measured policy](mesh_booleans.md) keeps
verification and tolerance separate from diagonal choice.

Alternating the two public options on one device, runtime and set
of prepared operands gave the following medians over 16 samples.
Compare `profile::fusion::complete::stage_cost` and
`profile::fusion::sparse::archive_first` for the same placement.
The WESL shaders construct the pair and first result together, then
reuse that pair for subsequent selections.

| Placement and scheduling | Fast one / four | Verified one / four |
|---|---:|---:|
| Staged, lexicographic | 12.52 / 13.87 | 18.76 / 20.07 |
| Staged, ranked | 8.49 / 9.82 | 14.68 / 16.01 |
| Fused, ranked | 8.87 / 9.83 | 15.70 / 16.66 |
| Fused with sparse retention, ranked | 9.09 / 10.09 | 16.15 / 16.95 |

The Fast split fell from 7.35 to 3.29 GPU ms. On this run
search, cuts, link verification, classification, selection and
indexing cost 0.57, 0.50, 1.40, 1.15, 0.20 and 0.11 GPU ms.
The host and scheduling remainder was 1.24 ms. The corresponding
Verified contact pass took 7.44 ms. These are separate medians.

Across 17 staged batches covering 134 real placements, the mean
total for two opposite orders fell from 345 to 321 ms (Fast compact),
412 to 378 (Fast wide), 919 to 805 (Verified compact) and 1,149
to 1,102 (Verified wide). The sparse and dense Fast paths agreed on
91 compact and 113 wide successes, the remaining refusals and all
32 control boxes in each layout. See the previous section for the
extra wide result's quality warning.

For compact storage, `large_compact_pair` uses six overlapping
box pairs (144 active source faces) to exercise the wider singleton
launch. Both staged orders passed the output and region checks and
produced different active records. The fused result matched the
ranked staged result in both modes for all four operations. On the
mixed analytic jobs, changing diagonals changed two contact counts
(2,496 to 2,416 and 6,448 to 6,048) and two classification test
counts (62 to 58 and 87 to 81). The remaining report fields agreed.

## Classify unseeded shells in one-shot experiments

The original transverse experiment needs a vote from a cut on every
connected component. CGAL classifies patches without enough local
information using a side query. Manifold rejects points outside
the solid bounds before winding queries. Trueform seeds a domain
and propagates inclusion to its neighbors. Try one symbolic parity
probe per untouched component without votes. The highest original
face ID wins a deterministic atomic election after seeding ends.
Conflicting votes remain failures. Reuse the existing traversal over
the opposite prepared surface. No additional bindings are required.

Only `bench_unseeded` inside the experimental one-shot shader
enables these probes. Reject point or area contacts before probing.
On a mixed job, require a gap between **every** unseeded face box
and **every** parent of a cut face on both operands. Those parent
boxes enclose all their rounded children. The additional margin is
eight representable steps on each side. This is conservative and
makes no allowance for early welding, automatic movement or extra
cleanup. A separation failure calls for full subdivision. No general
embedding, output validation or equivalence guarantee follows.

With `bench_gap_labels`, zero contacts and a strict gap greater than
16 steps between the two BVH root boxes also allow skipping unions
and queries. At a smaller gap with zero cuts there are no moving
faces and both component probes still run. The bypass only applies
to classification. Discovery and subdivision remain in these timings.

Use `profile::fusion::early::component_guards` to test nested,
mixed and disconnected shells, cavities, stale inputs, touching,
very small gaps and capacity failures. The lane-local limits are
262,144 each for node visits, candidate tests and clearance scan
rows. A limit, ambiguous crossing or inconsistent component cancels
the whole job with zero published counts. Work limits can depend
on lane count. The private report records queries and triangle
tests. It does not distinguish budget exhaustion from ambiguity.
The caller gets no reusable classification.

Across 134 placements and four operations, compare to the original
lexicographic Fast results. The first version without clearance
restored 88 of 148 missing matches. With clearance, 40 survive.
An overlapping box does not establish that anything actually moved.
Prefer the conservative refusal here.

| Experimental one-shot | Compact | Wide |
|---|---:|---:|
| Both paths emitted | 320 | 384 |
| Only the complete Fast path emitted | 44 | 64 |
| Only the one-shot path emitted | 4 | 8 |
| Neither emitted | 168 | 80 |
| One-shot passed all seven checks | 214 | 242 |
| One-shot failed quality alone | 110 | 150 |

There were no unresolved checks, lost successes or lost diagnostic
flags on common outputs. All 32 box controls also passed in each
layout. The 40 gains each needed one probe. Independent integer
triangle tests and region audits found no far discrepancies over
7,756 samples, and 148 differences in the same number of near
samples. Audit the 12 one-shot outputs refused by the original
Fast control separately. They all failed quality, with no far and
84 near mismatches out of 2,364 samples in each band. They are
not a gain in usable coverage.

On the locked bunny and teapot the new checks run even though no
extra component needs seeding. Two 16-sample subtraction runs with
256 lanes, subgroups, fine cut ranges and cached rounding cost
5.70 and 5.75 ms without the probes and 5.95 and 5.81 with them.
This is a coverage experiment. Keep it out of the default pipeline.

## Score a four-corner remainder once per diagonal

Manifold treats quadrilaterals separately during face assembly.
CGAL triangulates individual constrained faces. Trueform keeps
flips local to eligible unconstrained edges. Here the last four
vertices in any ranked ring present two possible diagonals.
Score each pair of children once. Opposite tips have the same
minimum score. Cyclic rotation preserves the determinant and
the three squared lengths. All integer intermediates are bounded
by twice 32,767 squared. The floating division and tie rule stay
the same as in the four-tip scan.

With `bench_four_scores` give both tips the same priority and
keep the usual blocker tests. With `bench_four_finish` also try
the higher-ranked pair immediately, preferring the first tip
on a tie. Two strictly positive turns put the other vertex on
the opposite side of the proposed diagonal. If either test
fails, run the full blocker and tip scan. Never use approximate
scores alone to decide orientation or inclusion.

Use `profile::fusion::early::four_` to check both the one-shot and
complete-pair schedules. The audit recomputes all four priorities
using the original tip order. A discrepancy must escape the local
rebuild as a failure.

Sixteen measured trials per cell on the locked pair with wide rows.
The one-shot columns use 256 lanes with subgroups, cached rounding,
boundary ordering and fine cut ranges. The complete fused rows
use portable collectives, ranked ears and the same fine ranges.
All entries are milliseconds.

| Schedule | Full tip scan | Paired scores | Also finish directly |
|---|---:|---:|---:|
| Experimental one-shot A minus B | 5.51 (5.30–6.30) | 5.65 (5.18–6.11) | 5.47 (5.24–5.87) |
| Fused Fast one | 8.89 (8.60–9.74) | 8.80 (8.64–9.65) | 8.88 (8.65–9.28) |
| Fused Fast four | 9.86 | 9.81 | 9.80 |
| Fused Verified one | 15.81 (15.55–17.77) | 15.73 (15.38–16.11) | 15.93 (15.68–16.38) |
| Fused Verified four | 16.69 | 16.68 | 16.87 |

In the first block, pairing scores took 8.89 ms vs 8.89 for Fast,
and 15.86 vs 15.81 for Verified. Leave these variants diagnostic.
The measured advantage is too small to distinguish from variation.

The two audited one-shot variants and the unaudited direct finish
matched all 304 compact and 372 wide results and the other 232 and
164 refusals respectively. The 128 small-box selections per layout
matched as well. The complete comparison checked each fused audit
against the staged ranked path on all 134 placements and 32 boxes
in both layouts and verification modes.

A separate test uses a square and a concave notch with all four
corners in one production preview cell. The priorities tie but the
notch blocks the first diagonal. Two other quadrilaterals use
distinct cells and prefer opposite diagonals. Both windings agreed
with the original full scan in all eight cases.

Injecting an impossible score of 2 produced diagnostic reason 7
in both selection schedules. That error took precedence over a
simultaneous ordinary split failure and both output counts stayed
zero. As usual the diagnostic requires sufficient workgroup scratch.

## Order points on individual source edges

CGAL sorts split nodes along each original halfedge. Manifold
orders crossings on partly retained edges. Trueform propagates
edge-local split orders around face rings. For a reusable ranked
pair, try the [delayed ordering](#delay-interior-ranks-during-a-single-selection)
previously measured on one selection. Also compare three bitmasks
of points, one per source edge. An edge with one new point needs
two assignments and no comparison. An edge with more points sorts
only its two endpoints and its own points. The lexicographic
comparator and orientation of the walk stay unchanged.

A complete path can skip
all the interior ranks when every child passes strict checks.
The general arrangement, the lexicographic retry and stored-position
repairs all require full ranks. The audit independently rebuilds
the forward links from a complete sort. Compare the unaudited
kernel separately because the audit fills in all missing ranks.

In `profile::fusion::complete::edge_ranking` run 16 warm trials
per column at 256 lanes. Rotate the order, reverse for the second
block, allocate a fresh wide pair and read back the reports. All
four indexed outputs matched the original ranked implementation.
Medians and subtraction ranges in ms on the bunny and teapot.

| Points ordered | Fast one | Four | Verified one | Four |
|---|---:|---:|---:|---:|
| Complete sort | 8.75 (8.60–8.93) | 9.68 | 15.78 (15.55–34.99) | 16.70 |
| Boundary together | 8.46 (8.26–8.70) | 9.40 | 15.44 (15.18–15.82) | 16.40 |
| Three edge lists | 8.65 (8.44–8.98) | 9.59 | 15.49 (15.25–15.87) | 16.46 |
| Lists and cached rounding | 8.60 (8.40–8.97) | 9.53 | 15.40 (15.11–39.41) | 16.30 |

Both Fast blocks favored the single boundary sort over the
complete sort (8.47 vs 8.76 and 8.45 vs 8.73). Verified gained
in both blocks too. Keep the extra branching of per-edge lists
and the storage traffic of cached rounding experimental.

A repeat gave 8.97, 8.70, 8.59 and 8.58 ms Fast and 15.86,
15.77, 15.59 and 15.42 ms Verified in the same order. Four
operations took 10.01, 9.59, 9.69 and 9.50 ms Fast and 16.71,
16.57, 16.58 and 16.51 Verified. The per-edge lists traded places
with the unified sort, but the latter improved on the full sort
in every block.

`edge_pairs` and `edge_boundary` matched the staged ranked
implementation on all 134 placements and 32 box pairs in both
layouts and modes. Cover all four combinations of the audit
and cached rounding with edge lists. Cover the unified boundary
order with and without the audit. Each comparison includes link
and label records, reports, indexed difference and refusals.
The first one-shot comparison at 256 lanes with Nibe subgroups
and cached rounding took 5.26 ms vs 5.39 ms with edge lists.
Reverse difference, intersection and union took 5.20 vs 5.26,
5.17 vs 5.23 and 5.31 vs 5.45 ms respectively.

The one-shot selectors matched their own all-point reference for
all four operations. The compact layout emitted 304 results and
declined 232. Wide emitted 372 and declined 164. Both layouts also
accepted all 128 box operations. These tests include combining
the successor audit with the rounding cache.

A deliberate boundary self-link returned reason 7 ahead of a
simultaneous ordinary split error. The original one-shot retry
would have collapsed any discrepancy into an ordinary refusal.
Run the audit check again after that rebuild. Inject the self-link
only during the retry in a separate run. Both selectors reported
the discrepancy with zero output counts.

The first staged microbenchmark stopped in its masked control.
That control uses Fast with an expired epoch, but its usual third
column had a fixed Verified kernel. Keep the setup refusal and
choose a Fast column explicitly. Put Fast in the third slot too,
so the two Fast variants run the additional damaged-link checks.

At fixed 128-lane width, `profile::boundary_batches` measured
the totals below in ms over 134 placements. Each number averages
the two orders of each of 17 batches. Each box timing is the
median for a separate 32-job batch over 20 repetitions. Check
the complete active data before timing and terminal reports in
each timed sample.

| Order | Full sort, two runs | Boundary, two runs | Boxes, full | Boxes, boundary |
|---|---:|---:|---:|---:|
| Fast compact | 335 / 345 | 312 / 321 | 2.83 / 3.64 | 2.85 / 3.55 |
| Fast wide | 374 / 377 | 368 / 373 | 3.08 / 3.06 | 3.03 / 2.98 |
| Verified compact | 816 / 818 | 789 / 793 | 8.01 / 8.14 | 8.01 / 8.11 |
| Verified wide | 1,093 / 1,122 | 1,089 / 1,112 | 8.34 / 9.08 | 8.33 / 9.02 |

The corrected `profile::boundary_cost` comparison ran twice at
256 lanes with eight observations per column per run. All live
words matched on all four outputs, as did the reports in the
damaged-link tests. The wide forced-retry error test also passed.

| Staged, bunny and teapot | Wall median, two runs | Wall range, repeat | GPU split, two runs |
|---|---:|---:|---:|
| Fast, full | 8.38 / 8.39 | 8.20–8.82 | 3.25 / 3.29 |
| Fast, boundary | 8.26 / 8.25 | 7.94–8.52 | 3.03 / 2.99 |
| Verified, full | 14.57 / 14.53 | 14.19–15.03 | 3.24 / 3.30 |
| Verified, boundary | 14.45 / 14.45 | 14.04–15.14 | 3.02 / 3.01 |

The small controls were noisy. Fast on compact boxes went from
3.30 to 3.52 ms on the first run and 2.16 to 2.01 on the repeat.
Separated Fast changed from 2.60 to 2.70 then 2.71 to 2.61.
The split in the separated case stayed within 0.01 ms throughout.
Use the simpler unified boundary order for ranked triangulation.
It adds no caller storage and keeps the original fallbacks.

## Ship boundary ranks on the first walk

Enable `boundary_order` for both Rust ranked variants and the
[fused and retained examples](boolean_dispatch.md). As in the
CGAL halfedge, Manifold crossing and Trueform edge-order studies,
a point only enters a boundary chain on its own edge. Sort the
union of those chains once per face, then scan it in the direction
of each original edge. No change to the ABI, storage or geometry.
General arrangements and recovery still build the full order.

In `stage_batches`, Fast went from 346 ms for the original
lexicographic order to 319 ms for the public ranked order in
compact storage. Wide changed from 413 to 375 ms. Verified went
from 943 to 828 ms compact and 1,163 to 1,109 ms wide. Each is
the sum of the means for two orders of the 17 batches. The
independent checks on all four outputs gave the same totals as
[the earlier complete pair](#try-quality-ranked-ears-on-a-complete-pair).
Forced refusals after filling all 53 children of face 571 still
reproduced all four original results. The 144-row compact singleton
and the 32 box pairs also matched.

`archive_first`, 16 samples, wide, 256 lanes, milliseconds.
The archive stores only the replacement rows for later selections.
The dense pair retains all rows and their side labels.

| Fused | Fast one | Four | Verified one | Four |
|---|---:|---:|---:|---:|
| Dense | 8.39 (8.26–8.66) | 9.34 | 15.44 (15.17–46.51) | 16.34 |
| Archive | 8.74 (8.55–9.16) | 9.62 | 15.73 (15.53–29.84) | 16.59 |

For the [42-sample public measurements](#prepared-boolean-results),
the two Fast subtraction blocks took 8.34 and 8.21 ms. Verified
took 14.32 and 14.37 ms. With all points ranked, the preceding
public build took 8.47 and 14.55 ms overall, and 9.96 and 15.91
for all four. The fixed-kernel comparisons above isolate the sort.
Run-to-run differences include changes in scheduling and clock speed.
For instance, a separate 16-trial `stage_cost` comparison during
the same test suite gave 8.73 vs 13.62 ms Fast and 15.11 vs 20.09 ms
Verified for ranked vs lexicographic diagonals.

A second 42-sample run gave 8.32 ms Fast (7.81–8.95) and 14.40 ms
Verified (14.03–15.46), or 9.58 and 15.74 ms for the four selections.
Four independent calls took 32.77 and 57.64 ms. In the accompanying
eight-trial `boundary_cost` run, GPU splitting dropped from 3.58 to
3.10 ms Fast and from 3.42 to 3.16 ms Verified. The quadrilateral
audit and forced tie cases also passed with boundary ordering enabled.

## Share strict edge tests between the two directions

CGAL separates proper edge–face hits from incidences. Manifold
reuses crossing data and Trueform keeps exact side evidence with
crossings. For our integer construction, `bench_keep_planes`
retains three signed volumes per direction from the rejection test
and uses them again for the homogeneous endpoints. For a strictly
straddling pair `bench_cross_table` also reduces twelve edge-pair
tests to four. Incidences and coplanar overlays still use the full
feature tests. Endpoint insertion and normalization are unchanged.

Consider an oriented edge of A crossing the plane of B. Its three
determinants against the oriented edges of B sum to the destination
plane value minus the source value. Dividing each determinant by that
sum gives the weight opposite the corresponding edge of B. A positive
weight therefore has the sign of the destination plane value. A zero
removes its bit from the feature mask. Interchanging the two directed
edges is an even permutation, so each sign serves both directions.

Of B's three edges, only two cross A's plane. The vertex opposite
the third lies alone on one side. Its weight must be strictly positive
if the other two weights are nonnegative. Otherwise the signed plane
values could not sum to zero with weights summing to one. This proves
that testing the two crossing edges suffices, including edge ties.

The staged `plane_cost` control uses lexicographic splitting at
256 lanes. Median GPU cut times over 12 measurements were 0.514,
0.490 and 0.473 ms Fast, and 0.509, 0.490 and 0.473 ms Verified,
in order of original, retained volumes and shared signs. Fast wall
times were 13.08, 12.85 and 12.91 ms. With 256 lanes for cuts and
128 for splitting, `plane_batches` matched the live records on all 134 placements and 32 box pairs.
The sums of the 17 mean batch times for two orders were 349, 343
and 340 ms compact and 425, 412 and 410 ms wide.

On the ranked fused path `plane_pairs` took 8.92, 8.97 and 8.83 ms
Fast and 15.52, 15.51 and 15.32 ms Verified. A repeat with 16 more
measurements gave 8.92, 8.78 and 8.76 ms Fast and 15.69, 15.68
and 15.80 ms Verified. Four selections on the repeat took 9.72,
9.89 and 9.63 ms Fast and 16.71, 16.64 and 16.62 ms Verified.
Keep the table experimental. The cut saving is small and the
Verified wall time did not consistently improve.

`crossing_table_words` compares the full 148 words per cut on
2,808 pairs. It also requires 720 pairs to pass with the general
incidence path disabled. The 216 large-coordinate cases must produce
segments, including 72 orientations of a tilted interval with both
endpoints on shared edges. The independent 2,088-case halfspace test
and the grid-limit test also passed.

## Keep pending siblings during candidate search

CGAL filters faces with boxes before running edge tests. Manifold
and Trueform both retain pending tree work on a stack. Try a private
stack of four or sixteen child and parent pairs in MopMesh. Visit the
left subtree before the right and charge one visit for entry and one
for each accepted child as in Nibe's cursor. Test every leaf again
against the actual source box. The prepared boxes include padding
for projection. A stack overflow, inconsistent parent, out-of-range
ID or budget limit replays only that lane with the original cursor
before publication. The existing second walk for over 64 hits is
unchanged. Each lane needs 32 or 128 additional private bytes.

`candidate_limits` matched all pair words and IDs for widths 64, 128
and 256 with a short candidate allocation, the minimum visit limit,
one visit fewer, forced overflow, and more than 64 hits on one lane.
`stacked_batches` matched the active outputs on all 134 placements and
32 box jobs in both layouts. With 256 search lanes and 128 split lanes the wide totals for two runs
were 369 and 375 ms with the cursor, 370 and 387 with four entries
and 368 and 376 with sixteen. A startup outlier on the first compact
batch in the cursor control makes the compact sums hard to compare.

Fused `stacked_pairs` matched all four indexed outputs and reports
in both modes. The 16-entry variant also matched when any successful
use of cursor recovery would have refused the job. With recovery
allowed, two 16-sample runs measured 8.59 and 8.58 ms Fast for the
cursor, 8.88 and 8.91 with four entries, 8.91 and 8.65 with sixteen.
On the repeat, four outputs took 9.48, 9.87 and 9.63 ms. Verified
one took 15.53, 15.78 and 15.60 ms, four 16.46, 16.66 and 16.49 ms.
The sixteen-entry runs included four-output outliers over 40 ms.

The separate `stacked_load` probe exposed a benchmark problem. The
staged `collective` option selects subdivision width only. At a nominal
width of 64 it recorded 102 lanes replaying. Use `search` for candidate
tests, assert the actual workgroup width in the GPU result, and repeat
`candidate_limits` at each width. Both tests passed. Here are the
numbers of lanes using cursor recovery for the 989 ordered candidates.

| Search lanes | Forced zero slots | Four | Sixteen |
|---|---:|---:|---:|
| 64 | 58 | 29 | 0 |
| 128 | 82 | 32 | 0 |
| 256 | 102 | 35 | 0 |

At 256 lanes, two 10-trial staged Fast comparisons measured GPU
search at 0.570 and 0.571 ms using the cursor, 0.646 and 0.665 with
four slots, 0.513 and 0.554 with sixteen. Wall medians were 8.12
and 7.99, 8.09 and 8.23, 8.06 and 8.13 ms respectively. Verified
took 14.19 and 14.10 with the cursor, 14.18 and 14.28 with sixteen.
Keep the production cursor. Even without overflow the complete fused
job lost time and the staged improvement failed to repeat.

### Choose exact 3D signs by local grid span

The `bench_narrow` trial keeps every coordinate, range check and cut
construction. It uses unsigned maxima minus minima per axis. For four
points with largest span below 2²⁰, each signed difference fits an i32
and each of the six triple products has magnitude less than 2⁶⁰.
Their absolute sum is less than 6 × 2⁶⁰ < 2⁶³. Widen the first multiply
and accumulate in signed I64. Otherwise use the original I128 predicate.
The `bench_narrow_pair` variant shares a conservative six-point box for
up to six plane signs. Other signs still use four points each.

The snap-radius experiments now use `bench_narrow_snap`. Between
the span experiment and this rename, `bench_narrow` also enabled
the narrower sign calculation in those builds. Earlier timings of
that combination cannot isolate the cost of changing the radius.

`local_spans` agreed with an independent Rust i128 determinant and guard
on 10,476 inputs including zeros, both sides of both thresholds and
translations near both signed limits. The 19- and 20-bit guards accepted
4,744 and 8,124 inputs. All 148 words on each of 2,088 triangle pairs
matched for both widths with and without sharing.

The untimed `span_trace` shader checks each narrow result against I128.
It verifies contiguous groups of 32 lanes on this adapter. Group each
call by subgroup, sweep iteration and sign site. A mixed group includes
both widths among the active lanes. These are route counts. The harness
cannot measure hardware branch serialization or predication.

| Bits | Check | Narrow cuts / 12,138 | Mixed plane sites / 186 | Narrow contacts / 105,556 | Mixed contact sites |
|---:|---|---:|---:|---:|---:|
| 19 | Per sign | 11,147 | 108 | 95,344 | 4,125 / 13,505 |
| 19 | Shared | 10,525 | 126 | 91,901 | 4,707 / 13,489 |
| 20 | Per sign | 12,138 | 0 | 105,520 | 27 / 13,495 |
| 20 | Shared | 12,138 | 0 | 105,482 | 41 / 13,509 |

Plane sites cover 5,934 signs on 989 candidates. Contact sites cover
all signs on 37,291 unordered jobs using ranked ears. The first trace
assertion used 37,886 from the other order. Correcting that count gave
zero sign mismatches and zero overflows. All five ray signs used I64.

Two rotated `span_cost` runs, 28 samples per cell, wide rows on the
bunny and teapot. Values in milliseconds are medians. The guard
controls keep I128 on both branches and use an even permutation to
keep the test live. They include the cost of that dispatch and any
compiler changes. No additional buffers are required for timing.

| Guard | Fast wall | Verified wall | Verified GPU cuts | Verified GPU verification |
|---|---:|---:|---:|---:|
| Always I128 | 8.20 / 8.18 | 14.53 / 14.35 | .510 / .515 | 7.49 / 7.47 |
| Per sign 19 | 8.23 / 8.16 | 14.85 / 14.70 | .545 / .540 | 7.89 / 7.84 |
| Shared 19 | 8.15 / 8.12 | 14.74 / 14.81 | .537 / .536 | 7.80 / 7.86 |
| Per sign 20 | 8.21 / 8.10 | 13.71 / 13.57 | .475 / .478 | 6.79 / 6.77 |
| Shared 20 | 8.16 / 8.11 | 13.64 / 13.45 | .473 / .478 | 6.70 / 6.69 |
| Per sign guard only | 8.26 / 8.15 | 14.79 / 14.71 | .539 / .537 | 7.89 / 7.81 |
| Shared guard only | 8.23 / 8.22 | 14.59 / 14.57 | .532 / .530 | 7.77 / 7.72 |

In the repeat, Verified ranged from 13.99 to 14.89 ms on I128 and
13.19 to 14.23 ms on shared 20. The Fast ranges overlapped at
7.90–8.61 and 7.86–9.12 ms. Guard-only wall outliers reached 36.66 ms.
The change in mixed groups helps explain the reversal at 20 bits.

Fused `span_pairs` matched four live indexed outputs and reports.
Two 16-sample runs measured Verified one at 15.62 / 15.57 ms with
I128, 14.99 / 14.82 per sign and 14.92 / 14.72 shared. Four took
16.54 / 16.44, 15.88 / 15.70 and 15.72 / 15.66. Fast one took
8.63 / 8.48, 8.53 / 8.53 and 8.60 / 8.51. Four took 9.66 / 9.50,
9.57 / 9.42 and 9.44 / 9.48. One Fast I128 four-output trial took
28.41 ms. Both variants used 20 bits.

Two `span_batches` runs matched active records and refusals across 134
placements plus 32 box jobs, both layouts and modes. Wide totals for
134 placements with 128 split lanes (mean of two passes per run) were
370 / 370 ms Fast with I128 and 373 / 370 shared 20. Verified took
1,098 / 1,096 and 1,083 / 1,081 ms. The repeat's 32 wide box jobs
took 8.30 vs 7.77 ms Verified. Separated operands took 5.66 vs 5.35 ms
Verified. A single pair of wide boxes took 2.21 vs 2.23 ms Verified.

The first compact batch had a startup outlier on the I128 control
in both runs. The first run also overlapped the end of an audit during
startup. The repeat had 57.5 vs 23.0 ms on that first Verified batch,
accounting for more than the total difference of 812 vs 797 ms.
In the last two compact batches the guard cost 2–4 ms per batch.
Treat wide Verified as the promotion candidate. Keep a full-width
control and check the production route separately.

### Time the ranked split on the dense row and its complement

`profile::ranked_stops` uses one compiled strict Metal shader, 256
lanes, the ranked order, boundary ranks and the production cut mask.
Bits 27–30 of the benchmark visit count select a stop. The high bit
still selects the complement. The normal corefinement interface never
sees these bits. The subset diagnostic always returns a resource
refusal with both piece totals zero, even when every row runs to
completion. Each stop checks unused rows against poison and checks
the count on bunny row 571 (31 corners, 53 triangles). Reading a
partial row is confined to this test.

These are cumulative GPU medians in milliseconds for the bunny and
teapot. Each run rotates all 36 combinations of stop and subset, with
eight samples in each direction after warmup. All rows share the
queue and the lane reductions. Rows removed from one subgroup can
overlap other subgroups. Differences between stops include the work
to expose the intermediate result and can be negative within noise.

| Through | All | Only 571 | Except 571 | Empty |
|---|---:|---:|---:|---:|
| Gather cuts | .571 | .445 | .529 | .174 |
| Materialize stored points | 1.070 | .884 | .895 | .174 |
| Projection and grid | 1.123 | .937 | .950 | .174 |
| Boundary successors | 1.241 | 1.025 | 1.097 | .174 |
| Trace rings | 1.304 | 1.061 | 1.155 | .175 |
| Clip ears and record triangles | 2.717 | 1.931 | 2.112 | .178 |
| Emit ordered pieces | 2.792 | 1.980 | 2.155 | .174 |
| Check first walk | 2.906 | 2.093 | 2.260 | .174 |
| Include retries | 2.980 | 2.107 | 2.355 | .175 |

The table is the second run. Its two direction medians on the whole
split were 2.991 and 2.973. The first run overlapped a host build and
varied more, at 3.095 and 3.612. It measured 3.286 overall, 2.422 for
571 and 2.591 for the other rows. Both runs put the largest increase
between tracing and completing the ears. Even without row 571 this
step adds around a millisecond. Parallelizing only this row leaves
the others on the critical path. The complete retry cost on the
second run is small. Separating scratch might still speed up the
first walk by reducing lane-local storage.

### Place the full sign and repair table in device storage

The ranked walk usually finishes before it needs a sign table.
The hypothesis was that a large private array might still affect
compiled code on the successful path. All variants retain the same
32-bit directed entries, order and arithmetic. The private control
and the alternatives use the same entry functions. Both general
arrangement and incident-triangle repair start by clearing the
entire selected table in the device variants. A successful first
walk never clears it.

`device_table_link` validates ten linked shaders and checks the
members and size of the graph type in Naga. The compact graph went
from 2,784 to 480 bytes, the wide graph from 4,736 to 640. There
is no remaining private table in that type. These sizes describe IR
data structures. The standalone Metal compiler toolchain was absent
and the wgpu timing interface exposed no register, spill, occupancy
or physical traffic counters. Neither the size change nor a timing
difference establishes a change in spills.

The new storage binding needs a limit of 21 for the preparation
entry point. At 256 lanes each pair reserves 589,824 bytes compact
or 1,048,576 wide. Contiguous placement keeps a lane's words
together. Striped placement puts consecutive lanes at the same
entry together. The borrowed alternative uses the existing neighbor
binding before verification. Stripes there preserve one writer for
each vector by interleaving groups of four words. The storage
barrier after split transfers ownership. A wide pair needs 1,111
neighbor rows. This fixture has 2,150 (2,029,600 bytes). Separate
scratch still works on smaller inputs and with one placeholder
neighbor in the experimental single-selection path.

`device_table_guards` forces the general arrangement on 12 affected
faces in each of two live, reversed box jobs after a stale job. In
both modes and layouts the separate table, prefilled with poison
and used twice, matched the private control. A buffer one word short
refused the last slot before writing it while preserving the other
two. Borrowing on this small pair refused both live slots and left
neighbor storage untouched. `device_table_early` used its one-row
placeholder and matched all four single selections with dedicated
storage. Subtraction medians over 16 samples were 5.01 ms private
and 5.05 for both device layouts. This is the limited single-choice
experiment without independent verification.

The untimed trace counts calls to table accessors before optimization.
On the ordinary ranked pair one face retried but the second walk
succeeded without any table access. Separated operands also left
every poisoned word untouched. Forcing repair of all 187 affected
faces initialized 765,952 bytes per pair. The shader requested 6,838
word reads and 198,573 word writes including initialization. These
are 27,352 and 794,292 logical bytes. Fresh allocations can also
incur implicit initialization costs. Timing includes setup, dispatch
and report readback. No scratch is allocated for later selections.

Forcing just the 31-corner retry caused a single table initialization,
404 reads and 1,551 writes. The full- and single-repair controls discard
the first walk on those faces, take the original order and force the
repair attempt. Compare placement **within** each stress case, since
forcing the choice of diagonals changes the geometry.

Three `device_table_pairs` runs matched live indexed results, cuts,
links, labels and reports. Wall medians in ms, 16 samples per entry,
rotating order and reversing it in the second block. A host rebuild
overlapped the end of the first run. The second run had no concurrent
build. Across runs individual Fast four-output outliers reached
30.65 ms and Verified four reached 38.06 ms.

| Table | Fast one | Fast four | Verified one | Verified four |
|---|---|---|---|---|
| Private | 8.56 / 8.59 / 8.56 | 9.55 / 9.59 / 9.49 | 15.42 / 15.41 / 15.54 | 16.41 / 16.37 / 16.28 |
| Separate | 8.44 / 8.38 / 8.57 | 9.33 / 9.36 / 9.49 | 15.47 / 15.49 / 15.38 | 16.49 / 16.28 / 16.35 |
| Striped | 8.37 / 8.48 / 8.44 | 9.47 / 9.55 / 9.30 | 15.64 / 15.33 / 15.33 | 16.43 / 16.27 / 16.39 |
| Borrowed | 8.48 / 8.47 / 8.44 | 9.50 / 9.43 / 9.46 | 15.48 / 15.36 / 15.28 | 16.43 / 16.26 / 16.28 |
| Borrowed striped | 8.55 / 8.47 / 8.55 | 9.44 / 9.48 / 9.31 | 15.61 / 15.38 / 15.35 | 16.42 / 16.23 / 16.26 |

Batch medians below are for **the entire batch** of independent jobs
using the same prepared operands with fresh pair and result storage.
Time includes a blocking read of reports, witnesses and counts. Use
16 samples at one job, six at each larger count, reversing the order.
The comparison also reads all live records outside the timer twice,
including reversed or refused slots in the separate guard test.
Zero uses separated operands. Single forces repair only at 571.
Normal and forced use all unmodified and all forced decisions
respectively. At 1,984 bytes per face × 2,150 faces, 31 pairs is
the limit of a 128 MiB binding. This is the largest measured batch.
It does not establish a hardware saturation limit.

| Mode | Case | Pairs | Private | Separate | Striped | Borrowed |
|---|---|---:|---:|---:|---:|---:|
| Fast | zero | 1 | 2.60 | 2.55 | 2.56 | 2.52 |
| Fast | zero | 8 | 6.81 | 7.00 | 6.84 | 6.87 |
| Fast | zero | 16 | 13.12 | 12.85 | 12.25 | 12.94 |
| Fast | normal | 1 | 8.55 | 8.55 | 8.52 | 8.52 |
| Fast | normal | 8 | 19.28 | 19.37 | 19.27 | 19.22 |
| Fast | normal | 16 | 22.44 | 22.31 | 22.66 | 22.23 |
| Fast | normal | 24 | 24.72 | 25.35 | 25.27 | 24.50 |
| Fast | normal | 31 | 27.74 | 28.16 | 28.05 | 27.42 |
| Fast | single | 1 | 11.81 | 11.70 | 11.83 | 12.07 |
| Fast | single | 8 | 26.00 | 25.92 | 26.66 | 26.70 |
| Fast | single | 16 | 28.90 | 28.92 | 29.07 | 29.14 |
| Fast | forced | 1 | 15.41 | 15.50 | 15.44 | 15.72 |
| Fast | forced | 8 | 33.64 | 33.71 | 33.07 | 34.16 |
| Fast | forced | 16 | 35.82 | 36.29 | 36.32 | 36.26 |
| Verified | zero | 1 | 5.81 | 5.85 | 5.77 | 5.74 |
| Verified | zero | 8 | 13.89 | 14.30 | 14.06 | 13.90 |
| Verified | zero | 16 | 16.95 | 17.77 | 17.28 | 16.80 |
| Verified | normal | 1 | 15.42 | 15.34 | 15.29 | 15.22 |
| Verified | normal | 8 | 34.25 | 34.55 | 34.51 | 34.29 |
| Verified | normal | 16 | 37.38 | 37.59 | 37.55 | 37.24 |
| Verified | normal | 24 | 40.63 | 41.13 | 41.26 | 40.57 |
| Verified | normal | 31 | 42.40 | 44.24 | 43.93 | 42.96 |
| Verified | single | 1 | 18.77 | 18.80 | 18.83 | 19.01 |
| Verified | single | 8 | 42.37 | 42.33 | 43.16 | 42.43 |
| Verified | single | 16 | 44.15 | 44.21 | 44.64 | 44.11 |
| Verified | forced | 1 | 21.94 | 22.07 | 22.04 | 22.34 |
| Verified | forced | 8 | 48.27 | 48.10 | 48.53 | 48.80 |
| Verified | forced | 16 | 51.09 | 51.52 | 51.70 | 52.14 |

The table uses the separate repeat without a concurrent build for
single and for 24 and 31 pairs. In the initial peak run 31 Fast jobs
took 27.76 ms private vs 27.27 borrowed and Verified 42.98 vs
42.18. The repeat ranged from 26.98 to 28.03 vs 26.84 to 28.66
in Fast, 42.04 to 42.95 vs 42.48 to 44.90 in Verified. The build
overlapped the first single-repair comparison, where Fast wall
ranges spanned 11.57 to 24.95 ms. On the repeated early selection
the private and two separate layouts took 5.11, 5.06 and 5.05 ms.

Keep private placement. There was no clear overall benefit to the
extra 1 MiB per pair. Borrowing avoided another binding but only
slightly improved larger Fast batches, with mixed Verified results.
The same experiment also passed the stale, repeated and undersized
checks after adding the single-repair control. Development failures
were a reserved identifier, misplaced WESL imports and Rust lint
errors. After correction all 57 focused regressions, 299 Niffer
tests, 50 library tests and seven shader package tests passed. Tint
accepted 169 runtime and example shaders and 25 function exports.

## Use the local span guard for wide contact verification

CGAL separates fast sign decisions from exact fallback. Manifold
uses local orientation tests during crossing construction. Trueform
filters exact decisions during arrangement. In MopMesh the fast sign
is itself exact on the admitted grid. The only production change
here is in the wide Verified sweep. Leave candidate intersections,
Fast and compact unchanged. The [span proof](triangle_contact.md#choose-the-accumulator-width)
uses no new storage or rounding. Enable `local_contact_signs` to
match this choice in a caller's WESL shader.

Compare to all-I128 contact signs with the ranked splitter, boundary
order and fine cut ranges held fixed. `contact_width_batches` uses
128 split lanes and two orders for each real batch. It checks the
live records including reports, link words, labels, attributes,
indexed output and refusals. All 134 placements and 32 boxes matched
in both layouts. Mean totals for the 17 wide batches went from
1,093 to 1,080 ms. The median of 20 samples on 32 wide boxes went
from 8.38 to 8.01 ms. The experimental compact comparison took
820 vs 798 ms and 8.25 vs 7.81 ms. Previous compact results
depended on the first batch, so leave that policy in place.

The complete caller-owned shader (`contact_width_pairs`, 256 lanes,
16 samples per cell) took 15.41 vs 14.86 ms Verified for one result
and 16.46 vs 15.75 ms for all four. Fast controls gave 8.53 vs
8.50 ms and 9.38 vs 9.34 ms. The first staged timing attempt lacked
the Fast pipeline required for the stale-epoch control. Include
that pipeline for `contact_width_cost` and repeat the run.

With 20 measurements per variant, staged wide Verified subtraction
went from 14.29 (14.05–14.50) to 13.44 (13.30–13.84) ms. The
combined link and contact pass went from 7.47 to 6.68 ms on GPU.
Separated operands took 5.56 vs 5.10 ms and a wide box subtraction
2.21 vs 2.22 ms.

Use the [first 42 production samples](#prepared-boolean-results)
for comparison with the previous 8.30 / 9.58 ms Fast and 14.36 /
15.71 ms Verified. A second 42-sample run measured 8.21 / 9.59 ms
Fast and 13.55 / 14.86 ms Verified. There is a long tail on the
four-result Verified measurement in both runs (37.00 and 36.87 ms).
All four active results matched. Both runs passed the mesh and
independent contact checks. Far samples still agreed with 14 of 780
near differences. The full public selection comparison passed on
134 placements in both layouts. The 58 focused regressions, 299
Niffer tests, 50 library tests and seven shader package tests passed.
Tint accepted 169 flat exports and 25 function exports.

## Check one-shot coverage against ranked Fast

Manifold propagates the winding of original components, CGAL chooses
oriented patches of the complete split and Trueform retains classified
cells across operations. Compare the component experiment against
today's ranked Fast split. The [earlier comparison](#classify-unseeded-shells-in-one-shot-experiments)
used lexicographic Fast, which had four fewer successes in wide storage.

`profile::fusion::early::ranked_coverage` uses the complete fused
Fast algorithm with ranked ears, boundary order, fine cut ranges
and local links. Use one small one-shot workspace per slot with a
single side per row, cached rounding, the same boundary ordering,
ear priority and repair. Compare seeded selection with and without
component probes. Every case uses 256 lanes. Repeat with subgroups
for both one-shot variants against the same portable control.

Across 134 placements × four choices in each layout, including
quality failures, the counts with probes were as follows.

| Layout | Both emitted | Fast alone | One-shot alone | Neither | Seeded matches without probes |
|---|---:|---:|---:|---:|---:|
| Compact | 320 | 44 | 4 | 168 | 300 |
| Wide | 388 | 64 | 4 | 80 | 368 |

Both workgroup variants agreed on coverage. All 128 box operations
also matched. On common outputs the seven checks lost no passing
flags. The position sets, source corners and weights, oriented
cell boundaries, untouched labels and indexed counts matched.
Interior diagonals can change. Of the Fast-only operations, 24 in
each layout failed one-shot classification. The other 20 compact
and 40 wide attempts failed the restricted path walk or constraint
collection. None of those failures published counts. Full Fast
passed all seven checks on 38 of the 44 compact misses and 45
of the 64 wide misses. Recovery matters even for callers who
require the full set of output checks.

All four additional one-shot outputs in either layout came from
`teapot,blub,3,y`. Full Fast refused with a precision failure on
row 1986. They passed the independent contact audit and all 792 far
probes, but failed the frame quality check. There were 29 near
differences in 792 samples in each layout. They cannot count as
additional quality successes. Across all emitted one-shot results
214 compact and 242 wide passed all seven checks. The remaining
110 compact and 150 wide failed only quality.

The [production decision](boolean_dispatch.md#when-a-single-operation-is-known)
needs both a guard on apparent successes and recovery on refusals.
Measure their cost on the same workloads. The primitive cannot stand
in for a reusable classification or a pair-wide contact verdict.

## Check the retained half of each crossing

CGAL keeps the marked intersection edges on both meshes. Manifold
pairs the two retained halfedges when assembling the output. Trueform
selects the incident sides of a shared arrangement. Try an intermediate
check in the [one-shot experiment](#check-one-shot-coverage-against-ranked-fast)
while keeping the small per-row allocations.

`bench_one_seams` follows each transverse segment back to its two
original rows. Find exactly one marked retained halfedge per row
with both endpoint keys. Check the directed side for this operation,
require identical stored endpoint positions and compare the crossing
order of these two triangles against the parents. Use the original
signed wide products, including on the path with subgroups. An absent,
zero-length, repeated or reversed match, exhausted budget or uncertain
order declines the trial. No neighbor storage is needed.

Separately, `bench_one_frame` declines a successful row if any of the
chosen children needed a relaxed frame after the normal repairs.
This test runs in donor order. It cannot certify a final mesh.
`one_shot_faults` injects a key, direction or endpoint mismatch only
in the second of two jobs. It checks zero published counts, successful
recovery in the same storage and a clean control. The other slot
keeps its report. Neither test changes any production feature.

In `one_shot_seam_batches`, checking just the seams kept every
success and refusal of the unguarded control across 536 requests
and 128 box operations per layout, with and without subgroups.
In `one_shot_guard_batches`, requiring the frame too reduced the
number emitted with probes to 214 compact and 242 wide. All of those
passed the seven checks. Without probes the counts were 203 and 231.
No one-shot-only outputs remained with both guards. These guards
still omit the unmarked edge links, the discarded halves of the
crossings and independent contacts. The stronger guard also discarded
110 compact and 150 wide meshes that passed all six solid checks.

`profile::fusion::early::one_shot_guards` measures a fresh wide
subtraction on the prepared bunny and teapot with 256 lanes.
Allocate the smaller one-shot buffers in the timer and block for
the report. Check complete active results for all four operations
outside timing. Each comparison uses rotating starts, alternating
order and 24 measurements per cell. The initial run overlapped
part of a build, so use the repeat to judge the cost.

| Single operation, ms | Portable | Subgroups | Portable repeat | Subgroups repeat |
|---|---:|---:|---:|---:|
| Control | 5.17 | 5.18 | 5.12 (4.95–5.90) | 5.17 (4.94–5.62) |
| Frame | 5.39 | 5.11 | 5.14 (5.01–5.66) | 5.08 (4.93–5.79) |
| Seams | 5.26 | 5.23 | 5.26 (5.11–5.83) | 5.21 (5.11–6.28) |
| Both | 5.27 | 5.27 | 5.25 (5.06–5.70) | 5.22 (5.13–5.76) |
| Seams and component probes | 5.34 | 5.30 | 5.31 (5.17–5.77) | 5.26 (5.14–5.72) |
| Both and component probes | 5.48 | 5.36 | 5.30 (5.14–5.84) | 5.30 (5.13–5.75) |

Use the paired edges as the starting point for additional topology
checks. Keep frame quality independently selectable. A full fallback
and recovery on unsupported jobs are outside these measurements.

### Compare rounded exports and diagnose refusals

The [native comparison](boolean_one_shot_study.md) checks 3,216
indexed outputs against the same six solid flags and separate frame
quality check. All six native configurations returned 536 meshes.
Between 534 and 535 per configuration passed all six solid checks
at `f32`. Between 243 and 396 passed frame quality as well. Face
identity and coordinate conversion affect the comparison.

The wide ranked Fast control declined 21 of 134 pairs. The
[per-face trace](boolean_one_shot_study.md#why-wide-fast-declined-21-pairs)
found 19 first failures at the row capacity and two turned children
after rounding. Only 40 of 207,072 rows crossed the wide limit. Include
an oversized-row control when evaluating the complete fallback. These
runs measure coverage outside timing.

### Check the complete selected topology

Use [`one_shot_topology`](../shaders/workgroup/one_shot_topology.wesl)
only after the private one-shot indexer has finished. The indexer
already requires exactly matching keys and equal finite positions
for merged corners. Reuse the same four words of scratch per
reserved triangle for one head per vertex and three list entries
per face. No additional storage binding or dispatch. A closed
triangular surface has at least three incident triangles per vertex,
so the heads fit in the first word per reserved triangle. Refuse
if that condition fails.

Each lane walks the list of incident corners of a vertex. Find the
unique successor whose incoming edge reverses the current outgoing
edge. Require the first return to the start after exactly as many
steps as there are corners, with at least three. This checks for
disconnected fans as well as unpaired or multiply paired edges.
A valid fan of degree `d` costs `d*d` comparisons. Limit each lane
to 262,144. With `bench_one_marks`, use both triangle origins and
their winding flips to require a matching mark on both sides of each
crossing and no change of operand along an unmarked edge. This applies
to transverse intersections. A separate [crossing check](#check-the-retained-half-of-each-crossing)
still tests the order of the two retained sheets.

The design draws on the paired edges and pinch handling in Manifold,
the incident patch traversal in CGAL and the operand edge connectivity
in Trueform. MopMesh builds this temporary index on the selected
result. It does not contain the omitted cells or validate embedding.

- `one_shot_fan_faults` omitted an incidence, sent a corner out of
  range, flipped a donor mark and forced traversal exhaustion. Two
  disjoint cubes then shared a single vertex with no unmatched edge.
  Each corruption suppressed both counts in the second slot, kept
  the first report unchanged and allowed a fresh successful call.
- `one_shot_fan_batches` compared the same 134 placements and 32
  overlapping boxes, four operations, compact and wide, with portable
  collectives and 32-lane subgroups. The [coverage table](#check-one-shot-coverage-against-ranked-fast)
  was unchanged. All 324 compact and 392 wide results and all 128 box
  results per layout passed the six solid checks.
- `one_shot_fans` compared active reports, selected rows, votes,
  donor IDs, positions and indices outside timing for all four
  operations. Time one wide bunny subtraction with 256 lanes, fresh
  allocations and a blocking report read. Keep the seam guard and
  component probes in each version. Use 16 measurements after two
  warmups, rotating and alternating order.

| One subtraction, ms | Portable | Subgroups | Portable repeat | Subgroups repeat |
|---|---:|---:|---:|---:|
| Seams and probes | 5.62 (5.07–5.86) | 5.20 (5.09–5.76) | 5.85 (5.42–6.28) | 5.36 (5.09–5.69) |
| Also pair edges and check fans | 5.60 (5.44–6.59) | 5.56 (5.34–6.00) | 6.11 (5.81–6.61) | 5.66 (5.40–6.22) |
| Also check marks | 5.62 (5.46–5.99) | 5.56 (5.43–6.03) | 6.15 (5.83–6.55) | 5.72 (5.44–5.97) |
| Also require usable frames | 5.72 (5.49–6.31) | 5.53 (5.38–5.99) | 6.16 (5.79–6.51) | 5.72 (5.41–6.36) |

On this device the subgroup check including donor marks cost 0.36 ms
in both comparisons after rounding. Portable results varied across
runs. These measurements exclude a full retry. Keep the check in the
dispatcher trial. Closing the selected mesh does not establish which
region was selected.

### Retry from the same cuts inside one dispatch

The original [caller-owned `bench_one_retry` trial](../shaders/workgroup/fusion.wesl)
uses `one_shot` and `bench_cells` with
`bench_recovery_control` for instrumentation. Keep the original
candidate report and immutable cut rows including the private crossing
direction and cached endpoint conversions. The first attempt uses
the **complete splitter's ranked order** on the retained loops.
It gets the same strict first walk, original-order retry and repair
schedule as that splitter. This differs from the earlier one-shot
ear experiment. The direct attempt uses component probes, the
retained seam check and the marked vertex fan check. The version
with `bench_one_frame` also requires usable child frames on this attempt.

Allow exactly one retry. Reconstruct every source row from the same
cuts, retaining both sides. Run the complete Fast link, classification,
selection and indexing passes. The workgroup chooses the next attempt
only after reading a uniform result and finishing all reads of the
previous split. The caller cannot observe the provisional counts
during the call. The consumed classification has status 2 on every
return. The private `rounds` field records the initial decline.
Its high nibble is 0 for direct, 1 for split, 2 for seam, 3 for
labels, 4 for selection, indexing or fan checks and 5 for forced
replay. For split failures bits 20–27 give the reason and the low 20
give the witness, with all ones for no row. Full recovery can still
fail and must then leave both output counts at zero.

This combines Manifold's early choice, CGAL's per-operation admission
and the separation of construction from selection used by Trueform.
No host round trip, additional dispatch or inter-workgroup wait.
The experiment reserves **all** buffers for a complete pair. On the
bunny and teapot, bindings 6–12 occupy 8,333,496 bytes. Allow another
327,680 bytes for 4,096 output slots including index scratch. These
figures exclude resident inputs, reports and driver overhead.
The first attempt uses dense side storage to keep the same layout
throughout. The small one-shot allocation is insufficient.

[The recovery tests](../tests/support/seam/batch/corpus/recovery.rs)
check the portable and subgroup shaders through Naga. On strict Metal,
`mixed_recovery` runs all four operations on eight slots including
a stale epoch, a forced retry, overlapping and coincident cubes,
containment, vertex contact and a gap. Reuse the same pair buffers
with output capacities 96, 1 and 96. An initial assertion incorrectly
required shell orientation on an empty result. The corrected test
requires precisely the [documented empty verdict](mesh_validation.md)
and zero counts where the requested region is empty.

The initial mixed corpus run found a cross-job write. On the X placement
of Blub and Roller, compact A minus B had 1,652 pieces and all 376
edge marks in common with the control. Every stored corner, triangle
and neighbor matched. The first differences were 768 representative
labels and 738 side decisions. Two roots were queried instead of six.
The resulting 564 faces failed shell orientation. The control's 354
passed all seven checks. This reproduced on the first focused replay.

The first attempt used six temporary words per row to locate a job.
The complete retry used `PIECES`, which is 43 compact or 59 wide.
With 1,944 rows reserved per job, the second direct job started at word
11,664 inside the first compact job's full allocation of 83,592 words.
A barrier inside one workgroup cannot fix that overlap. Both attempts
now validate and use the complete spacing. `recovery_repeat` checks a
stale leading slot and the untouched tail of every live direct slot
against poison. It repeats the failing eight-job batch 32 times with the
original sequence of prior calls. The existing production and direct-only
shaders each use just one spacing. The collision was specific to combining
the two in this trial.

Run `recovery_batches` for the same 134 placements with four
operations, both layouts, portable and subgroup collectives. Classify
only the returned **nonempty** results with all seven validation
flags. Compare each retry against the independent complete Fast
dispatch including counts, witnesses, mesh reports, live positions,
indices and origins. For direct successes compare live source corners,
oriented cell boundaries and positions against the complete operation
where available. Check the requested region independently with integer
contact and membership probes on every direct result in the first
policy. No distant disagreement or loss of a passing check was found.
The 32 box controls also passed all 128 requests per layout.

| Layout and first attempt | Direct | Recovered | Refused | Passed six solid flags | Passed all seven |
|---|---:|---:|---:|---:|---:|
| Compact, report quality separately | 322 | 44 | 170 | 366 | 251 |
| Compact, retry weak frames | 213 | 151 | 172 | 364 | 251 |
| Compact, always recover | 0 | 364 | 172 | 364 | 251 |
| Wide, report quality separately | 390 | 64 | 82 | 454 | 286 |
| Wide, retry weak frames | 241 | 211 | 84 | 452 | 286 |
| Wide, always recover | 0 | 452 | 84 | 452 | 284 |

The two extra results per layout were union and B minus A on
[Teapot and Blub, Y](boolean_one_shot_study.md#where-a-successful-return-can-mislead).
The other two requests on that placement were declined with this
ranked order. The two extras passed the six solid checks and failed
frame quality. With quality reported separately, 40 of the 64 wide
recoveries followed a rejected constraint and 24 followed a component
label failure. Of the 82 unsuccessful wide jobs, 72 started with a
capacity failure, four with an unsupported constraint, four with a
precision failure and two with failed labels. The first reported
failure can differ from the complete split's first failure on the
same placement.

A frame guard shifts 149 wide requests to the complete path. It
gives the same coverage as Fast in this sample. It **does not**
guarantee usable frames in the final mesh. The complete Fast fallback
can itself emit thin triangles. For a consumer requiring strong
frames check the final result explicitly.

Portable and 32-lane subgroup counts agreed throughout. The controls
for `recovery_cost` and `recovery_throughput` time fresh allocations and
a blocking report read with 256 lanes on the bunny and teapot. Rotate
and alternate order after two warmups. Take 24 measurements for one
operation and 16 for a batch of eight. Use only the runs with corrected
slot spacing. The forced case includes a complete first attempt,
including indexing, before replay.

| One subtraction, ms | Portable | Subgroups | Portable repeat | Subgroups repeat |
|---|---:|---:|---:|---:|
| Complete Fast | 8.59 (8.29–9.20) | 8.62 (8.36–9.02) | 8.51 (8.29–8.98) | 8.60 (8.30–10.16) |
| Direct with retry | 5.64 (5.49–6.29) | 5.73 (5.44–6.17) | 5.64 (5.44–6.37) | 5.66 (5.38–6.01) |
| Also retry weak frames | 5.65 (5.47–6.19) | 5.78 (5.42–6.24) | 5.68 (5.46–6.49) | 5.65 (5.41–6.49) |
| Forced retry | 11.77 (11.44–12.42) | 11.71 (11.50–12.10) | 11.77 (11.37–12.27) | 11.91 (11.42–12.85) |

| Eight wide subtractions, ms | Complete Fast | All direct | Force one retry | Force all retries |
|---|---:|---:|---:|---:|
| 32-lane subgroups | 19.43 (18.91–20.02) | 13.09 (12.75–13.63) | 19.31 (18.98–20.82) | 26.09 (25.56–26.85) |

For one prepared subtraction this recovers about a third of the full
Fast wall time. One forced retry in eight brings the batch back to
about the full Fast time. A retry on every call costs more than using
full Fast throughout. The CPU CGAL control remains faster on one pair.
Keep the single-dispatch trial experimental. Preserve complete pair
construction for repeated selections and Verified. Before changing
automatic routing, measure mixed real jobs and refusal costs, exercise
the repeated-cut and attribute tests and provide a separate result
contract for a consumed selection. The diagnostic use of `rounds` is
internal to this experiment.

### Propagate indexed corners through repeated direct calls

[`recovery::history::indexed_history`](../tests/support/seam/batch/corpus/recovery_chains.rs)
checks each intermediate mesh from the [repeated cuts](repeated_booleans.md).
Manifold keeps triangle and property references. CGAL exposes face
creation and copy events. Trueform can return source IDs and index maps.
Use the surviving MopMesh donor after every call. Decode each origin
and its winding flip, confirm the indexed positions against the live
source row and check the actual per-corner weights with the existing
independent double-precision UV and material oracle. No synthetic
pair report or solid certificate is needed.

This is a correctness test. Read the indexed mesh back and prepare
its actual stored coordinates and indices without repair for the next
operation. Component count, genus, boundary loops, volume and analytic
membership refer to the initial fixture and accumulated cutters.
Also check every fallback against complete Fast on its current inputs.

| Sequence | Completed | Direct | Recovered | Last successful face count |
|---|---:|---:|---:|---:|
| Slab | 9 | 4 | 5 | 448 |
| Carved solid | 9 | 0 | 9 | 580 |
| First difficult placement | 6 | 3 | 3 | 502 |
| Second difficult placement | 9 | 6 | 3 | 616 |
| Third difficult placement | 9 | 6 | 3 | 616 |

Both dispatch policies had the same counts in compact and wide with
portable collectives and 32-lane subgroups. The complete control took
the same number of steps. Across these 12 configurations the 504
successful results passed all seven flags, the integer contact test,
the analytic checks and the attribute checks. Normal displacement
was zero on the slab and below 0.00000132 across all carved results.
Cut seven of the first difficult placement refused for precision on
row 465 with zero output in every configuration. The original nine
chain tests also passed after sharing the checks.

Of the 23 successful recoveries per configuration of the dispatcher,
16 had point contacts, which are outside the transverse fast path.
The six late recoveries on the ordinary carved solid had just ten
segments each and no unsupported segment vote. Test an early decision
from the event types and incident source edges before paying for a
partial subdivision. These outcomes alone say nothing about resident
chain latency.

### Decide on complete construction from the cut events

The earlier chain test spent 23 of 42 successful calls on a retry.
Use the existing distinction between contact types in the spirit
of CGAL's coplanar patch handling, Manifold's early rejection of
irrelevant work and Trueform's explicit handling of coincident faces.
The decision here follows the preconditions of our own path walk.

- With `bench_route_events`, points or coplanar areas start directly
  on the complete Fast path. This only reads the completed cut report.
- With `bench_route_edges` as well, detect missing transverse votes
  and source triangles with no way to enter a cut from their outer
  boundary. Such a cut cannot be followed by the [path walk](../shaders/workgroup/cut_paths.wesl).
  The [decision](../shaders/workgroup/direct_eligibility.wesl) uses the
  splitter's 1,024 atomic words before splitting. Record a bit for
  segments interior at both ends, and another for segments touching a
  source edge. Each side has 8,192 buckets. If an interior bucket has
  no boundary bit, at least one affected face has only interior cuts.
  Collisions can hide such faces. The ordinary attempt and retry
  handle missed cases. Two additional workgroup words communicate
  the decision. This trial uses the static bitmap.

Neither test can accept an output. Both route whole jobs before
subdivision. Keep the initial report, full-size bindings, checks
and single-dispatch contract intact. The private reason code uses
high nibble 6 for a point or area and 7 for a missing vote or
isolated interior cuts.

On all 536 real requests, `route_batches` found 40 eligible
for immediate complete construction in **each** layout from the
boundary test. No real request had a point or area. The wide
trial finished 390 requests directly and attempted both constructions
on 106. Compact finished 322 directly and attempted both on 174.
The same tests covered 128 box requests per layout. Compare against
an ordinary direct attempt with recovery, including live indices,
positions, donors, status and witness. Only the private decision
diagnostic may differ. Both portable and subgroup versions matched.

Across the five [cut sequences](#propagate-indexed-corners-through-repeated-direct-calls),
testing points and areas routed 16 of 42 successful steps to full
construction in advance. The additional boundary check routed seven
more. The remaining 19 all succeeded directly. The first difficult
placement still refused at step seven for precision on row 465.
The 20 combinations of layout, collectives and policy passed the
same region, embedding and attribute checks. Mixed short, stale,
forced and live slots passed after adding both tests.

The `route_cost` trial times one wide subtraction with fresh buffers,
256 lanes, rotating and alternating order and a blocking report read.
Use 16 repetitions after two warmups. The examples are the bunny
and teapot and the first cuts in the slab and carved sequences.
The packed job retains the same allocation for all four variants.
The first development build used a reserved word for the common
edge mask. Renaming the argument allowed the Naga and Metal trials.

| Trial and input, ms | Complete Fast | Try direct | Check types | Also check edges |
|---|---:|---:|---:|---:|
| First, portable, teapot | 8.45 (8.36–8.99) | 5.54 (5.41–5.79) | 5.54 (5.40–5.87) | 5.52 (5.37–5.80) |
| First, portable, slab | 2.66 (2.59–2.83) | 3.26 (3.20–3.44) | 3.23 (3.19–3.37) | 2.67 (2.55–2.75) |
| First, portable, carved | 1.99 (1.90–2.11) | 2.29 (2.20–2.40) | 2.02 (1.96–2.22) | 2.03 (1.95–2.12) |
| First, subgroups, teapot | 8.41 (8.20–8.88) | 5.45 (5.32–5.90) | 5.45 (5.33–6.02) | 5.44 (5.33–5.92) |
| First, subgroups, slab | 2.66 (2.57–2.90) | 3.26 (3.14–3.88) | 3.21 (3.12–4.36) | 2.65 (2.53–2.75) |
| First, subgroups, carved | 1.90 (1.83–2.23) | 2.18 (2.13–2.32) | 1.96 (1.86–2.73) | 1.95 (1.90–2.14) |
| Repeat, portable, teapot | 8.82 (8.38–9.09) | 5.83 (5.49–6.32) | 5.69 (5.55–6.95) | 5.74 (5.48–6.54) |
| Repeat, portable, slab | 2.86 (2.64–3.46) | 3.44 (3.29–3.91) | 3.35 (3.22–3.64) | 2.78 (2.62–3.27) |
| Repeat, portable, carved | 2.06 (1.95–2.56) | 2.36 (2.22–2.83) | 2.15 (1.99–2.75) | 2.10 (1.99–2.57) |
| Repeat, subgroups, teapot | 8.45 (8.24–9.17) | 5.60 (5.36–5.94) | 5.63 (5.41–6.54) | 5.57 (5.38–6.45) |
| Repeat, subgroups, slab | 2.77 (2.57–3.37) | 3.42 (3.16–3.99) | 3.41 (3.17–3.83) | 2.71 (2.58–4.03) |
| Repeat, subgroups, carved | 2.02 (1.86–2.95) | 2.30 (2.17–3.13) | 2.14 (1.96–2.63) | 2.10 (1.92–2.47) |

Both runs avoided most of the cost of attempting an unsupported
selection on slab and carved. The extra edge test made little
difference on the bunny and teapot. The confidence to dispatch automatically
depends on how these jobs interact in a real batch.

### Count corners while constructing the crossings

Manifold counts new vertices on each participating face before assembly.
CGAL records nodes on the source edges and Trueform propagates boundary
splits between adjacent faces. For a proper transverse intersection on
closed meshes, estimate the workspace with a local incidence identity.

- An endpoint on a source edge is on the interior of one opposite
  triangle. Its key occurs once on this source triangle.
- An endpoint interior to this triangle is on the edge of the other
  surface. Both triangles incident on that edge provide the same key.
- Each segment contributes two endpoint occurrences plus the number
  on the source boundary. Their sum on the source triangle is twice
  the number of added corners. Include the three originals separately.

`bench_route_count` replaces the two bitmaps in
[direct eligibility](../shaders/workgroup/direct_eligibility.wesl)
with a byte per face for up to 4,096 source triangles. The high bit
records boundary incidence. The first addition to pass 42 compact
or 58 wide records the decision to run complete Fast. Each addition
is at most four. Any carry into another byte therefore implies a
decision to take the complete path, even if the atomic recording it
executes later. Read the result after all contributions finish.
Skip count and boundary checks on larger jobs. Missing transverse
votes and point or area events still take the complete path.

No decision here publishes an output or a refusal. The ordinary
complete split owns its failure reason and witness. The first
attempt retains all its capacity and geometry tests. This avoids
relying on an inferred count when input assumptions fail.

[`count_batches`](../tests/support/seam/batch/corpus/recovery.rs)
reconstructed the corner sets from the actual keys and compared
every event sum with twice the added key count. All 207,072 real
source rows agreed. The compact trial detected 105 oversized
rows on 41 pairs. Wide found all [40 on 19 pairs](boolean_one_shot_study.md#why-wide-fast-declined-21-pairs).
The live selected positions, indices, donors, public diagnostics
and refusals matched ordinary recovery on all 536 real operations
and 128 box controls per layout.

| Layout | Direct | Early width | Early boundary or vote | Attempt then retry |
|---|---:|---:|---:|---:|
| Compact | 322 | 164 | 16 | 34 |
| Wide | 390 | 76 | 28 | 42 |

Use `mixed_cost` for prepared wide pairs in corpus order. Each
operation gets 16 batches of eight pairs and one of six. There are
68 real batch calls across the four operations. Test a separate
32-pair box control for each operation. Include fresh pair and
result allocation, submission, and synchronous report and count
reads. Before timing, compare the three experimental schedules and
check each fallback against full Fast. Check the reports and counts
again on every measurement. Each run uses two warmups and eight
samples with rotating and alternating order, 256 lanes, strict Metal.
Sum equal-numbered samples across the calls in each group. Report
the median and range of those eight totals in milliseconds. Count a
win when the per-batch median using corner counts beats full Fast.
The batches have different costs and can include failed jobs.

The first portable run totaled 1,510.9 ms complete, 1,545.7
trying direct, 1,514.8 checking edges and 1,333.3 counting corners.
The first subgroup totals were 1,492.2, 1,525.9, 1,483.2 and
1,315.7 ms. Counting won 50 and 51 of the 68 batch comparisons,
respectively. Both runs won all 16 fully direct batches but just
six of 16 with a late retry and no refusal.

Before repeating, make the internal width reason take precedence
over any secondary diagnosis. If addition overflows a byte, the
adjacent boundary information can depend on scheduling. The width
decision already disqualifies the whole job. The test requires code
`0x70000004` on all those handoffs. No difference in output was
observed in the first run.

| Collectives | Batches | Complete Fast | Try direct | Check edges | Count corners | Count beat full |
|---|---|---:|---:|---:|---:|---:|
| Portable | All direct | 313.3 (310.0–314.9) | 218.5 (216.6–220.9) | 218.4 (216.7–222.4) | 219.0 (216.3–224.9) | 16/16 |
| Portable | Early handoff only | 646.3 (640.9–664.4) | 728.2 (724.4–733.5) | 692.5 (689.5–699.2) | 558.7 (553.9–562.0) | 26/28 |
| Portable | Retry and all succeeded | 323.3 (321.8–325.8) | 328.2 (325.3–330.5) | 325.4 (321.9–327.4) | 325.5 (321.7–326.7) | 6/16 |
| Portable | Retry and some refused | 214.6 (211.8–244.4) | 259.2 (257.1–265.0) | 258.0 (256.8–263.6) | 218.9 (215.3–227.1) | 4/8 |
| Portable | All real | 1498.0 (1489.5–1532.1) | 1535.4 (1528.1–1539.2) | 1496.8 (1486.3–1502.3) | 1322.4 (1313.6–1326.0) | 52/68 |
| Portable | Box controls | 18.5 (17.3–20.0) | 15.7 (14.6–17.2) | 15.4 (14.8–16.8) | 15.7 (15.1–17.1) | 4/4 |
| Subgroups | All direct | 317.4 (314.2–321.0) | 222.4 (219.1–227.2) | 220.3 (217.7–224.0) | 223.3 (220.6–225.0) | 16/16 |
| Subgroups | Early handoff only | 646.3 (641.6–664.8) | 730.1 (725.0–737.5) | 694.3 (689.4–701.1) | 557.4 (553.9–562.0) | 25/28 |
| Subgroups | Retry and all succeeded | 331.9 (325.9–342.8) | 334.2 (330.2–340.5) | 335.3 (327.8–339.3) | 333.4 (330.3–342.7) | 6/16 |
| Subgroups | Retry and some refused | 213.4 (212.5–214.3) | 258.6 (257.2–280.4) | 256.1 (254.5–277.1) | 217.0 (216.4–217.9) | 4/8 |
| Subgroups | All real | 1508.5 (1502.7–1529.8) | 1547.3 (1537.9–1582.7) | 1508.5 (1493.6–1531.7) | 1329.5 (1325.4–1339.8) | 51/68 |
| Subgroups | Box controls | 15.3 (14.8–16.7) | 13.5 (13.0–14.2) | 13.2 (12.8–13.8) | 13.2 (13.0–14.3) | 4/4 |

In both repeats the early width decision saved about 12% of total
wall time across the real requests. It prevented **76** late retries
on width and 28 more on unsupported geometry. Of the remaining 42
late retries, 36 succeeded and six failed. Early handoff only means
at least one immediate use of complete Fast and no late retry in that
batch. Counting won only ten of the 24 batches with late retries.
The one-shot path still needs real throughput and worst-case latency
measurements before automatic use. This changes no public policy.

## Mixed batch latency and sustained throughput

Use [`stream_load`](../tests/support/seam/batch/corpus/throughput.rs)
on strict Metal with 256 lanes and 32-lane subgroups. As in Manifold's
prepared one-operation control, start with resident input meshes. As
in the CGAL and Trueform comparisons, count each requested indexed
result. No reused classifications. Each workgroup makes its own
subtraction, including an independent candidate traversal. Repeat
operands across jobs to control for shape. No CPU comparison here.

- **Bunny** repeats the single prepared subtraction. Full uses
  complete Fast. Direct tries one-shot with ordinary recovery.
  One, Eighth, Half and All force one, one eighth, half and every
  job to retry after successful indexing. Rotate which jobs take
  that path by 37 places per sample. Eighth and Half distribute
  retries evenly. Forced variants include the mask upload. At
  eight pairs One and Eighth both force one retry.
- **Mixed** repeats eight real requests in order. The left operand
  is the bunny throughout. The right operand and placement are
  teapot X and Y, Spot X, Bob X, Blub X, and Cable X, Y and Z.
  Five succeed directly. The plain trial retries three, including
  one refusal. Count uses the corner decision. Two go straight to
  complete construction including that refusal. One still retries
  late. Full succeeds on seven. The wider [mixed comparison](#count-corners-while-constructing-the-crossings)
  uses all 134 placements.
- Keep each output in its own buffers through the last report.
  The binding limit on face storage is 128 MiB. Use one dispatch
  of eight or a sequence of 16-job dispatches. Each pair stays
  in one dispatch. Reuse the same scratch in FIFO queue order.
  Keep two independent sets of all the output buffers including
  indexing scratch, query resolves and readback. Verify all live
  vertices, indices and donors in both sets on warmup. The review
  added invalid sentinels before each warmup so one policy cannot
  reuse another policy's output unnoticed. The timing samples below
  predate this extra warmup check. A separate correctness replay
  with sentinels passed all 720 latency samples and 72 streams through
  512 jobs. Compare
  every report, refusal, count and first-position witness with
  the corresponding isolated operation on every measured call,
  adjusting only the batch offsets.
- Wall latency includes encoding, one submission and a synchronous
  map of reports, witnesses, counts and timestamp results. GPU
  time sums compute pass timestamps. Take 20 samples after two
  warmups per policy. Rotate and alternate trial order. The p95
  is the 19th sorted latency. Use the same buffers to time
  a separate report and count read without computation.
- For throughput issue eight batches with up to **two in flight**
  and repeat in reverse policy order. Submit the next batch when
  its buffer set is available. Include encoding, queue fill,
  readback and drain. Run comparisons after the timer stops.
  Report successful operations per second. Mixed rates charge
  all eight requests to the time for the seven completed meshes.
  Dividing by 0.875 gives the mixed rate including refusals.

Times in milliseconds. Allocation measures host buffer and binding
creation once per fixture and size. The memory columns are sums
of visible buffer lengths including both sets of output buffers.
Exclude compiled pipeline state, query objects, driver allocations,
temporary copies for the untimed audits and reference data. The
read column is the median for the separate copy and map test.

| Fixture | Pairs | Width | Prepared MiB | Shared MiB | Both banks MiB | Allocate ms | Read ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bunny | 8 | 8 | 0.33 | 63.45 | 5.01 | 0.32 | 0.22 |
| Bunny | 32 | 16 | 0.33 | 126.89 | 20.04 | 0.41 | 0.22 |
| Bunny | 128 | 16 | 0.33 | 126.89 | 80.14 | 1.03 | 0.24 |
| Bunny | 512 | 16 | 0.33 | 126.89 | 320.56 | 3.02 | 0.32 |
| Mixed | 8 | 8 | 2.02 | 64.85 | 5.01 | 0.35 | 0.24 |
| Mixed | 32 | 16 | 2.02 | 129.70 | 20.04 | 0.29 | 0.23 |
| Mixed | 128 | 16 | 2.02 | 129.70 | 80.14 | 0.89 | 0.25 |
| Mixed | 512 | 16 | 2.02 | 129.70 | 320.56 | 3.33 | 0.28 |

| Fixture | Pairs | Policy | Median ms | p95 ms | GPU ms | Meshes/s forward | Meshes/s reverse |
|---|---:|---|---:|---:|---:|---:|---:|
| Bunny | 8 | Direct | 10.99 | 11.67 | 10.50 | 777 | 784 |
| Bunny | 8 | One | 16.38 | 17.45 | 15.81 | 554 | 552 |
| Bunny | 8 | Eighth | 16.61 | 17.85 | 15.90 | 557 | 553 |
| Bunny | 8 | Half | 23.62 | 24.56 | 23.00 | 345 | 340 |
| Bunny | 8 | All | 24.26 | 25.22 | 23.66 | 334 | 334 |
| Bunny | 8 | Full | 17.23 | 17.98 | 16.76 | 478 | 478 |
| Bunny | 32 | Direct | 20.96 | 21.89 | 20.39 | 1,575 | 1,590 |
| Bunny | 32 | One | 26.68 | 28.36 | 25.91 | 1,316 | 1,331 |
| Bunny | 32 | Eighth | 32.98 | 34.55 | 31.99 | 1,135 | 1,151 |
| Bunny | 32 | Half | 46.79 | 49.97 | 46.07 | 708 | 716 |
| Bunny | 32 | All | 47.64 | 49.94 | 46.97 | 703 | 703 |
| Bunny | 32 | Full | 33.96 | 35.50 | 33.41 | 963 | 991 |
| Bunny | 128 | Direct | 81.15 | 83.60 | 79.90 | 1,604 | 1,599 |
| Bunny | 128 | One | 86.04 | 88.39 | 84.79 | 1,534 | 1,522 |
| Bunny | 128 | Eighth | 128.51 | 131.35 | 127.21 | 1,158 | 1,151 |
| Bunny | 128 | Half | 182.24 | 187.40 | 180.98 | 720 | 700 |
| Bunny | 128 | All | 186.38 | 191.85 | 184.74 | 695 | 695 |
| Bunny | 128 | Full | 131.47 | 133.49 | 130.15 | 988 | 988 |
| Bunny | 512 | Direct | 322.47 | 329.57 | 318.07 | 1,551 | 1,582 |
| Bunny | 512 | One | 327.56 | 334.45 | 324.05 | 1,531 | 1,607 |
| Bunny | 512 | Eighth | 510.79 | 540.87 | 507.25 | 1,107 | 1,158 |
| Bunny | 512 | Half | 728.31 | 747.90 | 724.46 | 715 | 721 |
| Bunny | 512 | All | 746.23 | 763.89 | 741.62 | 707 | 704 |
| Bunny | 512 | Full | 525.06 | 537.33 | 520.43 | 952 | 983 |
| Mixed | 8 | Direct | 20.25 | 20.70 | 19.79 | 355 | 359 |
| Mixed | 8 | Count | 18.06 | 18.46 | 17.59 | 400 | 398 |
| Mixed | 8 | Full | 18.53 | 18.74 | 18.10 | 390 | 387 |
| Mixed | 32 | Direct | 39.23 | 39.69 | 38.65 | 721 | 721 |
| Mixed | 32 | Count | 34.94 | 35.59 | 34.41 | 807 | 809 |
| Mixed | 32 | Full | 36.19 | 36.76 | 35.64 | 779 | 780 |
| Mixed | 128 | Direct | 155.37 | 156.07 | 154.26 | 722 | 722 |
| Mixed | 128 | Count | 138.58 | 139.20 | 137.47 | 813 | 812 |
| Mixed | 128 | Full | 143.84 | 144.28 | 142.67 | 782 | 781 |
| Mixed | 512 | Direct | 628.82 | 642.06 | 624.33 | 708 | 706 |
| Mixed | 512 | Count | 562.72 | 568.86 | 557.90 | 802 | 796 |
| Mixed | 512 | Full | 579.72 | 584.68 | 575.55 | 765 | 770 |

On the bunny the direct plateau with this dispatch width was about
1,550–1,600 meshes per second at 32–512 requests. A single forced
retry had the largest effect at eight, where it cost about half
the direct time again. At 512, the medians were 322.47 ms direct,
327.56 with one retry and 525.06 complete Fast. One retry per
eight still won at 512, but forcing half the jobs to retry cut
throughput below full construction. The crossover falls between
tested mixes and can depend on the device and workload. The GPU times track
the measured latency closely. The two banks plus shared scratch and
inputs took 447.8 MiB at that size.

In the mixed stream the highest throughput measured with Count
was 813 meshes per second at 128. At 512, Count delivered 796–802,
Full 765–770 and Direct 706–708. A high proportion of late retries
can still make Direct the slowest schedule. The 512-slot mixed
run reserved 452.3 MiB across the measured buffers. Neither workload
improved further at 512. This establishes a plateau for these
dispatch widths and repeated inputs on one adapter only.

Both warmup passes, 720 latency samples and 72 eight-batch streams
matched the isolated controls. The full test followed
`stream_smoke` on 8 and 32 jobs. Include code preparation and
buffer lifetime in any comparison to the fresh-call timings.
The rate here uses existing bindings and amortizes repeated input
access. No comparison to a CPU batch or guarantee for new shapes
follows from this experiment.

## Assign dense cut rings to 32-lane subgroups

CGAL handles local face constraints, Manifold ranks ears in selected
loops and Trueform tests each local triangulation before accepting it.
Try a different work assignment with the existing ranked diagonals,
using the lane rank and width checks in Nibe's subgroup collectives.
This trial is for complete Fast and Verified pairs.

Each lane gathers its rows as usual. On an eligible row reserve
one entry in a 64-word [queue](../shaders/workgroup/team_slots.wesl).
A missed reservation, partial subgroup, incompatible lane order or
width other than 32 keeps the serial walk. Use the same ranked
boundary and ring construction. The three original corners appear
once each. Every added point appears twice including points on the
boundary. The unpublished piece records need `2n − 3` entries.
Keep a completely full source row on the original path, since its
ring records would exceed the `2 × capacity − 5` piece allocation
by two. Check the total child count even before passing the rings
to a subgroup.

The [team](../shaders/workgroup/team_ears.wesl) gives each lane
one vertex of the current ring. Shuffle the neighbors, rank proposals,
break ties in ring order and ballot the blockers. A doubtful sign,
exhausted budget or invalid stored child sends the row back for
an ordinary reconstruction from intact cuts. A successful group
computes the serial order by ranking both result keys of every lane.
Shuffle those records to the original owners. Only lane zero reads
or writes the header, and each lane reads and writes only its own
two temporary piece slots. All lanes may read immutable positions.
Each task owns one row until publication. Workgroup storage barriers
bracket the entire assignment loop.

Charge 268 additional bytes per workgroup for 64 source IDs and
three counters in the shader declarations. The direct static
assignment strides over the queue by subgroup count. The rounds
variant synchronizes after every group of assignments. The dynamic
variant claims the next queue entry with one atomic increment and
a broadcast from the first lane. No barrier between claims. Only
compiled benchmark variants enable this schedule.

The `team_trace` run on the bunny and teapot used 256 lanes and
strict Metal. The diagnostic header counts visits and clipping steps
for each assigned row. Active entries count live ring corners before
each proposal. The denominator is 32 lanes times the number of
proposals, including repeated attempts. This measures participation
during clipping. It says nothing about hardware occupancy.

| Minimum corners | Queued | Team finished | Lane replay | Live corner entries | Proposals | Participation |
|---:|---:|---:|---:|---:|---:|---:|
| 17 | 3 | 2 | 1 | 2,581 | 180 | 44.8% |
| 13 | 6 | 4 | 2 | 2,897 | 235 | 38.5% |
| 7 | 51 | 48 | 3 | 4,892 | 666 | 23.0% |

At seven corners the fixed and synchronized queues assigned
7, 7, 7, 6, 6, 6, 6 and 6 tasks to the eight subgroups. Dynamic
claims assigned 8, 6, 8, 6, 6, 6, 5 and 6. All three runs returned
the same participation counts. Row 571 reached the 80-proposal
limit in every ordinary run, then finished on one lane. Forcing
the queue down to one slot left two other eligible rows on their
original lanes. A simulated unsupported lane order delegated no
rows. Forcing a decline after ranking sent all three back to
their lanes. All of these strict comparisons matched the live
records of the ranked control for four outputs. The initial
WESL parse caught a reserved identifier for the row header. All
three scheduling variants passed the Naga check after renaming it.

The review moved the slot cap before the workgroup broadcast so all
lanes receive a uniform count at the storage barrier. Strict Tint
still rejects the experimental `bench_team_ears` variants. Its
subgroup uniformity check cannot prove that every lane in a subgroup
takes the same exit from the clipping loop. Treat these schedules as
Naga and Metal experiments only. The production one-shot shader
excludes this feature.

[`team_batches`](../tests/support/seam/batch/corpus/complete.rs)
compares wide Fast subtraction at seven corners in the 17 real
batches, then reverses operands and repeats. Check all live records
on reused storage before timing. Include fresh pair and output
buffers and a blocking read of reports and counts in every sample.
Rotate and alternate order after two warmups. Sum equal-numbered
samples over the 17 batches, then take the median and range of
those eight totals in milliseconds. The last column counts batches
with a lower median for dynamic claims than for the subgroup control
without team clipping.

| Operand order | Ranked | Fixed | Rounds | Claim | Claim wins vs ranked |
|---|---:|---:|---:|---:|---:|
| Original | 370.85 (369.41–371.35) | 429.01 (426.87–439.55) | 429.37 (428.32–432.52) | 427.86 (426.63–432.32) | 0/17 |
| Reversed | 381.14 (378.10–385.42) | 439.85 (436.52–461.68) | 440.37 (437.41–458.68) | 436.98 (435.34–439.38) | 0/17 |

Keep this schedule experimental. Dynamic claims took 15.4% longer
than ranked in the original order and 14.7% longer with reversed
operands. They lost all 34 batch comparisons. Moving eligible rings
to a subgroup left the dense row on the serial retry path in the
trace. The trace alone cannot assign a cause to the wall time.
These results cover complete wide Fast subtraction. The separate
`team_split`, `team_cost` and `team_pairs` timing harnesses remain
unmeasured here. No production or one-shot schedule changed.

## Production one-shot Fast

This section records the initial promotion of the cell algorithm.
The [boundary algorithm](boolean_boundary_selection.md) now handles
one-shot Fast. Build with `workgroup-bench` to compare it with the
former cell implementation via `benchmark_cells`.

The [Rust call](mesh_booleans.md#construct-one-result) chooses a
[dedicated entry point](../shaders/kernels/prepared_one.wesl) before
subdivision. Use the early event and corner-count checks with the
conservative frame guard. The retry uses the original job and candidate
limits. A partial split cannot be retained. The public shader returns
only the mesh report, and Rust also retains the face records for donor
interpolation. The [schedule](boolean_dispatch.md#when-a-single-operation-is-known)
falls back to the staged implementation on smaller devices.

On the M1 Max, [`cell_batches`](../tests/support/seam/batch/corpus/production.rs)
ran all four operations for 134 placements from the research corpus.
Each row below covers 536 requests per collective implementation.
Portable and 32-lane subgroup counts matched. Every 64-byte mesh report
matched the corresponding complete Fast call at the same layout.
All 128 separate box controls succeeded in each configuration.

| Layout | Successful requests | Passed six solid checks | Passed all seven |
|---|---:|---:|---:|
| Compact | 364 | 364 | 251 |
| Wide | 452 | 452 | 286 |

Check every successful real output against the control flags, donor
positions in winding order and independent region samples. There were
no failed solid checks, lost flags or distant membership disagreements.
Near-contact samples can still differ and Fast omits independent
fragment contact verification. No containment guarantee follows.
[`production_guards`](../tests/support/boolean_one.rs) also compares
piece counts. A transverse pair discarded cells, a coplanar pair
retained its complete split and a stale job in the batch failed.
Two boxes overlapping by `2^-16` along x force a late retry.
The [instrumented replay](../tests/support/seam/batch/corpus/recovery.rs)
checks that the same operation succeeds directly with the frame guard
off, retries with it on and passes the six solid checks. The public
call matches the complete Fast positions, triangles and donor IDs for
all four operations. The thin triangles still fail the quality check.
The eight-binding test checks staged parity including XOR.

The [repeated-cut driver](../tests/support/seam/batch/corpus/recovery_chains.rs)
replayed the public call against the guarded diagnostic control on
both layouts and both collective implementations. It matched the
live mesh and origin words and used the production donor rows for
attribute transfer. Four sequences completed nine cuts apiece. The
fifth retained the known precision refusal at its seventh cut.

Run `production_cost` with the locked research inputs. The table
measures a prepared bunny minus teapot on wide rows, in milliseconds.
Start before creating the encoder and the intersection plan. Charge
fresh allocations, recording and submission through a blocking mesh
report read. Compare `encode_pair` followed by one construction against
`encode_one`. Alternate the recording order, discard two warmups per
path and report the median and range of the next 24 measurements.
Audit the first mesh from each path outside the timer. Both passed
all seven checks and the independent contact and distant region tests.

| Run | Collectives | Complete Fast | Automatic Fast | Reduction |
|---|---|---:|---:|---:|
| 1 | Portable | 8.58 (8.04–9.53) | 5.93 (5.47–7.30) | 30.8% |
| 1 | Subgroups | 8.26 (8.01–8.68) | 5.68 (5.42–5.99) | 31.3% |
| 2 | Portable | 8.44 (8.11–9.20) | 5.88 (5.53–6.50) | 30.3% |
| 2 | Subgroups | 8.18 (8.01–8.66) | 5.68 (5.52–6.02) | 30.6% |

The staged control uses portable kernels on both devices. Subgroups
in the table describe the automatic path. Fresh calls saved about
30–31% here. The 5.68 ms subgroup result remains 1.91 ms above the
3.77 ms CGAL control. Use the retained pair for four operations.
The earlier mixed-batch measurements used a different frame policy.

### Follow-up on the public path

Use `encode_one` as the production measurement and `encode_pair`
followed by one selection as the complete control. Keep instrumentation
for forced retries separate from the shipped schedule.

1. Repeat [mixed batches and sustained throughput](#mixed-batch-latency-and-sustained-throughput)
   with the public allocation, frame guard and readback contract. Measure
   time through the slowest report and bytes retained for donors.
2. Reduce the cost of late recovery on those jobs. Trace discarded work,
   complete split, linking, classification and indexing. Compare portable
   workgroups and supported subgroups.
3. Address the [oversized rows](boolean_one_shot_study.md) using separate
   source-key and ring limits. Preserve input epochs, donor identity,
   requested region, capacity diagnostics and the full Fast control.
