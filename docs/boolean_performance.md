# Boolean performance on the M1 Max

The [roadmap](../ROADMAP.md) targets one warm prepared subtraction with
fresh storage and attribute donors in **3.5 ms**. The measured median is
**5.38 ms**, 1.88 ms above that target. Use the one-shot dispatch for
one ranked Fast selection at zero tolerance. If all four operations are
needed, building a complete pair once costs 9.88 ms including the four
selections, against 19.45 ms for independent calls.

## Reproduce the comparison

Run the [benchmark](../examples/boolean_performance.rs) on an adapter with
20 storage bindings per compute stage. It accepts the directory containing
the prepared `bunny.off` and `teapot.off`. It checks both file fingerprints.
The [preparation recipe](https://github.com/phayes/pecania/tree/530c591e800ca2d48ffa13793ec75b6e2917f971/tools/boolean_corpus)
and [checksums](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/tools/boolean_corpus/prepared.sha256)
are archived. Use the Stanford bunny only under its research terms.
The example downloads nothing. No research mesh is included here.

```sh
cargo run --release --locked --features workgroup-gpu --example boolean_performance -- prior_art/boolean-corpus
cargo run --release --locked --features workgroup-gpu --example boolean_performance -- prior_art/boolean-corpus --portable
```

The December 2026 run used wgpu 31.0.0 with Metal on an Apple M1 Max,
256 lanes, [strict arithmetic](numerical_contract.md) and wide rows.
The first command enables Nibe subgroup collectives. The second uses the portable
implementation on the same GPU. The Rust staged kernels use portable
collectives in both. No other GPU backend was measured.

The placement is `bunny,teapot,3,x` with the bounds centered, the longest
axis scaled to 3 and the model and offset rounded separately on a 2⁻²⁰
grid. Both operands are captured and validated before timing. They have
900 and 1,250 faces. Each selection has room for 1,024 box candidates,
2,150 source rows and 4,096 output triangles. Subtraction finds 989
candidates and 223 transverse segments and produces 781 vertices and
1,562 faces. There is no additional cleanup tolerance.

Time starts before encoder creation and includes planning, allocation,
recording, submission and waiting for all mesh reports. Positions, indices
and donor data stay on the device. The example uses four warmups and
24 measured samples per schedule with rotating and reversed order.
For the paired comparison below, the same timing loop ran 48 measured
rounds per build after four warmups. An external driver alternated the
original and final processes in ABBA order between rounds. Synchronization and sample
logging were outside the timer. The p95 is the 46th ordered sample.
All outputs are checked for the expected counts and operation. Outside
timing, the first run checks all seven mesh properties
on every output and recaptures and validates each schedule's subtraction.
The cold first call on the original checkout took 29 seconds, almost
entirely pipeline creation. Keep the capture and its pipelines alive.

| Operation | Original | Final | Final p95 | Portable original | Portable final | Portable final p95 |
|---|---:|---:|---:|---:|---:|---:|
| Fast with donors, fresh | 5.683 | 5.376 | 6.159 | 5.771 | 5.473 | 6.098 |
| Fast with donors, workspace | 5.421 | 5.133 | 6.101 | 5.489 | 5.327 | 5.964 |
| Geometry only, fresh | 5.512 | 5.272 | 5.847 | 5.622 | 5.360 | 5.947 |
| Geometry only, workspace | 5.218 | 5.015 | 5.452 | 5.279 | 5.106 | 5.886 |
| Staged complete Fast | 8.537 | 8.500 | 9.514 | 8.523 | 8.568 | 9.471 |
| Staged Verified | 13.925 | 13.875 | 14.559 | 13.880 | 13.963 | 14.796 |
| Four results from one complete Fast pair | 9.963 | 9.881 | 10.414 | 9.878 | 9.983 | 10.841 |
| Four independent Fast calls | 20.452 | 19.453 | 20.293 | 20.922 | 19.879 | 20.793 |

Values are medians in milliseconds unless marked p95. The original control used
[9e2edb9](https://github.com/phayes/pecania/tree/9e2edb9c68b98a39a6c7b3d1c0e66fe348ac01a6)
with the same benchmark harness, inputs and output checks.

The median reduction on the target was 5.4%. In the first 24 rounds,
the original and final medians were 5.683 and 5.301 ms. In the second 24
they were 5.684 and 5.453 ms. The final call finished faster in
41 of 48 paired rounds. The original ranged from 5.296 to 6.452 ms and
the final build from 5.027 to 6.251 ms. A separate run of the unchanged
example on the final checkout measured 5.595 ms and a development run
before the last cleanup measured 5.266 ms.

With portable collectives, the same subtraction improved by 5.2% and
won 36 of 48 rounds. The portable staged and retained medians increased
by 0.05 to 0.11 ms. Neither build showed a consistent improvement for
those schedules.

The [earlier 5.44 ms result](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/roadmap_boolean_corefinement.md#beating-cgal)
pooled three separate runs. Small differences across runs can be noise.
The [decision log](failed_experiments.md) gives the isolated comparisons,
including regressions on other inputs.

## Where the time goes

A diagnostic build of the original shader stopped the workgroup at successive
uniform boundaries. Median GPU timestamps over twelve samples were 0.88 ms
through box traversal, 1.49 through exact cuts, 2.29 through vertex selection,
2.32 through unchanged rows and queue construction, 3.98 through cut rows,
4.29 through indexing and 4.70 through the final fan checks. These are
**cumulative** measurements. The extra control flow can change compilation.
Another 16-sample breakdown attributed about 0.95 ms to ring triangulation.
Of the 187 touched rows only three exceeded 16 corners. The largest had 31.
None required a hole bridge, general arrangement or repair in this placement.

The largest remaining cost is assembling and triangulating selected rows.
Even eliminating the entire vertex phase in this profile would leave
the compute pass above the wall-time target. Independent jobs can fill
more of the GPU. They cannot shorten the serial walk of a single difficult
row. Keep the single writer and the complete retry for now.

### What changed

- [Uncut triangles](../shaders/boolean/internal/boundary_vertices.wesl) connect
  original vertices on the same side of the other closed solid. Exclude
  point, area and unsupported events first. Atomic minima build a forest
  of decreasing vertex IDs. Each lane reads at most twelve parents.
  A self-parent supplies one decision. An unfinished walk gets its own
  query. This reduced 432 in-bounds queries to 54 on the target. Each
  kept vertex still uses its own original position and output ID.
  The forest fits in existing per-job scratch. It never crosses operands.
- [Crossing conversions](../shaders/boolean/cuts.wesl) are shared
  between directed segments. A transverse crossing is interior to a
  single face on one operand and lies on a shared edge on the other.
  Reversing the edge swaps the integer terms in `edge_crossing` and
  leaves the numerator and denominator unchanged. Convert the departing
  endpoint, then copy its preview to the matched incoming record. Only
  one lane writes each incoming slot. A storage barrier precedes use.
  Exact key and incidence checks still apply. Complete recovery can begin
  with an incomplete cache, so it always rounds its own exact constraints.
- Removed a redundant routing scan, the superseded selected-cell attempt
  and experimental controls. A direct walk still supports islands, holes
  and overflow pages. A failed attempt hands the intact exact cuts to
  complete Fast. The [dispatch contract](boolean_dispatch.md) and the
  independent checks in Verified still apply. A successful Fast report
  alone cannot certify the requested region.

### Ideas from the three local implementations

| Reference read | What it suggested | Decision |
|---|---|---|
| Manifold `6141fa33`, `src/boolean3.cpp`, `Winding03_` | Classify a connected region of unbroken edges once. | Share vertex decisions on untouched faces with a bounded walk. A shortcut for separated bounds failed its end-to-end comparison. |
| BoolMesh `951372e`, `src/boolean03/{mod,kernel03}.rs` and `src/triangulation/ear_clip.rs` | Try a fixed +Z ray and cheaper searches for vertices that obstruct an ear. | Keep the nearest box exit, symbolic ties and bounded blocker scan. Neither change improved the whole operation consistently. |
| Trueform `9c39e59e`, `include/trueform/csg/graph/make_census_classes.hpp` and `include/trueform/arrangement/planes/finalize_plane_piece_tickets.hpp` | Concentrate work on touched faces and preserve unchanged rows. | Keep the compact cut-row queue and optional sparse retained pair. Partial row stores and implicit geometry did not repay their overhead. |

These were design references. No source was ported. All three checkouts
were read only. No CPU library is a dependency of the package or example.

## Recovery and batches

| One fresh job, ms | Wall | Record | Submit | Wait | Readback | GPU | p95 wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 5.275 | 0.161 | 0.031 | 5.076 | 0.001 | 4.417 | 6.074 |
| Forced early | 8.814 | 0.179 | 0.035 | 8.582 | 0.002 | 7.857 | 10.057 |
| Forced late | 11.792 | 0.188 | 0.035 | 11.578 | 0.001 | 10.831 | 12.444 |
| Complete staged Fast | 8.305 | 0.281 | 0.044 | 7.975 | 0.001 | 7.248 | 8.832 |

For the diagnostic measurements, duplicate input slots held identical
bunny data. One forced complete construction before vertex selection.
Another discarded a successful direct attempt after indexing and forced
complete construction from the same cuts. On the original shader, early
and late recovery took 8.00 and 11.19 ms of compute time. For the final
shader the extra cost of discarding the direct result is 2.97 ms of
GPU time. No route override is included in production. Point or area
events already route early. A cycle without an original edge can bound a
valid island, so its presence alone cannot justify abandoning the walk.

An additional diagnostic run on the final shaders used the same uniform
stops, 24 warm calls per stop. Rows through indexing force the early
route. The last two rows are separate runs. Neither configuration
removes independent checks from Verified.

| Last completed step | Subgroup GPU ms | Portable GPU ms |
|---|---:|---:|
| Box candidates | 0.838 | 0.846 |
| Exact cuts | 1.412 | 1.435 |
| Full split on both operands | 4.327 | 4.424 |
| Link and check the complete Fast split | 6.449 | 6.400 |
| Classify components | 7.614 | 7.607 |
| Select | 7.754 | 7.841 |
| Index the complete result | 7.999 | 7.911 |
| Direct result through fan checks | 4.410 | 4.486 |
| Discard direct result and recover | 10.833 | 11.008 |

Rebuilding the two-sided split and its links accounts for about 5 ms
after the exact cuts. The direct attempt has no discarded-side mesh to
reuse for those checks. Keep the full retry independent of the provisional
selection. There is no consistent advantage here to requiring subgroups.

### Choose a batch size

Submit **256 jobs at a time** if you have the memory, or at least 64. Small
batches leave most of a large GPU idle. Median milliseconds on the M1 Max:

| Jobs per submission | Temporary memory | 256 jobs | 1,024 jobs |
|---:|---:|---:|---:|
| 16 | 0.13 GB | 134 | |
| 32 | 0.27 GB | 70.5 | |
| 64 | 0.54 GB | 62.3 | 224 |
| 128 | 1.1 GB | 53.1 | 207 |
| 256 | 2.1 GB | 49.5 | 192 |
| 512 | 4.3 GB | | 187 |

Each result takes another 0.26 MB with room for 4,096 triangles. A smaller
output capacity saves memory but no time. A smaller GPU should need smaller
batches to stay busy, so measure on your own.

- **Use one workspace.** Submit each batch without waiting for the one before it. All of them can share the workspace, because the GPU runs them in order. A second workspace needs twice the temporary memory and was no faster.
- **[Recycle results](mesh_booleans.md#reuse-temporary-storage) you no longer need.** This saved 1 to 6% for batches of 128 or more, and nothing clear below that.

These times come from the [Crater reference](../tools/crater_reference/README.md) and
its `batches` command. Each job subtracts a teapot at a different position.

To see how full the GPU is, its `occupancy` command runs copies of a single job.
This M1 Max has 24 GPU cores:

| Jobs per submission | Time per submission | Time per job |
|---:|---:|---:|
| 1 | 3.8 ms | 3.76 ms |
| 4 | 4.1 ms | 1.02 ms |
| 8 | 7.9 ms | 0.99 ms |
| 32 | 7.9 ms | 0.25 ms |
| 64 | 12.5 ms | 0.20 ms |
| 128 | 24.7 ms | 0.19 ms |
| 256 | 45.5 ms | 0.18 ms |

If every core ran one job at a time at full speed, a job would take 3.76 / 24 = 0.16 ms.
Batches of 256 come within 14% of that. From 8 to 32 jobs the time does not change, so
smaller batches leave cores idle.

### Batch throughput

The measurements below used at most 16 jobs per submission, which is too few to
fill this GPU. Use them to compare recovery costs, not to choose a batch size.

For 512 independent subtractions on prepared inputs, two workspaces
took **0.622 ms per indexed result**. Divide median batch wall time
by the number of indexed outputs. Include time spent on refused jobs
and on filling and draining the queue. Use [single-call latency](#reproduce-the-comparison)
to estimate how long an isolated request takes.

The fresh, one-workspace and two-workspace schedules used about 305 ms
of GPU time each for the 512 ordinary jobs. Two workspaces let the
host submit the next batch before collecting the previous reports.
This comparison varies the schedule on the same kernels. See the
[batch roadmap](../ROADMAP.md#optimize-boolean-batches) for open work.

The [full batch table](boolean_batches.csv) includes 8, 32, 128 and 512
requests, four schedules and the number of indexed outputs. Each combination
had one warmup and twelve samples in rotating order. The p95 is the slowest
of twelve. The repeated subtraction forced late recovery on zero jobs, one
job, one eighth, half or all jobs. The staged control always constructs
both sides. Repeated forced routes use the same geometry as that control.

A separate stream repeated eight jobs, rotating their slots. In order these
were subtraction, separated operands, subtraction, coplanar boxes,
transverse boxes, a box with an interior loop, subtraction and a stale
epoch. Six went direct, one routed early and the stale pair returned
`NoPair`. Refusals cost time and earn no output. The preflight compared
reports, positions, indices, origins, keys and donor weights between
isolated and reused 16-job batches and compared forced recovery and the
coplanar result with complete construction. Each timed report was checked
against its isolated reference after accounting for the slot offset.

| 512 requests | Indexed | Median ms | p95 ms | GPU ms | ms/indexed result | Indexed/s |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 512 | 504.0 | 533.2 | 304.5 | 0.984 | 1016 |
| Workspace | 512 | 434.6 | 444.2 | 306.0 | 0.849 | 1178 |
| Two workspaces | 512 | 318.6 | 332.5 | 305.6 | 0.622 | 1607 |
| Workspace, one eighth late | 512 | 542.3 | 569.8 | 414.9 | 1.059 | 944 |
| Workspace, half late | 512 | 732.0 | 791.5 | 601.2 | 1.430 | 699 |
| Workspace, all late | 512 | 938.2 | 1039.6 | 789.5 | 1.832 | 546 |
| Complete staged Fast | 512 | 598.3 | 623.2 | 384.3 | 1.169 | 856 |
| Mixed, workspace | 448 | 337.9 | 450.1 | 195.1 | 0.754 | 1326 |
| Mixed, two workspaces | 448 | 238.7 | 346.1 | 206.7 | 0.533 | 1877 |
| Mixed, staged | 448 | 527.9 | 592.9 | 307.7 | 1.178 | 849 |

With one workspace, late recovery on one eighth of requests cost
542.3 ms, below the staged control's 598.3 ms. At one half it cost
732.0 ms. These forced cases illustrate the cost of retrying work.
The runtime cannot predict how many jobs will need recovery.

Each submission contains at most 16 independent jobs. Fresh and workspace
runs wait after every submission. Two workspaces overlap at most two
submissions, including fill and drain. Eight jobs fit in a single submission.
The timer stops when the last report is available. Recording includes job
upload, planning, allocation and copies to staging. Submit measures the
CPU queue call. Wait covers polling through the map callback. Readback
covers copying mapped bytes and unmapping. GPU time sums the first-to-last
compute pass interval per submission. It overlaps wait time. Medians of
the individual columns need not add to the total.

From the [binding sizes](boolean_dispatch.md#storage-buffers), a one-shot
job uses `504C + (1984 + 28P)F + 80M + 88` bytes with wide rows, including
the job, counts and 64-byte report. At C = 1,024, P = 59, F = 2,150 and
M = 4,096 this is 8,661,264 bytes plus 20 bytes of shared options per
dispatch. Sixteen live jobs need 132.16 MiB and two sets need 264.32 MiB.
The face table retained for donors is 4,265,600 bytes per result.
These are logical sizes for active bindings. They exclude prepared inputs,
idle comparison buffers, timestamp queries, readback and driver allocations.
Actual device high-water marks, compiler spills and occupancy were unavailable.

## Preparation and CPU controls

### Starting with indexed arrays

Times below include rebuilding topology, publishing positions, capturing
features and spatial trees and computing a fresh Fast subtraction. The
indexed input buffers were already on the GPU. The compared batches shared
one `Runtime` and one 256-lane `TriangleBuilder` to reuse pipelines.
The test alternated the ordinary placement and the separated cutter.
Each column gives a median in milliseconds over 16 warm calls.
Checked runs include explicit solid validation on every rebuilt operand.
Other runs use the caller's solid precondition on the same known inputs.

| Capture strategy | Overlap | Separated |
|---|---:|---:|
| Rebuild both together | 7.058 | 3.395 |
| Rebuild and validate both together | 25.623 | 21.924 |
| Rebuild both separately and pack | 8.599 | 4.849 |
| Rebuild and validate both separately and pack | 43.014 | 39.018 |
| Keep validated A, rebuild B and pack | 7.310 | 3.472 |
| Keep validated A, rebuild and validate B and pack | 25.899 | 21.921 |

Recreating the runtime and triangle builder for each capture pushed
the overlapping two-input rebuild to 107.27 ms even after warmup.
`GpuBatch::allocate_empty` creates a [new runtime](../src/workgroup/gpu.rs).
Use [`Runtime::allocate_empty`](../src/workgroup/gpu/defaults.rs) when
the workload repeatedly replaces inputs. A geometry workspace alone
cannot recover the cost of repeatedly setting up pipelines.

Packing the separate captures with `pack_with` retained 344,064 bytes.
The following separate medians each include a submission and blocking
readback over 32 trials. Building and capturing both resident inputs
took 2.143 ms. Validating a captured pair of solids took
18.937 ms. Validating the seven output properties took
109.118 ms. Recapturing and validating the subtraction
took 41.360 ms. Reading the complete output allocations
for positions, indices and origins (256 KiB) took 0.395 ms.

Preparing a dense reusable Fast pair through its classification report
cost 7.959 ms. Additional selections with their own output and
report reads took 0.889 ms for difference, 0.783
for intersection, 0.829 for reverse difference and 0.961
for union. Four independent readbacks cost extra compared with the
single submission in the headline four-result comparison. The live
wide faces, side table and classification report use 4,773,064 bytes,
excluding descriptors, original attributes and temporary storage.

### Prepared host comparisons

The following medians include indexed host output in each library's
native precision. CGAL includes working copies and conversion to doubles.
Manifold forces evaluation and exports `MeshGL` with distinct source face
IDs. Trueform uses prepared membership, links and trees with zero extra
tolerance. None of these runs computes Pecania's barycentric donor rows.
CPU and GPU memory residency, rounding, validation and provenance differ.
The GPU did not reach the fastest CGAL result in this comparison.

| CPU library | One difference, ms | Four results, ms | Four-result method |
|---|---:|---:|---|
| CGAL 6.1.1, double constructions | 3.798 | 4.743 | One corefinement |
| CGAL 6.1.1, exact constructions | 3.979 | 5.368 | One corefinement |
| CGAL `172aae39f21`, double constructions | 4.102 | 5.005 | One corefinement |
| CGAL `172aae39f21`, exact constructions | 5.486 | 6.880 | One corefinement |
| Manifold `6141fa33`, TBB | 1.285 | 5.064 | Four evaluations |
| Trueform `9c39e59e`, one thread | 1.977 | 2.133 | One graph and four extractions |
| Trueform `9c39e59e`, ten threads | 2.689 | 2.835 | One graph and four extractions |

Local C++17 drivers used Clang, `-O3 -DNDEBUG -fno-fast-math -ffp-contract=off`,
the same placed OFF inputs and two blocks of 36 timed samples each.
The second block reversed library order. CGAL and Manifold had four
warmups per method and Trueform had five. The two CGAL 6.1.1 double
difference block medians were 3.824 and 3.755 ms. CGAL success and
counts were checked on every call. For each Manifold and Trueform block,
the first single and four-result exports had paired directed edges,
positive signed volume and no mismatches against the input region on
2,048 seeded probes per export. Setup alone took 0.866 ms on Manifold
and 0.346 or 0.202 ms on Trueform at one or ten threads respectively.
See the [earlier CPU study](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_trueform_study.md)
for the interfaces and precision differences.

## Correctness and limits

- Verified all twelve original file checksums. Ran 66 model combinations
  in fixed operand order at three offsets and two scales, plus twelve
  near copies. Each placement ran both differences, intersection and
  union. All **1,632 reports** matched the original byte for byte with
  subgroup and portable collectives. The 1,114 indexed results also
  matched on active positions, triangles, origins, key pairs and weights.
  Excluded unused capacity and private diagnostic words. Of 518 `NoPair`
  results, 512 involved rejected gear or oloid inputs. Near copies of
  teapot and blub account for the other six. These cases remain unsupported.
- For 540 outputs, checked that the source vertices and triangle lists
  matched the existing CGAL exact-construction reference inputs.
  Each output and the CGAL export agreed with the two input solids at
  256 seeded double-precision ray probes apiece, 138,240 probes in total.
  The largest absolute signed-volume discrepancy against CGAL was
  1.09 × 10⁻⁷. The largest coordinate discrepancy reconstructing a donor
  corner from the source and its weights was 1.65 × 10⁻⁶.
- On the target, integer ray tests at sampled face centroids offset along
  the dominant normal axis by 16 units of 2⁻²¹ agreed on 194 of 194
  points. At offsets of one third of that grid unit, **three of 194**
  disagreed with the requested difference, both before and after the
  change. Rounding the boundary still affects membership that close
  to a face. The broader sample cannot rule out small local errors.
- Repeated five subtraction chains. Four finished nine cuts each,
  including the nine through holes (448 faces), a carved slab (580)
  and two difficult placements (616 each). The fifth reproduced the
  known refusal at step seven. All 42 indexed steps passed all seven
  checks. The largest absolute volume error was below 1.44 × 10⁻⁵
  and the largest donor coordinate error was below 2.13 × 10⁻⁵.
- Exercised 30 box jobs at contact and at gaps or overlaps of one and
  eight representable steps, with three scales and two cleanup budgets.
  The twelve overlapping results passed the six solid checks and missed
  projection quality. With explicit cleanup, a one-step overlap changed
  from 36 to 34 faces and gained about 4.87 × 10⁻⁷ in normalized volume.
  Keep motion opt-in. No tolerance, precision or validation policy changed.
- The [seam comparisons](failed_experiments.md#checking-the-retained-seam-matcher)
  cover matching, three and seven extra samples per interval, protected
  attributes and a motion budget too small to weld.
