# How much checking does a mesh Boolean need?

In these 3.7a–e measurements, “preview” means construction through
indexing. “Checked” includes solid preparation. See the
[current API](mesh_booleans.md) for independent calls. Reproduce the
original CLI and CSV mode labels at `3a31568`.

**Keep the diagonal repair. Check triangle
quality on the selected output when an intermediate sliver would have
stopped the whole job.** On 134 real placements the last change took
compact A minus B from 51 to 66 checked results. Using wide storage
raised that to 74. The [four selections](boolean_slivers.md) share
a single subdivision. A preview still needs final validation before
it can serve as a solid.

## Production combinations

Use [the public API](mesh_booleans.md#choose-construction-work).
We repeated the mixed batches with the actual shipping configurations.
All rows retain repair, orientation checks and cross-operand contacts.
The reference runs an exhaustive scan. The other three use
`Runtime::with_contact_reuse` and `corefine_for_selection`. Only the
last row moves vertices, via `short_edge = 1./256.` at model extent 3.
No fallback retries are included.

| Public route | Indexed | Checked | Total preview s | Total checked s | Checked ms per success |
|---|---:|---:|---:|---:|---:|
| Compact reference | 51 | 51 | 3.76 | 5.37 | 105.3 |
| Compact with reuse and deferred quality | 91 | 66 | 4.26 | 6.17 | 93.5 |
| Wide with reuse and deferred quality | 112 | 74 | 5.44 | 7.49 | 101.1 |
| Wide, same checks plus short-edge cleanup | 112 | 92 | 5.50 | 7.69 | 83.6 |

[Three readings per batch](boolean_shipped.csv) with rotated order,
one warmup and identical precomputed operands per variant. We sum
batch medians over 134 attempted jobs. Dividing by the number of
certified differences accounts for wasted work on refusals. It is
a measure of throughput on this mix. For single-job latency compare
[the same 51 jobs](#where-the-time-goes). All 32 separate box
controls passed in each configuration.

The [production parity test](../tests/support/seam/batch/corpus/effort.rs)
compares both public scans against the measured subdivision in each
layout. It checks split and classification reports, live corners and
their weights, piece indices, neighbor links, region sides, output
reports, indexed geometry and provenance for each of four selections.
The independent audit also checks all returned production candidates.
The selected-edge trial independently verifies the displacement budget
on the wide corpus. The [analytic controls](../tests/support/booleans.rs)
exercise an XOR with space for only one slot, stale jobs and a small
box straddling a single face of a much larger cube. In that last case
the intermediate fan fails the original quality cutoff. Intersection
and reverse difference each give half the small box's volume. Union
and forward difference keep the slivers and fail solid capture.

### Successive cuts

[Full-pipeline controls](boolean_reuse_chains.csv) compare strict
quality with and without reuse. Each chain performs nine checked
differences, keeps the cutters prepared and recaptures every result
that becomes the next operand. These times include initial preparation,
rebase, intervening recaptures, final checks and live output readback.
The recorded time is the median of three whole chains. Additional
CPU comparisons run outside the timer.

| Workload | Reference ms | Reuse ms | Reference verify ms | Reuse verify ms |
|---|---:|---:|---:|---:|
| Nine holes | 887.5 | 794.1 | 234.5 | 140.1 |
| Nine carving operations | 689.9 | 587.5 | 201.8 | 100.9 |

The profiler compares reports and live outputs against the reference
at every step. Each step starts from a certified operand. These data
give no license to chain previews or skip recapture.

## Where the time goes

Each row starts from the same two prepared, certified inputs. We ran
one workgroup per pair or output per stage on an Apple M1 Max with
[strict Metal math](numerical_contract.md) and fast math disabled.
These are warmed, instrumented measurements on external power. We
repeated the timed runs after switching to a supply that sustained the
load. Only the reruns are included. Compare paired jobs within each run.

The [singleton study](boolean_effort_times.csv) starts before encoding
intersection discovery and includes new cuts, subdivision, verification,
classification, selection, indexing, queue submission and a blocking
report readback. The checked endpoint adds topology construction, solid
capture and validation. Both exclude operand preparation, compilation,
full mesh readback, profiler resolution and independent CPU audit.
The two endpoints start from scratch. Never add the preview time to
the checked time. After warming both, alternate direction and rotate
the starting case. Take the median of three readings per placement,
then the median and nearest-rank 95th percentile across placements.

| Construction | Preview p50 / p95 ms | Checked p50 / p95 ms | Indexed / 134 | Checked / 134 | Total preview / checked s |
|---|---:|---:|---:|---:|---:|
| Compact reference | 120.6 / 207.4 | 163.6 / 293.7 | 51 | 51 | 11.59 / 14.17 |
| Compact, defer quality | 120.3 / 207.3 | 164.2 / 294.2 | 91 | 66 | 16.13 / 19.61 |
| Wide, defer quality | 130.4 / 215.8 | 172.1 / 303.4 | 112 | 74 | 20.59 / 24.54 |
| Reference, omit fragment contacts | 75.2 / 133.2 | — | 51 | — | 9.13 / — |
| Defer quality, omit fragment contacts | 75.7 / 135.8 | — | 91 | — | 10.97 / — |

Percentiles compare the **same 51 original successes**. Totals sum all
134 medians including refusals. No retries here. More complete work
on jobs previously refused early raises the total. Including those
attempts, the three checked policies spent 278, 297 and 332 ms per
certified result respectively. Choose wide up front when the extra
yield justifies [its storage](boolean_width.md#storage-contract).

The median of the 51 individual speed ratios was **1.375×** for the
ordinary preview versus the checked reference. Median GPU time for
building and checking the output was 42.3 ms. Dropping independent
post-split contacts as well bought **2.24×**. Even then we spent
23.3 ms in the verifier, down from 68.0 ms. It still compares keys
and positions, checks directed edges, verifies crossing order and
builds neighbors and twins for classification.

### Reliability at each shortcut

The [timed audit](boolean_effort.csv) and [isolated controls](boolean_isolate.csv)
use the same placements. Each indexed difference went through both
the ordinary output checks and the [independent audit](boolean_slivers.md#what-we-can-conclude)
outside the construction timer. There were no legitimate empty
differences in this set. All returned differences passed the CPU
checks for closed connected vertex fans, edge incidence, nonzero
area, absence of unintended contact and shell orientation. All
resolved the sampled far probes without disagreement. Near probes
occasionally disagreed **even for the reference**. These are sampled
occupancy comparisons. No global fidelity bound follows from them.

| Mode in CSV | Change from compact reference | Indexed | Strict output checks passed | Near mismatches / probes |
|---|---|---:|---:|---:|
| `strict` | None | 51 | 51 | 150 / 9,766 |
| `links` | Skip post-split contact predicates | 51 | 51 | 150 / 9,766 |
| `thin` | Defer intermediate altitude test | 91 | 66 | 271 / 17,454 |
| `lean` | Both | 91 | 66 | 271 / 17,454 |
| `fast` | Both, also skip diagonal repair | 72 | 37 | 191 / 13,754 |
| `wide_thin` | Defer quality, 32 corners | 112 | 74 | 336 / 21,508 |

- A gentler intermediate altitude cutoff of 1/65,536 (`floor`)
  produced 85 candidates and 65 checked differences. Deferring
  altogether preserved one more checked result. Every route retained
  strict stored orientation and representability checks.
- Omitting repair with all contact checks (`raw`) gave the same 72
  candidates as `fast`. It lost 20 of 51 baseline certificates and
  gained six. Even the previews lost 11 baseline jobs. On the 40
  remaining common jobs, `fast` reached 67.4 / 105.1 ms. This is a
  different population from the 51 above.
- For each links-only variant the live link and side digest, indexed
  mesh and provenance digest, and output check disposition matched
  its fully verified counterpart. A missed collision outside this
  sample could still change classification. **Keep this experimental.**
  The diagnostic finish writes no live epoch and retires its mesh
  even after all output checks succeed. The `solid_check` column
  records that diagnostic result. The `certified` flag stays false
  for every construction that omitted contact tests.

## Can we inherit unchanged contacts?

These measurements use the `workgroup-bench` variant. A separate test
instruments the verifier and requires a positive number of contact
tests skipped on two disjoint boxes.

[Connectivity-based collision culling](https://sgvr.kaist.ac.kr/~sungeui/paper/spm08.pdf#page=1)
uses surface structure to eliminate redundant tests. Our much narrower
[identity test](../shaders/workgroup/reuse_contacts.wesl) has a useful
advantage. The old operand was already certified. A pair of unchanged
triangles in that operand has already passed its contact test.

During the normal face scan, require one original triangle in original
order, no cut flags, identical local vertex IDs, absent opposite keys,
and identical position bits. Check the capture, slot, epoch, solid report
and bounds on immutable source buffers. Keep one bit per row for the
first 4,096 rows in 512 bytes of workgroup memory. Synchronize before
using the bits. Fall back to a full contact test for missing evidence
or rows beyond the mask. Every cross-operand test and every changed
pair still runs. Directed topology and work limits stay in force.
The control kernel independently mutates position bits, both keys,
order, flags, counts and epoch and tries truncated tables.

We alternated current and deliberately stale epochs in the same 32-job
dispatch. Only the current rows could acquire bits. The 4,096-row
window covers both operands in these [reduced models](boolean_corpus.md).
For larger pairs A comes first, so an A with at least 4,096 rows
leaves B with no proof bits. This limits the saving.

| Compact, original quality | Verify GPU p50 ms | Preview p50 / p95 ms | Checked p50 / p95 ms | Checked total s |
|---|---:|---:|---:|---:|
| Exhaustive | 68.3 | 120.1 / 208.1 | 163.6 / 297.4 | 14.22 |
| Adaptive BVH | 70.2 | 122.2 / 210.0 | 166.2 / 299.6 | 14.31 |
| Reuse proved contacts | 47.9 | 101.5 / 183.3 | 145.4 / 252.1 | 13.23 |

The [separate comparison](boolean_identity_times.csv) took two readings
per endpoint with reversed order. These percentiles use the same
51 jobs as above, totals include all 134. Reuse improved checked wall
time on 51 of 51 with a median paired speedup of 1.12×, including the
proof cost. [Split statuses, fault codes, classifications, output
decisions and digests](boolean_identity.csv) matched the reference
across successes and refusals. Keep the [BVH option](boolean_adaptive.md)
for ordered inputs with favorable traversal costs.

We also reran [whole-face retriangulation](boolean_retile.md) on
remaining precision failures after allowing thin intermediates.
It recovered one additional preview, Teapot minus Blub on X.
Three thin triangles remained. The checked count stayed at 66.

## Mixed batches

[Three readings per endpoint](boolean_mixed.csv), using one workgroup
per job per stage. The first 16 batches each contain eight different
placements. The last batch contains six. Each batch reserves the largest capacity
needed by a member. The 32 identical box pairs form a separate control.
Each preview's audit preceded the timed rounds. Warm results must
match the timed reports and reuse must match the reference's live
vertices, indices and all pending and final reports.

| Construction | Batch preview p50 / p95 ms | Batch checked p50 / p95 ms | All 134 preview / checked s | 32 boxes preview / checked ms |
|---|---:|---:|---:|---:|
| Compact reference | 215 / 310 | 316 / 460 | 3.74 / 5.34 | 14.1 / 19.3 |
| Reuse proved contacts | 191 / 300 | 290 / 446 | 3.32 / 4.90 | 14.1 / 19.7 |
| Compact, defer quality | 252 / 580 | 378 / 727 | 4.77 / 6.64 | 14.3 / 19.3 |
| Wide, defer quality | 341 / 706 | 455 / 846 | 6.03 / 8.03 | 14.3 / 19.5 |
| Defer quality, omit contacts | 162 / 363 | — | 2.97 / — | 6.0 / — |
| Also omit repair | 131 / 210 | — | 2.37 / — | 5.8 / — |

Reuse improved 17 of 17 checked batch medians, saving 8.3% on total checked
wall time. The box control hardly moved. Counts of indexed and checked
real outputs matched the singleton results. Every indexed difference
again passed the independent embedding and far-sample checks. With
17 batches the nearest-rank p95 is the slowest batch.

## What changes with scale?

[Four frame controls](boolean_frames.csv) pair Bunny with Teapot on X,
cable guide on X, pin holder on Y and roller on Z. Run each at the
original extent 3, half scale, a translation by 0.125 on each axis
and double scale translated by −0.25 on each axis. Check the exact
representability of all transformed input points. Their coordinate
spacing ranges from 2⁻²¹ to 2⁻¹⁹. A short-edge limit of one quarter of
that spacing never edited a mesh. At 256 times the spacing the four
controls had zero, one, two and zero collapses respectively, preserved
across transforms. Teapot and roller passed the solid check in every
frame. The other two kept thin triangles.

[Separate submissions](boolean_frames_times.csv) measured preparation
including CPU topology, upload, solid capture and report readback.
Display and later validation each include their own report readback.
The report-only sample repeats the first read on an idle queue and
includes a new encoder and submission. All timings use the wide
deferred path without cleanup, three rounds in each frame.

| Result | Readings | Prepare p50 ms | First display p50 ms | Later validation p50 ms | Idle report p50 ms |
|---|---:|---:|---:|---:|---:|
| Checked | 24 | 31.38 | 257.95 | 75.56 | 0.32 |
| Capture refused | 24 | 35.54 | 193.42 | 3.48 | 0.34 |

A capture refusal cuts short downstream checks. The rows describe
different placements and cannot establish a speedup.

## What does a distance budget buy?

Early matching and selected-edge cleanup spend tolerance in different
places. We swept them independently. We always started from the same
certified operands. No chain accumulated several budgets.

### Moving rims before the cut

[Schmidt and Brochu](https://damassets.autodesk.net/content/dam/autodesk/www/autodesk-reasearch/Publications/pdf/adaptive-mesh-booleans.pdf#page=3)
move and remesh paired boundaries. [Biermann and colleagues](https://cims.nyu.edu/gcl/papers/biermann2001abo.pdf#page=6)
insert missing counterparts. Our [proposal sweep](boolean_drift.csv)
compares the existing direct ring, partial loops, adaptive band,
local zipper, band with zipper and curve matcher. It does not implement
an unconstrained remesher. Each receives 0.1, 0.2, 0.4 or 0.8 units of
travel per operand at extent 3, with a 30° normal limit. A proposal
alone never authorizes a weld. Replay promising proposals from clean
inputs with the ordinary geometric checks and fallback.

None of the 3,216 real trials produced a whole or partial proposal.
The direct and partial matchers each paired up to 27 vertices on some
jobs, and the band matcher reached 29. Local agreements did not close
all required rims. The combined band and zipper hit a work limit five
times. All other attempts reported incomplete matching or excessive
distortion. Turning up the distance alone never removed a residual cut.
The positive control did produce a partial weld. The deliberately
colliding control retried from the originals. Both produced a checked
difference and passed independent audit. Keep partial welding and the
additional matchers experimental.

### Changing the selected seam

[Unreal's mesh Boolean](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/GeometryCore/Operations/FMeshBoolean?application_version=5.5)
exposes controls for short edges and simplification. In our [cleanup
trial](boolean_trim.csv), each of 112 wide, deferred A minus B candidates
starts from one immutable classification. Each edit has its own preview
and independent audit. One round can collapse short seam edges, or also
simplify nearly planar edges within 1°. No attribute stream is present
in this corpus. The existing guarded-attribute tests cover protected
corners separately.

A [polyhedral envelope](https://doc.cgal.org/latest/Surface_mesh_simplification/)
can test whole triangles. For these particular contractions we can
check a simpler correspondence using
[vertex displacement](https://faculty.cc.gatech.edu/~jarek/papers/Fans.pdf#page=3).
Use the original piece ID and corner
order of each retained triangle to recover the map from every old
vertex to one new vertex. Check that all its surviving corners agree.
Check that the removed triangles map to retained edges or vertices and
that every output triangle appears in the correspondence. Each point
on a retained triangle and its image use identical barycentric weights.
Their distance is bounded by the largest vertex displacement. The same
argument covers collapsed triangles in the forward direction and all
retained triangles in reverse.

The CPU checks squared distances against the squared limit on the
fixture grid. The requested `limit` therefore bounds two-way distance
for **that cleanup step on those meshes**. The CSV's `bound` reports
the maximum vertex displacement rounded to the nearest `f64`. It can
round slightly down. This measure says nothing
about error before cleanup or how well a modified mesh preserves small
features. It does not apply to arbitrary zippering, retiling or snapping.

| Limit at extent 3 | Edited / 112 | Collapses | Extra checked | Checked / 134 | Near mismatches / probes |
|---|---:|---:|---:|---:|---:|
| None | 0 | 0 | 0 | 74 | 336 / 21,508 |
| 1/65,536 | 7 | 8 | 4 | 78 | 340 / 21,508 |
| 1/4,096 | 54 | 101 | 13 | 87 | 360 / 21,508 |
| 1/256 | 102 | 736 | 18 | 92 | 313 / 21,514 |
| 1/64 | 103 | 1,044 | 16 | 90 | 341 / 21,508 |

All 74 previously checked jobs passed at every tested distance.
All 896 trials passed the CPU embedding audit. The 1° simplifier
added no edits here. Larger limits can produce fewer successful
results. In this sample the best yield came at 1/256, about 0.13%
of model extent. A caller must explicitly permit the change.
The ordinary far probes move outward by twice the requested budget
in addition to their original offset. No far disagreements or
unresolved probes occurred. The near probes stay at one third of
a grid unit. Edited meshes have different faces and sample points.

## Reproduce

Prepare the [ten accepted models and two refusal controls](boolean_corpus.md),
including the optional research fixture. Each log must contain one
complete test and the expected model fingerprints. The importer checks
the fixture identities, counts, mode comparisons and timing endpoints.
Run on a Mac with sufficient external power and the pinned wgpu fork.

```sh
export MOPMESH_CORPUS="$PWD/prior_art/boolean-corpus"
export MOPMESH_STANFORD_RESEARCH=1
run_corpus_trial() {
    cargo test --locked --release --features workgroup-bench --test flat_cuts \
        "corpus::$1" -- --ignored --nocapture --test-threads=1
}
run_effort_matrix() {
    MOPMESH_EFFORT="$2" MOPMESH_REPEATS="$3" \
        run_corpus_trial effort::time_corpus > "$1.log" 2>&1 &&
        python3 -B tools/boolean_corpus/effort.py "$1.log" "docs/boolean_$1"
}
run_effort_matrix effort strict,links,thin,lean,fast,wide_thin 3
run_effort_matrix isolate strict,links,thin,lean,raw,fast,floor,wide_thin 0
run_effort_matrix identity strict,guarded,reuse,retile 2
run_corpus_trial effort::source_proof_inputs
run_corpus_trial effort::never_certify_links
run_corpus_trial effort::public_selection_quality
run_corpus_trial effort::mixed::shipped > shipped.log 2>&1
run_corpus_trial effort::mixed::mixed_effort > mixed.log 2>&1
run_corpus_trial effort::frame_controls > frames.log 2>&1
run_corpus_trial effort::trim_slivers > trim.log 2>&1
run_corpus_trial drift::seam_distance > drift.log 2>&1
for trial in mixed frames trim drift shipped
do
    python3 -B tools/boolean_corpus/effort_trials.py "$trial.log" "docs/boolean_$trial.csv"
done
python3 -B tools/boolean_corpus/effort_summary.py
MOPMESH_BENCH=1 MOPMESH_CASES=blocks1,blocks64,LargeLocal,LargeDisjoint,bore64_32,Pocket,Chains \
    MOPMESH_MODES=default,reuse MOPMESH_REPEATS=3 \
    cargo test --locked --release --features workgroup-bench --test flat_cuts \
        verification::profile -- --ignored --nocapture --test-threads=1 > chains.log 2>&1
python3 -B tools/boolean_verification.py chains.log > docs/boolean_reuse_chains.csv
```
