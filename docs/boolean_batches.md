# 3.6m follow-up. Partial welds in batches

**Follow-up.** [Shared verification](boolean_shared.md) runs known
full cuts alongside proposed partial welds in the same dispatch.
It keeps an exact retry available for an actual failure. The timings
below describe the earlier, separate schedule at `8d840bd`.

**Keep partial welding experimental.** On this Apple M1 Max, retaining
the primary weld saved time when every pair could use it. One ordinary
full cut among those pairs reversed the gain at every tested batch
size from 4 to 32.
The public [independent boundary matcher](boolean_matching.md) keeps
its complete-weld requirement.

Each pair owns one workgroup at each stage, even in a batch of 32.
Both paths operate on triangles directly. The benchmark never splits
one pair across groups.

## Results

**Local** is the production matcher. **Mixed** is the experiment
that can keep a whole welded loop while cutting the remaining
contacts on that pair. Both tables in this section use fresh plans
on prepared inputs. Values are forward / reverse medians in milliseconds per
batch. Negative changes mean less time. Each result comes from six
timed repetitions in that order.

| Workload | Jobs | Local, ms | Mixed, ms | Wall time change |
|---|---:|---:|---:|---:|
| All partial | 1 | 96.4 / 96.4 | 80.6 / 81.1 | −16.4% / −15.9% |
| All partial | 4 | 100.6 / 100.2 | 85.0 / 84.2 | −15.5% / −16.0% |
| All partial | 16 | 177.5 / 182.3 | 145.2 / 145.4 | −18.2% / −20.3% |
| All partial | 32 | 178.9 / 184.1 | 146.7 / 150.8 | −18.0% / −18.1% |
| Larger, all partial | 16 | 383.6 / 398.2 | 326.0 / 336.6 | −15.0% / −15.5% |
| One retry, rest partial | 4 | 106.2 / 103.4 | 145.7 / 143.9 | +37.1% / +39.2% |
| One retry, rest partial | 16 | 185.9 / 179.4 | 216.3 / 208.8 | +16.3% / +16.4% |
| One retry, rest partial | 32 | 192.9 / 189.1 | 226.1 / 220.1 | +17.2% / +16.4% |

At 32 partial jobs, throughput rose from 174–179 to 212–218 pairs
per second. With one ordinary retry, the same comparison went from
166–169 to 142–145 pairs per second. These are synthetic shapes on
one device. The only change between the two workloads is replacing
one of the independent cutters with a nearby cutter on one pair.

**The fraction of partial welds is a poor predictor.** The table
below shows the change in wall time for three mixes. Each `varied`
block of four jobs includes two full welds, one partial and one retry.

| Jobs | All partial | One retry, rest partial | Varied |
|---:|---:|---:|---:|
| 4 | −15.5% / −16.0% | +37.1% / +39.2% | +35.5% / +35.2% |
| 8 | −19.4% / −19.3% | +15.1% / +15.9% | −6.2% / −2.5% |
| 12 | −17.6% / −19.5% | +16.1% / +15.9% | −3.0% / −2.9% |
| 16 | −18.2% / −20.3% | +16.3% / +16.4% | −2.6% / −2.9% |
| 24 | −18.7% / −18.7% | +16.6% / +17.2% | −2.1% / −3.7% |
| 32 | −18.0% / −18.1% | +17.2% / +16.4% | −2.2% / −2.3% |

For comparison, with one partial and **three full welds**, four
jobs took 110.1 / 109.6 ms for Local and 95.7 / 92.8 ms for Mixed.
In the all-full and all-retry controls, Mixed cost an extra 0.2% to
2.4% with fresh plans. The small differences are descriptive. No
hardware-independent break-even point follows from these timings.

There is a step between four and eight jobs. Local took about 100 ms
for four partial jobs, 178–179 ms for eight and 179–184 ms for 32.
At eight, final checks rose from 31 ms to 58–59 ms as the validation
width changed. Fragment verification also rose from 45 ms to 89–91 ms
at a fixed 256 lanes. The width change alone cannot explain this.
The sweep did not isolate the cause. A similar step in Local with
one retry makes the extra verification less expensive as a percentage
of batch time at eight jobs.

## Why fewer cuts can take longer

A **full** job has one blind pocket that both modes weld. A
**partial** job adds a second, separate cutter to that pocket.
Local, the public `match_seams` path, needs a complete weld. It
uses the original exact cut for this job. Mixed keeps the first
weld and cuts the remaining contacts. A **retry** job places the
second cutter too close for the mixed proposal. Both paths use a
full exact cut. These fixtures have 1,024 or 1,036 input triangles
per pair for `n=4`. The larger `n=8` partial job has 2,316.
The parameter `n` is the number of samples per side of the main loop.

Only complete, independent loops qualify. Any insertion, collapse,
simplification or contact spanning the two regions disqualifies a
partial weld. The experiment filters the remaining candidate pairs
into a second allocation, cuts them, then copies the weld into the
resulting subdivision. It checks the entire combined
subdivision before masking the original exact job. If the proposal
fails, the job still has its untouched candidates. No job needs a
verdict from its neighbors.

The four-job `varied` case has two full welds, one partial and one
retry. Mixed reduced the candidate pairs sent to the exact cutter
from 440 to 272 and the reported comparisons from 61,462 to 54,902.
Yet the GPU had to run two substantial verification passes one
after the other.

| Stage in the four-job batch | Local, ms | Mixed, ms |
|---|---:|---:|
| Cutting | 0.46 / 0.47 | 0.63 / 0.63 |
| Subdivision | 12.7 / 12.9 | 18.1 / 18.2 |
| Fragment verification, total | 45.2 / 45.2 | 79.6 / 80.0 |
| Of which residual verification | 0 / 0 | 35.4 / 35.2 |
| Final checks | 30.8 / 30.5 | 30.1 / 30.0 |

Local verifies the two exact jobs in the same dispatch. Mixed
verifies the combined weld and residual cut first. Only after that
does it verify the ordinary retry in a second dispatch. The filter,
merge, commit and resolve steps together took about 0.12 ms in
Mixed. Verification and subdivision account for most of the extra
wall time.

With 16 partial jobs and no retries, Mixed reduced candidate pairs
sent to the cutter from 3,456 to 768. The total comparison count
fell from 445,056 to 340,096 and output triangles from 11,872 to
10,336. Verification dropped from 90 / 93 ms to 75 / 74 ms. The
final checks also benefited, falling from 59 / 60 to 45 / 46 ms.

## Extra storage

Every job in Mixed reserves a second set of candidate pairs, cuts,
split faces and neighbor links. For each batch the additional payload
in bytes is

```text
jobs × (1,024 × (8 + 496) + face_capacity × (1,472 + 688))
```

This excludes small reports, parameters and driver overhead. It
measures reserved payload. Actual peak residency can differ. Even if the
job welds completely, its second workspace is still allocated. At
16 jobs, this is 41.6 MiB for all full welds, 42.0 MiB for the
small partial batch and 84.2 MiB for the larger one.

| 16 jobs, existing plan | Local, ms | Mixed, ms |
|---|---:|---:|
| Full welds | 65.9 / 64.7 | 66.5 / 64.6 |
| Partial welds | 175.0 / 176.7 | 140.5 / 143.9 |
| Varied | 191.7 / 188.6 | 185.1 / 181.6 |

Reusing the plans keeps the same reserved payload. It leaves most
of the difference between modes intact.

## Design tested in the [follow-up](boolean_shared.md)

Route a known full cut and a proposed partial weld through the same
cut, split and verification dispatches. A full-cut job would supply all
its candidates. A partial job would supply its unclaimed candidates
and merge its welded faces before verification. Each job would still
have its own workgroup. Keep the original candidates intact for a
second full pass only when a speculative merge or its verification
fails. A failed verifier must still lead to an exact retry or a refused
result. Classification and final certification stay in place.

The aim is to eliminate a second expensive dispatch for a known full
cut. The slowest full-cut workgroup could still determine how long
the first dispatch takes. Measure the result before adding a policy.
In particular, keep the proposed faces alive until merge, and use
separate reports so a masked retry cannot overwrite a verified job.
Never use original contact stamps for moved rows. Check untouched
full cuts and refused partials against today's exact outputs, including
links and provenance, before timing.

[Laine, Karras and Aila](https://research.nvidia.com/sites/default/files/pubs/2013-07_Megakernels-Considered-Harmful/laine2013hpg_paper.pdf#page=6)
measured the cost of separating GPU work into stages for path tracing.
[Manifold](https://github.com/elalish/manifold/wiki/Performance-Considerations)
discusses the cost of scheduling independent Boolean jobs.
[Apple's guidance on scaling compute workloads](https://developer.apple.com/videos/play/wwdc2022/10159/)
describes how a dispatch with too few groups can leave GPU cores
idle. The question here is whether dispatching the same operation
twice leaves too few active groups in each dispatch. The measurements
here separate those passes. They do not measure hardware occupancy.

## Timing and verification

The [harness](../tests/support/seam/batch/profile.rs) runs A minus B
on an Apple M1 Max on AC power. Each input pair is a separate capture,
including repeated copies of the same shapes. Every stage for a pair
uses one workgroup. Other pairs can run concurrently. No device-wide
mesh operation or CPU decision between stages is needed.

Both paths use `metal_strict_math` with fast math disabled, 64 lanes
for matching, 256 for fragment verification and the ordinary validation
width policy. The two output checks that change width use 256 lanes
for one or four jobs and 128 for eight or more. The allowed motion
from each donor is 0.1. The short-edge threshold is 1/64 and the face
turn limit is zero. Each job reserves 1,024 box-pair slots. Its face
capacity is the largest sum of the two input face counts in the batch. Output
capacity adds 1,400 faces per job.

The clock starts after input preparation. Fresh trials allocate the
job table and both the proposed and fallback workspaces, including
the additional residual plan for Mixed. Reuse trials re-encode an
existing pair plan. Both allocate a fresh Boolean output, run through
final certification and wait for four 64-byte reports per job. Both
exclude geometry readback, extra diagnostic readback and resolving
the timestamp queries. Separate untimed runs read the full geometry
and check the residual headers. The earlier [one-pair study](boolean_strips.md)
included more setup and readback.

The main matrix and retry sweep ran separately. Each configuration
has a warm-up followed by six measurements per mode and order.
The modes alternate which goes first. The second
run reverses both the configuration list and the starting mode.
Each timed set of report words must match the corresponding warm-up.
The [CSV](boolean_batches_timings.csv) shows medians per batch.
Stage columns are GPU timestamps. `cuts`, `split` and `verify` include
both the residual and fallback dispatches. `resolve` includes filter,
merge and commit. The six `residual_*` columns isolate those passes
and the residual cut, split and verification within these totals.
Do not add them to the other columns. `checks` adds the seam and
fallback comparison counters. A welded seam and a full subdivision
have different sets of faces to check.

The [correctness test](../tests/support/seam/batch.rs) compares ten
jobs in one allocation with singletons for difference, union and
intersection. It reverses the caller's job table and then restores it.
Each arrangement runs twice. This changes a slot from a partial weld
to a full weld and back. A collision that fails combined verification
sits between two successful partial welds. The other cases include
opposing boundaries, short-edge edits, two exact retries, disjoint
operands, a stale epoch and a self-pair. The collision test allows
ten degrees of normal change to reach the verifier.

The test compares live position bits, triangle indices, source piece
IDs and reports after normalizing slot offsets. It checks candidate
and face bases separately. Successful results must be closed. The
singleton results also pass the integer triangle intersection oracle.
For a partial weld, the reference is the public matcher's full exact
retry. The tests require fewer pieces and a volume difference below
1e-6 on these fixtures. Other jobs must reproduce the public result,
including the rejected partial weld.

## Reproduce

These two-mode commands describe `8d840bd`. The current harness
adds Shared as a third mode, includes forced collisions and reuses
plans for additional cases. See the [current instructions](boolean_shared.md#reproduce).

```sh
cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 seam::batch::
MOPMESH_BATCH=6 cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 seam::batch::profile::
MOPMESH_REVERSE=1 MOPMESH_BATCH=6 cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 seam::batch::profile::
```
