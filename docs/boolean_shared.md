# Shared verification for batched partial welds

**Schedule known full cuts alongside partial welds.** The shared
schedule removes the previous penalty for one known full cut in
a batch of partial welds. A weld that fails during verification
still costs a second round. Keep partial welding experimental.
Production `match_seams` still requires a complete weld.

## Results

All three modes use direct triangle mesh difference. **Local** is
production. **Mixed** cuts and verifies the residual contacts of
partial welds before processing all ordinary full cuts. **Shared**
puts both kinds of cut through the same stages.

A partial job has one weldable pocket and one separate cut. In a
known full cut the two pockets are too close for the proposal, so
the matcher knows before verification to use the entire candidate list.
A collision job has a thin cavity that defeats a provisional weld
during verification. In both one-exception workloads all other jobs
are partials. Varied repeats a block of two complete welds, one
partial and one known full cut.

These are forward / reverse wall medians in milliseconds per batch,
using fresh plans. Each order has six measurements per case and
mode. Negative percentages mean less wall time.

| Workload | Pairs | Local, ms | Mixed, ms | Shared, ms | Shared vs Local |
|---|---:|---:|---:|---:|---:|
| All partial | 1 | 97.5 / 95.3 | 80.1 / 80.1 | 80.7 / 79.0 | −17.3% / −17.1% |
| All partial | 16 | 179.3 / 177.1 | 144.0 / 142.3 | 142.9 / 141.1 | −20.3% / −20.3% |
| All partial | 32 | 180.0 / 183.7 | 148.0 / 150.8 | 146.3 / 148.1 | −18.7% / −19.4% |
| Larger, all partial | 16 | 382.4 / 397.4 | 323.8 / 336.6 | 320.8 / 332.5 | −16.1% / −16.3% |
| One known full cut | 4 | 103.9 / 104.4 | 143.7 / 144.4 | 102.7 / 103.2 | −1.2% / −1.2% |
| One known full cut | 16 | 186.9 / 186.8 | 217.3 / 216.9 | 173.5 / 172.8 | −7.2% / −7.5% |
| One known full cut | 32 | 189.8 / 184.4 | 220.5 / 217.9 | 175.9 / 171.1 | −7.3% / −7.2% |
| Varied | 4 | 112.6 / 113.0 | 151.8 / 152.1 | 111.7 / 112.1 | −0.8% / −0.8% |
| Varied | 16 | 192.8 / 194.7 | 188.1 / 188.5 | 177.6 / 180.9 | −7.9% / −7.1% |
| One collision | 4 | 241.0 / 246.4 | 344.8 / 350.9 | 342.9 / 348.4 | +42.3% / +41.4% |
| One collision | 16 | 345.8 / 356.2 | 444.3 / 456.1 | 442.7 / 458.8 | +28.0% / +28.8% |

In the 32-pair case with one known full cut, Shared saved 7% of
wall time against production and 20.2–21.5% against Mixed. The two
experimental schedules sent the same 1,712 candidate pairs to the
cutter, made the same 688,334 reported comparisons and produced
20,778 output triangles. The gain came from when the work ran.

## Where verification time went

These are GPU timestamp medians. The second dispatch for Shared
is still present even if all its groups are masked. For Local, there
is only one verification dispatch. Medians are computed independently.

| Workload | Mode | First, ms | Second, ms | Total, ms |
|---|---|---:|---:|---:|
| 31 partial, 1 known full cut | Local | 92.96 / 91.65 | — | 92.96 / 91.65 |
| 31 partial, 1 known full cut | Mixed | 74.98 / 73.89 | 46.83 / 47.15 | 122.21 / 121.00 |
| 31 partial, 1 known full cut | Shared | 84.98 / 83.50 | 0.08 / 0.08 | 85.06 / 83.57 |
| 15 partial, 1 collision | Local | 153.41 / 157.50 | — | 153.41 / 157.50 |
| 15 partial, 1 collision | Mixed | 131.99 / 135.66 | 108.03 / 111.27 | 240.03 / 247.03 |
| 15 partial, 1 collision | Shared | 132.43 / 138.65 | 108.19 / 111.80 | 240.77 / 250.95 |

The known full cut can now run concurrently with the residual cuts.
In the collision case only the first verifier can establish that the
provisional weld is invalid. The second round then has to run a
full cut for that pair. Both partial-weld schedules paid for it.

## Reusing the allocation

These trials keep the pair plans and allocate new output meshes.
They separate the effect of scheduling from the cost of creating the
temporary buffers. The one-known-cut speedup and the collision
penalty both persisted.

| Workload | Pairs | Local, ms | Mixed, ms | Shared, ms |
|---|---:|---:|---:|---:|
| All full welds | 16 | 63.1 / 65.4 | 63.2 / 65.9 | 63.6 / 65.6 |
| All partial | 16 | 177.4 / 174.8 | 141.7 / 139.6 | 141.6 / 140.3 |
| One known full cut | 16 | 184.3 / 184.2 | 212.9 / 212.2 | 170.2 / 170.2 |
| Varied | 16 | 187.3 / 191.6 | 180.5 / 186.5 | 175.0 / 178.5 |
| One collision | 16 | 346.1 / 349.6 | 443.0 / 447.2 | 443.8 / 448.0 |

## What shares memory

The [shared path](../tests/support/seam/batch/shared.rs) runs the
same cutter, subdivision and fragment verifier as the regular
workgroup Boolean. The first dispatch of each stage accepts jobs
from two paths. It can cut every original candidate for an ordinary
miss, or just the unclaimed candidates for a provisional weld. The
merge step only touches provisional welds.

| Pair after matching | First round | Second round | Final report |
|---|---|---|---|
| Complete weld | Masked | Masked | Certified by the seam checker |
| Known full cut | All candidates | Masked | First verdict, including refusals |
| Successful partial | Remaining candidates plus the weld | Masked | Verified combined pieces |
| Rejected partial | Failed combined attempt | All original candidates | Second verdict |

The second round is still encoded. A masked workgroup can write
its own inactive report. It cannot overwrite live triangles or links.
An independent [restore pass](../tests/shaders/seam_restore.wesl)
selects the first verdict for an ordinary cut. Classification and final
certification still run. Neither a queue shared across jobs nor a CPU
decision is needed between stages.

The filter reads original headers and face pairs from separate backups
while writing the shorter lists. The matcher's workspace is free
after the seam check. A [saved face](../tests/shaders/seam_saved.wesl) needs 128
bytes for three corners, one triangle and the row metadata. These fit
inside the existing 672 bytes per input face. The current partial
matcher rejects insertions, collapses and simplification. If that
restriction changes, revisit the single-triangle representation and
the lifetime of neighbor links.

At 1,024 candidate slots per pair, Shared adds 8,192 bytes of candidate
IDs and four 64-byte reports per pair. Two reports are for measurement.
These figures describe extra buffer capacity above the production
matcher. They exclude the existing matcher, output allocations, small
driver and binding overhead, and any alignment beyond the requested
buffer sizes.

| Inputs per batch | Separate verification | Shared verification |
|---|---:|---:|
| 16 × 1,036 triangles | 42.0 MiB | 132 KiB |
| 32 × 1,036 triangles | 84.0 MiB | 264 KiB |
| 16 × 2,316 triangles | 84.2 MiB | 132 KiB |

## Design references

[PBRT's wavefront renderer](https://www.pbr-book.org/4ed/Wavefront_Rendering_on_GPUs/Mapping_Path_Tracing_to_the_GPU)
routes different kinds of work into common downstream stages.
[Apple's GPU scaling guidance](https://developer.apple.com/videos/play/wwdc2022/10159/)
explains why a dispatch with few groups can leave cores idle.
[The gDel3D thesis](https://argos.vu/wp-content/uploads/2016/12/gdel3d_thesis.pdf#page=89)
separates routine predicate evaluation from expensive cases. Here
the decision concerns a whole pair. Both rounds keep the existing
predicates. Each group owns its slot throughout a dispatch. Between
stages, the encoder orders storage reuse. This respects the
[workgroup scope of WGSL barriers](https://www.w3.org/TR/WGSL/#sync-builtin-functions)
and [WebGPU dispatch usage scopes](https://www.w3.org/TR/webgpu/#usage-scopes).

## What to test next

First measure how often combined verification rejects partial
welds on real meshes with the usual zero-degree turn limit. The
forced collision here uses a ten-degree limit. If retries are
frequent enough, check whether a proposed weld would intersect a
nearby wall of the same operand before combined verification.
[Brochu and Bridson](https://epubs.siam.org/doi/10.1137/080737617)
use collision checks to decide when to abandon a proposed mesh edit.
For MopMesh, first test the moved seam triangles against unchanged
triangles whose boxes overlap their new positions. Reuse the existing
seam checker where possible. Treat this only as a reason to reject
the proposal early. Retain combined verification and final output
certification on every accepted partial weld.

The forced cavity illustrates a cost. It says nothing about the
frequency of such failures in real models. Measure the extra work
on successful welds as well as the savings on collisions before
deciding whether to add this check.

## Test conditions

The [batch profile](../tests/support/seam/batch/profile.rs) runs A
minus B on prepared synthetic pairs. Each pair has separate input
slots even when its geometry is identical to a neighbor's. Each
stage uses one workgroup per pair or output. This is batch throughput
on one Apple M1 Max on AC power. It does not establish how one
larger pair would scale across groups.

The main loop uses a resolution of `n=4` or `n=8` per side.
The smaller partial case uses 258 vertices on the slab and 266 on
the cutter, including its second block. That is 524 vertices and
1,036 triangles per pair. The larger partial case has 578 and 586
vertices, 2,316 triangles together. The single-pocket full-weld
control uses 258 vertices on each side. The CSV records total input
vertices and the padded per-job face capacity separately.

The settings match [the earlier study](boolean_batches.md#timing-and-verification).
The distance limit is 0.1, the short-edge threshold is 1/64, and
each pair has 1,024 candidate slots. The normal turn limit is zero
except for collision batches. Those allow ten degrees so a proposed
weld reaches a cavity and fails verification. Strict Metal math is
enabled and fast math is off. Verification uses 256 lanes. Final
validation follows the production width policy.

### Checks

The [ten-job test](../tests/support/seam/batch.rs) covers union,
intersection and difference, changing the job order in the same
allocation. It includes a collision, a stale epoch, a self-pair,
a disjoint pair and two accepted partial welds. It compares the
final reports, live position bits, triangle indices and provenance
against the separate schedule and individual runs. The two schedules
also agree on live split corners, pieces and neighbor links. The
capacity test swaps a successful partial and a refused full split in
a buffer with an odd face stride. The refusal retains its capacity
report and publishes no mesh.

Each timed configuration first runs a separate full readback and
audit. The harness checks routing in both rounds, volume on these
fixtures and closed topology. It checks a representative of each
repeated shape against the integer triangle intersection oracle.
Shared and Mixed must agree on the resulting geometry and final
reports. A failed first pass can stop at a collision, so its check
count may differ between schedules. Both recorded 430,948 checks
in the 16-pair collision batch in both orders.
During timing, each schedule has a warm-up and six measurements per
order. All four report buffers must match the warm-up bit for bit.
The three modes rotate through the first, middle and last timing
positions. The second run reverses both mode order and the cases
within each sweep.

### Reading the timings

Fresh timings start with allocating the pair plan. Reuse timings
re-encode the same plan, including matching. Both allocate the
output, build it, certify it and wait for report readback. Input
preparation, full geometry readback, timestamp resolution and the
separate audits are outside the clock. The GPU copies that preserve
headers, candidates and diagnostics count toward wall time. Compute
pass timestamps exclude the copies.

The [CSV](boolean_shared_timings.csv) contains one row per mode,
configuration and order. Stage times are medians in milliseconds per
batch. The last two columns separate the two verification dispatches.
Local has one dispatch. For Mixed the first is residual-only. For
Shared it includes known full cuts. The second includes any masked
workgroups. `filtered_*` times are subsets of the totals for the
first filtered round in Mixed and Shared. Filter, merge, commit and
restore are included in `resolve`. Counters come from the untimed
audit and include a failed combined attempt when present. Medians
of individual stages need not sum to a median total.

## Reproduce

On a Metal host, run the tests and each timed order separately.
Include both standard output and standard error in the two log files.

```sh
cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 seam::batch::
MOPMESH_BATCH=6 cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 seam::batch::profile:: > forward.log 2>&1
MOPMESH_BATCH=6 MOPMESH_REVERSE=1 cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 seam::batch::profile:: > reverse.log 2>&1
python3 tools/boolean_shared.py forward.log reverse.log > boolean_shared_timings.csv
```
