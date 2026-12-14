# Choosing the Boolean split width

**Start compact for small memory use. Choose wide for jobs known to
need 25–32 corners on a source triangle.** Adaptive is an option when
density is unknown and wide storage fits. In the measured batches it
won a little overall against wide, and lost every batch that retried.
Both wider policies recovered five valid differences. Neither relaxes
the precision or final validation requirements.

```rust
use mopmesh::workgroup::{BooleanOp, SplitPolicy};

// Reserve the maximum combined source face count of any job in the batch.
let split = cuts.corefine_with_policy(source_capacity, SplitPolicy::Adaptive)?;
let pair = split.classify()?;
cuts.encode(&mut encoder);
split.encode(&mut encoder);
pair.encode(&mut encoder);
let ab = pair.construct(BooleanOp::Difference, output_capacity)?.encode(&mut encoder);
let checked_ab = ab.prepare_geometry()?.validate_solid()?.encode(&mut encoder);
```

`cuts.corefine(source_capacity)` still selects `Compact`. No new Cargo
feature is required. As with [all direct operations](mesh_booleans.md),
use immutable captures, check the final report, and consume only valid
output slots. Reuse the pair for other selections. The early seam
matcher and its exact fallback still use compact rows. The wider
policies apply to direct corefinement. They support selection with
cleanup and [adaptive fragment verification](boolean_adaptive.md).

## Storage contract

| Policy | Corners | Pieces | Face bytes | Link bytes | Label stride |
|---|---:|---:|---:|---:|---:|
| Compact | 24 | 43 | 1,472 | 688 | 43 |
| Wide | 32 | 59 | 1,984 | 944 | 59 |
| Adaptive | 32 | 59 | 1,984 | 944 | 59 |

Every job in a dispatch uses the same stride, including compact successes
in an adaptive batch. Source bases are exact multiples of the requested
capacity (minimum one). `split.layout()`, `pair.layout()` and
`ab.layout()` agree. Compile custom WESL consumers of wide faces,
links or labels with the `wide_split` feature, including
[attribute transfer](../examples/shaders/workgroup_boolean.wesl).
Keep six bits for the local piece number in an origin or neighbor ID.
Use `layout.pieces()` for the dense stride of [classification tables](classification.md).
The 64-byte reports have the same shape. Typed `prepare_readback()`
uses the matching decoder. When reading raw buffers pass the layout to
`from_bytes_with_layout` for refinement, classification and Boolean
reports. The ordinary `from_bytes` assumes compact, including when
decoding a failed classification's witness.

## What gets retried

Each stage uses one workgroup per ordered pair. The
[adaptive split](../shaders/workgroup/corefine.wesl) works as follows.

1. Compute exact intersections once. Run the compact face algorithm
   into wide rows. Each lane processes its own strided list and stops
   at its first failure. A lane at the width limit can inspect up to
   one additional bounded list of candidate IDs to count distinct
   non-corner keys on that face. Three original corners leave 29 free.
2. Mark a failed job only when every observed failure is a width
   failure and no inspected face is already too large. The private
   mark uses the reserved word of the intermediate failed report.
   There are still eight storage bindings. The CPU never reads the
   decision. A later face can still fail.
3. In a second dispatch, unmarked workgroups exit together. For a
   marked job, recheck the captures, rebuild the candidate index and
   keep the successful prefix of each lane. Recompute from that lane's
   first failure to the end, including rows that might contain stale
   data from a previous run. The lane count and ownership are identical
   in both passes. This replaces the marked report.
   In the worst case one failing lane pays three bounded candidate
   scans, one for the compact pass, one for the count and one for
   the retry. Each permits up to 262,144 rows.
4. Verify the resulting subdivision once. Classification, selection,
   optional cleanup, topology checks and final validation are unchanged.
   A refusal exposes no geometry.

Splitting out exceptional work also appears in
[gDel3D's treatment of uncertain predicates](https://www.comp.nus.edu.sg/~tants/gdel3d_files/gDel3D.pdf#page=5).
Our decision concerns local capacity. Both attempts use the same
arithmetic and rounding checks.

## Measurements

Apple M1 Max on AC power, strict Metal math and fast math disabled.
[Batch medians](boolean_width.csv) cover 134 real A minus B placements
in 17 batches of up to eight. After an untimed warmup, the three
policies ran in all six orders. Each timing starts with prepared solids
and includes candidate generation, cuts, all split dispatches, verification,
classification, selection, final validation and report readback.
The table sums the per-batch medians. Buffer figures are the largest
single batch's retained candidate pairs, cuts, faces, links, labels,
sides and three final reports (intersection, verification and
classification). They exclude the intermediate 64-byte split report
per job, preparation, temporary scratch and output storage.

| Policy | Valid | Wide jobs | Wall sum | Split GPU sum | Largest retained batch |
|---|---:|---:|---:|---:|---:|
| Compact | 51 | 0 | 5.393 s | 1.609 s | 60.98 MiB |
| Wide | 56 | 134 | 6.233 s | 2.140 s | 76.66 MiB |
| Adaptive | 56 | 8 | 6.148 s | 2.058 s | 76.66 MiB |

Adaptive saved 1.35% in aggregate against wide. The median paired
saving was 0.27%, with nine wins in 17 batches. In the six batches
with retries it cost a median 5.41% extra. The eleven without retries
saved a median 0.99%. On a separate batch of 32 box pairs, wall times
were 19.05, 19.21 and 19.49 ms respectively. Small differences on one
GPU are weak evidence for a general speed advantage.

The [singleton study](boolean_retry.md) could allocate wide storage
after a CPU decision. The GPU route reserves that storage for every
job, including jobs that never widen. It adds 896 retained bytes per
source slot over compact, plus 64 bytes of classification scratch.
The performance and memory results from the two studies are not
interchangeable.

Warmups compare geometry, origins, weights and reports with the
selected reference. All wide successes also have to succeed under
adaptive. Every successful difference passes an independent integer
contact audit. A separate test puts all five recovered pairs after
a compact box job and reuses their classification for union,
intersection and both differences. All 20 results passed the contact
audit and matched the [earlier triangle counts](boolean_retry.md#does-each-recovered-pair-support-all-four-operations).
The largest absolute volume identity residual was 2.53 × 10⁻⁷ cubic
units. The test also checks replay and recapture.
A separate through-hole fixture exercises a compact success, a successful
retry, a retry refused on precision and a veto above 32 corners without
the optional meshes. The [cleanup tests](../tests/support/seam/cleanup.rs) check repeated
short-edge removal and attribute locks at nonzero offsets.

## Reproduce

The [shared benchmark helpers](../tests/support/seam/batch/corpus/differences.rs)
select the intersecting size-three placements and use the same
candidate capacity, report comparison and timer for each policy on
the same jobs. The [host retry reference](boolean_retry.md#reproduction)
retains its intermediate report readback. The indexed trace and
legacy verification controls use the production verifier entry
point with different WESL features. The Oloid and planet gear fail
input capture. A separate test requires both to refuse publication
under all three split policies.

Use the [corpus setup](boolean_corpus.md) and its environment variables.
For the full matrix include the opt-in Stanford research fixture.

```sh
MOPMESH_WIDTH=6 cargo test --locked --release --features workgroup-bench --test flat_cuts corpus::width::batched_width -- --ignored --nocapture --test-threads=1 >width.log 2>&1
python3 -B tools/boolean_corpus/width.py width.log >width.csv
cargo test --locked --release --features workgroup-bench --test flat_cuts -- --ignored --nocapture --test-threads=1 corpus::differences::capture_refusals corpus::width::wide_operations corpus::width::retry_gate corpus::width::reject_compact cleanup::reused_pair_and_batched_rows booleans::wide_provenance
```
