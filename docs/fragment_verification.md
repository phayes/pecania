# Fragment verification in one workgroup

**Current default.** The verifier scans all rows and shares exact
contact by fragment ID. The production shader and the benchmark's
`default` now use the schedule called `once` in the original measurements.
Use `directed` for the two-sided reference. For spatially ordered
inputs, [guarded BVH selection](boolean_adaptive.md) is now available
through `Runtime::with_adaptive_verification`. The count-only policies
below are experimental. See the [failure contract](corefinement.md) for behavior
at a limit. The historical CSV files retain their original labels.

## 2a. Where the time goes

**Exact contact dominates on all six workloads.** Traversal also matters
on the dense pocket and on the [mixed seam](boolean_rounds.md#where-the-time-went-on-dual-dense).
There it takes about one third of verification. The 64-sided bore
spends less than 3% on the box pass.

GPU milliseconds, medians of six measured rounds per run. Each cell
gives forward / reverse starting order. These are cumulative times for
one verification dispatch on the same frozen split. They exclude
construction, classification, final validation and readback.

| Workload | Fragments | Directed checks | Boxes | Boxes + links | Full |
|---|---:|---:|---:|---:|---:|
| 8-sided bore | 192 | 5,312 | 0.19 / 0.19 | 1.49 / 1.49 | 9.64 / 9.64 |
| 64-sided bore | 1,312 | 75,692 | 2.28 / 2.29 | 15.33 / 15.16 | 104.26 / 104.03 |
| Local cut | 584 | 11,302 | 1.12 / 1.12 | 3.65 / 3.65 | 28.44 / 28.47 |
| Disjoint | 524 | 8,716 | 0.99 / 1.00 | 2.53 / 2.53 | 20.10 / 19.94 |
| Dense pocket | 6,400 | 128,206 | 105.84 / 120.43 | 121.91 / 145.52 | 339.42 / 359.67 |
| Mixed seam | 5,756 | 107,164 | 103.83 / 124.72 | 121.76 / 140.55 | 334.11 / 352.19 |

For the mixed seam the incremental cost of calling `triangle_contact`
was about 212 ms in both runs. On the bore with 64 sides it was 89 ms.
These differences estimate what removing work could save. They include
branching and memory effects. Halving the calls need not halve the time.
On the mixed seam the busiest lane handled 518 candidates and 132,365
charged visits. The 64-sided bore had 619 candidates on its busiest lane
despite the much smaller total.

### How the probe works

The [harness](../tests/support/seam/fragment.rs) first verifies the split
with the ordinary pipeline. The [probe](../tests/shaders/fragment_probe.wesl)
then replays that immutable subdivision in one 256-lane workgroup.
The mixed case includes the merged rows after partial snapping and
residual splitting. A runtime parameter selects the stopping point
within one compiled shader. This limits changes in register allocation
between measurements. See [Apple's shader guidance](https://developer.apple.com/videos/play/tech-talks/111373/)
and the separation of traversal and triangle tests in
[gProximity](https://gamma-web.iacs.umd.edu/GPUCOL/gProximity.pdf).

- **Boxes** includes preflight, lane assignment, traversal, closed box
  filters, candidate checksum and scratch writes. It stops before
  loading the partner's keys or constructing its local frame.
- **Links** adds feature keys, directed neighbors, seam flags, coincidence
  and the exact crossing-order check.
- **Full** adds the exact triangle contact predicate.

Each mode checks candidate counts, charged visits and a checksum per
lane against the other modes. The checksum detects differences but
cannot prove equality of candidate sets. The two link-producing modes
also compare warmup neighbors with the ordinary result. No coincident
faces bypass contact on these fixtures. Reduced modes clear the verdict.
No probe binds an output report usable for classification. Scratch
links are private and discarded.

### Reproduce

Apple M1 Max, release Rust, [strict Metal math](numerical_contract.md),
fast math disabled. Exclude round zero. Rotate modes after every timed
round. The second run reverses the initial order.

```sh
unset MOPMESH_REVERSE
MOPMESH_PROBES=6 cargo test --locked --release --features workgroup-bench --test flat_cuts fragment::cost -- --ignored --nocapture --test-threads=1
MOPMESH_PROBES=6 MOPMESH_REVERSE=1 cargo test --locked --release --features workgroup-bench --test flat_cuts fragment::cost -- --ignored --nocapture --test-threads=1
```

The `PROBE` columns are case, round, mode, live fragments, charged
visits, directed checks, contact calls, the three per-lane maxima and
GPU milliseconds. The exhaustive visit charge includes every other
fragment even when a whole source row was culled.

## 2b. Reusing the source BVHs after motion

**The index saved 19% on the dense pocket and 21–22% on the dense
mixed seam.** It cost 21–22% on the 64-sided bore. The scan has a
regular access pattern. The index can skip many rows, but introduces
node visits and diverging lane paths. [Wang et al.](https://min-tang.github.io/home/BVH-OR/files/eg2018.pdf)
investigate the effect of layout and traversal order. The indexed
schedule here keeps source order to preserve the first fault witness.

End-to-end milliseconds, forward / reverse run. GPU verification is
also shown separately. All modes include final solid checks, use the
same validation widths and retain all directed comparisons. Mixed
seam timings include the proposal, residual cut and masked fallback.
See the [13 exact workloads](fragment_index_timings.csv) for the rest.

| Case | Scan verification | Indexed verification | Scan total | Indexed total |
|---|---:|---:|---:|---:|
| 64-sided bore | 104 / 104 | 145 / 144 | 184 / 182 | 223 / 222 |
| Local cut | 28 / 28 | 35 / 35 | 77 / 77 | 84 / 84 |
| Dense pocket | 348 / 348 | 211 / 212 | 703 / 702 | 566 / 567 |
| Mixed seam, 2,404 fragments | 119 / 119 | 77 / 77 | 231 / 231 | 189 / 189 |
| Mixed seam, 5,756 fragments | 340 / 336 | 198 / 197 | 663 / 658 | 520 / 520 |

### Why a moved row cannot escape

The first three positions of a merged row may already have moved.
Testing the remaining corners against those three only proves local
containment. The [indexed verifier](../shaders/workgroup/verify_split.wesl)
also binds the captured triangles and nodes of the **same** immutable
surface. It checks the job, epochs, counts and buffer ranges first.

For each row, compare its current box C with its captured triangle box S.
Estimate a nonnegative expansion E from the greatest outward change
across all axes. Round it up one f32 step if necessary. Then prove
both `C.low + E >= S.low` and `C.high - E <= S.high` on every axis.
Use the maximum proven E for the pair. If a row fails the test, scan.

For any fragment box Q touching C, monotonicity gives
`Q.high + E >= C.low + E >= S.low` and
`Q.low - E <= C.high - E <= S.high`. The original leaf contains S.
This is why querying both trees with the expanded Q retains boundary
contacts under strict math. The final filters use the actual, unexpanded
row and child boxes. The measured dense mixed seam needed E ≈ 0.06250001.
Exact jobs used zero. No prepared node is rewritten, no second tree
is allocated and the expansion never changes a contact tolerance.
This guards candidate discovery. Crossing order still uses the current
merged rows, as in the exhaustive verifier.

Equal-key leaves follow face order, all faces are live, and Nibe visits
left before right. Traverse A then B. Reject a non-increasing leaf ID.
The new schedule keeps exhaustive admission and the 32,768 directed
check cap. It allows at most 262,144 additional node steps per lane.
If those run out, resume scanning just after the last returned leaf.
The [3.6j benchmark](boolean_seams.md) has a separate historical budget
that charges actual nodes and children together. It still verifies the
8,448-fragment job that exceeds exhaustive admission.

### Evidence and reproduction

The [audit](../tests/support/seam/fragment/check.rs) records each
directed pair ID into a private column per lane. A CPU Cartesian scan
of the live fragment boxes must match every ID in order. This includes
128,206 directed pairs on the pocket and 107,164 on the mixed seam.
It also forces scan resumption after zero and nine node steps and moves
each operand in turn beyond its old leaves to a one-ulp gap, exact
touch and one-ulp overlap.
Both schedules accept the gap and refuse the other two with the same
witness. A colliding mixed proposal must retry from original geometry.

Use the same two-run protocol as 2a, with six measured rounds. Run
these commands once as shown and again after setting
`export MOPMESH_REVERSE=1`. The exact harness prints `TIMING` rows
for [the summarizer](../tools/boolean_verification.py). The `LOOPS`
columns are fixture size, round, mode, fragments, directed checks,
verification milliseconds and wall milliseconds.

```sh
export MOPMESH_MODES=directed,bvh
MOPMESH_BENCH=1 MOPMESH_CASES=blocks1,blocks64,Pocket,bore8_32,bore32_32,bore64_32,bore64_128,Local,Disjoint,Batch,Mixed,Reuse,Select MOPMESH_REPEATS=6 cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1
MOPMESH_MIXED=6 cargo test --locked --release --features workgroup-bench --test flat_cuts fragment::mixed_schedules -- --ignored --nocapture --test-threads=1
cargo test --locked --release --features workgroup-bench --test flat_cuts fragment::check -- --ignored --nocapture --test-threads=1
```

## 2c. One exact contact evaluation per unordered pair

**Both changes together saved 30% of the dense mixed Boolean.** On
5,756 fragments, verification fell from 336 / 343 ms to 140 / 141 ms.
Wall time fell from 668 / 678 ms to 471 / 475 ms. On 2,404 fragments
the combined change saved 28%. The bore benefited from sharing the
contact test while keeping the scan.

These [four schedules](../tests/support/verification.rs) use the
historical labels from commit `0159570`.

| Original mode | Current mode | Traversal | Exact contact on non-twins |
|---|---|---|---|
| `default` | `directed` | Scan | Both directions |
| `once` | `default` | Scan | Lower piece ID |
| `bvh` | `bvh` | Guarded source trees | Both directions |
| `bvh_once` | `bvh_once` | Guarded source trees | Lower piece ID |

### End-to-end results

Wall milliseconds on an M1 Max. Each cell shows the forward and reverse
medians. These runs include output checks. See the [exact jobs and
chains](fragment_sharing_timings.csv) and the [mixed seams and
retry](fragment_seam_timings.csv) for all measurements.

| Workload | Scan | Scan once | BVH | BVH once |
|---|---:|---:|---:|---:|
| Batch of 64 small cuts | 25.5 / 25.6 | 23.6 / 23.6 | 34.3 / 34.6 | 29.9 / 30.4 |
| Local cut | 78.3 / 78.3 | 70.5 / 70.2 | 84.3 / 84.5 | 74.6 / 74.3 |
| 64-sided bore | 184.8 / 184.6 | 145.2 / 144.8 | 225.3 / 225.6 | 184.8 / 184.8 |
| Nine holes | 1,023.4 / 1,043.3 | 915.7 / 923.8 | 1,339.8 / 1,352.3 | 1,160.8 / 1,164.8 |
| Nine carving cuts | 814.5 / 815.1 | 711.5 / 711.8 | 904.8 / 907.4 | 800.8 / 805.7 |
| Dense pocket | 715.2 / 716.9 | 627.3 / 626.9 | 570.8 / 575.6 | 508.8 / 508.0 |
| Mixed seam, 2,404 fragments | 232.4 / 233.9 | 191.8 / 192.4 | 191.4 / 192.4 | 168.1 / 168.3 |
| Mixed seam, 5,756 fragments | 668.0 / 677.8 | 568.6 / 580.8 | 529.4 / 532.6 | 470.6 / 474.8 |
| Rejected seam and exact retry | 630.5 / 618.0 | 536.9 / 528.4 | 556.4 / 540.5 | 497.0 / 491.6 |

The one-sided scan saved **5–22%** on all 14 exact workloads that ran
verification. The selection-only control reused a classified result
and spent zero GPU time in verification. The dense pocket saved **29%**
with both changes. Indexing hurt the bore and both chains compared
with the one-sided scan. The bore has 288 source rows for 1,312 pieces.
The pocket has 5,632 rows for 6,400 pieces. A large number of fragments
alone is a poor reason to traverse the trees. The next scheduling test
should vary source rows, pieces per row and spatial overlap independently.

Reserved bytes were identical across all four modes for each exact
workload, including 23,325,788 bytes for the pocket. This is the
harness estimate of buffer space. It excludes shader registers and
compiler-managed spills. The mixed tests reuse the original allocation
for the BVH and add no verifier buffer.

The retry test injects a collision into the proposed weld. All four
schedules identified the same fault and retried the original operands.
The one-sided variants reached 49,032 directed checks on the rejected
proposal versus 44,754 for both directed controls. The successful retry
needed 63,076 checks in every case. The published result matched an
ordinary exact cut, including position bits, triangle indices and
reports. Combined verification across the rejected proposal and retry
fell from 285 / 279 ms to 155 / 152 ms. The whole operation saved
20–21%. Retry validation is pinned to 64 lanes, as in the original
collision test. Successful mixed seams use 256 validation lanes.
All four modes use the same width for each case.

### What can be shared

An accepted result still needs **107,164 directed checks** on the
dense mixed seam. Each fragment has its own three edge links and
coincident twin slot. Both lanes compare construction keys and positions,
match barrier flags, check winding, handle twins and verify crossing
order. Both pay the directed visit and comparison charges. Only after
all that does the higher piece ID skip the [contact call](../shaders/workgroup/verify_split.wesl).
No lane writes its partner's data. The final group reduction collects
any fault. A successful result requires every owner to finish.

The [contact predicate](../shaders/workgroup/contact.wesl) uses a common
integer grid chosen symmetrically, including the range check. Each
triangle needs three different construction keys so that the two maps
of shared vertices are inverses. For a shared edge, swapping triangles
preserves coplanarity and whether their opposite vertices lie on the
same side. With zero or one shared vertex, either plane can separate
the triangles and both sets of relevant edges are tested. Swapping
arguments only changes the order of those tests. Coincident triangles
take the directed twin path without calling the predicate.

The [Metal contact test](../tests/flat_contact.rs) runs each input with
its original IDs and both orders of the verifier's local ID mapping.
Cases include all shared counts, winding permutations, 1,500 random
pairs, a translated grid near 8,388,640, degeneracies and signed grid
overflow. The trace flags every actual contact call. An independent
CPU pass compares each ordered ID and flag and checks per-lane totals.

| Verified split | Directed checks | Original calls | Shared calls |
|---|---:|---:|---:|
| Coincident boxes | 456 | 432 | 216 |
| 64-sided bore | 75,692 | 75,692 | 37,846 |
| Dense pocket | 128,206 | 128,206 | 64,103 |
| Dense mixed seam | 107,164 | 107,164 | 53,582 |

[Parallel self-collision culling](https://min-tang.github.io/home/PSCC/files/pscc.pdf#page=5)
removes duplicate candidate pairs earlier. Doing that here would lose
the other side's link checks. [Al-Kharusi and Walker](https://orca.cardiff.ac.uk/id/eprint/123194/1/main3.pdf#page=12)
report worse GPU lane utilization with half neighbor lists in a different
application. Our measurements also show why it is important to time the
full operation. Halving contact calls gave a smaller reduction in time.

### Refusals and resource costs

- An incoming piece with two equal construction keys is malformed.
  The one-sided modes reject it as `Resource` in preflight. The old two-sided
  verifier continues into the directed checks.
- With enough budget, the earliest failing contact must be owned by
  the lower ID. A higher piece may now run farther before the group
  rejects the result, so the count of checks on failure may increase.
- When an owner exhausts its budget, the reverse lane could have
  reported the intersection first. The one-sided path can instead
  report `WorkLimit` or another fault. Neither result permits selection.
  A test caps the trace at eight comparisons per lane to exercise the
  same exhaustion path on touching cubes. This is a deliberate stress
  test of error reporting. The normal directed cap remains 32,768.
- The timed shaders use one 256-lane workgroup per pair for verification.
  Sharing a predicate needs no extra buffer, atomic operation, group
  barrier or dispatch. The guarded traversal reads two additional
  existing buffers and reduces its expansion using the existing workgroup
  scratch. The trace buffer is exclusive to the correctness tests.

The production schedule preserves the first **observed** fault and the
existing work cap. Replaying exhausted jobs to recover a witness from
the old schedule would spend another budget. [Belgrod et al.](https://www.dbelgrod.com/publication/ccd-parallel-architectures/ccd-parallel-architectures.pdf#page=10)
discard and retry overflowing collision work in smaller batches.
MopMesh leaves an exhausted pair unpublished.

### Reproducing the four-way comparison

Use a release build with strict Metal math and fast math off. These runs
were made on an M1 Max on AC power. The first sample per mode is a
warmup for compilation and detailed correctness comparisons. Each run
then rotates the mode order for eight rounds. The second run reverses
the starting order. The exact harness also reverses the case order every
two rounds. Chain times sum the nine operations in a round before taking
the median. The mixed and retry timings include **both** proposal and
fallback verification, even when fallback is masked.

```sh
unset MOPMESH_REVERSE
export MOPMESH_MODES=directed,bvh,default,bvh_once
export MOPMESH_CASES=blocks1,blocks64,Pocket,bore8_32,bore32_32,bore64_32,bore64_128,Local,Disjoint,Batch,Mixed,Reuse,Select,Chains
for direction in forward reverse
do
    if [ "$direction" = reverse ]; then export MOPMESH_REVERSE=1; fi
    MOPMESH_BENCH=1 MOPMESH_REPEATS=8 cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1 > "exact-$direction.log" 2>&1
    MOPMESH_MIXED=8 cargo test --locked --release --features workgroup-bench --test flat_cuts fragment::mixed_schedules -- --ignored --nocapture --test-threads=1 > "loops-$direction.log" 2>&1
    MOPMESH_RETRY=8 cargo test --locked --release --features workgroup-bench --test flat_cuts mixed_collision_retries_originals -- --ignored --nocapture --test-threads=1 > "retry-$direction.log" 2>&1
done
python3 -B tools/boolean_verification.py exact-forward.log exact-reverse.log
python3 -B tools/boolean_verification.py --seams loops-forward.log loops-reverse.log retry-forward.log retry-reverse.log
```

## Adaptive BVH selection

**Use the number of live source faces and the amount of splitting.**
The host can rule out small reservations. Only the workgroup knows the
live counts for a specific pair. All of these choices live in MopMesh.
Nibe supplies the same overlap query and step iterator. No change to the
tree, its ordering or the Nibe API was needed.

The [benchmark runtime](../src/workgroup/gpu/benchmark.rs) offers four
alternatives to the one-sided scan. All keep one workgroup per pair for
verification. Every schedule runs the same exact predicate and directed
topology checks.

| Mode | Decision |
|---|---|
| `default` | Use the production scan. |
| `bvh_once` | Always bind the guarded tree verifier. |
| `capacity` | Bind the tree variant if **both** the reservation per pair and the combined source allocation contain at least 1,024 face slots. Otherwise bind the production scan. |
| `adaptive` | Bind the tree variant. Traverse only when a pair has at least 1,024 source rows and at most two fragments per row on average. |
| `hybrid` | Apply the capacity test at binding, then let each pair admitted to the heavier shader make the live decision. |

The capacity test is a heuristic. Two slots can reference the same
mesh. Conversely a packed capture can include unrelated meshes.
The live decision uses the counts already reduced during preflight.
No CPU readback, new buffer or extra pass is needed. A switch to the
scan inside the shader still incurs the cost of the index guard.
If index coverage is missing, the adaptive kernel uses the scan.
Stale jobs and invalid split rows still fail. The scalar thresholds
are empirical, measured on an M1 Max. As in [BVH cost models](https://meistdan.github.io/publications/bvh_star/paper.pdf#page=3),
the relative cost of traversing a node and examining its contents
matters. This heuristic does not evaluate the surface area heuristic.

### Two pairs with the same source count

A sweep of tessellated pockets put the crossover between 896 and
1,024 rows for this family. To test that observation, pack 16 separate
eight-sided bores in a single pair of meshes. This also gives 1,024
source rows. Each tree leaf now represents more fragments and pruning
does much less to help. A second control puts 24 live source faces in a
2,048-row reservation and captures a third unused mesh.

Wall milliseconds, medians of four measured rounds in each order.
These are the [seven follow-up comparisons](fragment_threshold_timings.csv).
The [initial sweep](fragment_selection_timings.csv) compared the
capacity and per-pair rules separately. These two runs preceded the
additional missing-index fallback. All supplied complete indexes.

| Case | Scan | BVH | Host capacity | Hybrid |
|---|---:|---:|---:|---:|
| Padded | 30.8 / 31.1 | 33.0 / 33.0 | 33.0 / 33.1 | 30.9 / 30.9 |
| Pocket, 1,024 rows and 1,216 pieces | 88.9 / 88.7 | 86.3 / 86.0 | 86.4 / 86.6 | 86.3 / 86.1 |
| Sixteen bores, 1,024 rows and 3,072 pieces | 231.2 / 230.9 | 279.5 / 279.6 | 279.5 / 279.7 | 234.9 / 234.5 |
| Dense pocket | 624.5 / 622.4 | 506.0 / 506.4 | 507.0 / 507.6 | 507.7 / 507.3 |

The [binding and ordered-stream tests](../tests/support/seam/fragment/check.rs)
check pipeline identity, actual node visits, every candidate ID,
predicate ownership, links and refusal reports. A truncated node binding
on the 1,024-row pocket forces a complete scan and must reproduce the
same candidate stream.

### Final comparison

The [23-case repeat](fragment_hybrid_timings.csv) includes the fallback.
Both orders ran on AC power with strict Metal math and fast math disabled.
Four timed samples per order, one warm-up. Milliseconds through readback.

| Case | Scan | Hybrid |
|---|---:|---:|
| 64-sided bore | 149.4 / 148.6 | 149.0 / 149.4 |
| Sixteen separate eight-sided bores | 238.1 / 235.3 | 240.7 / 237.1 |
| Large local edit | 277.5 / 277.9 | 276.3 / 276.3 |
| Large disjoint | 209.8 / 210.3 | 203.0 / 203.1 |
| Tiled pocket, 8 × 11 | 284.7 / 283.6 | 229.7 / 229.9 |
| Dense pocket | 638.8 / 638.0 | 520.9 / 519.6 |

The dense pocket spent 270 ms verifying with a scan and 151 ms with
the hybrid. The same heuristic also helped the 3.6l mixed experiment
with fresh bounds on moved faces. Before the missing-index fallback,
the two-loop case at size 8 fell from 192.3 / 191.0 to 166.5 / 166.5 ms.
At size 16 it fell from 570.2 / 572.0 to 461.7 / 462.6 ms. Each run
checked identical outputs, residual and seam reports.

Keep the one-sided scan as the production default. The hybrid is a
promising MopMesh policy for dense work. Its cutoffs need independent
workloads and other GPUs before general use. The thresholds describe
fragment verification and the cost of binding a different pipeline.
Nibe's traversal primitive needs no new policy or API.

### Reproduction

Run each command once with `MOPMESH_REVERSE` unset, then with
`MOPMESH_REVERSE=1` exported. Capture both output streams. Use
`python3 -B tools/boolean_verification.py forward.log reverse.log`
for each of the first three pairs of logs. For the last pair take
the median of the last two columns of `LOOPS` rows for each size,
mode and order, skipping repetition zero.

```sh
MOPMESH_BENCH=1 MOPMESH_MODES=default,bvh_once,adaptive,capacity MOPMESH_CASES=blocks1,blocks64,Padded,bore8_32,bore64_32,bore64_128,Local,Disjoint,Batch,Mixed,Reuse,tile2_1,tile2_11,tile4_1,tile4_3,tile4_7,tile4_11,tile8_1,tile8_11,LargeLocal,LargeDisjoint,Pocket MOPMESH_REPEATS=4 \
  cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1
MOPMESH_BENCH=1 MOPMESH_MODES=default,bvh_once,capacity,hybrid MOPMESH_CASES=ManyBores,blocks64,Padded,tile4_1,tile4_3,bore64_32,Pocket MOPMESH_REPEATS=4 \
  cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1
MOPMESH_BENCH=1 MOPMESH_MODES=default,hybrid MOPMESH_CASES=blocks1,blocks64,Padded,ManyBores,bore8_32,bore64_32,bore64_128,Local,Disjoint,Batch,Mixed,Reuse,tile2_1,tile2_11,tile4_1,tile4_3,tile4_7,tile4_11,tile8_1,tile8_11,LargeLocal,LargeDisjoint,Pocket MOPMESH_REPEATS=4 \
  cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1
MOPMESH_MIXED=4 MOPMESH_MODES=default,hybrid \
  cargo test --locked --release --features workgroup-bench --test flat_cuts fragment::mixed_schedules -- --ignored --nocapture --test-threads=1
```
