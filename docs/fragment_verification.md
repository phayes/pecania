# Fragment verification in one workgroup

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
export MOPMESH_MODES=default,bvh
MOPMESH_BENCH=1 MOPMESH_CASES=blocks1,blocks64,Pocket,bore8_32,bore32_32,bore64_32,bore64_128,Local,Disjoint,Batch,Mixed,Reuse,Select MOPMESH_REPEATS=6 cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1
MOPMESH_MIXED=6 cargo test --locked --release --features workgroup-bench --test flat_cuts fragment::mixed_schedules -- --ignored --nocapture --test-threads=1
cargo test --locked --release --features workgroup-bench --test flat_cuts fragment::check -- --ignored --nocapture --test-threads=1
```
