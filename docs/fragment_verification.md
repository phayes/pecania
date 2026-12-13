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
