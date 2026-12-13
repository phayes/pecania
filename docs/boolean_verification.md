# Measuring single-workgroup mesh Booleans

Use this benchmark to reproduce the [3.6i comparison](boolean_verification_plan.md)
on a Metal adapter with timestamp queries. The opt-in `workgroup-bench`
feature enables pass timestamps and dispatch assertions in integration
tests. The regular runtime has no instrumentation dependency. Keep
[`metal_strict_math` enabled and fast math off](numerical_contract.md).

```sh
MOPMESH_BENCH=1 cargo test --locked --release --features workgroup-bench --test flat_cuts verification::profile -- --ignored --nocapture --test-threads=1
```

[The driver](../tests/support/verification.rs) uses a separate cached
runtime per setting on one device. It asserts one workgroup per pair
in verification and classification. Initially compare the same face
assignment with 64 and 256 verification lanes. The classifier uses 64.
Rotate variants between rounds and reverse fixtures every two timed
rounds. Repeat with `MOPMESH_REVERSE=1` to reverse the starting order
of the measured variants across the two 21-round runs. Round zero
warms the pipelines and checks every variant against the first. Read
back the split, links, labels, sides, reports, output indices and position
bits. Run the [independent contact test](../tests/support/sat.rs). Test
topology and volume in every round. The default is 21 measured rounds.
Set `MOPMESH_REPEATS=0` for the warmup comparison alone.

Set `MOPMESH_CASES` to a comma-separated subset or omit it for all cases.

| Case | Timed workload |
|---|---|
| `bore8_32`, `bore16_32`, `bore32_32`, `bore64_32`, `bore64_128` | Fresh cut, named for cutter sides and slab triangles |
| `Local`, `Disjoint` | A small through cut or a miss on 512 triangles |
| `Batch`, `Mixed` | Eight independent jobs on shared inputs, all small or one larger cut |
| `Reuse`, `Select` | One 16-sided cut using existing captures or just selecting again on a classified pair |
| `Chains` | All steps of both [nine-cut tests](repeated_booleans.md), recapturing the previous published result |

The log has a `FIELDS` header for `TIMING` rows. Times are milliseconds.
Wall time includes host setup from the specified reuse point, submission,
readback, topology adoption and volume integration. It excludes fixture
generation, independent checks and timestamp resolution. Chain timings also
include reading origins, indices and split faces and decoding attribute
weights. Discard round zero before computing statistics. GPU columns
report compute passes. Preparation includes recapture on later steps.
Rebase excludes buffer copies. Check includes final solid checks and
publication. Copy costs and host overhead contribute to the wall clock.
Passes can overlap. Sum the nine wall times **within a round** before
taking a chain median or p95. `ALLOCATION` rows estimate reserved bytes
for standalone cuts using the [3.6h accounting](boolean_benchmarks.md),
excluding timer and audit buffers.
