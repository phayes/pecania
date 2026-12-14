# Direct mesh Boolean benchmarks

**The 3.6h tests retained exact cutting as the baseline.** The
[3.8 precision decision](boolean_precision.md) now permits small
numerical repairs by default. For a known
convex extrusion, a certified shortcut paid off on the first use, including
planning and result validation. Merging a unit gap cost more. A general
tolerance control would need a way to recognize safe shortcuts, protect
attributes and bound the **whole** chain. Keep the two length controls in
the [experiment](tolerance_experiment.md) until those conditions are met.
A future generalization could test [conservative envelope containment](https://doc.cgal.org/latest/Surface_mesh_simplification/index.html)
for each simplified patch. That would still need a reverse-distance
check and a bound on changes to the solid after the cut.

The exact path calculates intersections from the stored input, then checks
the rounded f32 embedding. It can refuse a result. The [chain tests](repeated_booleans.md)
include three precision refusals on curved cuts and two on thin walls.
They published no live output at the failed step. Across these tests we
observed zero invalid publications. Neither a larger
deviation allowance nor a faster path waives the validity checks.

See the [3.6i measurements](boolean_verification.md) for the faster
single-workgroup verifier and the [3.6k matcher](boolean_matching.md)
for an opt-in shortcut on complete crossing loops. The results below
use the 3.6h schedule.

![Wall time against geometric error](boolean_timings.svg)

## Reproduction

Use the [benchmark driver](../tests/support/boolean_bench.rs) on Apple
M1 Max, Metal strict math, fast math disabled, release Rust, one test
thread. All units below are local lengths or cubic units. See the
[median and p95 data](boolean_timings.csv). Keep this test independent
of [field extraction](field_extraction.md).

```sh
MOPMESH_BENCH=1 cargo test --locked --release --test flat_cuts tolerance::comparison:: -- --ignored --nocapture --test-threads=1
cargo test --locked --release --test flat_cuts chain:: -- --ignored --nocapture --test-threads=1
MOPMESH_BENCH=1 cargo test --locked --release --test flat_field workgroup_build_limits -- --ignored --nocapture --test-threads=1
```

Measure wall time after device initialization and pipeline compilation.
Use one warmup per combination followed by 21 observations, reversing
case order on alternate rounds. The p95 is the second slowest. Fresh
starts before fixture planning and upload. Each full job includes the
required captures, candidate search, construction, classification,
selection, stitching, validation, submission and readback. Include
host adoption, index and topology checks, provenance decoding and
volume checks. Run the additional all-pairs contact test, membership
and interpolation oracles on separate correctness runs. No timing is
credited for a refused final result.

## Two successive bores

Weld two 16 × 16 × 8 slabs along one side, removing both internal
faces. Cut vertical holes centered 16 units apart. Each cutter uses a
radius-four convex profile on the original 1/128 grid. Keep eight
anchors and shorten only runs with the [proved strip bound](tolerance_experiment.md#controls).
Do all actual cuts with the direct Boolean pipeline. Reserve 896
candidate rows, 1,152 input face slots and 1,536 output faces per step
for every setting. This design holds the dominant buffers fixed and
does not test possible memory savings from smaller reservations.
Recapture the first publication each time. Cutters
in the reuse column are both already prepared at the chosen setting.
It still pays for plan selection, the initial slab, packing, both
classifications and both selections.

| Sides | Budget | Worst rim error | Extra volume per cut | Final extra volume | Fresh ms | Reuse cutters ms | Peak bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 0 | 0 | 0 | 1004.03 / 1024.38 | 995.18 / 1007.44 | 7170996 |
| 16 | 0.125 | 0.076915 | 7.628906 | 15.257812 | 389.48 / 393.61 | 386.49 / 394.25 | 7089060 |
| 8 | 0.5 | 0.304687 | 37.476563 | 74.953125 | 196.76 / 203.05 | 194.32 / 199.01 | 7048084 |

All 126 timed chains completed. At 16 sides the fresh median improved
by 2.58× and p95 by 2.60×. Preparing only the cutters ahead of time
made relatively little difference here. The break-even count for shortening
these profiles was one use. The shorter profiles saved work
in both cold and reused runs, consistent with the earlier
[single-bore results](tolerance_experiment.md#timing-method).

| Sides | Candidates per cut | Faces split per cut | New points per cut | Triangles after cut 1 / 2 | Final volume |
|---:|---:|---:|---:|---:|---:|
| 32 | 320 | 80 | 128 | 312 / 568 | 3297.046875 |
| 16 | 192 | 48 | 64 | 184 / 312 | 3312.304688 |
| 8 | 128 | 32 | 32 | 120 / 184 | 3372 |

Count split source faces with more than one piece and distinct new
positions among their corners before selection. The output stays one
component with genus one then two. Each cut has a different reference.

- At step one compare to an original cutter on the original stock.
- At step two apply the original second cutter to the **same** rounded
  first publication. This measures the incremental change.
- Also run both original cutters from the start and compare both rims
  with this exact-path chain. Sample the real rim edges in both directions
  at endpoints and seven intervening points. Compare with the analytic
  strip maximum and check volume against integer polygon areas.

The largest drift stayed the same because these two changes have
disjoint support. The added material doubled. This explains why a
per-operation tolerance does not establish a cumulative bound.
The checks also pass with a fourfold subdivision of the original
56-triangle stock, or with 64-sided original cutters. These are separate accuracy checks outside
the timing matrix. The latter gave
0.023321 maximum rim error and 2.1875 extra cubic units per cut at
budget 0.03125. The same budget on a 32-sided input retained the
original profile. See the [single-cut sweeps](tolerance_experiment.md)
for the denser slab timings and the cost of simplifying afterwards.

## Preparation, reuse and retries

For fixed pairs compare a fresh request with retained inputs and with
a [retained classification](classification.md). In the latter case each
selection still pays for new output, all final checks and readback.
Retry starts with the same planning and upload as fresh, reserves only
one output face, checks every refused slot is empty and reruns selection
on the same pair using the largest reported count. This may reserve
less memory on the second try than the fresh run does. The separate preparation
column times uploading both already generated meshes, capture, solid
checks and a report readback. It has its own synchronization cost.

| Job | Preparation ms | Fresh ms | Reuse inputs ms | Reuse pair ms | Including retry ms |
|---|---:|---:|---:|---:|---:|
| Connected | 4.87 / 6.15 | 126.09 / 128.21 | 121.62 / 122.85 | 18.90 / 19.38 | 127.21 / 129.69 |
| Batch of two | 3.25 / 3.47 | 52.78 / 54.27 | 49.47 / 50.06 | 6.94 / 7.27 | 53.84 / 54.20 |
| Unit gap | 1.47 / 1.58 | 5.24 / 5.62 | 4.02 / 4.65 | 2.25 / 2.71 | 6.20 / 7.09 |
| Drift only | 1.49 / 2.19 | 5.32 / 5.78 | 4.06 / 4.97 | 2.28 / 2.62 | 6.24 / 7.02 |
| Allow merge | 1.48 / 1.60 | 7.00 / 7.62 | 5.80 / 6.09 | 2.65 / 3.38 | 8.05 / 9.00 |
| Almost coplanar | 1.56 / 1.82 | 27.22 / 28.22 | 26.07 / 27.11 | 4.78 / 5.37 | 28.86 / 30.33 |
| Near tangent | 1.46 / 1.52 | 18.00 / 18.38 | 16.78 / 17.14 | 3.32 / 3.86 | 19.08 / 19.39 |

A classified pair is already created for the first request. Keeping
it pays at the second selection in all seven cases, with a 6.67×
median speedup for additional connected selections. A changed input
requires new classification. All 588 final timed requests completed,
including 147 with an intentional capacity refusal followed by retry.

| Job | Candidates | Split faces | New points | Triangles | Components / genus | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| Connected | 256 | 64 | 64 | 184 | 1 / 2 | 897540 |
| Batch of two, totals | 256 | 64 | 64 | 192 | 2 / 2 | 935608 |
| Unit gap or drift only | 0 | 0 | 0 | 24 | 2 / 0 | 289764 |
| Allow merge | 84 | 0 | 0 | 20 | 1 / 0 | 289764 |
| Almost coplanar | 16 | 10 | 8 | 36 | 1 / 0 | 289764 |
| Near tangent | 8 | 6 | 6 | 26 | 1 / 0 | 271956 |

The connected case cuts both octagonal holes in a single operation.
The batch cuts each half independently. Both reserve 384 candidate
and 256 result slots in total. Both remove the same volume. The two
independent jobs finished 2.4× faster. That comparison excludes the
cost of splitting and stitching a connected part.

For the unit gap, union two aligned cubes of side two. The gap and
its width are known by construction. The host checks declared lengths
and constructs an extended second operand for a merge. Time includes
that construction in fresh and retry. It excludes detecting or measuring
a gap in an arbitrary mesh. At zero or
deviation 0.5 alone the gap stays open. The latter falls back to the
original inputs. Permitting a feature change of width one merges them
and adds four cubic units. The analytic maximum changed membership distance is 0.5
in the removed gap. Exact separation was cheap, while contact introduced
84 candidate pairs. Use a merge only for the desired shape change.

For the almost coplanar cut, shave a 4 × 4 patch to mean depth 1/32
with slope 1/1024. For the near tangency, clip the tip of an octahedron
by 1/32. Their removed volumes are 0.5 and 0.000020345 respectively.
Probe both sides of the cut at depths 1/64 and 1/16 in addition to
the general winding checks. These fixtures have no shortcut certificate.
They run the exact path by construction, with no positive setting timed.
No timing benefit is attributed to tolerances on unsupported shapes.

### Memory accounting

Peak bytes are a reservation model for one live request, including
the input meshes, preparation scratch and reports, packed copies where
applicable, candidate and cut buffers, split records, links, labels,
selection, topology construction, validation, provenance and combined
readback. The second step keeps the prior output and recaptures it.
Count the largest simultaneous submission, including reused inputs.
Conservatively count the uploaded batch’s edit scratch even when
that allocation can be released before submission.
Exclude unrelated warmup fixtures, pipeline caches, driver padding and CPU
memory. The [code](../tests/support/boolean_bench.rs) shows the arithmetic.
This is distinct from a physical GPU high-water mark.

## Grid and topology limits

The [size probe](../tests/flat_field.rs) builds one periodic triangular
grid with genus one, checking every index on the first run. Use
64 lanes, pre-uploaded indices, a fresh empty destination and report
readback. Measure topology alone over 21 trials after one warmup.

| Triangles | Median ms | p95 ms |
|---:|---:|---:|
| 1024 | 1.54 | 1.60 |
| 4096 | 1.78 | 2.44 |
| 16384 | 6.64 | 7.63 |
| 65536 | 27.86 | 28.31 |

The largest tested build succeeded. This is a connectivity test, with
no assertion about arbitrary geometry at that size. For comparison, keep
the field at 64³ samples with spacing 0.125 and vary a sphere's radius.
Samples and extraction scratch together take 3,145,728 bytes at every
size. Each row below is a **single** full run from samples through solid
validation after a separate capacity probe.

| Radius in cells | Nets faces | Nets ms | Cubes faces | Cubes ms |
|---:|---:|---:|---:|---:|
| 8 | 2496 | 130 | 4160 | 233 |
| 16 | 9744 | 413 | 16736 | 835 |
| 24 | 21648 | 878 | 37344 | 1805 |
| 30 | 33936 | 1401 | 58400 | 2722 refused, 2847 retry |

The 58,400-face job built topology but exhausted the default validation
budget and published nothing. Repeating with 32,768 tests and 1,048,576
visits per lane succeeded. Total time for the two attempts was 5,569 ms,
excluding sizing. Estimated peak was 26,513,928 bytes per attempt. The
largest successful field job therefore used the same sample allocation
as the smallest one. The validation budget and cost of processing the
surface matter even when the grid fits.
