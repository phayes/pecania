# 3.6i. Faster direct mesh Booleans in one workgroup

**Complete on Metal.** See the [implementation, measured results and
remaining limits](boolean_verification.md). The rest of this document
records the original proposal and pilot.

**Try more lanes in the same workgroup, balance the split triangles
across lanes and reject distant pairs earlier.** Together these changes
cut median time for one 64-sided bore from 1,259 to 321 ms in a pilot
with the same exact predicates. With work assigned by fragment, going
from 64 to 256 lanes alone cut the median from 884 to 408 ms.

Next measure how much work we can safely inherit from prepared solids.
Keep floating-point shortcuts and local repair as separate experiments.

This is a plan against `9de35e5`. [3.6h](boolean_benchmarks.md) remains
the baseline. The pilot ran in a temporary build. Its variants and timing
harness are absent from that revision.

## What we verify today

A fragment is one triangle after [splitting both operands](corefinement.md).
A face that survives unchanged contributes one fragment. The expensive
loop works on **all fragments of both operands**, including ones that a
later operation discards. It does not test every vertex against every
other vertex.

1. [Prepare](solid_queries.md) each input as a checked solid. Reuse that
   capture while it stays current.
2. [Verify the split](../shaders/workgroup/verify_split.wesl) in its stored
   `f32` coordinates. Each fragment visits every other one. Overlapping
   boxes trigger a comparison. This also builds the neighbor table,
   matches coincident triangles and checks that rounding preserved the
   crossings. [Classification](classification.md) needs these links and
   both complete surfaces to determine inside and outside. Even a cutter
   with no crossings can create a cavity.
3. Select union, intersection, either difference or XOR. [Check the
   assembled output](mesh_booleans.md#output-checks-and-cost) before
   publication. A new cut [recaptures](repeated_booleans.md) the published
   positions and indices. A new selection on the same pair reuses step 2.

## Pilot evidence

[245 trials](boolean_verification_pilot.csv) on an M1 Max, release Rust,
strict Metal math, fast math off. One verification dispatch with one
workgroup per pair. Medians below use seven warmed fresh cuts per setting
on the [32-triangle slab](../tests/support/tolerance.rs) with a 64-sided
cutter. The other passes kept their original settings.

| Verification assignment | Lanes | Median cut, ms | Median verification, ms |
|---|---:|---:|---:|
| Source face and all its fragments | 64 | 1,259.22 | 1,123.26 |
| Individual fragments | 64 | 884.30 | 745.88 |
| Individual fragments | 128 | 561.27 | 424.37 |
| Individual fragments | 256 | 407.78 | 271.02 |
| Individual fragments with earlier box tests | 256 | 321.15 | 184.33 |
| Source face, experimental `f32` signs | 64 | 968.40 | 831.52 |
| Individual fragments, experimental `f32` signs | 256 | 335.91 | 198.13 |

Of 1,312 fragments, only 544 reached the output. The verifier visited
1,312 × 1,311 = 1,720,032 directed pairs, with 75,692 comparisons after
box filtering. Verification took about 89% of the original wall time.
Constructing the exact intersections took 0.82 ms. The last two rows
replace only the contact predicate's 2D and 3D orientation signs. They
lack an error bound and use the original box tests. No repair was timed.

At 64 lanes, distributing individual fragments helped three of five
fixtures. It slowed the smallest bore and the more finely divided slab.
The pilot did not test face assignment at 256 lanes. Add that control
before picking a default.

| Cutter sides | Slab faces | 64 lanes by face, ms | 64 lanes by fragment, ms | 256 lanes by fragment with early boxes, ms |
|---:|---:|---:|---:|---:|
| 8 | 32 | 52.16 | 64.55 | 33.87 |
| 16 | 32 | 167.21 | 134.50 | 66.42 |
| 32 | 32 | 435.22 | 316.36 | 137.46 |
| 64 | 32 | 1,259.22 | 884.30 | 321.15 |
| 64 | 128 | 933.70 | 975.33 | 337.95 |

Each cell is a median cut time. The harness rotated the variants each
round and reversed fixture order on alternate rounds.
Wall time includes fresh meshes, upload, GPU work, readback, adoption
and volume checks. It excludes device and pipeline setup, timestamp
resolution and extra link readback. GPU columns cover selected passes.
The split and Boolean reports, links, output indices and position bits
agreed across variants per trial. Warmups also passed independent contact
checks. All cases succeeded within the original preflight limits. This
leaves refusal behavior, batches, other hardware and repeated cuts open.

## Delivery order

Keep **one workgroup per pair in every pair pass**, including read-only
verification. Ordered passes and independent pairs in a batch are fine.
Preserve one group per mesh for existing input and output checks, including
the two possible XOR slots. Leave device partitioning for Checkpoint B.
Use [strict Metal math](numerical_contract.md) with `metal_strict_math`
enabled and fast math disabled throughout, including custom WESL tests.

### 1. Establish the baseline and regression tests

- Extend the [benchmark driver](../tests/support/boolean_bench.rs) with
  repeatable pilot variants, dispatch assertions, per-pass timestamps and
  counters. Separate preparation, packing, pair search, intersections,
  splitting, verification, classification, selection, indexing, build,
  output checks, recapture and host costs. Attribute time on the two
  [nine-cut sequences](repeated_booleans.md) before choosing later work.
- Run the existing exhaustive verifier as a reference wherever it fits.
  Compare live links, flags, twins, region labels and sides, output bits,
  winding, indices, attributes and reports. Include failed jobs, stale
  snapshots, short allocations and retries. Check status, reason, both
  witnesses and directed `checks` independently of elapsed time.
- Separate latency for one pair from throughput for independent batches,
  including a mixed batch with one costly pair. Measure fresh inputs,
  reused solids, repeated selections and recaptured results separately.
  Add a small local cut on a densely tessellated solid, a crowded cut
  and a large disjoint pair. Count untouched, changed and selected faces.

### 2. Balance the exact work and cull early

- For N lanes, lane i owns live fragments i, i + N, i + 2N and so on.
  Start with each lane scanning row counts and tracking a running offset.
  Measure this overhead against building a shared prefix table. Preserve
  the public face and piece IDs and a single writer per `links[k]`.
  Try both assignments with early box tests on and off. Test 7, 32,
  64, 128 and 256 lanes where supported. Use a separate
  pipeline specialization if smaller inputs or batches favor fewer lanes.
  [Collaborative Task Engagement](https://www.cs.ucr.edu/~gupta/research/Publications/Comp/ipdps2016.pdf)
  motivates measuring the imbalance of nested GPU loops.
- Test the source triangle box before its children. Test the child's
  stored positions before loading keys and building a full triangle.
  Cull only strictly disjoint boxes. An exact child point lies within
  the parent bounds. Monotone rounding keeps it between those representable
  endpoints. Before culling, check every live fragment for finite positions
  inside its source box. Reject violations as `Crack` before using the
  boxes. Moving a point during a drift experiment requires fresh bounds.
  Keep siblings, touching boxes and both directed comparisons.
- Change [verification](../shaders/workgroup/verify_split.wesl) and
  [classification](../shaders/workgroup/classification.wesl) together.
  Both preflight by face today. Bound verification by each lane's assigned
  fragments. Only noncoincident region representatives need membership
  rays. After region labeling, distribute those representatives across
  lanes and preflight the opposite fragments each lane must scan.
  Bound labeling separately. Preserve scratch and overflow guards, including
  callers using fewer lanes downstream.
- Preserve 262,144 visits per lane in each pass and 32,768 post-box
  comparisons per verifier lane. Initially charge culled children as
  visits. Compare equal widths and equal aggregate budgets. Report which
  jobs fit and test verification `WorkLimit` and classification `Resource`
  separately. Increasing lane count alone increases the aggregate budget.
- **Diagnostics.** Reduce faults by source face, local piece and fault
  (17 + 6 + 4 bits), preserving candidate order for the other witness.
  Check the first failure even when two pieces on one face fail
  differently. Keep [`checks`](../src/workgroup/corefine.rs) as the actual
  directed comparisons after box filtering. Require equal counts on
  successful exhaustive scans. On failure each lane stops at its first
  fault, so totals may vary with scheduling. Compare with a full reference
  run in tests and document differences. Do not replay in production.

### 3. Reuse prepared geometry where it proves something

For a small cut on a large mesh, distinguish **unchanged geometry**
from **unchanged connectivity**. An old corner may acquire a second
source key or a new barrier even if the triangle never splits.

| Candidate relation | Required work |
|---|---|
| Two untouched triangles on the same certified input | Reuse only the geometric contact decision after proving identity. Still match keys, coordinates, edge direction, cut marks and unique neighbors. |
| Either triangle changed or uncertain | Compare against every possible neighbor, including untouched faces outside the local patch. |
| Across operands, even if both triangles are unchanged | Check all surviving candidates for contact, cut correspondence, crossing order and coincident twins. |
| Selected output | Initially run every existing build and solid check on the actual indexed result. |

Require the same immutable allocation, slot, capture epoch and source
faces, bitwise original positions and matching source vertex identities
and shared incidence. Check [pair freshness](../shaders/workgroup/pair.wesl)
and the originating solid certificate. A single piece, equal epoch numbers
in different allocations or an empty cut mask cannot establish identity.
The host must retain ownership of the snapshot. `pair_current` checks
status and epochs only. Account for any extra bindings or storage needed
to compare the source features and positions in WESL.
Invalidate on edits, refit, recapture or buffer reuse. Keep packed copies
tied to their own snapshot. If proof is missing, run the existing test.
Count predicates actually saved and the cost of establishing identity.

**Why test a sparse cut?** In the 64-sided cut on the 32-face slab,
the untouched faces are 16 wall triangles and 128 cutter cap triangles. Only
16 × 15 + 128 × 127 = 16,496 directed pairs are untouched on the same
input, under 1% of visits. Of these, 80 wall pairs and 2 × 64 × 63 cap
pairs have overlapping boxes. That puts at most 8,144 of the 75,692
comparisons in scope for reuse. These are counts derived from the fixture.
The time saved depends on the cost of those particular predicates.

Profile two further opportunities independently.

- **Too many visits.** Earlier box tests still leave a quadratic worst
  case. If visits dominate or cap useful jobs, query both prepared Nibe
  BVHs with each fragment box and filter children of the surviving source
  faces. Retain node buffers in [Intersections](../src/workgroup/gpu/prepared/pair.rs),
  respect local leaf IDs and packed offsets, and bound traversal, rows
  and tests. Check the directed candidate set against exhaustive scans.
  [Verification](../shaders/kernels/prepared_verify.wesl) uses five storage
  bindings. [Classification](../shaders/kernels/prepared_classify.wesl)
  already uses eight and needs its own ray bounds. Measure traversal and
  memory before building a temporary index over fragments.
- **Repeated output contacts.** Only experiment if output checks dominate.
  Prove a one-to-one map from each emitted triangle to a distinct verified
  fragment with identical stored coordinates, corner equivalence and
  incidence, allowing documented reversals. Reuse only the contact result.
  Always recheck topology, closure, fans and shell orientation. Keep
  recapture checks intact. Fall back to full validation on any uncertainty.

### 4. Test arithmetic and repair separately

These are experiments, each compared with the **fastest verified exact
path**. They need their own evidence before any public option.

1. **Certified `f32` filter.** Use a cheap orientation sign only outside
   a proved error bound for the actual conversions, operations and Metal
   compilation. Send zeros, ties and uncertainty to the existing exact
   predicate in the same lane. Follow [Shewchuk's adaptive approach](https://www.cs.cmu.edu/~quake/robust.html).
   Measure the fallback rate and end-to-end savings. An unguarded sign
   or fixed epsilon cannot authorize a result.
2. **Private candidate and bounded repair.** Allow a speculative split
   to contain defects in scratch. Independently check completeness against
   exact source intersections, including cuts a speculative pass missed.
   Keep the first three source corners immutable. The verifier uses them
   to reconstruct the original normals for crossing order.
   Retry a small affected patch by rebuilding shared constraints and
   retriangulating both sides. Cap patch size, iterations and total work.
   Rebuild bounds and links, recheck contacts against the rest of both
   meshes and verify coverage and crossing order before classification.
   Test a thin layer whose far side is close in space but distant along
   the surface, as in [Intersection Free Simplification](https://cg.cs.uni-bonn.de/backend/v1/files/publications/gumhold-2003-intersection.pdf).
   Restart classification after edits. Fall back to the exact operation
   from the originals or refuse if proof or budget runs out.
   [CGAL's iterative snap rounding](https://www.cgal.org/2025/06/13/autorefine-and-snap/)
   illustrates a [bounded repair attempt](https://doc.cgal.org/latest/PMP_Boolean_operations/group__PMP__corefinement__grp.html).
   A watertight repair can still erase the requested hole.
3. **Permitted drift.** In this 3.6i proposal zero allowance retained
   the original exact target. [3.8](boolean_precision.md) permits
   automatic `f32` repairs at zero extra tolerance.
   Test seam simplification and snapping only under the [two experimental
   controls](roadmap_mopmesh_sdf.md#tolerance-aware-direct-booleans).
   Bound surface drift and changed membership against the reference result
   with `max_deviation`. Require explicit `feature_tolerance` as well for
   a topology change. Sweep the unit gap around 0.5 movement and 1.0
   permitted width. Protect seams and measure cumulative error against
   the original exact chain. Compare against simplifying after a valid cut.

## Decision before Checkpoint B

- **Correctness comes first.** Test all five operations, self and empty
  inputs, containment, coplanar overlap, tangencies, T-junctions, slivers,
  high valence, the [thin annulus](corefinement.md#construction), thin walls,
  rotations and scale changes. Replay both nine-cut chains and all
  [five precision refusals](repeated_booleans.md#precision-refusals).
  Use [independent contacts](../tests/support/sat.rs), coverage, winding,
  membership, volume, components, genus and attribute checks after each
  success. Every required success must still pass. Require zero invalid
  publications and account for each changed refusal individually.
  Failed slots expose zero live elements. Both XOR slots
  succeed or retire together. Never feed a failed result into another cut.
- **Promote on measured benefit.** Use the [3.6h protocol](boolean_benchmarks.md#reproduction)
  with a warmup and 21 timed runs per case. Report median and p95 wall
  time, throughput, peak bytes, busiest lane, visits, box hits, exact
  predicates, retries, repair and refusal rates. Include all failed
  attempts in costs. Repeat the comparison in a second run. Adopt a path
  only where both runs improve median end-to-end cost with comparable
  completion and no repeatable p95 or batch regression. Keep the existing
  path for other workloads. Publish the measurements even if no change wins.
- **Finish 3.6i** with the reproducible baseline, an exact scheduling and
  culling comparison, a measured test of same-input reuse and a decision
  on each remaining experiment. Pursue the measured bottleneck first.
  Document deferrals and carry residual limits into
  [Checkpoint B](refactor_plan.md#checkpoint-b-choose-the-first-device-workload).
  No tolerance API or device-tier implementation is required.
