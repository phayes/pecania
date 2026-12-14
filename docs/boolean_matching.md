# 3.6k. Early snapping and seam matching

Try this when two solid meshes already have lines of edges near the
intended crossing. A successful match skips construction of exact
intersections, general subdivision and the full fragment verifier. It
still finds actual contacts and checks the proposed changes. A failed
match pays for the attempt and the ordinary [direct Boolean](mesh_booleans.md).

**The public matcher now chooses a boundary independently in each
connected region of contacting faces.** It uses [3.6m Local](boolean_strips.md),
including wider discovery, direct insertion and spacing of short splits.
Partial matches still take the complete exact path. A separate
[batch experiment](boolean_batches.md) measures retaining complete
loops and cutting only the remaining contacts. The later
[shared verifier](boolean_shared.md) schedules those cuts alongside
full cuts in a batch. Both remain experimental. The ordinary Boolean
passes without `match_seams` still request exact subdivision.

**The original 3.6k matcher cut end-to-end time by 34% on the dense pocket
and 40% on the uneven one** in [two Metal runs](#measured-results).
Comparing dense medians, wall time fell by 412–416 ms and the stages
before classification saved 314–316 ms. Pairing samples by round gave
median wall savings of 405 and 414 ms. Classification processed 768
fewer pieces. The output
had 3,200 faces instead of 3,584 and its final checks saved 81–84 ms.
Late cleanup left the dense time close to the original or higher.
Large early matches remain opt-in. The [3.8 precision policy](boolean_precision.md)
separately permits automatic numerical repair. Try early matching when local drift
is acceptable and the crossing appears close to complete edge loops.
The [3.6l experiments](boolean_rounds.md) compare the cost of matching
longer intervals, keeping independent closed loops and matching in rounds.

## Record one reusable pair

```rust
use mopmesh::workgroup::{BooleanOp, gpu::BooleanCleanup};

// After recording both solid captures, with the same jobs and capacities
// as an ordinary direct Boolean. Distances are in the input coordinates.
let plan = solid.intersections(&jobs, 1, 4096)?.match_seams(
    6000,
    0.1, // snap_distance, including travel to a surviving vertex
    BooleanCleanup {
        short_edge: 1. / 64.,
        max_normal_change_degrees: 0.,
        ..Default::default()
    },
    None,
)?;
let pair = plan.encode(&mut encoder);
let hole = pair.construct(BooleanOp::Difference, 7000)?.encode(&mut encoder);
let checked_hole = hole.prepare_geometry()?.validate_solid()?.encode(&mut encoder);
let union = pair.construct(BooleanOp::Union, 7000)?.encode(&mut encoder);
let checked_union = union.prepare_geometry()?.validate_solid()?.encode(&mut encoder);
```

The capacities and tolerances are examples. In 3.6l, pass the snap radius
as the second argument to `match_seams`. Remove `snap_distance` from
`BooleanCleanup`. This keeps snapping exclusive to the early path. Pass the **unencoded**
intersection plan to [`match_seams`](../src/workgroup/gpu/prepared/pair/seam.rs).
It consumes the plan so it can mask the exact stages for individual
jobs. Reuse the classified pair across operations, including both
differences and XOR. Keep the inputs and jobs fixed. To require the
ordinary exact path, use `intersections`, `corefine`, `classify` as before.
The separate [late cleanup](boolean_cleanup.md) works after selection
and can change the output again if explicitly requested.

## Where work is saved

1. Search the prepared BVHs for overlapping triangle boxes. The
   [matcher](../shaders/kernels/prepared_match.wesl) tests these pairs
   for actual contact without computing cut coordinates. Vertices on
   contacting triangles compete within twice `snap_distance` because
   both donors can move. Reciprocal pairs vote for a consistent side
   on each mesh within each [contact region](../shaders/workgroup/seam_strips.wesl).
   Reuse the contact bits to rank partners along the selected rings.
   Prefer anchors and compatible turns. Fill an isolated gap only if
   both sides choose each other uniquely between paired neighbors.
2. Choose one position for both vertices by projecting each onto
   opposite incident planes. Minimize the largest normal displacement
   over both fans, then movement from the projected endpoint and
   source corner ID. Check actual travel from both originals.
3. Reconcile differing sample counts between two matches whose
   partners share an edge. Transfer up to seven ordered extra samples
   directly. For one surplus sample, try contracting a short edge or
   simplifying a near-planar interval first. Require the link
   condition, angle and travel limits. Otherwise split the opposite
   edge and both incident triangles. Without attributes a short split
   can move toward the interval midpoint if both original donors stay
   in budget. Attribute-bearing inputs keep the original weights.
   Subdivide at most one edge per source face. Longer or ambiguous
   chains can force a retry.
4. [Verify the proposal](../shaders/kernels/prepared_zip.wesl). Require
   one closed fan at each live vertex, unique reversed edges and exactly
   two seam neighbors per match. At every matched edge, each incident
   triangle must strictly separate the two opposite apexes of the other
   solid. Test this in both directions with grid orientation predicates.
   This rules out tangencies and ambiguous folds.
5. Include the full incident faces of moved, matched and removed
   vertices, plus both children of each split. Every original contact
   must be covered. Compare each live changed triangle against **both**
   solids using the new bounds, testing changed pairs once. Require
   disjointness or only the shared feature identified by the keys.
   Original BVH boxes could miss a newly created collision. Untouched
   self-pairs inherit input certification. Untouched cross-pairs were
   disjoint in the initial search.
6. On success the exact dispatches see an inactive job. They still
   launch but do no cutting, subdivision or fragment checks. Otherwise
   they use the original candidate list and overwrite any provisional
   pieces. [Resolution](../shaders/kernels/prepared_resolve.wesl) feeds
   one verified table to classification. Selection orients the requested
   pieces and welds matching construction keys. Final topology and solid
   checks still run. **Only a valid Boolean report publishes geometry.**

All of this stays on the GPU with one workgroup per pair per pass.
Independent jobs can batch. Final build and validation use one group per
output mesh. The automatic retry covers a rejected proposal. An exact
fallback can itself fail. A later classification or output failure is
reported normally. To retry without edits, record a fresh
`solid.intersections` for the same captures and jobs, then use the
[ordinary passes](mesh_booleans.md#record-the-passes) through selection.

## Tuning and limits

* Zero `snap_distance` skips matching. A positive radius limits the
  travel of every original vertex, including a removed vertex measured
  to its survivor, and new corners measured from their interpolated
  donors. `short_edge` and `simplify_distance` independently
  limit original edge length. `simplify_angle_degrees` limits departure
  from flatness during simplification. A larger radius can also create
  competing matches. It cannot guarantee that every edge will snap.
* `max_normal_change_degrees` defaults to 30. Zero requires each
  surviving changed face to stay in its original plane with the same
  orientation. Every surviving face must preserve projected orientation
  on its original dominant axis. These are local f32 travel and turn
  controls. They give no global volume or membership error bound.
* With `None`, only geometry is protected. Supply
  [per-corner attributes](boolean_cleanup.md#attributes-and-diagnostics)
  in source row order including padding to guard groups, UVs and normals
  within each operand. Opposite operands may retain distinct attributes.
  Surviving rows keep their corner donors. New samples use weights on
  the original edge. Deleted faces retain their row with zero pieces.
  On the wire, bit 31 of classification rounds marks fewer live pieces
  than source rows. The Rust decoder removes this bit.
* The matcher reserves 672 extra bytes per source face slot, plus
  reports, settings and optional attributes. It retains exact fallback
  capacity. Limits include 16,384 combined source triangles, 262,144
  candidates, local vertex IDs below three times the respective face
  count, and 48 incident faces per vertex. One bit per box candidate
  must fit in six workspace words per face. Region labeling reads a
  frozen set of labels per pass and must converge within 16 passes.
  Ambiguous rings may cause a retry even if an older matcher could
  weld the pair. A per-lane budget of 262,144
  bounds the nested fan comparisons for projections, link checks and
  protected attributes. The direct scan allows up to
  262,144 box visits and 32,768 narrow checks per lane. Partial matches,
  coplanar contacts, unsupported predicates and limits take the fallback.
  Insufficient buffer capacity at setup is an error.

Decode `plan.reports()` with `SeamReport::from_bytes` in 64-byte rows.
Counters describe the attempt, including refused edits. Only
`SeamStatus::Matched` indicates a shortcut. On a match the raw
`fallback_reports()` contain `RefinementStatus::NoPair` with zero pieces
and checks. See [the Metal tests](../tests/support/seam/early.rs) for
mixed batches, position and donor audits, rotated and reordered meshes,
two contractions to one vertex, a fan above the limit, a second crossing
missed by the proposal and a void that the proposed motion would hit.

## Design references

[Epic's FMeshBoolean](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/GeometryCore/FMeshBoolean?application_version=5.8)
exposes snapping, shared-edge welding, short-edge removal, planar
simplification and attribute guards. Its public API describes operations
on cuts. Moving the matching attempt ahead of cutting is our experiment.
[Unity ProBuilder](https://docs.unity3d.com/ja/Packages/com.unity.probuilder%405.0/api/UnityEngine.ProBuilder.MeshOperations.VertexEditing.html)
offers radius welding and a choice between averaging and keeping an
endpoint when merging. Those are mesh editing operations. Its separate
[experimental Boolean tool](https://github.com/Unity-Technologies/com.unity.probuilder/blob/master/Documentation~/boolean.md)
documents union, subtraction and intersection. We found no documented
early seam-matching contract there.
[Adaptive Mesh Booleans](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=3)
motivates splitting or collapsing to align samples.
[CGAL's border stitching](https://doc.cgal.org/6.1.2/Polygon_mesh_processing/index.html)
pairs identical border edges. Here the crossing and contact checks
establish when welding those edges is appropriate for two closed solids.
CGAL also describes [checking whole triangles against an envelope](https://doc.cgal.org/6.2/Surface_mesh_simplification/index.html).
Our travel check measures individual sample displacements. Applications
requiring an envelope guarantee should keep the exact path.

## Measured results

These are the historical 3.6k numbers at `5c27308`, including its
late comparison. The current cleanup policy can choose different edits.

The [full measurements](boolean_matching_timings.csv) cover two
opposite schedules on an Apple M1 Max with strict Metal math. Times
are medians in milliseconds for a fresh difference. Each cell shows
the two runs. “Before labels” includes the matching attempt, its
verification, resolution and all ordinary cut, split and verification
dispatches. It starts after the BVH candidate search. “Final check”
covers validation and publication after the output build.

| Pair | Strategy | Wall | Before labels | Final check | Output faces |
|---|---|---:|---:|---:|---:|
| regular | exact | 422 / 416 | 149 / 146 | 194 / 193 | 1,664 |
| regular | late | 417 / 415 | 147 / 147 | 190 / 189 | 1,636 |
| regular | early | 267 / 267 | 24 / 24 | 171 / 171 | 1,472 |
| regular | tight | 418 / 416 | 148 / 147 | 193 / 193 | 1,664 |
| dense | exact | 1,222 / 1,216 | 384 / 386 | 636 / 631 | 3,584 |
| dense | late | 1,226 / 1,247 | 384 / 387 | 640 / 647 | 3,552 |
| dense | early | 811 / 800 | 70 / 70 | 556 / 547 | 3,200 |
| dense | tight | 1,215 / 1,212 | 387 / 387 | 631 / 632 | 3,584 |
| uneven | exact | 1,377 / 1,389 | 458 / 464 | 696 / 696 | 3,712 |
| uneven | early | 828 / 834 | 71 / 71 | 547 / 549 | 3,200 |
| uneven | insert | 962 / 962 | 143 / 143 | 598 / 598 | 3,328 |
| uneven | simplify | 832 / 827 | 71 / 72 | 549 / 548 | 3,200 |
| tapered | exact | 411 / 419 | 145 / 147 | 190 / 191 | 1,664 |
| tapered | strict | 413 / 418 | 147 / 147 | 190 / 191 | 1,664 |
| tapered | loose | 265 / 269 | 22 / 22 | 171 / 172 | 1,472 |
| tapered | guarded | 416 / 417 | 146 / 147 | 190 / 191 | 1,664 |
| cavity | exact | 447 / 444 | 161 / 160 | 208 / 206 | 1,664 |
| cavity | collision | 466 / 470 | 181 / 183 | 208 / 209 | 1,664 |

**What the shortcut replaces.** On the uneven mesh the matcher tested
904 BVH candidate pairs and found 384 contacts. It matched 64 pairs
of original vertices. Short-edge removal retired 128 faces. The
changed set covered 512 live triangles and required 8,840 narrow
contact checks after filtering the new boxes. Ordinary refinement
produced 6,784 pieces and ran 148,292 directed triangle comparisons.
On a match those stages produced zero pieces and did zero checks.
Classification consumed 5,632 pieces from the matched table.
Those counts describe different loops. They exclude box visits and
the independent tests inside output certification.

Keeping the extra samples instead split 64 opposite edges. The longer
rim required 768 changed triangles and 14,836 narrow checks. The two
policies that removed the extra samples both produced a rim with 64
edges. Insertion produced 128, ordinary cutting 256. Every planar
variant reproduced the analytic pocket with volume 11.537109375.

**What tolerance changes.** Requiring exact support planes rejected
the tapered proposal. Allowing 10° of turn accepted it. The maximum
sample travel was 0.0828641 and volume changed from 11.539913 to
11.539548. Assigning distinct protected groups to each face vetoed
all 32 proposed pairs even at 10°. Those vetoes and the too-tight
radius cases recovered the ordinary results.

**Cost of missing a match.** The four configurations rejected in the
first matching pass took at most 1.5 ms of median GPU time in that
pass. Median paired wall deltas ranged from −1.0 to +4.1 ms. Differences
that small can be hard to distinguish from run-to-run variation.

The cavity case failed later. The matcher proposed 32 pairs. Checking
the edited faces found an unexpected contact and the original cut ran
in the same submission. The median paired wall penalty was 17.7 / 24.8
ms. The entire `prepared_zip` pass took about 20 ms of GPU time,
including topology checks, emitting pieces and the changed-face scan.
The penalty varied by about 7 ms between runs. Compare this separate
two-mode experiment only with its own exact control.
A later failure on a larger mesh could cost much more. Successful
checks on dense and uneven inputs took 67–139 ms. These fixtures give
no estimate of match or rejection rates on arbitrary surfaces.

**Size limit probe.** On the [3.6j pocket](boolean_seams.md) with
3,840 triangles per operand, ordinary verification reached its work
limit. The [regression test](../tests/support/seam/early.rs) reproduced
that refusal on fallback with a radius of 1/128. Both failures left
zero live output faces. The experimental indexed verifier accepted all
8,448 pieces from the same ordinary splitter.

At radius 0.1 the matcher found 64 pairs, retained all 7,680 input
triangles for classification and produced a certified difference.
The independent contact, donor, boundary and volume checks passed.
Volume agreed with the indexed result. This probe measures capacity
only. There is no successful ordinary result to time at this size.

**Where time goes next.** On the dense pair the initial match took
about 3 ms and checking the proposal took 67 ms. The old full
verification alone took roughly 350 ms. The final builder's solid
checks still consumed 547–556 ms, about 68% of the matched wall time.
The regular and uneven pockets show the same shift. Retain that
publication gate in any further experiments.

## Reproducing the timings

Use revision `5c27308` for the original 3.6k policies. The current
benchmark keeps all cases, with the retired snapping control removed
from the late comparison. The original late pass accepted no snaps
on the regular and dense cases.

The [Metal benchmark](../tests/support/seam/early/profile.rs) performs
a fresh A minus B. Only the original meshes are supplied, with no seam
hints. It uses the same [pockets](boolean_cleanup.md#how-to-reproduce-the-measurements)
and capacities as the earlier cleanup measurements. One pair per
submission, one workgroup per pair stage, 4,096 candidate slots and
one source row per original triangle. Output capacity is the sum of
both input triangle counts plus 64n. Here n is the number of intervals
per side of the original square column.

| Case | A | B | n | Input |
|---|---:|---:|---:|---|
| regular | 1,280 | 1,280 | 8 | Square blind pocket |
| dense | 2,816 | 2,816 | 16 | Denser slab and column |
| uneven | 2,944 | 2,816 | 16 | One surplus sample 1/16 along every nearby slab interval |
| tapered | 1,280 | 1,280 | 8 | Scale x and y at z = −1/32 on the column by 255/256, then translate both meshes by eight on each axis |
| cavity | 1,292 | 1,280 | 8 | Add a narrow sealed void to the tapered case, in the path of the moving wall |

| Mode | Settings |
|---|---|
| exact | Ordinary selection without edits |
| late | Cleanup after selection. Historical run also enabled snapping at 1/128. Today short 0.5/n, simplify 1/n at 5°, allow 30° face turns |
| early | Match within 0.1, remove short edges up to 1/64, require exact support-plane slides |
| tight | As early with radius 1/128, too small to close these loops |
| insert | As early with contraction disabled, split the opposite edges |
| simplify | As insert with planar simplification up to 1/32 |
| strict | Early settings on the tapered column |
| loose | As strict with a 10° face-turn allowance |
| guarded | As loose with a distinct protected group on every face |
| collision | Loose settings on the cavity pair |

The historical late comparison used the earlier policy. Its lengths apply to
different features from those used by early matching. This compares
two usable strategies, with different edit budgets. Only the exact
control keeps all original geometry and cutting decisions fixed.

```sh
MOPMESH_MATCH=8 cargo test --locked --release --features workgroup-bench \
  --test flat_cuts early::profile -- --include-ignored --nocapture \
  --test-threads=1 > forward.log 2>&1
MOPMESH_MATCH=8 MOPMESH_REVERSE=1 cargo test --locked --release \
  --features workgroup-bench --test flat_cuts early::profile -- \
  --include-ignored --nocapture --test-threads=1 > reverse.log 2>&1
MOPMESH_MATCH=8 MOPMESH_MATCH_CONTACT=1 cargo test --locked --release \
  --features workgroup-bench --test flat_cuts early::profile -- \
  --include-ignored --nocapture --test-threads=1 > cavity.log 2>&1
MOPMESH_MATCH=8 MOPMESH_MATCH_CONTACT=1 MOPMESH_REVERSE=1 cargo test \
  --locked --release --features workgroup-bench --test flat_cuts \
  early::profile -- --include-ignored --nocapture --test-threads=1 \
  > cavity-reverse.log 2>&1
python3 tools/boolean_matching.py forward.log reverse.log cavity.log cavity-reverse.log
```

Use strict Metal math with fast math off. Each case starts with one
untimed warmup per mode, then eight rounds rotating the starting mode.
Reverse the cycle in the second run. Time the cavity separately with
two modes per round. The other cases have four. Wall time includes allocation,
upload, input certification, all pair stages, selection, build, output
certification, readback of geometry and reports, CPU adoption and
volume. Fixture generation, source attribute generation, timestamp
resolution and independent audits are outside timing. Guarded attribute
packing and upload occur inside timing.

Check all warmups with the independent [contact oracle](../tests/support/sat.rs).
Also check matched corners, weights, reverse edges and donors. For every
planar result, verify the [analytic boundary](../tests/support/seam/audit.rs)
including winding, areas and volume. On tapered and cavity record volume
and travel separately. Every timed result must pass solid validation
and reproduce its warmup geometry and reports. On an automatic fallback
compare the exact refinement, classification, final report, coordinates
and triangles with the ordinary run.

The [summary script](../tools/boolean_matching.py) checks order, counters
and geometry statistics across both runs. It sums the GPU times for
match, zip, cuts, split, verify and resolve within each sample before
taking the median (`producer_median_ms`). This includes the cost of
masked dispatches. Stage medians need not add to the wall median.
The last three columns give quartiles of wall time minus the exact
wall time in the same round. Negative values mean faster. A zero in a
matcher counter with status `Off` means the pass was absent. The exact
control still searches the BVHs. `rim_edges` is unused for tapered
and cavity.
