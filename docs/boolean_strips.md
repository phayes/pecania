# 3.6m follow-up. Independent boundaries and better short splits

**17 full welds, three partial welds and two full exact retries.**
Independent selection lets one pocket use the inner ring while another
uses the outer ring on the same mesh. Better spacing raised minimum
triangle quality from 0.036 to 0.279 on the offset uneven pair at the
same maximum travel. Both changes happen during early seam matching.

**Promotion.** [`match_seams`](boolean_matching.md) now uses Local,
including spacing and independent selection. On promotion we froze
the input labels for each pass to remove scheduling dependence at
the pass limit. These timings predate the change. Mixed remains an
experiment. Nibe is unchanged. All measurements below are for
direct mesh difference on synthetic pairs.

## Results

Wall time in milliseconds, forward / reverse medians. **Bold** denotes
a full weld. A dagger (†) marks a weld plus an exact residual cut. Other
entries include full exact cutting. [All eight controls and stage
medians](boolean_strips_timings.csv) include refusals. On a refusal,
the edit and movement fields describe the proposed weld. Output
geometry metrics describe the exact retry.

| Mode | How it treats a seam |
|---|---|
| Exact | Ordinary cutting and fragment verification. |
| Single | Former public matcher, up to one missing sample per interval. |
| Direct | 3.6l interval insertion, up to seven samples. In the CSV only. |
| Loops | 3.6l single-sample matcher with residual cutting. |
| Combined | Previous wide search, one vote per mesh, turn preference and isolated-gap repair. |
| Spaced | Combined with a choice of insertion position for a short edge. |
| Local | Spaced with an independent side vote per connected contact region. Requires a full weld. |
| Mixed | Local with the residual cutter for contact regions left unclaimed. |

| Pair | Exact | Single | Loops | Combined | Spaced | Local | Mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `regular` | 88 / 88 | **56 / 55** | **56 / 56** | **56 / 56** | **56 / 56** | **56 / 56** | **56 / 56** |
| `dense` | 618 / 620 | **355 / 354** | **362 / 357** | **363 / 356** | **359 / 358** | **359 / 359** | **359 / 359** |
| `missing` | 89 / 93 | 89 / 97 | 90 / 95 | **55 / 59** | **56 / 60** | **56 / 59** | **56 / 60** |
| `sparse` | 88 / 89 | 90 / 90 | 91 / 92 | **56 / 57** | **55 / 57** | **56 / 56** | **57 / 57** |
| `mid` | 95 / 95 | **64 / 63** | **64 / 63** | **63 / 63** | **63 / 63** | **63 / 63** | **64 / 64** |
| `three` | 102 / 101 | 103 / 102 | 103 / 103 | **69 / 69** | **69 / 69** | **69 / 69** | **69 / 69** |
| `uneven` | 251 / 251 | **131 / 130** | **131 / 131** | **131 / 132** | **132 / 131** | **132 / 132** | **132 / 132** |
| `both` | 95 / 95 | **61 / 61** | **62 / 61** | **61 / 61** | **61 / 61** | **61 / 61** | **61 / 61** |
| `short` | 93 / 94 | **57 / 57** | **58 / 58** | **58 / 58** | **58 / 58** | **58 / 58** | **58 / 58** |
| `offset` | 94 / 93 | 95 / 95 | 96 / 95 | **56 / 56** | **56 / 56** | **56 / 56** | **56 / 57** |
| `curved` | 206 / 205 | **116 / 116** | **116 / 116** | **116 / 117** | **117 / 117** | **117 / 117** | **117 / 118** |
| `nearby` | 105 / 105 | 106 / 106 | 107 / 107 | 106 / 106 | 106 / 106 | 107 / 106 | 107 / 107 |
| `dual` | 221 / 220 | 222 / 221 | 193 / 192† | 222 / 221 | 224 / 222 | 224 / 222 | 195 / 192† |
| `offset_gap` | 94 / 94 | 94 / 95 | 95 / 95 | **56 / 56** | **57 / 56** | **57 / 56** | **57 / 56** |
| `offset_chain` | 109 / 109 | 109 / 110 | 110 / 110 | **68 / 68** | **68 / 68** | **68 / 68** | **69 / 70** |
| `offset_uneven` | 261 / 261 | 265 / 262 | 265 / 263 | **137 / 136** | **140 / 137** | **139 / 136** | **137 / 137** |
| `offset_dense` | 652 / 649 | 653 / 651 | 658 / 652 | **359 / 357** | **359 / 357** | **357 / 358** | **357 / 359** |
| `outer` | 89 / 89 | **54 / 54** | **55 / 54** | **54 / 54** | **55 / 54** | **55 / 54** | **55 / 55** |
| `opposite` | 164 / 162 | **89 / 88** | **92 / 88** | 165 / 163 | 166 / 164 | **92 / 89** | **91 / 90** |
| `dual_gap` | 220 / 220 | 221 / 221 | 222 / 222 | 221 / 221 | 221 / 221 | 222 / 223 | 192 / 192† |
| `dual_dense` | 652 / 649 | 655 / 651 | 569 / 567† | 655 / 655 | 653 / 654 | 654 / 655 | 567 / 571† |
| `dual_chain` | 113 / 114 | 114 / 115 | 115 / 115 | 114 / 114 | 114 / 114 | 115 / 115 | 115 / 117 |

Summing one unrounded wall median per input gives the following totals. Larger
jobs contribute more. These sums describe this particular mix of
synthetic pairs measured individually. They do not predict throughput
on arbitrary batches.

| Mode | Full | Partial | Full exact path | Total ms, forward / reverse |
|---|---:|---:|---:|---:|
| Exact | 0 | 0 | 22 | 4,501 / 4,497 |
| Single | 9 | 0 | 13 | 3,799 / 3,795 |
| Direct | 10 | 0 | 12 | 3,773 / 3,765 |
| Loops | 9 | 2 | 11 | 3,706 / 3,695 |
| Combined | 16 | 0 | 6 | 3,243 / 3,235 |
| Spaced | 16 | 0 | 6 | 3,243 / 3,238 |
| Local | 17 | 0 | 5 | 3,171 / 3,169 |
| Mixed | 17 | 3 | 2 | 3,030 / 3,036 |

**Mixed saved 6.6% / 6.1% over combined and 20.2% / 20.0% over
single.** On just the original 18 pairs it saved 1.1% / 0.7% over
combined. The four added pairs deliberately stress multiple crossings.
Local and mixed retained all 16 full welds from combined. On these
16 pairs, local added a median 0.11 / 0.12 ms to matching,
and mixed added a median 0.57 / 0.69 ms to wall time. On the
5,632-face dense pair, matching alone took 4.25 / 4.25 ms for
combined and 4.76 / 4.86 ms for local.

Spacing alone left total time within 0.2% of combined. Among the 16
shared full welds, only `offset_uneven` changed its minimum triangle
quality. Spaced took 140 / 137 ms there against 137 / 136 ms for
combined. The benefit there is triangle quality.

On the 5,644-face dual pocket, the mixed path took 567 / 571 ms. Of that,
241 / 244 ms went to fragment verification and 200 / 200 ms to
final checks. Matching took 4.88 / 4.90 ms. The [previous loops
strategy](boolean_rounds.md) already retained the primary weld there.

**Recommendation.** Take local matching and short-edge spacing
forward together for broader evaluation. They reuse the matcher's
workspace and recover the opposing-pocket case. Keep the mixed path
separate until its extra allocation, per-pair indexing and rejection
behavior have been tested with batches. The remaining retries need
more than a different distance threshold.

### Which cases changed?

- **Opposite pockets.** The public and direct matchers already
  handled this geometry. The previous combined approach lost a weld
  because it had to make the same side choice for both pockets. Local
  recovered both rings with 32 pairs and no triangle splits.
- **Dual, dual gap and dual dense.** Local found the primary loop but
  could not finish the whole pair with a weld. Mixed kept that loop.
  The earlier loops control also handled dual and dual dense. Only the
  new mixed variant handled dual gap with a partial weld. In the dual
  and dual gap tests, [48 of 376 box candidates](../tests/support/seam/whole/strips.rs)
  went to exact cutting.
  Verification still examined the complete combined geometry. On dual
  dense that meant 107,164 fragment checks.
- **Nearby and dual chain.** Nearby has overlapping contact regions
  only 1/32 apart. The matcher could not certify a separate closed
  weld there. Dual chain proposed 12 inserts on one loop and needed
  cutting on the other. The residual merge accepts a single uncut
  piece per claimed face. Both cases correctly recovered the full
  exact result. Neither is a partial success.

### Reading the CSV

`seam_checks` counts contact checks for an accepted full weld. For a
partial weld it counts the combined verifier's fragment checks.
`fallback_checks` counts ordinary full refinement checks. A partial
weld has zero full fallback checks even though it still cuts a
residual. The `rounds` column belongs to the previous zipper and
curve experiments. It does not count strip labeling passes.

## How a strip gets its own choice

The [previous matcher](boolean_combined.md) picked one side on each
mesh for the entire job. That fails on a slab with blind pockets in
both ends when only the inner ring fits at the top and only the outer
ring fits at the bottom.

The [new experiment](../shaders/workgroup/seam_strips.wesl) builds a
graph from the positive triangle contacts already recorded by the
[matcher](../shaders/kernels/prepared_match.wesl). Its nodes are faces
of both meshes. Each contact links a face on A to a face on B. We call
a connected component of this graph a strip. No exact cut coordinates,
sorted boundary arrays or host-provided loop IDs are needed.

1. Start with one label per face. In parallel, link the larger of two
   labels to the smaller and shorten paths by following a parent twice.
   Require one complete pass with equal labels on every contact.
   A limit of 16 passes bounds work. Failure takes the exact path.
2. Each reciprocal vertex pair votes once for the inside or outside of
   each mesh on its strip. A vertex incident on two strips abstains.
   Ties favor the inside. A strip with fewer than three votes is
   left for exact cutting. This threshold is a proposal heuristic.
3. Extract the [rings](../shaders/workgroup/seam_boundary.wesl) from
   the chosen sides. Repeat the filtered search, turn preference and
   one isolated-gap repair from the combined matcher. Retain all
   attribute, orientation, travel, topology and contact checks.

The labels, counts and side choices reuse the spare half of the
existing pair workspace before the matcher can create split vertices.
The election runs inside the same 64-lane match stage. Its cost includes
replaying the saved contact bits and scanning the face slots.

This is conservative. Loops touching the same source face belong
to one strip. Nearby strips can share an unmoved vertex, but an
original contact across claimed and unclaimed stars vetoes the mixed
attempt. A broken ring, failed fit or protected edit can still reject
the whole pair. The experiment does not retry individual bad proposals
on new sides.

### Labeling passes

An untimed diagnostic read the pass count from the proposal before
certification. It ran each case in the original and reversed face order.
The counts include the last pass that confirmed agreement. Both
orders gave the same counts in this run.

| Pair | Box candidates | Labeling passes |
|---|---:|---:|
| Regular | 168 | 6 |
| Dense | 648 | 7 |
| Offset dense | 644 | 8 |
| Opposite | 336 | 6 |
| Dual dense | 712 | 7 |
| Large, 15,360 input faces | 1,320 | 7 |

The original maximum was eight of 16. After promotion, the frozen
labels took 6, 8, 9, 6, 8 and 9 passes respectively in both orders.
The new maximum was nine of 16. This margin applies only to these
inputs. Different contact graphs can change the pass count.
The large pair was a separate 128-sample test and
welded completely. Dual dense finished labeling but still required
residual cutting. A forced one-pass limit on regular returned
`Limit` and reproduced the full exact result. The diagnostic reuses
the proposal word normally reserved for residual work and cannot be
enabled with mixed plans.

### Partial welds

The **local** variant requires full coverage. **Mixed** adds the
[3.6l residual path](boolean_rounds.md#one-matched-loop-and-one-exact-cut).
It can weld a complete loop and cut unclaimed candidates exactly if
the claimed stars need no splits or collapses. The mixed plan must
pass the verifier on all combined fragments using current geometry
before it can suppress the ordinary full cut. A failed mixed attempt
restarts from the immutable original pair.

This residual path uses extra storage and filter, merge and commit
stages. Each still runs in one workgroup. The harness supports one
pair at a time. A public batch implementation would need independent
offsets and capacity checks in those stages. The local and spaced
variants do not pay for a separate residual subdivision.

## Short edges that exceed the collapse budget

On `offset_uneven` the short-edge threshold is 1/64. The mesh has
32 extra samples near their original neighbors. The [regression
test](../tests/support/seam/whole/strips.rs) reads the actual fitted
anchors back from the live face rows. It checks each surplus vertex
against its closest original anchor after fitting. Two would have to
travel farther than 0.1 to collapse. Keeping those samples and copying
their original fractions to the other mesh created very thin triangles.

**Spaced** keeps the anchors fixed and still inserts those two
counterparts. For a single short sample between two anchors, it tries
half, a quarter and an eighth of the interval from the nearer anchor,
stopping at the first fraction farther from the endpoint than the
original fraction that both donors can reach. It uses the corresponding
interpolation weights on the other mesh. The original fraction remains
the fallback. Protected inputs keep the original weights, even when the
attributes agree. Multi-sample runs keep their previous rule.
The normal and collision checks still apply after repositioning.

| Offset in units of 1/128 | Previous minimum quality | Spaced minimum quality | Maximum travel, both |
|---|---:|---:|---:|
| ±x or ±y | 0.0358 | 0.2785 | 0.09457 |
| +x and +y | 0.0333 | 0.2691 | 0.09944 |
| +2x | Exact retry | Exact retry | — |

Quality is `4√3 × area / (a² + b² + c²)` over triangle side lengths.
One is equilateral. For the axial shifts the shortest output edge grew
from 0.015625 to 0.0546875. Both versions collapsed 30 edges and
inserted two counterparts. The spacing heuristic improves separation
along one interval. It does not optimize the angles of all neighboring
triangles or guarantee a minimum quality on other meshes.

## Related work

- [Schmidt and Brochu, §3.3](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=4)
  use votes between loops to decide which boundaries to zipper. We use
  the original contact graph for grouping and vote on sides within it.
- [GPU graph connectivity algorithms](https://www.cs.umd.edu/~laxman/papers/GCONN.pdf#page=5)
  use linking and path compression. Our bounded variant accepts a
  labeling only after a full check of the cached contacts.
- [CGAL's constrained relaxation](https://doc.cgal.org/latest/PMP_Remeshing/group__PMP__local__remeshing__grp.html)
  allows boundary vertices to move along their polylines. Our spacing
  trial tests three locations during a single insertion and checks the
  movement from each donor separately.

## Measurement and reproduction

The first 18 pairs repeat the [combined study](boolean_combined.md).
The four added cases all have multiple crossings.

| Pair | Geometry |
|---|---|
| `opposite` | One slab, two opposing blind pockets. Each needs a different side. |
| `dual_gap` | Lower the main cutter ring on `dual` from −1/32 to −11/128. Only wider discovery reaches it. |
| `dual_dense` | Increase the primary loop on `dual` to 64 samples. |
| `dual_chain` | Four intervals on the primary loop each need three new samples. A second pocket still needs exact cutting. |

The [harness](../tests/support/seam/whole.rs) times mesh difference
on an Apple M1 Max on AC power, in release mode with
`metal_strict_math` enabled and fast math off. The snap distance is
0.1, the short-edge limit is 1/64 and permitted normal rotation is
zero degrees. Every stage uses a single workgroup per pair or output.
The matching and seam checks use 64 lanes. Fragment verification and
the two variable-width output checks use 256 lanes.

Each pair and mode has an audited warm-up and four timed runs in each
order. Rotating the start and reversing the order puts each mode first
once. Wall times include capture, any residual work and retries,
classification, output assembly, validation, readback and decoding.
Stage medians are selected GPU times. They do not sum to the wall
median.

Each warm-up checks closed topology and runs an independent integer
separating-axis test. Full welds get donor, motion and adjacency
checks. Mixed welds must pass combined verification. Every weld must
stay within the movement limit and agree with the exact volume to
within 0.000001 on these inputs. This volume check alone cannot
establish equivalence on arbitrary shapes. Timed outputs must reproduce
their warm-up geometry and reports. Retries must recover exact output,
including auxiliary rows in the audits.

Regression tests reverse operands and face order, exercise protected
inputs and all five operations, and force a residual collision. The
collision must fail combined verification and reproduce the original
exact result. Collision tests loosen the normal limit to 10°
to get past the earlier fit check.

```sh
unset MOPMESH_REVERSE MOPMESH_STRIPS
cargo test --locked --release --features workgroup-bench --test flat_cuts whole:: -- --ignored --nocapture --test-threads=1
export MOPMESH_STRIPS=4
cargo test --locked --release --features workgroup-bench --test flat_cuts whole::strips_profile -- --ignored --nocapture --test-threads=1 >forward.log 2>&1
MOPMESH_REVERSE=1 cargo test --locked --release --features workgroup-bench --test flat_cuts whole::strips_profile -- --ignored --nocapture --test-threads=1 >reverse.log 2>&1
python3 -B tools/boolean_whole.py --strips forward.log reverse.log
```
