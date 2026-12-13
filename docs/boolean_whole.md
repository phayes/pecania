# 3.6m. Whole-boundary matching in one workgroup

**A wider search and a consistent boundary choice explain the gains
on these 13 pairs.** The two whole-loop proposals each welded 11.
Widening the direct search got 10 of those 11, preserved the per-donor
motion budget and gave better triangles on the uneven mesh. For the
remaining offset case a consistent choice of ring alone was enough.
The [follow-up benchmark](boolean_combined.md) combines both ideas in
one early proposal and adds five harder cases. The measurements below
are the original comparison of the separate strategies.

## Results

Apple M1 Max on AC power, strict Metal math, fast math off. Median
wall milliseconds in two opposite orders, four timed repetitions per
order. Each job computes a difference and includes preparation, all
candidate work, any automatic exact retry, classification, selection,
output build, final checks and readback. Bold values denote a full
weld. A star marks a mixed weld plus residual cut. Plain values
include ordinary exact cutting.

| Case | Exact | Single | Direct | Wide | Loops | Strip | Curve | Zipper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Regular | 88 / 88 | **55 / 55** | **56 / 55** | **55 / 56** | **56 / 56** | **55 / 56** | **56 / 56** | **56 / 55** |
| Dense | 624 / 615 | **361 / 351** | **361 / 352** | **363 / 352** | **358 / 351** | 626 / 618 | **365 / 354** | **365 / 352** |
| Missing | 89 / 90 | 89 / 90 | 90 / 90 | **55 / 55** | 90 / 90 | **56 / 56** | **56 / 56** | **56 / 56** |
| Sparse | 89 / 88 | 90 / 89 | 91 / 89 | **56 / 56** | 91 / 90 | **56 / 55** | **56 / 56** | **56 / 55** |
| Mid | 96 / 95 | **64 / 64** | **64 / 64** | **63 / 64** | **64 / 65** | 96 / 96 | **64 / 63** | **63 / 63** |
| Three | 103 / 101 | 103 / 102 | **70 / 69** | **70 / 69** | 104 / 103 | 104 / 102 | **70 / 69** | **69 / 68** |
| Uneven | 253 / 250 | **131 / 130** | **132 / 131** | **132 / 131** | **135 / 131** | 256 / 252 | **153 / 150** | **143 / 142** |
| Both | 95 / 98 | **61 / 64** | **60 / 62** | **60 / 61** | **61 / 63** | 94 / 99 | **61 / 63** | **60 / 63** |
| Short | 92 / 98 | **56 / 61** | **57 / 61** | **57 / 61** | **57 / 61** | 92 / 100 | **59 / 64** | **57 / 62** |
| Offset | 93 / 99 | 94 / 101 | 94 / 100 | 94 / 100 | 95 / 101 | **55 / 59** | **55 / 60** | **55 / 60** |
| Curved | 203 / 214 | **114 / 124** | **115 / 124** | **115 / 124** | **115 / 125** | **115 / 125** | **116 / 125** | **115 / 124** |
| Nearby | 105 / 112 | 105 / 113 | 105 / 115 | 105 / 114 | 106 / 113 | 105 / 113 | 105 / 116 | 105 / 114 |
| Dual | 217 / 222 | 219 / 222 | 220 / 223 | 221 / 223 | 190 / 192★ | 219 / 223 | 219 / 224 | 219 / 227 |

The [full results](boolean_whole_timings.csv) include stage medians,
attempted edits, check counts, minimum edge length, worst triangle
quality and volume.
The number of rounds is one for a curve refinement, the actual number
of movement steps for zippering and zero for the other methods.
The three whole-boundary modes read one extra 64-byte proposal report
inside the timer. The independent audits run on the untimed warm-up.
Each timed result is checked against that mode's warm-up outside the
timer. The reverse run slowed on several late cases. Compare modes
within the same case and order.

The timed runs preceded the last diagnostic changes for overfull
edges and stalled rounds. Neither path was taken in this matrix.
Both whole-loop refusals occurred during ring extraction.

In the 5,632-face dense trial the direct proposal took 3.34 / 3.21 ms.
Curve discovery and matching took 6.13 / 6.12 ms. Zippering took
3.91 / 3.87 ms. Certifying the seam cost 65–71 ms and output checks
alone cost 184–188 ms. The advantage comes from avoiding a complete
cut and subsequent fragment verification. Sub-millisecond differences
between successful proposals are small compared with the variation
between runs.

### Which part helped?

- **Sparse and missing anchors.** The 16-sample pair has either four
  tool vertices within 0.1 of a source vertex or none. The harness
  counts them independently. Direct found four or zero matches and
  retried. Wide, strip, curve and zipper all got 16 pairs with at most
  0.09145 displacement. This is the clearest win for wider discovery.
- **Offset.** Moving the cutter by 1/128 along one axis changed the
  local pairings. The topology check vetoed both direct and wide.
  Strip, curve and zipper all succeeded with 16 pairs and no new
  vertices. The strip control needed no movement rounds.
- **Dense.** The strip alone paired 60 of 64 vertices. One movement
  round made all 64 reciprocal. Direct already reached 64. The result
  has 3,200 faces, down from 3,584 with exact subdivision.
- **Insertion.** Both whole-loop strategies inserted on both operands
  in the same job. On four intervals missing three samples each,
  curve inserted 12 in one pass and zipper took three movement rounds.
  Direct also welded all four intervals. The single-sample control
  retried.
- **Uneven.** Direct and wide removed 32 short edges. Curve inserted
  32 counterparts. Zipper removed 24 and inserted eight. The max
  displacement was 0.08839 on curve and 0.09929 on zipper and direct.
  Worst triangle quality was 0.0193 on curve, 0.0182 on zipper and
  0.3149 on direct, using four times the square root of three times
  the area divided by the sum of squared side lengths. One is
  equilateral. A valid result can still have very thin triangles.
- **Competing loops.** A second cut 1/32 away fell inside the snap
  radius. Every proposal refused and the exact output was recovered.
  With a second cut 1/8 away, only the independent-loop experiment
  retained the first weld and cut the second loop separately.

These are synthetic pockets and a polygonal curved control, with
different densities, offsets and edits. They cannot establish a
general success rate or universal thresholds. In particular, this
compares difference volumes under a zero-degree normal-turn policy.
All matches preserve the exact volume to within 0.000001 on these
fixtures. Volume alone cannot establish shape equivalence. Proposals
with greater allowed distortion need their own error and quality tests.

## What changed

The [new module](../shaders/workgroup/seam_boundary.wesl) generates
candidate correspondences. The [matcher](../shaders/kernels/prepared_match.wesl)
fits them to the two original surfaces. Only the
[existing certifier](../shaders/kernels/prepared_zip.wesl) can authorize
skipping the exact cutter. Curve and zipper remain benchmark controls.
Public callers now get [independent selection](boolean_strips.md) and the
[one-sided fragment verifier](fragment_verification.md).

Every stage uses one workgroup per pair or per output. A group of 64
lanes proposes the seam, another certifies it. The validation schedule
is the same across modes, including 256 lanes for fragment verification
and the two variable-width output checks. All modes use a 0.1 snap
budget when matching and a 1/64 short-edge limit where applicable.
[Unreal’s FMeshBoolean](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/GeometryCore/FMeshBoolean)
also distinguishes snap tolerance from short-edge removal. The 3.6l
historical measurements used other widths and cleanup settings. Compare
within this harness. Both whole-loop strategies operate entirely on the
GPU using the pair's existing six workspace slots per reserved source
face. They take no ordered vertices, known seam, or loop count from the
host. All tests use triangle meshes on both sides.

| Mode | How it finds a common boundary |
|---|---|
| exact | Cut, split and verify the original operands. |
| single | Former public matcher, at most one missing sample per interval. |
| direct | [3.6l](boolean_rounds.md) direct insertion, up to seven missing samples in a run. |
| wide | Same as direct, with twice the search distance and unchanged motion limits. |
| loops | [3.6l](boolean_rounds.md) independent loops plus exact residual cutting. |
| strip | One consistent ring per side and one reciprocal nearest search. No motion rounds, splits or collapses. |
| curve | Establish a common curve parameter, then insert missing counterparts on either side. |
| zipper | Move both loops, split and collapse locally, then search again. |

### Separate the search radius from the motion budget

If two donors can each move at most *s* to the same point, they can
start as far as *2s* apart by the triangle inequality. That is a necessary
condition. It says nothing about feasible support planes or connectivity.
[Open CASCADE's vertex interference test](https://github.com/Open-Cascade-SAS/OCCT/wiki/boolean_operations/f545082329b32787bca9a2f776aef92e244983cf)
also considers the sum of the two tolerances. The wide control changes
only the radius used to find and rank candidates on contacting faces.
The wider squared-distance ranking bins can change a tie even when
both candidates were already in range. A projected pair still
has to fit both individual motion budgets. A farther tentative pairing
can displace a good match, so the wider search has no guarantee of
success.

### Find the rings

Strip, curve and zipper mark the corners of contacting triangles
against all incident crossing planes. An exterior vote wins at a
crease. The two interior vertices of a triangle with one exterior
corner define a directed edge. Require exactly one incoming and one
outgoing edge per boundary vertex. This conservative heuristic can
refuse concave crossings, branching strips or an isolated contact.
It is a proposal for closed, oriented inputs. It does not establish
inside/outside classification for the Boolean.

### Match along the intersection curve

[Biermann, Kristjansson and Zorin](https://cims.nyu.edu/gcl/papers/biermann2001abo.pdf#page=6)
use curve correspondence to refine either boundary at missing samples.
Here the match stage pays for the actual triangle cuts. Two original
feature IDs identify a segment endpoint. A unique mate is required on
another segment. One lane walks each closed component with a canonical
start and orientation. The matching metric uses arclength on the
rounded polyline. Equal rounded positions never connect components.

Project the samples onto their closest component, reject ambiguous
components and require locally monotone circular order. Accept
reciprocal neighbors within *s* in the common parameter. For every
remaining sample, find its unique open interval in the other ring.
Insert on that edge, even if its endpoints lack direct partners.
The fit retains the projected curve point and the original edge
weights. Order inserts by weight and use the same chain on the two
incident faces in opposite directions. Our fixed arclength threshold
and bounded simultaneous insertion differ from the paper's local
spacing rule and repeated refinement.

### Move and remesh the rings

[Schmidt and Brochu, §3.2](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=3)
use alternating movement and remeshing to establish a bijection. Here
each round starts from a fresh exhaustive nearest search on the live
samples, including all virtual splits and excluding collapsed vertices.
An equal-distance tie cannot establish a unique partner.

1. Move simultaneously by at most half the gap and at most *s*/8.
   Freeze a step that would exceed the cumulative distance from the
   fixed donor. A pilot at *s*/4 pulled some samples too close to an
   existing neighbor before a counterpart was inserted.
2. Propose short-edge collapses only into retained mutual neighbors.
   For runs of unmatched samples, find the current opposite subinterval
   on the original donor edge. If it exceeds 1.5 times the shorter
   adjacent length, the sample closest to the relative midpoint gets
   priority. Insert at most one virtual sample per original edge per
   round. Keep the original donor parameter throughout.
3. Search again. Require a complete reciprocal pairing, including each
   virtual sample and its owner. Stop on no progress or after six rounds.
   On success fit real pairs to the original face planes, and interpolate
   new edge points from those fitted endpoints. Motion guides the search.
   Final positions and all retired donors get a separate drift check.

The trials bound the combined ring size at 256 original samples. The
curve trial additionally needs at most three candidates per source
face on average and at most 512 nonzero segments. Each triangle may
have one subdivided edge and at most seven inserts. Long searches
and segment linking can be quadratic in these small bounds.

The limit tests check that the curve path accepts seven inserts on
one edge and refuses eight. Zippering reaches the six-round ceiling
on the four long intervals even after creating 28 virtual samples.
A 272-sample boundary exceeds the ring budget for both methods.
Each refusal must reproduce the exact result. These tests do not
independently exhaust the 512-segment limit.

## Correctness and accounting

The matcher checks attributes, link conditions on collapses, face
orientation, support planes and original-donor motion. It regenerates
current triangle bounds after fitting. The certifier enforces order
agreement on the staged mesh by requiring two shared seam neighbors
at every paired vertex. It
checks both fans, mutual seam edges, crossing directions and contacts against the
combined geometry. It uses the updated bounds on **both** sides.
Only a certified match masks further exact work. Refusal runs the
ordinary exact path on the immutable captures. A failed exact result
cannot become a valid Boolean through this retry.

The [tests](../tests/support/seam/whole.rs) check closed topology and
run an independent integer separating-axis test on every audited output.
They check corner donors and reverse adjacency on full matches, including
splits on both operands. Mixed residual results use the existing 3.6l
combined verifier. Every retry must reproduce the exact reports,
geometry bits and, on audited runs, the split rows, links, classifications
and provenance. Separate tests reverse the operands and face order,
exercise all five operation modes, veto protected groups, reduce the
motion budget and force a collision with a nearby cavity. A successful
proposal has zero exact fallback fragments. Curve discovery still pays
for its own cuts inside the match stage.

## Reproduction

Run on an idle machine on AC power. The runtime requires
`metal_strict_math` and disables fast math. The [summary tool](../tools/boolean_whole.py)
checks stable counters, geometry diagnostics and the rotation of the two
complete runs, then excludes sample zero before computing medians.

```sh
unset MOPMESH_REVERSE
cargo test --locked --release --features workgroup-bench --test flat_cuts whole:: -- --ignored --nocapture --test-threads=1
export MOPMESH_WHOLE=4
cargo test --locked --release --features workgroup-bench --test flat_cuts whole::profile -- --ignored --nocapture --test-threads=1 >forward.log 2>&1
MOPMESH_REVERSE=1 cargo test --locked --release --features workgroup-bench --test flat_cuts whole::profile -- --ignored --nocapture --test-threads=1 >reverse.log 2>&1
python3 -B tools/boolean_whole.py forward.log reverse.log
```
