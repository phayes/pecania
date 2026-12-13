# 3.6m follow-up. Wider discovery with consistent boundary selection

**The combined matcher welded 16 of 18 pairs.** Widening the direct
search alone welded 11. Selecting a consistent boundary at the old
radius also welded 11, with different failures. The combination kept
every success of either strategy. It used the original 0.1 motion
limit throughout. The other two pairs took the ordinary exact path.

The gains come from avoiding retries on offset meshes. A single choice
of side for an entire operand can conflict across multiple loops, and
one successful weld produced thin triangles. The [follow-up study](boolean_strips.md)
tests independent side votes and better spacing of short inserts.
The follow-up's local matcher has since been promoted. Nibe is unchanged.

## Results

Wall time in milliseconds, forward / reverse medians, five timed
differences per order. **Bold** means a certified full weld. All
other entries include exact cutting and verification. Compare within
each row and order. The [complete CSV](boolean_combined_timings.csv)
includes all ten modes, timings by stage, attempted edits, refusal
reasons, check counts, drift and output quality. For a retry, proposed
edits and motion refer to the rejected attempt. Geometry metrics
describe the final exact output.

| Pair | Exact | Direct | Wide | Ring | Combined | Zipper |
|---|---:|---:|---:|---:|---:|---:|
| `regular` | 89 / 90 | **56 / 55** | **56 / 56** | **56 / 56** | **56 / 56** | **55 / 55** |
| `dense` | 621 / 621 | **356 / 358** | **361 / 359** | **359 / 358** | **359 / 357** | **356 / 356** |
| `missing` | 89 / 89 | 90 / 90 | **55 / 56** | 90 / 89 | **56 / 55** | **56 / 55** |
| `sparse` | 88 / 88 | 90 / 89 | **55 / 55** | 90 / 89 | **56 / 55** | **55 / 55** |
| `mid` | 96 / 96 | **63 / 64** | **63 / 64** | **63 / 64** | **63 / 63** | **63 / 63** |
| `three` | 102 / 102 | **68 / 69** | **68 / 69** | **69 / 69** | **69 / 69** | **68 / 69** |
| `uneven` | 253 / 251 | **131 / 131** | **131 / 131** | **131 / 131** | **131 / 131** | **141 / 140** |
| `both` | 96 / 94 | **61 / 61** | **61 / 60** | **61 / 60** | **61 / 61** | **61 / 60** |
| `short` | 94 / 93 | **58 / 57** | **58 / 57** | **58 / 58** | **59 / 58** | **58 / 57** |
| `offset` | 94 / 94 | 97 / 96 | 96 / 95 | **58 / 56** | **56 / 56** | **57 / 56** |
| `curved` | 205 / 206 | **116 / 116** | **116 / 116** | **116 / 117** | **117 / 117** | **116 / 116** |
| `nearby` | 105 / 106 | 107 / 107 | 107 / 106 | 106 / 106 | 106 / 106 | 106 / 106 |
| `dual` | 221 / 221 | 222 / 224 | 223 / 223 | 221 / 220 | 223 / 220 | 224 / 222 |
| `offset_gap` | 95 / 93 | 95 / 94 | 96 / 96 | 95 / 95 | **56 / 56** | **56 / 56** |
| `offset_chain` | 110 / 110 | 111 / 109 | 112 / 112 | 110 / 110 | **68 / 69** | **68 / 68** |
| `offset_uneven` | 261 / 262 | 265 / 265 | 264 / 265 | **136 / 138** | **137 / 137** | 266 / 265 |
| `offset_dense` | 650 / 661 | 654 / 656 | 657 / 663 | 658 / 662 | **357 / 356** | 654 / 659 |
| `outer` | 89 / 89 | **54 / 54** | **54 / 54** | **54 / 56** | **54 / 55** | 89 / 90 |

Summing one wall median per pair gives 2,084 / 2,076 ms combined,
2,636 / 2,637 ms for wide and 3,358 / 3,367 ms for exact. This is
about 21% less time than wide and 38% less than exact for this mix.
These are synthetic workloads. **On the original 13, the saving over
wide was 2.8% / 3.0%.** On the five added cases designed around
offsets and side selection, it was 43.2% / 43.5%. Summing individual
medians gives more weight to large jobs. Actual batch costs and
performance on other meshes remain open.

On the 11 pairs that wide also welded, the median increase in the
matching stage was 0.23 ms in each order. The median change in wall
time was +0.5% / +0.3%. Small timing differences are hard to separate
from run variation. On the two 5,632-face inputs, the extra matching
cost was larger, about 1 ms. On the offset one, matching took
4.24 / 4.22 ms against 3.29 / 3.36 ms for wide. Certification took
66.99 / 66.66 ms and final checks took 185.98 / 185.79 ms for the
combined matcher. The win comes from avoiding a full cut and fragment
verification when the original proposal would fail.

### What changed the outcome

- **Offset and gap.** The wide search found 16 pairs but failed the
  topology check on `offset_gap` and `offset_chain`. At the old radius
  the ring matcher found no partners. The combination welded both
  inputs with 16 real pairs each and 12 inserts on the chain. Maximum
  travel was 0.09440. All three modes saw the same candidate and
  contact counts on each input.
- **Dense offset.** Wide found 64 pairs but failed topology. Electing
  a side found 62, preferring similar turns found 63, and filling one
  remaining gap gave 64. Filling gaps without the turn preference gave
  only 62 in an untimed control. The combined result had 3,200 faces
  and 8,541 seam contact checks. Exact cutting gave 3,708 faces and
  141,526 fragment checks. These counters describe different tests
  and exclude the common final output checks.
- **Outside ring.** Forcing the inside failed the distortion check on
  `outer`. Allowing the vote to select the exterior yielded 16 pairs.
  The simpler direct matcher also succeeded here. Zipper uses the
  interior ring, so this fixture rules out that choice before any
  comparison of motion strategies.
- **Uneven spacing.** The combination removed all 32 short edges on
  `uneven`. It retained the direct matcher's minimum triangle quality
  of 0.315. Zippering removed 24 and inserted eight samples, giving
  a minimum of 0.018.
  On `offset_uneven` the combination removed 30 and inserted two.
  Its minimum quality dropped to 0.036. Quality is `4√3 × area / (a² + b² + c²)`
  for side lengths `a`, `b` and `c`. One is equilateral.
- **Competing loops.** Both `nearby` and `dual` were incomplete.
  The [earlier independent-loop trial](boolean_whole.md#which-part-helped)
  retained a partial weld on `dual`. This study does not combine
  per-loop selection with residual cutting.

### Controls

The first 13 pairs repeat the [whole-loop comparison](boolean_whole.md).
Five stress tests combine its failure modes. The offset moves the
cutter by 1/128 along x. The gap also lowers its nearest ring from
−1/32 to −11/128. The two surfaces still intersect.

- `offset_gap` has no original cross-mesh vertex pair within 0.1.
- `offset_chain` adds three extra samples in each of four intervals
  to that pair.
- `offset_uneven` combines the offset with short edges on a
  32-sample ring, at the original depth.
- `offset_dense` repeats the offset and gap with 64 samples per ring.
- `outer` moves the inner ring from 15/16 to 14/16 and leaves the
  outer ring at 17/16. Only the outside can reach the seam.

| Mode | Proposal | Original 13 welded | All 18 welded |
|---|---|---:|---:|
| exact | Always cut and verify | — | — |
| single | Former public matcher, one missing sample per interval | 7 | 8 |
| direct | Direct insertion for up to seven missing samples | 8 | 9 |
| wide | Direct with search radius 2s | 10 | 11 |
| ring | Full combined algorithm with search radius s | 9 | 11 |
| inner | Wide, restricted to the two interior rings | 11 | 14 |
| elect | Inner with a vote on which side to use on each mesh | 11 | 15 |
| turn | Elect with a preference for compatible turns | 11 | 15 |
| combined | Turn with one pass to fill isolated gaps | 11 | 16 |
| zipper | Iterative [3.6m zippering](boolean_whole.md) | 11 | 13 |

## How it works

This is one early proposal in [prepared_match.wesl](../shaders/kernels/prepared_match.wesl).
It runs before the exact cutter, with no extra dispatch, host readback or
allocation for the new steps. It extends the [3.6l direct interval
matcher](boolean_rounds.md).

1. **Discover contacts once.** Each candidate triangle pair gets one
   contact test. Save a bit for each hit in the workspace field later
   used for valences. Mark each original vertex against the incident
   crossing planes. Any exterior or on-plane observation wins.
2. **Vote on a boundary.** Within contacting faces rank potential
   partners up to twice the snap limit, `2s` apart. Each reciprocal
   pair votes once for the inner or outer side of each mesh. Use the
   majority on each mesh, breaking ties inward. This keeps the choice
   consistent around an offset loop where the closest side changes
   from one edge to the next.
3. **Rank partners on those two rings.** Require each ring vertex to
   have one predecessor and one successor. Replay the cached hits,
   restricting votes to the selected rings. A turn over 60° marks a
   corner. Unless the points coincide, put corner-to-straight votes
   in the same lower priority class as spare samples. Distance ranking
   uses the squared search radius, so doubling the radius also makes
   the squared-distance bins four times wider.
4. **Fill isolated gaps once.** If an unpaired vertex has two paired
   neighbors, look between their partners on the other ring. At most
   two vertices need checking. Require a unique in-range candidate
   and a mutual choice. The workgroup records all proposals before
   publishing any new pairs. This can connect vertices whose own
   triangles never touched. They can still fail the surface fit.
5. **Edit and certify.** On ring edges only, remove eligible short
   edges and insert missing counterparts using direct interval
   matching. Allow up to seven inserts per edge and one subdivided
   edge per source face. Account for every chosen ring vertex.
   Fit to the original supports and enforce motion limits on the
   original donors, including donors of inserted and collapsed
   samples. Rebuild bounds on both sides. The [seam certifier](../shaders/kernels/prepared_zip.wesl)
   checks links, fans, crossings and contacts on the staged geometry.
   Only its approval skips exact cutting, splitting and fragment
   verification. Output validation always runs.

Both donors can move, so two points up to `2s` apart may still reach
a shared position with each moving at most `s`. Discovery alone
cannot prove that a position exists. In particular, the 60° turn
heuristic changes candidate ranking only. The normal-change limit
in the benchmark is **zero degrees**.

The [ring extractor](../shaders/workgroup/seam_boundary.wesl) uses
the original vertex slots directly. This avoids the 256-sample table
used by the curve and zipper experiments. The contact bitset must fit
in six existing workspace words per source face, with the usual
candidate, row and traversal limits still in force. Any failure
retries from immutable captures. A rejected chain now clears the extra
links it wrote beyond the live exact pieces. The offset-chain control
exposed stale auxiliary links even when the final mesh was correct.

### Related work

[Gobewan, Xu and Turner](https://diglib.eg.org/server/api/core/bitstreams/ac1d7f59-3ab8-4449-8df6-94db6dbff6d3/content#page=3)
prioritize sharp features when choosing correspondences for stitching.
They consider dihedral angles. Here we measure turns along the selected
boundary. [Unreal's coincident-edge merge](https://dev.epicgames.com/documentation/en-us/unreal-engine/API/Runtime/GeometryCore/FMergeCoincidentMeshEdges)
can require unique edge pairs. Here uniqueness is local to a gap
between two anchors and both sides must agree. The vote and thresholds
are experimental.

[Schmidt and Brochu](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=4)
pair multiple loops by having vertices vote for the nearest opposite
loop and requiring agreement. Our vote here selects a side for an
entire mesh. The follow-up combines separate votes on isolated contact
regions with the existing residual cutter.

## Measurement and checks

- Apple M1 Max, AC power, release build, `metal_strict_math` on and
  fast math off. One workgroup per pair per stage, 64 lanes for
  matching and 64 for certification. Fragment verification and the
  two variable-width output checks use 256 lanes.
- The [harness](../tests/support/seam/whole.rs) times difference with
  `s = 0.1` and a short-edge limit of 1/64 where applicable. Each
  mode gets an audited warm-up and five timed repetitions per order.
  Starting positions rotate and the second run reverses mode order.
  Wall time includes input preparation, retries, downstream stages,
  readback and mesh decoding. Zipper also reads a 64-byte proposal
  report. Stage medians cover selected GPU work and do not sum to
  the wall median.
- Each warm-up checks closed topology and runs an independent integer
  separating-axis test. Matched outputs also get donor and adjacency
  checks. Each timed output must reproduce its own warm-up geometry
  and reports. Every retry must reproduce exact geometry and reports,
  including auxiliary rows on audited runs. Every weld must respect
  the travel limit and agree with the exact volume within 0.000001
  on these fixtures. Equal volume alone does not establish shape
  equivalence.
- Separate tests reverse operands and face order, exercise union,
  intersection, both differences and XOR, protect groups, tighten
  the snap limit and force contact with a nearby cavity. They also
  pin the dense corner and gap controls and the rejected-chain retry.

### Reproduction

Run on an idle machine on AC power. The [summary script](../tools/boolean_whole.py)
checks the rotation, completeness and stable diagnostics across orders.

```sh
unset MOPMESH_REVERSE MOPMESH_COMBINED
cargo test --locked --release --features workgroup-bench --test flat_cuts whole:: -- --ignored --nocapture --test-threads=1
export MOPMESH_COMBINED=5
cargo test --locked --release --features workgroup-bench --test flat_cuts whole::combined_profile -- --ignored --nocapture --test-threads=1 >forward.log 2>&1
MOPMESH_REVERSE=1 cargo test --locked --release --features workgroup-bench --test flat_cuts whole::combined_profile -- --ignored --nocapture --test-threads=1 >reverse.log 2>&1
python3 -B tools/boolean_whole.py --combined forward.log reverse.log
```
