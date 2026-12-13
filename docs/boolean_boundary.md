# Repairing Boolean boundaries before matching

**One-ring growth removed all 63 pinched-band refusals. No real
placement welded.** All six variants returned the same 51 validated
differences and 83 explicit refusals as the [direct cut](boolean_diagonals.md).
Keep this a benchmark. It spends more time finding cleaner boundaries
that are usually too far apart to weld.

## What changed from 3.6m

The [original zipper](boolean_whole.md) adapted §3.2 of
[Schmidt and Brochu](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=3).
It needs closed loops before the first motion round. The
[79 earlier ring failures](boolean_capacity.md#early-matching) were
from the direct matcher with the partial-weld experiment enabled.
Here we test both full matchers on the same 134 intersecting
translations at extent 3. The contact tests find the band without
constructing intersection coordinates.

The [new experiment](../shaders/workgroup/seam_band.wesl) adapts the
region removal and repair in [§§3.3–3.4](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=4).

1. Mask contacting faces. Trace edges between masked and unmasked
   faces on each operand. Keep all original faces for fallback.
2. At a vertex with multiple incoming or outgoing boundary edges,
   add its entire star to the mask. All lanes use the same snapshot.
   Rebuild the boundary, with up to three growth rounds. The static
   control refuses a pinch immediately.
3. Require at most 1,024 rim vertices in total and trace each closed
   loop up to 256 vertices. The smallest vertex ID
   selects a representative surviving face. Classify it against the
   opposite original solid using the symbolic parity predicate.
   A connected surviving patch is disjoint from the other solid.
4. For the reusable proposal try the inside loops on both operands.
   Give them to the ordinary direct matcher or to the six-round
   zipper. Keep the original contact coverage test, donor limits,
   fit, orientation and combined geometry checks. Rejection uses
   untouched inputs. A missing loop can leave zero samples.

This changes the proposed boundary before matching. It does not
physically remove faces in a published Boolean. Growth adds whole
faces to the masked region. It does not subdivide the band to create
a closer rim or reproject every motion step onto the source surface.
A direct match still gets partner votes only from the original contact
pairs, and all touched faces need coverage. Growth can introduce
vertices without votes or leave a contact in the interior. Read the
direct results as a test of reusing that matcher. The zipper can fit
the new samples independently of the vote list.
The existing zipper still splits and collapses boundary samples and
checks the final fit against the originals.

## Results

| Proposal | Ring failures | Fewer than three pairs or too few samples | Projection | Interval | Zipper rounds or fit | Match ms |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 79 | 44 | 10 | 1 | — | 1.70 |
| Original zipper | 122 | 3 | — | — | 9 | 1.07 |
| Static band + direct | 63 | 53 | 17 | 1 | — | 2.04 |
| Static band + zipper | 63 | 14 | — | — | 57 | 1.92 |
| Growth + direct | 0 | 97 | 36 | 1 | — | 3.45 |
| Growth + zipper | 0 | 18 | — | — | 116 | 3.49 |

These are the first stops of each proposal. Growth processed 156
pinches across 63 placements. Twelve placements had no inside
samples after growth. A zero ring-failure count does not imply that
two usable loops exist. The regular synthetic control produced a
certified weld with 16 reciprocal pairs for all six variants, with
output volumes agreeing to within 0.000001. The script also reports
timings separately for each first failure to show the cost of early
exits. For example, growth with the zipper spent a median 1.52 ms
on the 18 early exits and 3.64 ms on the 116 later failures.
The fan scan and the parity scan each have their own limit of
262,144 visits per lane. Each vertex has at most 48 incident corners.

[Results by placement](boolean_boundary.csv) contain the untimed
diagnostic gates and the timed medians. Wall time through fallback
would include the same cutter on all 134 placements. To isolate the
cost before fallback, the table reports only `prepared_match` GPU
timestamps, median of six rotated samples per placement, then median
over placements. Every timed run checked the final seam report.
The separate untimed run compared full fallback reports, indices
and position bits and ran the CPU integer contact audit. M1 Max on
AC power, strict Metal math on, fast math off. One workgroup per
pair per stage.

## Could choosing the operation first help?

We also tested the rims of the patches that would survive deleting
the band for each operation. For example A minus B uses A's outside
and B's inside. For every rim vertex, find the closest point on **any**
surviving opposite rim edge. Repeat in both directions and take the
largest gap. The probe caps the combined rim size at 1,024 vertices.
It never authorizes a weld.

| Operation | Both sides present | Minimum gap | Median gap | Gap ≤ 0.20 | Gap ≤ 0.40 |
|---|---:|---:|---:|---:|---:|
| Intersection | 48 | 0.2108 | 0.8635 | 0 | 5 |
| A minus B | 83 | 0.2683 | 0.7162 | 0 | 11 |
| B minus A | 87 | 0.2680 | 1.2648 | 0 | 5 |
| Union | 134 | 0.2523 | 1.0787 | 0 | 6 |

If every vertex must meet an opposite donor on these original edges
and each can move at most 0.10, a gap above 0.20 prevents a full
weld by the triangle inequality. We truncate gaps to 0.0001 for
readback. The 0.40 column is a hypothetical screen at twice the
travel limit. Neither column predicts successful welds. This test
ignores ordering, normal constraints and collisions. It is a sampled
distance. Certifying surface error would need additional checks.
This screen leaves open removing
additional vertices, changing the rims by subdivision, or bridging
the gap with new faces. No operation-specific output or speedup is
claimed.

## Reproduction

Prepare the [fixtures](boolean_corpus.md#reproduce) and export both
environment variables for the run including Bunny. Use AC power.

```sh
MOPMESH_RINGS=6 cargo test --locked --release --features workgroup-bench --test flat_cuts -- \
  --ignored --nocapture --test-threads=1 corpus::boundary::compare_rings > rings.log 2>&1
python3 tools/boolean_corpus/boundary.py rings.log > boundary.csv
```
