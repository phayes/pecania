# Certifying projected turns from rounding cells

[Phase 3.8](roadmap_boolean_corefinement.md) first measured this filter on
the original triangulation. The split dominated the first complete
profile. Keeping the same set of requested turns lets us compare every
decision with the homogeneous determinant before trying a different
triangulator. This changes neither the output resolution nor the motion
allowed by the caller.

## Domain

The [splitter](../shaders/workgroup/split_face.wesl) uses original corners
that passed the lossless grid check, and exact intersections that passed
[nearest-even rounding](cut_constructions.md). Each stored coordinate is
normal or an exact zero. All points on the same face use the same pair
frame. Project to the two axes in cyclic order around the dropped axis.
The two axes may have different positive scale factors. Neither changes
the orientation sign. The standalone rational arrangement still works
without previews.

First use the source incidence masks. If their union excludes a source
corner, all three points lie on the opposite edge, so the original
turn is zero. This proof requires exact incidence. Using interpolation
weights or a determinant of the rounded vertices would be unsound.
For lexicographic order, distinct rounded x coordinates suffice by
monotonicity. Equal previews require the exact comparison.

## Integer bound

The [filter](../shaders/workgroup/turn_filter.wesl) uses bit extraction
and integer arithmetic. It never subtracts two floating-point coordinates.

1. For one axis let E be the largest biased exponent of the stored
   coordinates and U = 2^(E − 150). With all coordinates zero use zero
   cells. Otherwise U is the spacing in the largest binade. For a
   nonzero coordinate with exponent e and unsigned 24-bit significand m,
   form the signed integer q by shifting m right by E − e and restoring
   its sign. Shifts of 24 or more give zero. In units of U, rounding
   contributed at most 2^(e − E)/2 and truncation at most 1 − 2^(e − E).
   The true coordinate therefore differs from q by at most one unit,
   including at powers of two and across the origin.
2. Subtract the minimum q and shift right by s bits, the smallest shift
   that fits the span in 15 bits. Differences of the signed 24-bit
   magnitudes are below 2^25. The remainder discarded by this shift
   is at most 2^s − 1 old units. Together with the first bound that
   costs at most **one** new unit. The translated exact coordinate is
   within one unit of its integer cell on each axis.
3. For the three integer points a, b and c, compute D = det(b − a, c − a).
   Each difference is at most 32,767 in magnitude, so the products and
   their difference fit signed 32 bits even under the loose bound
   2 × 32,767². Expanding the determinant as the six signed products of
   the three coordinates in cyclic pairs, each first-order error has
   the opposite edge component as its coefficient. The six products
   of errors each cost at most one. The total error is bounded by

   `B = |b − a|₁ + |c − a|₁ + |c − b|₁ + 6`.

   B is at most 196,608. Accept the sign **only** if |D| > B. Equality,
   zero and all uncertain signs go to the original signed 384-bit
   computation. No precision tie or repair is inferred from uncertainty.

Collinear chains use a prefix bitset of the exact sorted order. XOR of
two such sets, excluding the endpoints, gives the open interval.
Intersect it with the collinear mask. For n vertices with b on the
boundary, triangulation of a disk has 3n − 3 − b edges by Euler's
formula. Once that many edges exist no further diagonal is admissible.
Emission still checks triangle count, winding and every rounded child.

## Packed cells and coarse rejection

`profile::preview` tests a smaller storage format and a separate
visibility filter. Neither changes the represented points, the
caller tolerance or the predicates used to emit a rounded triangle.
In the packed variant, compute extrema before narrowing. Recalculate
the truncated point once the shifts are known. Both 15-bit cells then
fit in one word, one coordinate in each half. Widen before subtracting.
This takes 128 bytes for 32 previews in place of 256, excluding the
x coordinates used for sorting.

For the optional visibility filter, shift the nonnegative final cells
right by four. All resulting integers and their differences are between
−2047 and 2047. Thus both integer and binary16 subtraction are exact.
Only a coarse gap of at least two cells can reject the edge. The
smallest such gap in the original cells is 17, attained at the last
index in one block and the first index two blocks later. This exceeds
the two-cell uncertainty of the pair. Keep the original visibility
tests otherwise. Test all 32,768 cell indices and compare every
rejection with the full-width closed boxes on the corpus.

## Controls

Use the [stage driver](boolean_performance.md#reproduce) with
`corpus::design::profile::turns`. `old` requests all exact signs and
scans intervals. `exact` uses the new graph logic with exact signs.
An untimed shader recomputes every sign, including the zeros, from
the rational points and rejects any mismatch. Its `TURNS` row gives
total triples, proved zeros and wide fallbacks. Separate
[Metal tests](../tests/flat_cuts.rs) check every accepted sign against
a signed base-2¹⁶ expansion, including permutations, extreme denominators,
adjacent representable values, reflections and nearly collinear triples.

The bunny and teapot requested 14,850 turns. Masks proved 606 zeros
and the grid certified 14,162 signs, leaving 82 wide evaluations.
The same placements matched all active records and the four selected
meshes. The [quality and region checks](boolean_performance.md#correctness)
were unchanged. These figures describe the general arrangement.

The path walk with local diagonal repair requests 5,160 signs including
repeated triples, partial walks before fallback and turns during repairs.
Six are proved zeros by incidence and 173 reach the
wide predicate. Face 571 alone requests 735 signs, two incidence zeros
and 30 wide evaluations. Count these with `profile::preview::dense`.
This changes the case for an intermediate filter. Try retaining the
larger integer values already computed before the final shift before
introducing a floating expansion or adding a Nibe API.
