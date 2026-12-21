# Certifying projected turns from rounding cells

Use the rounding cells of three projected points to certify a turn.
When the cells leave the sign uncertain, evaluate the exact homogeneous
determinant. The filter changes neither the output resolution nor the
motion allowed by the caller.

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

The [filter](../shaders/workgroup/internal/turn_filter.wesl) uses bit extraction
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

## Before coarsening

The [overflow walk](../shaders/workgroup/internal/boundary_overflow.wesl)
uses `fine_turn` with q from step 1. Its absolute
value is below 2²⁴, so each signed difference has magnitude below
2²⁵. The exact two-product difference fits a signed 64-bit word
because its magnitude is below 2⁵¹. B is at most 6 × (2²⁵ − 1) + 6,
which fits in 28 bits. In two's complement the closed uncertainty
interval consists exactly of

- high word zero with low word at most B, or
- high word all ones with low word at least 2³² − B.

Outside it the top bit gives the certified sign. Nibe's integer
products and subtraction implement this comparison without hardware
64-bit arithmetic. The same two-unit closed box padding remains
valid on this finer grid. Its coordinates and padded extrema fit i32.
