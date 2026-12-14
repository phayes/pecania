# Exact triangle intersections

## WESL use

```wesl
import mopmesh::workgroup::contact::face_units;
import mopmesh::workgroup::intersection::{triangle_cut,CUT_UNRESOLVED};
import mopmesh::workgroup::rational::{compare_points,ordered_output,ORDER_OK};

// For two captured SourceTriangle rows in one isolated query
let units = min(face_units(a),face_units(b));
let cut = triangle_cut(a,b,units);
```

[The application shader](../tests/shaders/flat_cuts.wesl) shows the
storage boundary. The [binding-free routine](../shaders/workgroup/intersection.wesl)
returns a 496-byte `TriangleCut` with up to six 80-byte `CutVertex`
rows. The header follows the rows and holds `count`, `kind` and the
`coplanar` flag. Retain the two snapshot handles, epochs, face IDs
and frame with the record. No operation-specific tie rule is needed.

| Kind | Count | Meaning |
|---|---:|---|
| `NO_CUT` | 0 | Disjoint |
| `CUT_POINT` | 1 | Isolated contact |
| `CUT_SEGMENT` | 2 | Endpoints of a shared interval or a crossing |
| `CUT_AREA` | 3–6 | Corners of the convex coplanar intersection |
| `CUT_UNRESOLVED` | 0 | Refuse the pair |

Read only the first `count` rows. On a resolved pair, `coplanar`
reports coincidence of the supporting planes, even on a miss.
`on_a` and `on_b` each set bit i for a strictly positive barycentric
weight at corner i. They distinguish original corners, edges and face
interiors. For an area, two distinct corners are adjacent when they
share a zero weight on one of the two source faces. Rows are sorted
lexicographically, separate from this boundary walk.

Original corners in the opposing triangle and strict edge crossings
of the opposing plane give all endpoints for different planes. When
one edge lies in the opposing plane, additional endpoints come from
the reverse test or the other triangle's corners. In a common plane,
add proper crossings between projected edges. This handles containment,
collinear overlaps and tangencies without an epsilon. Duplicates must
agree on both source masks. Reject an inconsistency or excess count.

## Contract

Use the coordinate contract for [triangle contacts](triangle_contact.md#numerical-contract).
Transform both inputs into one right-handed frame before capture.
Predicates and constructions operate on those stored f32 values. Choose
a common vector of grid units for **all** points whose answers will
be compared. Take the componentwise minimum of `face_units` over both
operands. Validate every face with `grid_face`. For an isolated pair,
the two faces suffice. A finer power-of-two unit on any axis is fine
as long as every coordinate still fits. Do not compare results from
different frames. A refusal invalidates the whole dependent operation.

This exact intersection primitive never snaps its inputs. The higher-level
[Boolean precision policy](boolean_precision.md) governs what construction
may do with the resulting events. Each zero or normal f32 input has
magnitude at most 2³⁰ and its magnitude in grid units must be strictly
less than 2³¹. Check that the full span on each axis in every test
fits i32 before taking differences. Non-finite, subnormal, invalid or
degenerate inputs and out-of-range frames produce an unresolved result.
Use [strict Metal math](numerical_contract.md) including for capture.
Floating-point reassociation and contraction have no role in deciding
a cut. The arithmetic after decoding the input bits uses integer words.

## Representation

Preserve the defining feature on both original triangles. As in
[the indirect approach](https://arxiv.org/abs/2205.14151), this lets
later stages identify a vertex, edge or face without searching for
a nearby rounded position. To compare several cuts repeatedly, cache
a homogeneous integer point, an approach informed by
[EMBER](https://www.graphics.rwth-aachen.de/publication/03339/).
This trades space for a fixed arithmetic bound. It also avoids long
chains of predicates that depend on prior constructions. Only original
grid features define new points.

For a proper edge crossing let a and b be the endpoints. Use the
magnitudes A and B of their signed plane determinants. For coplanar
edges use the projected line determinants instead. In both cases the
signs are opposite. The point is

```text
(X, Y, Z) = B a + A b
D = A + B
position on the grid = (X/D, Y/D, Z/D)
```

An original corner has D = 1. For a span below 2³¹ each 3D determinant
has magnitude below 2⁹⁴ by the [Nibe orientation bound](https://github.com/phayes/nibe/blob/97f8c66/shaders/geom/predicates.wesl).
A 2D determinant fits i64. D is positive and below 2⁹⁵. Each signed
numerator has magnitude below 2¹²⁶. Four signed 128-bit values take
64 bytes. The numerator of one point times another denominator needs
at most 221 magnitude bits. Compare those products exactly using
256 bits. A point can have many equivalent representations. Raw word
equality is insufficient. Lexicographic order along a line is monotone
in one of the two directions. Reverse the comparison for traversal
from a lexicographically greater endpoint to a smaller one.

The [arithmetic module](../shaders/workgroup/rational.wesl)
also provides `projected_turn` for exact checks on three constructed
points. Drop the same axis as `contact::planar` and take the sign of
the determinant of rows (X, Y, D) in that projection. Each 2 by 2
minor fits a signed 256-bit integer. Multiplying by D and summing
gives six terms below 2³⁴⁷ each in magnitude. The signed 384-bit
accumulator has room for the entire result. Only use points produced
by the constructors above.

## Output boundary

Keep identity and order exact through subdivision. To preview a
coordinate, normalize the integer numerator and denominator, divide to
24 significant bits and round the remainder to nearest, ties to even.
Restore the binary scale of that axis. Exact zero becomes +0. Refuse a
nonzero magnitude below 2⁻¹²⁶ before rounding, even if rounding up
would give the smallest normal. Each successful coordinate
has at most half an ulp of rounding error. Preserve untouched input
positions directly.

The [significand filter](../shaders/workgroup/rational.wesl) uses a
floating quotient of the leading words only to choose a starting
integer. Normalize magnitudes N and D so D ≤ N < 2D and the top
bit of D is 125. D originally had at most 95 bits. Its low 31 bits
are now zero, so S = D / 2²³ is an exact integer. The desired
significand is N / S rounded to the nearest integer.

Clamp the estimate q to [2²³, 2²⁴]. Form qS with three wide
word products and one narrow product. The highest word of S is
at most 127 and the complete product is smaller than 2¹²⁷. Compute
the sign and magnitude of N − qS exactly. Step toward N at most
twice while the gap is at least S. If the gap remains at least S,
discard the estimate and run all 23 iterations of binary division.
Otherwise compare twice the gap with S, stepping once more on a
strict majority or on an odd tie. This works from either side and
does not depend on a floating division error bound. Apply the
original carry, exponent and sign rules, including refusals.

The [two-cut regression](roadmap_mopmesh_sdf.md#36b-robust-intersection-predicates-and-constructions)
requires an explicit precision failure when two different ordered
points would both become (1.25, 0, 0). Use `compare_points` for exact
identity and order, then `ordered_output` to check a proposed pair.
`ORDER_COLLISION` preserves the exact comparison but rejects the
rounded pair. `ORDER_RANGE` rejects an unsupported conversion. Ignore the order
field on this status.
Only `ORDER_OK` passes this check. Never use the preview as the
cut key. A successful individual conversion cannot certify that a
whole mesh remains representable. Check collisions, orientation and
intersection again before publication.

## Verification

Run the [tests](../tests/flat_cuts.rs) on an adapter with strict math.

```sh
cargo test --locked --test flat_cuts -- --include-ignored --test-threads=1
```

On Metal the [CPU reference](../tests/support/cut_reference.rs)
matched all 2,088 small pairs. It solves triples of the eight bounding
planes using i128 and filters the solutions against all halfspaces.
It checks exact reduced fractions, feature masks, coplanarity, ordering
and rounded results. The suite includes both operand orders, all
corner permutations on fixed fixtures, tilted coplanar faces and planes
approaching parallel. The arithmetic tests separately use continued
fractions to compare wide ratios, integer division for rounding and
signed base-2¹⁶ expansion for 960 triples in each of three projections.
Check exact ties, cancellation, negative coordinates, invalid frames
and the minimum normal output. These checks cover individual cuts.
They do not constitute a mesh publication test.
