# Exact contact decisions for prepared triangles

Use [triangle_contact](../shaders/workgroup/contact.wesl) to confirm
box candidates. This is the contact stage of [solid diagnostics](prepared_geometry.md#solid-diagnostics).
A ray picker cannot decide whether a triangle touches a surface.

## Numerical contract

Use one right-handed local frame. Supply original, nondegenerate
[prepared triangles](projection.md) in their captured corner order.
Any instance transforms run before capture. The predicates decide the
geometry of those stored f32 values. There is no epsilon, snapping or
implicit conversion to a coarser input. Use [strict Metal math](numerical_contract.md).

For each axis separately, express the six coordinates as integers in
units of the smallest significant binary place on that axis. Decode
the exponent and mantissa as bits. Ignore zero when picking the unit.
Accept zero and normal finite coordinates of magnitude at most 2³⁰.
Refuse subnormal values and axes needing more than 31 magnitude bits.
Check each face and each combined test for span at most 2³¹ − 1.
Subtract the minimum from the maximum as unsigned words, including
when the range crosses zero. Only after this check may the signed
orientation predicates take differences. This lets the grid use
its full span even if the coordinates lie mostly on one side of zero. Scaling each axis by a positive
power of two preserves orientation and incidence. A range refusal
says nothing about contact. Propagate it to the caller.

**This can affect ordinary meshes.** Full-precision f32 values near
0.001 and 0.9 on the same axis can need 33 bits. A face near a local
coordinate plane can therefore require a wider predicate. Until a
wider path is available the pass reports such pairs as unresolved.
An exactly collapsed face that survived the floating-point capture
filter also prevents an exact decision.

Use Nibe's [integer orientation predicates](https://github.com/phayes/nibe/blob/97f8c66/shaders/geom/predicates.wesl).
The benchmark control uses its [segment test](https://github.com/phayes/nibe/blob/97f8c66/shaders/geom/triangle.wesl).
The triple product uses wide integer arithmetic. No rounded constructed
point participates in the decision. [Constructing and ordering cut
vertices](cut_constructions.md) precedes any publication.

### Choose the accumulator width

The wide Verified sweep enables `local_contact_signs`. The same WESL
feature works with caller-owned buffers. All grid admission checks above
still apply. Only the integer width used to evaluate the 3D determinant
changes. See [the implementation](../shaders/workgroup/local_span.wesl)
and [timings](boolean_performance.md#choose-exact-3d-signs-by-local-grid-span).

If the four points span less than 2²⁰ grid steps on each axis, each
of the six signed triple products has magnitude below 2⁶⁰. Even the
sum of their absolute values is below 2⁶³. Widen the first product
and accumulate in signed 64-bit arithmetic. Above the cutoff, use
the original signed 128-bit predicate. A single six-point check
covers the plane tests for both triangles. Edge and vertex tests
use their own four points. The check preserves exact zeros, including
coplanarity, and never changes the input or the cut construction.

## Adjacency

For independent inputs, treat every contact as significant. For pairs
from the same validated mesh, identify common corners by source vertex
ID. Equal coordinates alone do not establish adjacency. A duplicate
face is an overlap.

- With one shared vertex, a contact beyond the vertex must reach the
  opposite edge of at least one face. Extend the segment from the
  common vertex through any other shared point until it leaves one
  triangle. This gives an independent test using the two opposite
  edges. The shader checks for a common ray at the shared corner.
- With a shared edge, noncoplanar faces can meet only on that edge.
  In one plane, project along an axis with nonzero signed area and
  check which side of the edge contains each third vertex. Equal sides
  mean overlap. Opposite sides mean only the expected adjacency.
- With no shared IDs, compare the closed intervals where the triangles
  meet the line common to both planes. If coplanar, test the six
  projected edge normals for strict separation. This includes contained
  coplanar triangles and isolated point contacts.

### Shared rays

Write the common corner as the origin and the two pairs of incident
vectors as `a,b` and `c,d`. A common ray exists exactly when the columns
`[a,b,-c,-d]` have a nonzero, nonnegative linear dependence. Neither
pair alone can be dependent because each triangle has area. Scale any
such dependence down far enough to remain inside both triangles.

In rank three, the alternating minors span the null space. Abbreviate
a signed determinant as `abc`. The four coefficients are
`[bcd,-acd,-abd,abc]`. A common ray requires all nonnegative or all
nonpositive signs, allowing zero. If `abc` and `abd` both vanish, both
sectors lie in the same plane. Project along a nondegenerate axis.
Each sector subtends less than half a turn, so a shared direction
exists exactly when a boundary ray of one belongs to the other.
Test both closed wedges using signed 2D orientations.

### Comparing intervals without constructing endpoints

First reject a triangle strictly on one side of the other's plane.
Handle coplanarity separately. The two sections on the line directed by
`L = normal(A) × normal(B)` are then nonempty. A directed edge rises
when it starts on or below the opposite plane and ends on or above it,
with at least one strict sign. A falling edge reverses the signs.
A section through one vertex can have two rising or two falling edges
at the same endpoint. Either choice gives that endpoint. When an entire
edge is in the plane use the two other edges.

For A's rising edge with vector `u`, the inward vector
`normal(A) × u` has positive dot product with L. This endpoint is the
lower bound of A's section. B's rising edge gives its upper bound by
the reverse argument. Compare those two endpoints P and Q. If B's
rising edge has vector `v`, then

```text
L · (u × v) = -(normal(A) · v)(normal(B) · u) < 0
orient(A_start,A_end,B_start,B_end) = sign(-(Q-P) · (u × v))
```

Thus a negative orientation puts B's upper end below A's lower end.
Both falling edges also give a negative dot product, but compare
A's upper end with B's lower end. A positive orientation there rejects
the pair. Equal endpoints count as contact. At most eight exact 3D
signs are needed including the initial plane tests.

## Check a whole capture

```rust
let plan = Preparation::new(4096).with_features().with_index();
let prepared = gpu.prepare_surface(&positions, plan)?;
let check = prepared.self_contacts()?;
prepared.encode(&mut encoder);
check.encode(&mut encoder);
```

Bind already published positions and a validated mesh. Read
`check.reports()` as one 40-byte `ContactReport` per mesh or use
`check.prepare_readback()?`. In a custom shader use
[`self_contacts`](../shaders/workgroup/self_contact.wesl) with one
linear workgroup per mesh and one free scratch word per lane.

The check visits each usable triangle, walks the BVH, retains larger
face IDs and rechecks the unpadded triangle boxes. It tests each
overlapping unordered pair once. `tested` includes expected adjacency.
The three issue counts and their first witnesses are independent.

| Count | First witness | Meaning |
|---|---|---|
| `contacts` | `first_contact` | Face pair intersecting beyond the shared feature |
| `unresolved` | `first_unresolved` | Face pair outside the exact range or lacking a nondegenerate frame |
| `skipped` | `first_skipped` | Degenerate face omitted during capture |

Only `Checked` publishes counts. WESL packs a pair as
`(lower_id << 16) | higher_id` with all ones reserved for no witness.
This limits the pass to 65,536 faces including skipped faces per mesh.
Larger slots return `TooManyFaces`. A missing or failed capture gives
`Unavailable`. Rust requires both features and an index at setup.

`self_contacts()` limits each lane to 8,192 exact pair tests and
262,144 BVH node visits across all its source faces. Dense overlap
can exhaust either limit. The mesh returns `Budget` with no partial
counts. Retry with `self_contacts_with_budget(tests, visits)` after
assessing the workload. WESL takes the same two words in a
`ContactBudget`. These limit the work per lane, without promising
a particular execution time. Rust [chooses the workgroup width](boolean_validation.md)
for the batch. More lanes can finish some previously refused jobs with
the same per-lane budget. A successful check still covers the whole mesh.

Call `report.contact_free(live)` with the latest prepared descriptor
on the same mesh and allocation. This checks status as well as epoch
because exhaustion keeps the last epoch. It requires a nonempty check with all three
counts zero. An open sheet can pass. Separately validate topology,
closure and shell orientation before using a solid classifier.

The [Metal test](../tests/flat_contact.rs) uses an independent CPU
separating-axis test with i128 arithmetic on small integer fixtures.
It exercises plane-side triples on intersecting coordinate planes and
checks thousands of shared corners against opposite-segment SAT.
Cases include one-ULP changes, scale limits, adjacency and permutations.
A batch test compares counts and first contacts against
all 4,656 unordered pairs of a 97-face soup. It also checks failed
slots and repairs a fold between two incident triangles.
