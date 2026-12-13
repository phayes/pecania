# Split two surfaces along shared cuts

Corefinement gives both operands matching edges on their intersection
and matching triangles in coplanar overlap. It preserves both surfaces.
A later operation decides which triangles to keep.

```rust
// After setting up the two solids and their intersections
let split = cuts.corefine(128)?; // total source faces of A + B per job
cuts.encode(&mut encoder);
split.encode(&mut encoder);
```

Start with [an ordered pair of checked solids](intersection_curves.md).
Use the same immutable captures, jobs and intersection results throughout.
Recapturing either surface invalidates the pair. Recheck `pair_current` in WESL or
`RefinementReport::matches` in Rust on the same descriptors before consuming it later. Use newly allocated
handles to keep previous results. Re-encoding a handle overwrites its
work buffers. Neither dispatch writes the inputs.

The [Rust handle](../src/workgroup/gpu/prepared/pair.rs) records
[split](../shaders/kernels/prepared_corefine.wesl) then
[verify](../shaders/kernels/prepared_verify.wesl), each one workgroup
per job with one free scratch word per lane. The second pass reads
the first pass's output verbatim. Only a final
`RefinementStatus::Verified` authorizes access. Bind `split.reports()`
as 64-byte [RefinementReport](../shaders/workgroup/corefine.wesl) rows
or use `split.prepare_readback()`. A failure exposes zero pieces, even
if individual work slots hold triangles.

## Reading the tables in WESL

Each job reserves an equal number of source slots, at least one.
Use the report's `base` plus a relative face number. A occupies
`0..faces_a`, then B starts at `faces_a`. This also recovers the
original face ID on each operand.

- `split.faces()` contains one 1,472-byte [FaceSplit](../shaders/workgroup/split_face.wesl)
  per slot. Only the first `vertices` corners and `count` pieces are live.
  The first three corners are the original positions in source order.
  A 32-byte corner holds the rounded position, both [feature IDs](intersection_curves.md#shared-curves)
  and approximate source barycentric weights. An original vertex away
  from cuts has `INVALID` on the other side. Use the two IDs together
  to stitch pieces within this pair. Interpolate per-corner attributes
  separately on each source face to preserve seams.
- Each piece stores three local corner indices and a mask in a `vec4u`.
  Bit i marks the cut from corner i to (i + 1) modulo three. Interior
  diagonals added to complete the triangulation are unmarked.
- `split.links()` contains one 688-byte [Neighbors](../shaders/workgroup/verify_split.wesl)
  per slot. Read `links[k].xyz` for the same operand's neighbor across
  each directed edge of piece k. Read `w` for the coincident triangle
  on the other operand. Test for `INVALID` first. Bit 31 on a valid twin
  means opposite winding. Use `piece_face` and `piece_local` to decode
  the relative face number and local piece index from either kind of ID.

## Construction

[Each face](../shaders/workgroup/arrangement.wesl) gathers the exact
endpoints from all incident triangle pairs. Merge only consistent keys,
masks and rational points. Sort by exact 3D coordinates. Cache the
signs of projected homogeneous turns. Connect consecutive points on
each source edge. Split required links at all intervening points.
Reject crossings without a common endpoint.

Visit the remaining possible diagonals in the same lexicographic
endpoint order on both operands. Add an edge only if it skips no point
and crosses no edge. The constraints enclose each shared cell, so edges
outside it cannot affect the choice inside. Both copies consequently
compute the same triangulation, including for different source diagonals.
This trades repeated work for a local decision without an owner table.
Emit empty triangular cycles with the parent's winding. With n vertices
and b boundary vertices, require exactly 2n − 2 − b pieces. No extra
points are introduced. See [CGAL's corefinement contract](https://doc.cgal.org/latest/PMP_Boolean_operations/)
and [mesh arrangements](https://www.cs.columbia.edu/cg/mesh-arrangements/mesh-arrangements-for-solid-geometry-siggraph-2016-compressed-zhou-et-al.pdf)
for the shared subdivision problem.

Round the exact positions [once](cut_constructions.md). Reject collapsed
positions, degenerate pieces and changes of projected orientation.
Project back for attribute weights, restoring exact source-edge zeros.
The weights are for interpolation only. Shared positions come from the
construction. Recheck contacts on the actual stored triangles. Require
one reversed neighbor per edge, consistent constraints on each side,
a counterpart for every marked edge and at most one coincident twin.
Outside coincident cells, every edge shared across operands must
also carry a cut mark.
Reject additional intersections, T-junctions and unresolved predicates.

An additional check catches changes from crossing to tangency even
when the seams still match. Pick an axis on which a shared edge's
rounded endpoints differ. Rounding is monotone, so this preserves
the direction along that axis. The cross product of the oriented
source normals is parallel to the exact intersection line. If nonzero,
the sign of its selected component must agree with the corresponding
sign for the two rounded pieces. Compare signed 128-bit products of
grid areas. Coplanar originals have no transverse order to preserve.
The test includes a thin annulus whose two boundaries remain intact
but whose volume disappears after rounding at a large translation.

## Refusals and limits

| Status | Meaning |
|---|---|
| `NoPair` | Inspect the intersection report first |
| `Stale` | A capture changed |
| `Capacity` | Reserve at least the sum of the source face counts |
| `Resource` | Inconsistent storage, metadata or scratch |
| `WorkLimit` | A per-lane work budget would be exceeded |
| `Failed` | Read `failure` for a relative face and reason, and `second` for a comparison witness when present |
| `Split` | Intermediate only, requires verification |

The reference path allows 24 vertices including the three originals
and at most 43 pieces on a source face. It scans at most 256 faces
and budgets 262,144 candidate rows per lane in the first pass.
Verification compares each piece with all others, up to 262,144
visits and 32,768 overlapping box tests per lane. Preflight the visit
limit using the actual per-lane piece counts before comparing triangles. The report counts
directed tests after box filtering. Both sources must fit the
[exact arithmetic limits](triangle_contact.md#numerical-contract).
A valid exact arrangement can fail to fit the rounded representation.
For example, a tilted cutter through a 64-unit-wide block hits the
bottom at x = 1/33. Keeping all bits of this small rounded coordinate
alongside the block corners exceeds the 31-bit frame. The GPU reports
`Precision`. Moving the cutter 16 units along x makes this case fit.
The exact path never silently snaps to a coarser grid.

[Metal fixtures](../tests/support/corefinement.rs) check coverage in
barycentric coordinates, winding, matching positions and barriers,
reciprocal links, operand reversal, cavities cut through a block,
four loops, coplanar overlap, both diagonals of a square, disjoint and
empty inputs, capacity, precision, crowding and stale captures.
