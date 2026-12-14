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

Start with [an ordered pair of checked solids](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/intersection_curves.md).
Use the same immutable captures, jobs and intersection results throughout.
Recapturing either surface invalidates the pair. Recheck `pair_current` in WESL or
`RefinementReport::matches` in Rust on the same descriptors before consuming it later. Use newly allocated
handles to keep previous results. Re-encoding a handle overwrites its
work buffers. The dispatches leave both inputs unchanged.

The [Rust handle](../src/workgroup/gpu/prepared/pair.rs) records
[split](../shaders/kernels/prepared_corefine.wesl) then
[verify](../shaders/kernels/prepared_verify.wesl), each one workgroup
per job with one free scratch word per lane. The optional
[adaptive policy](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_width.md) inserts a GPU retry before
verification. `RefinementReport::matches` requires a verified split.
The [fast policy](mesh_booleans.md#choose-construction-work) reports
`Linked` instead. Check `linked_to` for current links on either path.
Do not infer a checked embedding from links alone. Bind `split.reports()`
as 64-byte [RefinementReport](../shaders/workgroup/corefine.wesl) rows
or use `split.prepare_readback()`. A failure exposes zero pieces, even
if individual work slots hold triangles.

## Reading the tables in WESL

Each job reserves an equal number of source slots, at least one.
Use the report's `base` plus a relative face number. A occupies
`0..faces_a`, then B starts at `faces_a`. This also recovers the
original face ID on each operand. Sizes below use compact rows.
For `SplitLayout::Wide`, compile consumers with `wide_split` and
use 1,984 bytes per face and 944 bytes per neighbor row.

- `split.faces()` contains one 1,472-byte [FaceSplit](../shaders/workgroup/split_face.wesl)
  per slot. Only the first `vertices` corners and `count` pieces are live.
  The first three corners are the original positions in source order.
  A 32-byte corner holds the rounded position, both [feature IDs](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/intersection_curves.md#shared-curves)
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
signs of projected homogeneous turns. The [integer filter](boolean_turn_filter.md)
certifies signs from bounded rounding cells and exact source incidences.
Uncertain cases use the original rational points. Connect consecutive points on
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

The deferred splitter tries a [cut path walk](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_cut_paths.md)
on faces with open transverse paths. It extracts the same ranked
diagonals from simple cells. The complete array of orientation
signs is needed only on fallback. The standalone strict splitter
retains the original arrangement.

Round the exact positions [once](cut_constructions.md). Reject collapsed
positions, degenerate pieces and changes of projected orientation.
If a child fails the triangle frame or orientation check, a face with
at least five vertices and no coplanar area overlap can try a different
triangulation. The same lane uses the exact turn table or the two
incident triangles recorded for each path diagonal. It can flip
only an unconstrained interior diagonal in a strictly convex quadrilateral.
Use the rounded positions to score each triangle by its squared ratio of
shortest altitude to longest side. A failed frame scores zero. A flip
must strictly improve the lower of the two scores. Stop after four
sweeps or one unchanged sweep. Re-emit and check every child again.
The [repair](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_diagonals.md) adds no vertices and moves none.
Coplanar cells keep the original common ordering on both meshes.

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

The default splitter allows 24 vertices including the three originals
and at most 43 pieces on a source face. Wide rows support 32 and 59.
In the first pass the workgroup
reads the candidate IDs once to [index occupied ranges](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_lookup.md)
in 4 KiB of shared memory, in addition to the reduction scratch.
Each lane then scans at most 256 faces. The existing budget of
262,144 candidate rows per lane for these scans still charges every
range, including those the index lets the lane skip.

For `corefine_with_options` and `corefine_for_selection` the splitter
uses a [queue of affected faces](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_lookup.md#scheduling-the-affected-faces).
The group prefers 256 lanes for a single job with more than 128
source face slots. It uses 128 for batches and small jobs, falling
back to 128 or 64 if the device limits require it. Each
lane handles at most 256 original rows and at most 256 entries from
the active set. Only the latter need the candidate search. The same
per-lane scan bound applies. This admits up to 16,384 rows at 64 lanes
and 32,768 at 128, or 65,536 at 256, subject to the candidate budget.
Above 16,384 rows
the bitmap no longer fits and the entire group uses the row schedule.
The other split modes, including the two stages of the automatic
width retry, retain their original 64-lane schedule.

### Index for topology

Both modes can [index incident triangles](../shaders/workgroup/verify_split.wesl)
without allocating a second buffer. Each lane counts its fragments
during preflight. A prefix sum assigns one temporary record per live
fragment, striped across the unused ends of the neighbor rows. If the
widest row has M children and there are N rows, at most N × (PIECES − M)
records fit. The live neighbor writes cannot alias this scratch.

The workgroup inserts each of a triangle's three corner keys into
one of 2,047 buckets. The head array including one queue counter
takes 8 KiB. The temporary record holds three next pointers and the
original fragment ID. After workgroup and storage barriers, lanes
visit these records cyclically. Check the position for every full
key match. Count a pair at the owner's earliest shared corner.

For each common corner, look for the owner's next key on either
side of the partner's corner. Preflight proved local keys distinct,
so this identifies the outgoing edge and its direction uniquely.
Check the barrier on that edge. A match on both incident edges means
all three keys match. Check all three barriers, record a twin only
at corner zero and reject a duplicate within an operand.

For two shared keys across operands, the A fragment puts the pair
and comparison axis in a queue following the temporary records.
Each pair has only one common edge. Both endpoints match exactly,
so reversing the comparison chooses the same axis, exchanges the
two determinant products and negates both signs. Invalid inputs
remain invalid in either direction. After barriers the workgroup
distributes these order checks over all lanes. If the queue fills,
the A owner checks further crossings immediately. A failed check
triggers the same scan as before.

This suffices for topology because a pair with no shared key cannot
contribute to these tests. It cannot certify contact between unrelated
triangles. Verified retains its independent geometric checks.
A successful Fast report using this index counts directed pairs
sharing at least one key. Keep the scan's admission test on the fragment count.
Limit actual chain visits to 262,144 and comparisons to 32,768 per
lane. If storage is short, a chain exceeds budget or any check fails,
run the scan for the whole job on the immutable split to obtain its
verdict and witnesses. No partial table authorizes classification.
Devices with too little workgroup storage for the index use the scan
at their original lane count. A single full row also forces the scan.
Many unrelated overlapping triangles can thus hit the scan's comparison
limit on one device and fit the indexed pass on another. Check the
report before consuming any links.

### Independent contacts for Verified

With deferred quality, the same 8 KiB also supports a sweep before
indexing topology. Use the neighbor buffer for two records per live
fragment and one per unordered overlap. No new allocation is needed.
Check containment on the current split first, including after any
seam motion. Sort closed boxes by lower x bin using a histogram and
prefix sums. A single monotone transform maps both endpoints into
the same bins. Use a power of two scale and clamp the extreme bins.
Check each scatter against its own bin's exclusive end before writing.

For a box at sorted position i, test every later box through the
last element of its upper bin. All overlapping boxes must start in
that bin or earlier. Keep pairs whose closed boxes overlap on all
three axes. Within-bin order has no geometric effect. For each pair
run the same exact contact test, smaller ID first, except for twins
which are checked by the topology pass. Count two directed comparisons
per pair for the report. Never infer geometric separation from keys.

Preserve the scan's visit bound. If L boxes start at or before a
fragment's last bin and B end strictly before its first bin, that
fragment has at most L − B − 1 possible partners. Require this
bound times the maximum striped load to fit the per-lane comparison
budget. On any doubt, storage overflow, budget failure or suspected
fault in either pass, discard both results and run the scan. The scan
alone then determines the report, including any failure witness.
The standalone strict-quality verifier and devices without enough
workgroup storage continue to use the scan.

### Scan and independent contacts

The scan assigns consecutive live fragments cyclically to the
lanes of one group. The Rust verifier prefers 256 lanes, falling back
to 128 or 64 according to device limits. The rest of the pipeline
retains its existing widths. These per-lane limits intentionally depend
on the width. A larger group can admit a job that exhausted a smaller
one. Every admitted comparison has the same geometric requirements.
With P fragments and W lanes, the busiest lane
owns ceil(P/W) fragments. Each visits P − 1 others. Check the visit
budget of 262,144 per lane before the first comparison. First confirm
that all stored corners lie inside the source triangle's box. Skip
strictly separated source boxes, charging all skipped children against
the visit budget. Test surviving fragment boxes before loading their
feature keys. Retain touching boxes and comparisons within one face.

The scan report counts directed comparisons after both box tests, with a
limit of 32,768 per lane. Both directions check keys, positions,
directed links, barriers and crossing order. Only the smaller fragment
ID evaluates exact triangle contact. Coincident twins use their own
link checks. Preflight rejects repeated construction keys within any
one triangle as `Resource`, since the shared-corner map must be invertible.

On failure each lane stops at its own first
fault. The total can therefore vary with the schedule. Choose the first
observed fault by source face and local piece, preserving the opposite
face witness. A definite fault takes precedence over budget exhaustion
on another lane. That lane may have left other faults unobserved.
An owner that runs out of checks before reaching a collision can
therefore yield `WorkLimit` where the old reverse test found a fault.
Both outcomes clear the piece counts and prevent selection. See the
[contact-sharing comparison](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/fragment_verification.md#refusals-and-resource-costs).

Both sources must fit the
[exact arithmetic limits](triangle_contact.md#numerical-contract).
A valid exact arrangement can fail to fit the rounded representation.
For example, a tilted cutter through a 64-unit-wide block hits the
bottom at x = 1/33. Keeping all bits of this small rounded coordinate
alongside the block corners exceeds the 31-bit frame. The GPU reports
`Precision`. Moving the cutter 16 units along x makes this case fit.
The exact path never silently snaps to a coarser grid.

[Metal fixtures](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/tests/support/corefinement.rs) check coverage in
barycentric coordinates, winding, matching positions and barriers,
reciprocal links, operand reversal, cavities cut through a block,
four loops, coplanar overlap, both diagonals of a square, disjoint and
empty inputs, capacity, precision, crowding and stale captures.
