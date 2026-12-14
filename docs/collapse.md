# Edge contraction on a flat surface

The WESL library supports single-edge and [parallel contractions](#committing-many-contractions).
Both start with a read-only [collapse offer](../shaders/workgroup/collapse.wesl). It checks
one edge of an oriented, **simplicial** triangle surface with optional
boundary and isolated vertices. Run [strict validation](calling.md#construct-and-validate)
on untrusted input first. The ordinary validator permits an
opposite-winding duplicate face.

## Eligibility

`collapse_offer(mesh, d, e, keep_second)` chooses which stored endpoint
survives. The offer includes the two original incident faces, their
oriented sides and the opposite vertices from the split query. It
reserves no storage and changes nothing. Use only a result with status
`COLLAPSE_ALLOWED` and recompute it if the endpoint stars change.

For edge ab, consider the links of its two vertices. A link consists of
the neighbours and the edges between consecutive neighbours around the
fan. When b is identified with a, the triangles on ab disappear. Their
other two edges merge in pairs. No additional identifications are safe.

1. Reject a lone triangle. Erasing it leaves a bare edge. Reject an
   interior edge joining two boundary vertices. The boundary would pinch.
2. The only common neighbours may be the third vertices of the faces on
   ab. Walk both fans, including each open fan's last neighbour. An extra
   common neighbour means two edges would merge outside those faces.
3. The links must share no edge. For boundary ab only one common vertex
   remains, so there is no such edge. For interior ab with faces abc
   and bad, only cd can belong to both links. It does so exactly when
   both neighbours across bc and ca of abc contain d. Contracting that
   tetrahedron would create a two-face pillow.

The test is symmetric in a and b. It can take work proportional to the
product of their degrees. Surface orientation, intersection avoidance,
feature constraints and attribute transfer remain application decisions.
Topology alone cannot show that a given placement is geometrically safe.

## Dense rows and long-lived identity

A local row index is useful while a pass owns the current snapshot.
A long-lived reference needs a separate identity. [Row retirement](../shaders/workgroup/retire.wesl)
keeps the version 2 layout dense and moves at most one row per deletion.
It works independently for vertices, edges and faces. No global renumbering
or second copy of the mesh is needed.

`retire_rows(n, erased)` accepts one to three distinct live indices in
any order, with `INVALID` in the remaining slots. For k deletions, as many
survivors remain in the final k slots as there are holes below n−k.
Pair these survivors and holes in ascending order. This also covers
deleting only tail rows and deleting every live row. `remaining_row`
maps survivors forward and returns `INVALID` for a retired row.
`source_row` maps new rows back. Complete all reads of the tail before
overwriting it. An application can use these moves for its own data.

For handles, reserve three u32 words per row of capacity in a separate
table for each mesh and kind. The base passed to `handle_table` is in
words. Each triple i stores the ID of row i, the row of ID i and the
generation of ID i. The first two columns are inverse permutations over
the **entire capacity**. Live rows form the prefix. Initialize once with
`initialize_handles` from old capacity zero. Use `row_handle` to capture
an `ElementHandle` and `handle_row` to resolve it given the current count.

For example, deleting rows 0, 2 and 7 from eight fresh rows moves ID 5
to row 0 and ID 6 to row 2. IDs 0, 2 and 7 go to the free suffix with
generation 1. A subsequent append at row 5 uses ID 0 with generation 1.
The old handle (0, 0) still fails. Keep these rules in the calling kernel.

- Scope a handle by batch instance, mesh and kind. Resetting or replacing
  a mesh or shrinking its capacity requires a new scope. On growth copy
  **all** prior capacity, including the free suffix and its generations,
  then initialize only the new suffix with the old capacity as the start.
- Require exclusive access throughout planning and commit. Resolve
  handles within that interval. Check every table with `can_retire_handles`
  and preflight application data. If any check fails, leave everything
  unchanged. All writes after acceptance must be infallible.
- Reserve generation u32 max for a saturated free ID. Before appending,
  use `can_append_handles` to check the entire new range. A saturated ID
  blocks growth past its slot until a new scope is created. This prevents
  stale handles from becoming valid again after generation wrap.
- Have one lane call `retire_handles` per table after all previous readers
  finish. Synchronize storage after moving rows and updating tables, then
  publish live counts. Append only in a later edit. Invalidate cached row
  indices. Track the revision separately from the stable handle.

## Committing one contraction per mesh

The [consumer](../examples/shaders/contract.wesl) uses the same storage
as the other edits. The application owns the handles, attributes and
decision to contract. The example demonstrates
topology only. It keeps existing per-row labels and face-corner payloads,
including at a substituted vertex. Real meshes may need a restriction
or interpolation at those corners.

1. Validate with the simplicial rule. Resolve the input edge handle
   and verify the expected topology revision. Both checks matter since
   an edge can keep its ID while changing its endpoints.
2. Read a fresh offer and call [`plan_collapse`](../shaders/workgroup/contract.wesl).
   Reserve one claim word per surviving vertex. Before accepting,
   check the application policy and all three handle tables. Retain
   the plan until every move is complete. Do not start another edit.
3. Call `apply_collapse` uniformly with exclusive access. In each deleted
   triangle, preserve the leg at the kept vertex and drop the other
   leg. A surviving face using the dropped leg traverses it in reverse.
   After substituting the kept vertex, this is exactly the direction
   vacated on the preserved leg. Apply those substitutions **before**
   mapping old row indices to new rows. Stored edge order is retained.
4. Each destination gathers from itself or a tail row. After a storage
   barrier, scatter backlinks from the surviving faces. Each oriented
   edge slot has at most one writer. Choose the minimum incident edge
   for an interior seed and override each boundary vertex with its
   unique outgoing boundary word. Clear the newly unused rows.
5. Move attributes and retire IDs under the same exclusive access.
   `publish_collapse` synchronizes writes, shrinks live counts and
   publishes the chosen revision. Discard old row indices. Invalidate
   cached revisions before wrap. Inspect results after the dispatch.

This implementation deliberately scans the surviving rows. The single-edge path
needs only a small plan, with no extra storage for row maps. Both paths
use the same topology repair. Workgroups for different meshes are independent.

## Selecting concurrent contractions

Papageorgiou and Platis describe [independent neighborhoods for GPU
simplification](https://users.uop.gr/~nplatis/files/PapageorgiouPlatisGPU.pdf#page=5)
whose centers have graph distance at least three. Here the removed
vertices are those centers. Claiming every vertex within distance one
implements that separation directly. One round can leave usable space
between the winners. Recompute offers in the next round.

Use one unique slot per directed offer. For one direction per edge this
can be the original local edge number, or its `edit_slot` in a completed
[priority order](https://github.com/phayes/pecania/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/edit_priority.md). Use `INVALID` to skip an offer.
A smaller slot wins. Keep the same offers, slots and mesh until the
entire round has finished.

1. Clear the claim of each live vertex to `INVALID` and synchronize storage.
2. Call [`collapse_claim`](../shaders/workgroup/collapse.wesl) for each
   eligible offer b→a. It bids for b and **all** its neighbours.
3. Synchronize storage and use `collapse_won` to check the same slots.
   Every claimed vertex must agree. Losing bids can block other offers
   until the next round, so this independent set need not be maximal.
4. Finish all checks and synchronize storage before applying any winner.
   Discard cached offers after mutation. Recompute geometry and costs
   where affected.

Every simplex changed by b→a has all its vertices in that claim, both
before and after substitution. No endpoint of a different winner belongs
to the claim. Neither the link nor
the boundary status of either endpoint of the other winner changes.
No face is rewritten by two winners, and no kept vertex is removed.
By induction all the local tests still hold in any order, even if two
kept vertices are adjacent. This covers a
**fixed** position at a. Repositioning it could change other triangles
in a's fan. Nonlocal checks such as self-intersection need separate work.
Shared tables and row moves also need their own synchronization.

On a triangulated cylinder four vertices around, opposite edges of the
middle ring can pass the individual tests and have disjoint incident
triangles. Contracting both would leave just two vertices on that ring.

## Retiring many rows at once

[`begin_deletions`](../shaders/workgroup/compact.wesl) takes a disjoint
range of two temporary words per original live row and prepares two
identity maps. Give each deleted row one writer calling `mark_deleted`.
Call `finish_deletions` uniformly and check `ok`. Discard failed plans.
The reduction and the ordered scans each need one ordinary workgroup
scratch word per lane. They release it for reuse between calls.

For n original rows with k deletions, set m = n−k. The tail [m,n)
has k rows. Each deletion there removes one tail survivor and one hole
that would otherwise need a mover. So there are as many survivors in
the tail as holes in [0,m). Match them in increasing order.

- Reduce the number of deletions. Scan the tail for survivors, using
  Nibe's ordered range allocation in tiles. Store the survivor list
  in the unused tail of the inverse map.
- Synchronize storage. Scan [0,m) for holes. For a hole of rank r, read
  the rth survivor, map that survivor forward and the hole backward.
  Each column has disjoint read and write ranges.
- Use `move_destination` for surviving references and `move_source` to
  gather rows. Deleted sources and unused destinations return `INVALID`.
  Keep the temporary maps intact for the whole transfer.
- For stable IDs, check all tables with `can_move_handles` before any
  changes. After every preflight passes, call `move_handles` on each.
  One worker per deleted row increments its ID's generation and, for a
  hole, swaps its ID with the survivor's ID. All pairs are disjoint.
  Different pairs can touch separate words of the same triple, so the
  implementation writes individual scalar columns.

## Committing many contractions

The [batch consumer](../examples/shaders/coarsen.wesl)
uses a single workgroup per mesh, eight storage bindings and one
ordinary scratch word per lane. The application supplies a proposal
per original edge at an expected revision, with priority, tie key,
direction and an enable bit. It owns all storage ranges and validates
their lengths and disjointness. The validator must have just checked
the same snapshot under the simplicial rule.

1. Reserve 3V + 3E + 2F temporary words for `begin_collapses`, where
   V, E and F are the input live counts. The example rounds this up to
   three per capacity row and allocates another four per input edge
   for priority order. Keep these ranges separate.
2. Choose winners as above. Use `mark_collapse` once per winner to record
   deletions and substitutions. Each deleted edge leg stores the signed
   replacement originally traversed in the deleted triangle. A face can
   need two such replacements. Marking only writes temporary storage.
3. Use `finish_collapses` to compute all three row maps. Preflight the
   handle tables and any application state. A failure leaves even
   partially prepared jobs unpublished. A successful empty set leaves
   the revision and incident seeds intact.
4. Call `apply_collapses`. Resolve the substitutions **before** row
   moves, because an unrelated deletion can move the kept vertex or a
   preserved edge. The gathered rows have a unique destination. Repair
   the backlinks and vertex seeds using the single-edge procedure.
5. Transfer attributes and handle tables, then call `publish_collapses`.
   One changed round advances the revision once. Recompute proposals
   against the new topology before another round.

See the [WESL regression tests](../tests/niffer/flat_retire.test.wesl).
