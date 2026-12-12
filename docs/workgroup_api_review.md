# Workgroup tier design review

11 December 2026 · Recommendations after P2.4 and the Nibe 0.2 migration.
The [agreed plan](phase2_plan.md) remains the baseline. This assessment
describes the P2.4 snapshot. See [next stages](workgroup_next.md) for
progress since then.

## Keep the ownership model. Change what we prove next.

One workgroup owning one mesh is a good unit for **editing**. Its lanes
can decide conflicts, apply writes and see the new topology before the next
round. Independent meshes need no inter-group coordination. The packed
layout keeps mesh-sized data in storage, and the stored incident edge makes
local traversal practical. Gate V measured a median time ratio of 1.013
for that edge plus the checked load. Keep both.

The [Metal results](spike_workgroup_mesh.md) show a strong case for batches
of small meshes. They say little about a single large mesh, a batch with
one unusually large member, or edits that allocate rows. Treat one group
per mesh as an execution strategy. A caller should be able to ask for
face areas without choosing how many groups read the faces. A later
read-only kernel can distribute independent rows without partitioning the
mesh or changing its IDs. The [face query experiment](face_queries.md) now measures this case.

## Move one application through the API earlier

Today a downstream shader can import the [flip functions](../shaders/workgroup/batch.wesl)
and the [read-only queries](../shaders/workgroup/query.wesl). A Rust caller
cannot build their input through the public API. The [flat builder](../src/workgroup/harness/layout.rs)
is test-only, the [flip harness](../src/workgroup/harness/kernel.rs) allocates a
uniform and bind group each time it encodes, and the [query harness](../src/workgroup/harness/query.rs)
uploads and reads everything. Those helpers work for tests. Turning them
directly into a public runtime would make the test workflow the default.

After P2.5 and P2.6, bring a small part of Phase 3 forward. Keep it
experimental until an independent consumer can do all of the following.

1. Build a mixed batch from indexed triangles with per-mesh spare capacity.
   Ask for buffer sizes and device-limit checks before allocating. Bind
   caller-owned positions and corner UVs without copying into a prescribed
   application vertex format.
2. Record a read-only summary, a flip with a caller rule, and a second
   summary against the same mesh buffers in one command encoder. Use the
   same scratch sequentially. Leave submission and readback to the caller.
3. Consume the result in another GPU pass. Confirm that the rule protected a
   seam, that the other mesh changed, and that old derived data can be
   identified. Repeat with a rejected descriptor and dirty scratch.

Offer a ready-made operation for ordinary use and expose the same buffers,
layout and WESL functions for custom kernels. Keep the shader package usable
independently of the optional wgpu runtime. Avoid one trait forcing the
workgroup and device tiers to expose the same storage or scheduling.

## Decisions to settle before growth

**Validation has three scopes.** Host layout checks establish disjoint
ranges across meshes. Operation setup checks actual binding lengths,
strides, scratch and device limits. Mesh validators check topology. Today
`check_layout` receives no attribute lengths and computes attribute ends in
`u64`. A base near `u32::MAX` can pass disjointness and still wrap in
`base + id` or `3 * (face_base + face) + corner`. Test these explicitly.
Agree whether padded buffers are allowed. The CPU currently requires exact
length while the shader accepts a valid prefix.

**Give every attempted mesh a fresh outcome.** A bad descriptor cannot
safely address its own result block. The existing flip kernel leaves that
block untouched. Use a trusted, dispatch-indexed slot for validation, as in
[workgroup_counts](../examples/shaders/workgroup_counts.wesl). For the eight-binding
[custom flip](../tests/shaders/flat_consumer.wesl), try reserving a fixed
prefix of the edit buffer before adding a ninth binding. Keep the low-level
no-write-on-refusal contract. A wrapper can clear a trusted status slot
before dispatch and require explicit completion. Include a test where the
previous dispatch succeeded.

Distinguish invalid topology, incomplete validation due to a walk limit,
and insufficient scratch. All three block editing, but only the first
calls for repairing the input. Pick a fixed fault precedence and the lowest
element ID for diagnostics. Compare CPU and GPU on the agreed scope, using
one mutation per invariant plus a few faults that trigger multiple checks.

**Separate identity from freshness.** An edge ID survives a flip while its
endpoints change. The descriptor's `revision` is caller-owned today. Decide
who advances it before exposing caching. Keep batch identity and mesh index
with host handles. Invalidate topology-derived data on edits and geometry
results on position changes too. Keep live counts on the GPU when edits
start growing the mesh. A CPU copy of the initial descriptors can describe
capacity but cannot answer how many rows are live after a split.

**Make the first growing edit deterministic under pressure.** Start with
one fixed-cost edit, such as interior face insertion. After selection,
scan winners in increasing face ID in consecutive tiles. Nibe's
`allocate_ranges_ordered` gives lane order within each tile. Feeding it an
atomically appended list would preserve a scheduling accident. Calculate
how many winners fit across every required resource, including attributes
and provenance, before mutation. Publish counts only after initialization
and commit. Test capacity for zero, one and all winners across lane counts
and shuffled request order. This gives repeatability for fixed IDs.
Renumbering-independent priority requires a caller key and a separate test.

## Keep refinement and device scheduling as separate decisions

- Keep the adaptive heightfield as an integration target. First prove one
  growing edit and its failure semantics. Nibe 0.2 already supplies exact
  `geom::predicates::{orient2d_grid, incircle_grid}` for integer coordinates
  within its span limits. Use them where the input domain really is a grid.
  Define snapping, ties and out-of-range behavior before relying on them.
- Share topology access, local legality checks and mutation code across
  tiers. Before promising the whole kernel is identical, demonstrate one
  edit across a patch boundary with a stale ribbon and a full neighbor.
  Ownership checks, retries and publication may need a different driver.
- At Gate A compare like dependency versions. Measure throughput and time
  to finish the slowest mesh for homogeneous and skewed batches, including
  high-valence inputs. Record scratch bytes, dispatches, refusals and
  retries alongside GPU time. Keep the second-backend gate open.
