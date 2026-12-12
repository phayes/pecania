# Checking two overlapping patches on the GPU

This first Phase 4.0 experiment uses two [flat meshes](../README.md) per
surface. The [junction experiment](workgroup_next.md#phase-40-experiment)
extends the tests to three and four copies. Both use the workgroup
runtime. The [device API](api_design.md#where-the-device-tier-fits)
remains a proposal.

```sh
cargo run --release --locked --example patch_pair
cargo test --release --locked --example patch_pair -- --include-ignored
```

## What the checks establish

The [input](../examples/patch_pair.rs) is a strip of four by three
cells. Each patch owns faces in two columns and holds one more column of
faces across the seam. This overlap is the *ribbon*. The right patch
renumbers vertices and faces in reverse and rotates triangle corners.
The global mesh has 20 vertices, 43 edges and 24 faces. The two copies
of a shared triangle may use different local row numbers.

The host supplies trusted, disjoint dense batch ranges, a matching
full-capacity array of records and small global counts per surface.
Each live row has four words. These store global ID, owner side, revision
and a payload. The payload holds vertex coordinates in half-cell units,
a physical boundary bit and feature label for an edge, or a face material.
IDs are local to a surface and a dimension. Spare rows have no meaning.

1. Run the strict simplicial validator on each patch in an earlier
   dispatch. Every local triangle must include its edges and vertices.
   Even an outer ribbon vertex must have a connected fan or be isolated.
   Never change the input between validation and inspection.
2. [Inspect the pair](../examples/shaders/patch_pair.wesl) with one group
   per surface. Check current revisions, each ID range and uniqueness
   within each side. Shared IDs must agree in all four fields. Match
   unordered edge endpoints and oriented face cycles of both vertices
   and edges. Rotations match and reflections fail.
3. Count owners with a Nibe reduction. A row with no copy on the other
   side must be owned locally. With exactly two sides, a valid owner
   and matching copies imply one owner per present ID. If the total
   equals the sum of the three trusted counts, no ID can be missing.
   This reasoning assumes small counts whose sum fits in u32.
4. Require every edge at both endpoint owners and every triangle at
   all of its vertex and edge owners. Thus an owner sees the full
   neighborhood. Local validation there rules out a disconnected fan,
   two edges for one vertex pair, duplicate faces, or inconsistent
   winding across a shared edge, even under different IDs.
5. At the edge owner and the owners of its endpoints, a local boundary
   must be a true surface boundary. Elsewhere an interior edge may have
   just one face at a ribbon cut. A physical boundary always has one.

| Bit | Failure |
| ---: | --- |
| 1 | Local validation or descriptor check failed |
| 2 | Revision differs from expected snapshot |
| 4 | ID, owner, uniqueness or coverage failure |
| 8 | Copies disagree |
| 16 | Incomplete owner neighborhood |
| 32 | Physical boundary and local cut disagree |
| 64 | Insufficient collective scratch |

The Metal tests at 1, 3, 64, 128 and 256 lanes include swapped edge
identities, reversed cycles, stale copies, wrong labels, a missing ribbon,
an orphan face and live-looking spare rows. Two additional tests in the
same batch distinguish an agreed transfer to an eligible owner from
assigning two IDs to one edge and adjusting the counts to match.

These checks establish consistency of the **given** snapshot. Coordinated
changes on both sides and a wrong value present only once can pass.
An independent reconstruction is needed to test preservation across
edits. The checker allows disconnected components and isolated vertices.
It does not certify an embedding, infer intended ownership, or accept
ribbons with disconnected local fans. The linear searches make a full
check quadratic. The layout contract and the two-side assumption are
essential. Do not apply this checker to arbitrary imported descriptors
or to a mesh with a third replica.

## Coordination choice

[Mahmoud, Porumbescu and Owens](https://escholarship.org/content/qt1sm051d2/qt1sm051d2_noSplash_29b4474356c298d75bce47ae1ac1f7c7.pdf#page=9)
group changes into nonconflicting cavities. A CUDA block owns a patch,
attempts to acquire neighbors when required, and can reschedule work
on contention. Grouping requests to a given neighbor amortizes the
cost. Keep that locality and explicit conflict set.

For portable WGSL, use bids for exclusive patch ownership in a dispatch
before changing topology. [WGSL barriers synchronize one workgroup and
atomics have relaxed memory semantics](https://www.w3.org/TR/WGSL/#memory-model).
An atomic claim by itself cannot publish the preceding ordinary writes
of another group. [WebGPU gives each dispatch its own usage scope](https://www.w3.org/TR/webgpu/#synchronization).
Use ordered passes for claims, edits and publication. Avoid waiting for
another group's progress inside a workgroup.

This choice has a cost. The [legacy measurements](../ROADMAP.md#legacy-patch-code-record)
on 524 K faces show 43–52 ms of cross-patch work on input-order meshes
even after tuning cleanup. Repeatedly visiting every candidate is
expensive. Benchmark sparse resubmission of losers and batching multiple
changes inside one claimed patch before selecting a general scheduler.
The two-patch case alone cannot decide throughput, slicing, or the
switchover point for large meshes.

## Splitting one seam edge

Two requests per pair compete for one split. The first pass inspects
the input copy. Workgroups in the next pass each assess one request
against both patches. They require the requested revision, a seam edge
with two incident faces in both copies, an exactly representable midpoint,
and room for one vertex, three edges and two faces on each side.

The two patch claim words start at zero. Each acceptable request applies
`atomicMax` to both with the unsigned ticket 2 × (priority + 1) − slot.
Priority ranges from zero through 2³¹−2. Slot zero wins ties. Both words
must agree on a nonzero ticket. The low bit then identifies the winner.
This is one bounded round with no waiting. Each candidate has the same
two-patch footprint here, so a reduction over the two requests would
also suffice. The test exercises concurrent bids on both patch words.

Each workgroup edits its **own** trial patch using the existing
[split functions](../shaders/workgroup/split.wesl). The two views start from
one vector of global counts, so they allocate the same IDs without an
inter-group counter. A local edge keeps the half at its first endpoint.
The global ID follows the half at the smaller global endpoint instead.
The same rule applies to the incident triangles. The directed side of
the original edge from smaller to larger global endpoint gets the first
new spoke and child. Both edge halves inherit the feature. Children
inherit their own parent's material, and spokes have no feature.

After the edits, repeat strict validation and the entire overlap check
at the prospective counts and revision. A single record per pair chooses
the visible bank for **both patches and their attributes**. The decision
is consumed only in later dispatches. There are no concurrent readers
and no CPU decision between passes. The original buffers never serve
as destinations for trial writes.

| Outcome | Bank observed by the next pass |
| --- | --- |
| Validated update | Trial |
| Invalid original pair | Neither, input needs repair |
| No eligible bid or insufficient room | Original |
| Failed local or pair postcondition | Original, discard the trial |

[Tests](../examples/support/patch_pair_tests.rs) reconstruct the expected
result directly from the original unpartitioned triangles. They check
all owner and replica rows, rebuild the surface from the 26 owner faces,
and compare the original buffers byte for byte. A GPU consumer reads
both sets of counts, revisions and final vertex records through the
decision. Clear the record before reusing a trial. A reader checks the
outcome, bank and visible revision against both the expected snapshot
and the selected descriptor. A cleared record cannot authorize a read.
Cases include a lost update on one side, corrupt connectivity
and a mismatched feature after mutation. The 17 pairs give identical
trial storage, decisions and observations at all five lane counts on
Metal. Other tests cover stale decisions, odd coordinates, extreme
midpoints, duplicate requests and priorities either side of the limit.
Full copies, exhaustive validation and readback for testing are expensive.

## Growth and one retry

The [driver](../examples/support/patch_pair_gpu.rs) can record one
additional round in the same submission. Its fresh, disjoint capacities
must be at least as large as the old capacities **on each side**.
The host checks both destinations together with `BatchLayout::grow_to`
before encoding the schedule or either copy. The scheduler rejects a
missing snapshot before adding a revision, so an old revision-zero
decision cannot revive it. Allocation
failure on the host remains outside this experiment.

A scheduling pass checks the first decision against the expected
revision and both selected descriptors, then writes the next global
ranges and two request slots. A second pass copies only live relations
and labels to the new bases. The row references are patch-local IDs.
The only absolute offsets are in the new descriptors. Original and
trial sources stay immutable throughout. The new pair has no readers
until both copies finish. Repeat the full local and overlap checks
before accepting any bid.

- **No room.** Carry the old surface. Copy an eligible request unchanged
  only when addressed to that same revision. Try it once with the larger
  allocation. A second refusal keeps the relocated old surface.
- **Success.** Carry the trial. Only an explicitly supplied follow-up
  addressed to the new revision may run. The losing bid cannot reappear
  with a new timestamp.
- **No bid or a failed postcondition.** Carry the original. Disable
  both requests. Enlarging the storage cannot fix a broken edit.
- **No valid source.** Leave both destination meshes empty. A reserved
  revision produces a distinct no-snapshot outcome. No request can
  read or promote that pair. Decline edits at the last usable revision
  so incrementing cannot reach the reserved value or wrap.

Both attempts keep their own outcome. A second-round fallback refers
to the checked input of that round. A failed check on that input
invalidates it, and the earlier decision and buffers remain available.
The example dispatches the whole batch again, including idle pairs.
A general scheduler will need to measure the cost of this against
compacting pending work.

The mixed test follows 11 pairs through both attempts at each lane
count. It checks live rows byte for byte at their new offsets, unused
relation and label slots, a second split at revision 2, stale follow-ups,
exact and insufficient capacity, and a failure reached only after
relocation. An independent CPU reconstruction checks the resulting
topology and labels. The host deliberately retains both generations
and all trials to make these comparisons possible.

### What the retry review changed

[Dynamic Mesh Processing on the GPU, sections 5.1–5.3](https://escholarship.org/content/qt1sm051d2/qt1sm051d2_noSplash_29b4474356c298d75bce47ae1ac1f7c7.pdf#page=10)
separates storage limits and patch slicing from scheduling unfinished
work. In the first implementation here, a full patch reported a capacity
failure even when all requests were stale. A scheduler would waste an
allocation on that signal. Now check legality before reporting any
shortage. A full patch with no eligible request reports no bid.

For a capacity refusal, the diagnostic word uses bits 0–2 for missing
vertex, edge and face space on the left, bits 3–5 for the right, and
bits 6–7 for eligible request slots. Each affected slot adds all its
bits with one atomic OR. Both requests have the same cost and the same
two exclusive destinations. Thus if one eligible request is short, all
eligible requests are short. This reasoning would fail for variable
costs or overlapping destinations between pairs. When planning a
larger input, reserve the full (1, 3, 2) bundle **above the live counts**
on both sides. The mask identifies shortages without encoding quantities.
Clear both claims and the mask before each round. A capacity change
alone preserves the logical revision. The host records at most one
retry, so a repeated refusal is terminal.

[Awad, Porumbescu and Owens, A GPU Multiversion B-Tree, section 4.4](https://escholarship.org/content/qt4mz5t5b7/qt4mz5t5b7.pdf#page=8)
distinguish the lifetime of versions used across kernels from versions
used by concurrent operations. Here every reader is an ordered pass.
Keep the selected storage alive until the last reader has finished.
Revision checks catch a stale choice but cannot make a buffer safe to
overwrite while an earlier consumer still reads it. A reusable pool
needs an explicit completion rule before it can recycle those buffers.
