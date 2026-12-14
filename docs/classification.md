# Classify a split pair of solids

Each small triangle on A lies inside B, outside B or on B. For a
coincident pair of triangles we also need to know whether their
outward directions agree. Compute this once for both operands.

```rust
let split = cuts.corefine(face_capacity)?;
let pair = split.classify()?;
cuts.encode(&mut encoder);
split.encode(&mut encoder);
pair.encode(&mut encoder);
```

Start with [two checked solids](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/intersection_curves.md) captured in
one common frame. Keep both snapshots, jobs and [refinement](corefinement.md)
unchanged during reuse. Moving either mesh relative to the other
requires a new capture in that frame and a fresh pair. Re-encoding
an upstream pass can replace the geometry even when epochs match.
Re-encode its consumers in order. A new Boolean operator alone needs
no new classification.

## Read a prepared pair

Use [the Rust handle](../src/workgroup/gpu/prepared/pair.rs) or
[the WESL kernel](../shaders/kernels/prepared_classify.wesl).
Dispatch one group per pair, with one free scratch word per lane.
Admission still limits the reserved stride to 262,144 slots per lane.
For contraction each lane counts live pieces. A prefix sum assigns
disjoint ranges in the label buffer to a temporary list of live IDs.
The side buffer holds the current representatives at their original
offsets. Only active entries participate in joining and pointer jumps.
After the last barrier, copy each live representative to its final
label slot. Reuse the temporary buffer for a list of noncoincident
representatives. Distribute the list cyclically over the classifier's
own lanes. Before casting any ray, count one visit for each fragment
of the opposite operand per representative. Exceeding 262,144 visits
on any lane gives `Resource`. This works even when verification and
classification use different widths. Bind the original, unmodified
verification output. The classification pass needs eight storage
bindings.

When there are at least two lanes per query and each side has
at most 131,072 pieces, up to 32 lanes share each ray. They test
disjoint source rows and combine crossing parity in the high bit
of the temporary query slot. A relative piece ID fits in 23 bits.
If any lane is uncertain, replay in source order to preserve the
first failure and test count. The half-budget limit allows both
passes within the same 262,144 visits per lane.
The preflight budget is per physical lane, so the same job may
fit a wider group even if a narrow classifier returns `Resource`.

Check the [64-byte report](../src/workgroup/classification.rs) in
`pair.reports()` for each job. Only `Classified` authorizes reading
labels. Check `matches` on the same live descriptors or call
`pair_current` in WESL. `NoSplit` means to inspect the refinement
report. `Stale` means to recapture or update epochs. `Resource`
indicates a storage, scratch, metadata or work budget error. `Uncertain` means
the exact crossing queries could not decide. Inspect `first` for the
relative face and local piece. Re-encoding overwrites the label and side buffers even on failure.
Use a separate handle to retain a prior result.

The rows of `pair.faces()` are the same as `split.faces()`. For relative
face i in the report and local piece k below that face's count, use
index `stride * (base + i) + k` for both tables below. A comes before B.
Use `pair.layout().pieces()` for the stride. It is 43 for compact
and 59 for [wide and adaptive splits](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_width.md).

With [early matching](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/docs/boolean_matching.md), a source row can have zero
pieces after a contraction. Skip it and keep using the original face
numbers. A split edge can leave two pieces on each incident face.
`pair.links()` uses the same row numbers. Bit 31 of the raw round count
marks a total piece count below the source face count. The Rust decoder
removes it. Use the individual face counts to find retired rows even
when new pieces balance the number retired.

- `pair.labels()` holds a u32 representative of the connected patch.
  It is the smallest **job-relative** value `stride * i + k`. Coincident
  pieces label themselves. Ignore unused slots. These offsets use a
  different stride from the packed neighbor IDs. Use
  [classification::offset](../shaders/workgroup/classification.wesl)
  to convert a valid neighbor ID.
- `pair.sides()` holds a u32 membership code for each piece. Decode
  with `Side::from_word` or the WESL constants below.

| Side | Code | Other solid just inside this face | Just outside |
|---|---:|---|---|
| `INSIDE` | 1 | in | in |
| `OUTSIDE` | 2 | out | out |
| `ALIGNED` | 3 | in | out |
| `OPPOSED` | 4 | out | in |

## How it works

The verifier supplies a closed adjacency graph with matching cut edges.
Remove coincident pieces and block traversal across marked edges.
[Contract](../shaders/workgroup/groups.wesl) the other edges, as for
[ordinary face regions](../shaders/workgroup/regions.wesl). Each round
joins each unfinished set to its lowest neighboring representative.
Break mutual choices at the smaller ID and compress parent chains.
At most half the sets in each unfinished component remain after a
round. Each region retains its minimum ID.

An unmarked path stays off the other boundary, so all points in the
interiors of a region have the same membership. Probe only the
representative. Use [symbolic interior rays](solid_queries.md)
against the other **rounded split** surface. Clip the candidate set
by the box of the positive ray at the first corner. Closed boxes
retain boundary ties. The exact test resolves the infinitesimal
movement into the triangle. This includes nested shells, disconnected
surfaces and jobs with zero cut candidates. The opposite pieces are
drawn from the verified split. Coincident pieces
get their side from the winding bit of the matched twin without a ray.

This use of one ray per patch follows
[Cherchi and colleagues](https://iris.unica.it/retrieve/150684c2-b7b8-4f8d-be9b-a9c2b3b79daa/3550454.3555460%282%29%20%281%29.pdf).
Storage costs three words per reserved piece, including temporary
storage, plus the report. The fixed slots trade memory for simple
indexing. A reduction in rays alone does not establish a speedup.

[Nineteen Metal cases](https://github.com/phayes/mopmesh/blob/530c591e800ca2d48ffa13793ec75b6e2917f971/tests/support/classification.rs) used 56
probes for 744 noncoincident pieces and no probes for 104 coincident
ones. The test independently evaluated both sides at the center of
every triangle using analytic box membership, including a tilted
box with rounded intersections. A separate flood fill reconstructs
each region from its edge keys. It includes a reversed
cavity, disconnected blocks, coplanar patches, edge and point contact,
empty operands, a short allocation and invalidation on recapture.
If a triangle is strictly ahead of the starting corner, projection
alone suffices. A long separation on the ray axis can therefore succeed.
A twentieth job checks a refusal. Two disjoint boxes individually
fit the common grid but their combined span in the projection plane
exceeds the signed difference range. Classification reports `Uncertain` at face 0,
piece 0. No neighboring pair loses its result. The test also compares
7, 32 and 64 lanes and checks short buffers and scratch.

## Crossing evidence in a single dispatch

The opt-in `bench_seeds` experiment uses the existing order check in
[verification](../shaders/workgroup/verify_split.wesl). Only the fused
benchmark enables it, with `local_links` and `deferred_quality`. It
reads spare links immediately after verification and before any other
pair uses the workgroup. Setup costs and scratch traffic count against
any saved rays.

Consider a directed seam edge e on A. Let a be the vector from its start
to the third vertex and let nA and nB be the two ordered normals in
the same integer frame. Since nA = e × a and nB is orthogonal to e,

```text
nA × nB = a (e · nB) − e (a · nB) = −e (a · nB).
```

Verification chooses a nonzero coordinate of e and checks that the
same component of nA × nB keeps its original sign after rounding.
For a strict result the signs of that component and e agree precisely
when A's third vertex is on the inside of the B plane. Exchange A
and B to get the second result, reversing the sign of the cross
product and taking account of B's edge direction. Axis scales are
positive. An original zero skips the post-rounding test and supplies
no evidence.

Each verification task leaves two votes in its fourth word. An
incomplete queue, a failed index or a fallback to the original scan
disables all votes. After label contraction, clear one temporary
atomic word per live piece. Its low 12 bits hold two two-bit counts
for each of the three edges. At most two opposite incident triangles
can vote per edge after the unique reverse checks succeed. Require
both votes to agree strictly and the same-surface reverse to have
two votes for the opposite side. Skip coincident pieces. Combine
the remaining decisions by atomic OR into separate bits at each
component root. No new storage allocation is needed.

A root with neither bit uses symbolic rays. A root with both refuses
as uncertain. Count every noncoincident root in `queries`. The
experiment puts only unresolved roots in the work queue, sharing
lanes and budgeting visits across those rays. It keeps the earliest
contradiction or unresolved ray in source order. A skipped ray
might have refused on a numerical ambiguity, and the new schedule
can change work-limit refusals. Its status is therefore not
interchangeable with the production policy. The audit mode runs every
ray and refuses any contradiction with a seed. In Fast a missed
contact elsewhere can still invalidate the geometric inference.
Every selected output requires the same policy for independent
validation.
