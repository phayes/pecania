# Recovering a projected breakline

[Library](../shaders/workgroup/segment.wesl) · [Consumer](../examples/shaders/recover.wesl) · [Host](../examples/recover.rs) · [Tests](../examples/support/recover_tests.rs)

## Contract

Use `recover_segment_grid` on an embedded planar triangulation with valid
connectivity. The endpoints are existing local vertex IDs with incident
triangles. All live vertices have distinct `vec2i` positions in one
projection. This includes isolated vertices. Their coordinates count
toward the span and an isolated point on the open segment still blocks
recovery. Spare rows are ignored. Either winding works. Each axis span must fit in a positive
signed 32-bit integer. Supply a checked descriptor and call uniformly
from one workgroup per mesh, with one `SegmentState` in workgroup memory.
The caller checks the embedding. The connectivity validators do not
establish that triangles have positive area or disjoint interiors.

Each request supplies two endpoints, a nonzero edge label and a flip
budget. The points use the vertex base, the writable labels the edge
base. Zero labels are free. A protected crossing vetoes the whole request.
An existing edge can receive a label or retain the same label. Revise
application caches separately when a label changes. For per-corner
transfer or additional locks, use `crosses_grid` and `recovery_flip_grid`
with a caller policy and `flip_quad`. A policy that rules out otherwise
legal flips may prevent recovery.

| Status | Meaning |
|---|---|
| `SEGMENT_OK` | The returned local edge joins the endpoints and carries the requested label. |
| `SEGMENT_MORE` | The budget ran out. Resubmit the same request. The committed prefix is valid. |
| `SEGMENT_TARGET` | Invalid, coincident or isolated endpoints, or a zero label. |
| `SEGMENT_BINDINGS` | The position or label array is too short. |
| `SEGMENT_SPAN` | The grid exceeds the predicate domain. |
| `SEGMENT_THROUGH_VERTEX` | Another vertex lies on the segment. Split the request into subsegments first. |
| `SEGMENT_BOUNDARY` | The open segment crosses a boundary. |
| `SEGMENT_LOCKED` | A crossing edge is protected or an existing target has a different label. |
| `SEGMENT_OUTSIDE` | The segment is absent and crosses no edges. |
| `SEGMENT_INVALID` | The scan or flip failed an invariant. Check topology and embedding. |

Only success returns an edge ID. The other results use `INVALID`.
Always consume the committed flip count. A nonzero count means the caller
must update its topology revision, including on `MORE`. Refresh any
derived face data before use. A zero budget can still label an existing
edge. No intermediate CPU decision is needed. The example submits two
bounded passes in one encoder. A repeated successful request is idempotent.
Preflight runs on every call. Failure on a later call leaves the prior
committed prefix intact. Keep positions, other constraints and
connectivity fixed between retries for the progress guarantee.

## Why an intermediate crossing can be necessary

Take a horizontal segment from (0,0) to (10,0), with two upper vertices
(2,1), (5,10) and two lower vertices (5,−10), (8,−1). The
[example](../examples/recover.rs) joins the first upper to the first
lower, the second upper to the first lower, and the second upper to the
second lower. The two end quads are concave. The middle diagonal can
flip but its replacement still crosses the segment. Three more flips
complete recovery.

## Why the algorithm terminates

Write A(p,q,r) for the signed double area and S,T for the target.
Set h(p) = max(0, A(S,T,p)). This function is convex. Let F be the
piecewise-linear interpolant of the vertex values of h over the current
triangulation.

1. On segment ST, F is zero at both ends and positive at each proper
   crossing. If a crossing remains there is a strict downward change of
   slope at some crossing. At that edge the two lifted triangles make a
   strictly concave crease.
2. Suppose ab is such an edge, oriented so its faces are abc and bad.
   If a were a reflex or flat corner of their union, it would lie inside
   or on triangle bcd. Concavity would put h(a) strictly above the plane
   through the lifted b,c,d. Convexity of h rules that out. The same
   holds for b. Both opposite corners are triangle corners. The quad is
   strictly convex and the alternate diagonal lies in its interior.
3. A flip across that crease lowers F at the intersection of the two
   diagonals. Comparing on the four smaller triangles shows F never
   increases anywhere and strictly decreases throughout the open removed
   diagonal. That endpoint pair cannot become an edge again because linear
   interpolation between its fixed endpoint values would restore the old
   value. Only finitely many pairs join opposite sides of ST.
4. With no crossings, no intermediate vertex and ST inside the domain,
   ST must be an edge. Boundary crossings and conflicting labels are
   checked before any edit. A missing segment entirely outside the domain
   has no crossing and is reported separately.

For the crease test expand the determinant of the four rows
`[x, y, h, 1]` down its height column. Its sign must match A(a,b,c).
With maximum span L each height and area has magnitude at most L².
Nibe's wide integers hold each area in signed 64 bits and the sum of four
products in signed 128 bits. No intersection coordinates or tolerances are
needed. Reversing S,T changes h(p) by the affine function −A(S,T,p).
Adding a linear combination of the x, y and constant columns to the height
column leaves every determinant unchanged. Either endpoint order therefore
selects the same flips, even when resuming a request.

## Limits and checks

Each workgroup scans the edges in parallel and commits the lowest eligible
edge ID, one flip at a time. Work is proportional to the edge count per
flip, plus a fan check. Choose a small dispatch budget for long corridors.
A fixed numbering gives repeatable choices. Renumbering may change the
surrounding triangulation. Run projected Delaunay legalization on free
edges separately. The procedure does not split intersecting constraints.

The Metal tests check every step on the four-triangle example, including
both windings, reversed endpoints and large signed coordinates. A CPU
integral over every face must strictly decrease at each flip. Two dozen
longer grid cases compare different lane counts. The refusal cases compare
all packed words and labels, including neighboring meshes. Both
connectivity validators check every recorded round.
