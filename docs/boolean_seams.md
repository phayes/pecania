# 3.6j. Matched seams in direct mesh Booleans

The experiment asks how much work a complete matching loop can save.
It lives in [flat_cuts](../tests/support/seam.rs) behind
`workgroup-bench`. Exact corefinement remains the default.
[3.6k](boolean_matching.md) adds an opt-in GPU matcher that discovers
the loop itself before cutting and falls back on a rejected proposal.
All pair stages use one workgroup per pair, including verification.
Preparation and output checks retain their usual group per mesh.

## What knowing the loop buys

**A supplied loop saved 27–28% of the complete cut on the larger timed
pair.** Part of that saving is available without moving a single vertex.
Using the prepared trees on the original inputs cut about 11–12% from
wall time. On this fixture the final solid checks still take about
550–562 ms of the 879–893 ms weld. Keep these checks.

Median milliseconds on an M1 Max, two 21-round runs in opposite orders.

| Faces on each input | Exact | Indexed | Aligned | Aligned indexed | Weld |
|---:|---:|---:|---:|---:|---:|
| 1,280 | 416 / 418 | 375 / 378 | 394 / 397 | 332 / 334 | 304 / 307 |
| 2,816 | 1,222 / 1,222 | 1,085 / 1,080 | 1,164 / 1,155 | 993 / 982 | 893 / 879 |

Five schedules rotate through 21 rounds, leaving one extra starting
position. Restricting both runs to the first 20 rounds preserves the
ranking at both sizes. At 2,816 faces the saving is then 27.1% / 28.0%.

The most direct comparison is between the last two columns. Those runs
use identical inputs, fragments and verifier. At 2,816 faces the custom
producer took 0.30 ms in place of about 99.5 ms of splitting and 3.7 ms
of candidate search and cuts. Both passed 102,024 directed comparisons
to the same exact predicates. The ordinary inputs needed 128,206.
Merely feeding an aligned mesh to the current path increases the number
of touching face boxes and can make the splitter slower.

For the larger pair, subtracting the supplied weld from the ordinary
indexed baseline leaves **192–201 ms per successful cut** for discovering
and aligning the seam. For the smaller pair it leaves only 71–72 ms.
These differences of medians assume every proposal succeeds. Any failed
attempt consumes part of that allowance.

## Separate verification from alignment

| Schedule | Input | How it finds the seam | Verification |
|---|---|---|---|
| exact | Ordinary | Full corefinement | Exhaustive |
| indexed | Ordinary | Full corefinement | Prepared BVHs |
| aligned | Same solid, aligned vertices | Full corefinement | Exhaustive |
| aligned_indexed | Aligned | Full corefinement | Prepared BVHs |
| weld | Aligned | Supplied ordered pairs of vertex IDs and positions | Prepared BVHs |

The indexed experiment changes the search for comparison partners.
**Every fragment still participates.** First establish containment of
all rounded pieces within the closed boxes of their source faces.
Walk both immutable input trees with the fragment box. Test children
of returned rows with the same exact contact, feature, barrier and
order checks as the [default verifier](../shaders/workgroup/verify_split.wesl).
Traversal order can change which error witness is reported on a refusal.
Charge actual node visits and child visits against 262,144 per lane
instead of reserving one visit per other fragment. Keep the 32,768
contact limit. The experiment binds the trees that certified the same
snapshots, in the same allocation, without intervening writes. An
arbitrary replacement tree or split buffer is outside this contract.

The [matched producer](../tests/shaders/seam_split.wesl) accepts one
closed transverse loop on two certified solids. The fixture guarantees
transversality. The producer does not test arbitrary loops for tangency.
It checks epochs, rank
tables, vertex keys, exact coordinates and two incidences per loop edge
on each side. It copies each source triangle into one fragment with
identity interpolation weights. Consecutive loop ranks mark barriers.
This skips candidate generation, triangle cuts and subdivision. The
regular verifier still detects missed crossings. Region classification
selects which side of the seam to keep. Subtraction reverses the selected
cutter faces. Ordinary indexing welds the shared keys, then the builder
and final solid checks gate publication. A loop alone cannot settle
containment or certify a result.

## Workload and checks

[Two tessellations](../tests/support/seam/fixture.rs) describe exactly
the same slab and column. The slab has half-width 27/16 and spans
−11/8 ≤ z ≤ 0. The column has half-width 1, starts at −33/32 and
protrudes above the slab. The expected blind pocket leaves volume
11.537109375. In the aligned version one flat ring slides radially from
15/16 to 1 and one column layer slides from −1/32 to 0. All sample
coordinates are dyadic. Neither move changes a surface. The ordinary
cut introduces 12n new seam points for n subdivisions per side, adding
48n fragments across the two inputs. Use that larger fragment count for
output capacity in all five schedules.

Compare the two traversals on the same inputs and the matched producer
against aligned corefinement. Check split rows, links, classification,
provenance, reports, position bits and indices. Include union, intersection,
both differences and split XOR on the small case. Reject a stale epoch,
truncated or inconsistent maps and a real crossing missing from the loop.
On larger differences, check volume and closed genus-zero topology.
An independent integer separating-axis test runs on successful warmups.

## Discover and simplify the seam

**On unequal loops, removing the surplus samples before the weld gave
the best time and eliminated the shortest rim edges.** In both runs
this saved 36% against exact corefinement and 13% against splitting
the other loop to match on the larger unequal pair. The [full table](boolean_seam_timings.csv)
has both sizes, stage medians and rim measurements.

Median milliseconds across two 12-round runs in opposite orders on
the same M1 Max. The equal case has 2,816 faces per operand. The unequal
case starts with 2,944 on A and 2,816 on B. Each method within a group
receives the same original meshes.

| Input | Operation | Wall ms | Output faces | Rim edges | Shortest rim edge |
|---|---|---:|---:|---:|---:|
| Unequal | Exact | 1,373 / 1,378 | 3,712 | 256 | 0.00366 |
| Unequal | Indexed exact | 1,258 / 1,268 | 3,712 | 256 | 0.00366 |
| Unequal | Insert 64 samples on B | 1,014 / 1,020 | 3,328 | 128 | 0.00781 |
| Unequal | Collapse 64 short edges on A | 882 / 887 | 3,200 | 64 | 0.125 |
| Unequal | Insert, weld, then collapse 64 edges | 1,570 / 1,578 | 3,200 | 64 | 0.125 |
| Equal | Exact | 1,207 / 1,214 | 3,584 | 192 | 0.03125 |
| Equal | Exact, then collapse 64 short edges | 1,809 / 1,822 | 3,456 | 128 | 0.05859 |
| Equal | Automatic match, zero drift | 873 / 880 | 3,200 | 64 | 0.125 |
| Equal | Match, then halve both loops before welding | 898 / 902 | 3,136 | 32 | 0.25 |
| Equal | Bound travel and permit a small waist | 875 / 881 | 3,200 | 64 | 0.12109 |
| Equal | Refuse before capture, run exact | 1,206 / 1,214 | 3,584 | 192 | 0.03125 |
| Equal | Reject a stale map on the GPU, retry exact | 1,345 / 1,358 | 3,584 | 192 | 0.03125 |

In run one, the unequal case spent 0.94 ms finding and collapsing the surplus
samples. Inserting them instead took 0.48 ms on the CPU but left more
work for verification and output checks. Cleaning up after the weld
took 1.19 ms on the CPU. The combined output check time grew from
602 to 1,151 ms because the edited boundary needed another certificate.
The postprocessing control also pays for host topology construction
and a fresh upload. These tests do not time a fused GPU cleanup pass.

### Controls and guarantees

The [automatic experiment](../tests/support/seam/adaptive.rs) is a CPU
proposal followed by a fresh, fully checked GPU Boolean. It only operates
on this generated family. It knows that the crossing is between a square
column of half-width 1 and the slab top at z = 0. It gets neither vertex
IDs nor a seam order. It selects the nearest row on each support, checks
for the expected source offsets, sorts vertices by distance around the
square and checks both directed incidences along the ring. An incomplete
nearest row refuses the proposal without searching farther. All edits are
on copies before capture. A refusal here or
on the GPU runs the original exact operation on the untouched pair.
If that also refuses there is no output.

Three different controls matter here.

* **Travel** caps vertex displacement, including a removed vertex's
  distance to its final survivor. At 0.1 the true crossing is reachable
  without changing the shape. At 1/16 the farthest slab corners on the
  candidate ring cannot reach it. Asking for zero drift at that travel
  limit forces fallback.
* **Drift** bounds changes to the solid. With travel 1/16 and drift
  3/64, try shrinking the column only at its rim to half-width 31/32.
  Both adjacent layers stay put. Between layers the square cross sections
  vary linearly. At every height a changed point is within √2/32 of the
  original boundary and the reverse bound also holds. For the difference,
  only the top 5/32 of the pocket changes. Its volume there is the volume
  of a square frustum. All four corners, the pocket floor and the separation
  from the exterior survive. This proof is specific to the extrusions.
* **Short-edge threshold** controls local simplification after alignment.
  It grants no extra drift. On A alone insert one surplus vertex 1/16
  of the way along each edge of the candidate ring. This makes the two
  loops 2:1. Compare adding the missing samples on B with removing the
  short edges on A at a threshold of 1/64. Also try removing alternating
  samples from both already matched loops with a threshold of 1/4 and
  travel of 3/8. On the smaller pair the surplus interval is exactly
  1/64 and the farthest removed sample travels about 0.0993. A smaller
  threshold or stricter travel budget can therefore refuse the match.

The [collapse test](../tests/support/seam/edit.rs) rechecks the current
vertex fans, the [link condition](collapse.md#eligibility), coplanarity
and positive orientation of every surviving affected triangle. It protects
turns and never smooths across them. The test assets have no UVs, materials
or other per-corner discontinuities. A general implementation would have
to preserve or explicitly remap those as well.

Two postprocessing controls start with actual published boundaries.
Remove short segments from the ordinary Boolean at a threshold of 1/(2n),
or remove the inserted short segments at 1/64. Both pay for a fresh
topology build and solid certificate after cleanup. This measures the
cost of editing an already checked output. An internal edit before the
first publication could avoid that second check. It would need its own
proof for stale links, provenance and classification.

The [geometry audit](../tests/support/seam/audit.rs) checks the oriented
support planes and projected areas of the top, bottom, pocket floor and
walls. It measures the shortest surviving rim edge and counts rim segments.
The independent contact test checks both proposed inputs and final outputs
on the warmup. Each timed result checks usability, topology and volume.

### What to take forward

1. **Test the indexed exact verifier on the wider Boolean corpus.** It
   needs no shape approximation. Check small, disjoint, coplanar, nested,
   mixed and dense cases, lane budgets and refusal witnesses before any
   change to the default. [EMBER](https://www.graphics.rwth-aachen.de/publication/03339/)
   also exploits input guarantees to avoid some local arrangement work.
   Here the BVH only prunes disjoint candidates.
2. **Use short-edge removal to resolve actual mismatches.** On the
   unequal pair, prefer collapsing the surplus sample when the local
   tests pass. Splitting its counterpart is another way to match.
   Coarsening an already clean seam produced fewer faces but did not
   improve latency. Discovery and edits here run on the host and scan
   whole arrays. Their cost cannot predict a general curved-seam matcher.
3. **Keep the tolerance permission separate from the cleanup threshold.**
   At fixed small travel, a little drift can unlock a weld. At larger
   travel the same example admits a zero-drift solution. The experiment
   provides no basis for a universal snap distance.
4. **Profile final solid checks before broadening the shortcut.**
   A fresh certificate after editing published geometry is expensive.
   A future fused implementation would need to prove that it preserves
   the meaning of the Boolean and validates the geometry it returns.
   The 3.6 experiment kept its exact path and publication gate.
   See [3.7 validation](mesh_validation.md) and the
   [3.8 working precision decision](boolean_precision.md) for the new contract.

### Prior art behind the experiments

Epic's [FMeshBoolean API](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/GeometryCore/FMeshBoolean?application_version=5.8)
separates four related operations. This comparison covers documented
options as of 3.6j. The measurements above concern MopMesh only.

| Operation | MopMesh coverage | Remaining gap |
|---|---|---|
| Snap cut points | The experiment moves existing rows to a common curve before capture. | No general point-to-vertex or point-to-edge tolerance during cutting. |
| Weld matching edges | The [public indexer](mesh_booleans.md#stitching-and-attributes) joins identical construction keys with matching positions. | The shortcut for known loops is experimental. The public path refuses a bad stitch. |
| Collapse tiny cut edges | Trials remove short segments before the weld and from completed outputs. | No in-pipeline removal of tiny edges as the cutter creates them. The trial threshold is independent of drift. |
| Simplify along new edges | The experiment removes redundant straight intervals while preserving planes and winding. | No general search over new triangles with a configurable near-planar angle. |

The API also exposes protection for groups, UVs and normals and tracking
of new edges and failed welds. MopMesh retains source provenance for
attribute transfer and has [separate simplification policies](surface_simplification.md).
Those policies have not been combined with the experimental seam edits.
[3.6k](boolean_cleanup.md) tracks edges introduced by the actual cut
and tries protected contractions before the first final solid check.

* Schmidt and Brochu's [Adaptive Mesh Booleans](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=3)
  motivates making two loops bijective with local splits and collapses.
  The experiment uses ordered, planar intervals instead of iterative
  smoothing and nearest-neighbor attraction.
* [Manifold's edge operations](https://raw.githubusercontent.com/elalish/manifold/master/src/edge_op.cpp)
  separate short-edge cleanup from other degeneracy work. The two
  postprocessing controls isolate the short-edge part on valid meshes.
* [CGAL's Euler operations](https://doc.cgal.org/latest/BGL/group__PkgBGLEulerOperations.html)
  describe the link condition for topology-preserving contraction.
  The local plane checks and the global solid certificate address
  geometric validity separately.
* For curved inputs a [polyhedral envelope filter](https://doc.cgal.org/6.1.3/Surface_mesh_simplification/classCGAL_1_1Surface__mesh__simplification_1_1Polyhedral__envelope__filter.html)
  could reject a collapse if any affected triangle leaves a permitted
  region. A complete drift guarantee would also need the reverse coverage
  bound and protection against loss of thin features.

## Reproduce on Metal

```sh
MOPMESH_SEAM=21 MOPMESH_ADAPT=12 cargo test --locked --release \
  --features workgroup-bench --test flat_cuts seam:: -- \
  --include-ignored --nocapture --test-threads=1 > first.log 2>&1
MOPMESH_REVERSE=1 MOPMESH_SEAM=21 MOPMESH_ADAPT=12 cargo test --locked \
  --release --features workgroup-bench --test flat_cuts seam:: -- \
  --include-ignored --nocapture --test-threads=1 > second.log 2>&1
python3 tools/boolean_seams.py first.log second.log first.log second.log
```

The [table generator](../tools/boolean_seams.py) also accepts separate
logs for the first two arguments (supplied loop) and last two (automatic).
Use strict Metal math with fast math
off. Rotate the schedule order after warmup. Wall time includes fresh
input upload and certification, the pair stages, output validation,
readback, CPU adoption and volume. The matched schedule includes map
upload and validation but receives correspondence for free. It reserves
a minimal unused intersection handle to share the downstream allocations.
Exclude fixture generation, warmup, timestamp resolution and independent
audit readbacks from timed samples. A refusal publishes no faces and
never counts as a fast answer. The two largest cases probe limits only.

The adaptive suite rotates all twelve schedules once in each direction.
It uses 2f + 64n output slots per case where f counts faces on one
unmodified input. Adding 4n surplus vertices adds 8n faces on A.
The discovery column includes host copies, loop search, edits and map
creation. Cleanup measures just the CPU postprocessing. The check column
also charges the GPU for revalidating such edits. The retry row injects
a stale epoch after discovery, then includes the refused attempt and
the complete exact rerun. The fallback row refuses before upload.
GPU stage medians need not add up to the median wall time.

At 3,072 and 3,840 faces per operand the aligned full splitter hits
its own limit, before either verifier runs. It budgets 2,976 candidates
times 96 or 120 source faces per lane against 262,144. At 3,840 the
ordinary splitter succeeds but the exhaustive verifier would require
33 × 8,447 visits on its busiest lane. Both the indexed ordinary path
and the supplied weld succeeded here. When the corresponding exhaustive
path refuses, the independent contact, topology and volume checks still
apply but there is no bitwise reference for that case. Use 64 lanes
for the splitter and 256 for each verifier. Round zero includes audits
and is never a timing sample.
