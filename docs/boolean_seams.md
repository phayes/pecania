# 3.6j. Matched seams in direct mesh Booleans

The experiment asks how much work a complete matching loop can save.
It lives in [flat_cuts](../tests/support/seam.rs) behind
`workgroup-bench`. The public path still uses exact corefinement.
All pair stages use one workgroup per pair, including verification.
Preparation and output checks retain their usual group per mesh.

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

## Reproduce on Metal

```sh
MOPMESH_SEAM=21 cargo test --locked --release --features workgroup-bench \
  --test flat_cuts seam:: -- --include-ignored --nocapture --test-threads=1
```

Repeat with `MOPMESH_REVERSE=1`. Use strict Metal math with fast math
off. Rotate the schedule order after warmup. Wall time includes fresh
input upload and certification, the pair stages, output validation,
readback, CPU adoption and volume. The matched schedule includes map
upload and validation but receives correspondence for free. It reserves
a minimal unused intersection handle to share the downstream allocations.
Exclude fixture generation, warmup, timestamp resolution and independent
audit readbacks from timed samples. A refusal publishes no faces and
never counts as a fast answer. The two largest cases probe limits only.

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
