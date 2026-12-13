# When a Boolean discards a skinny triangle

**Fifteen additional A minus B results passed the existing solid checks
in compact storage.** Only the intermediate shape test changed. With
32 corners per source face, the same change recovered 18 more checked
differences relative to the ordinary wide policy.

## What changed

In [the previous study](boolean_diagonals.md) a failure of any child's
triangle frame stopped both operands and all four operations. That
frame requires the shortest altitude to exceed 1/4096 of the longest
side. A triangle on A that lies inside B disappears in A minus B.
It can still matter when classifying B, so deleting it early is unsafe.

Keep the original cuts, stored positions, topology, greedy diagonal
repair and all fragment contact predicates. On the last attempt, allow
a child without a usable frame only if all three points and the span
are supported and the exact projected turn of the stored points agrees
with the parent. The verifier and classifier can use raw corners in a
zero-unit record for bounds, incidence, crossing order and grid rays.
Never use that record for projection, interpolation or a surface normal.
Final capture still requires the original quality threshold. No point
moves deliberately. The default path still checks every child frame.

Run verification and classification once on each pair. Reuse the result
for union, intersection and both directed differences, as in
[CGAL's shared corefinement](https://doc.cgal.org/latest/PMP_Boolean_operations/).
Each selection produces an indexed candidate before topology construction
and solid validation. See [the preview API](mesh_booleans.md#preview-and-defer-validation).

## Outcomes

The [raw data](boolean_slivers.csv) cover [134 placements](boolean_corpus.md)
on M1 Max with strict Metal math, fast math disabled and one workgroup
per pair or output at each stage. Operand preparation is unchanged.
Only the columns marked checked authorize solid use.

| Width | Indexed per operation | Checked A minus B | Checked union | Checked intersection | Checked B minus A |
|---|---:|---:|---:|---:|---:|
| Compact | 91 | 66 | 54 | 70 | 61 |
| Wide | 112 | 74 | 62 | 79 | 69 |

The [original compact and wide policies](boolean_capacity.csv) returned
51 and 56 checked differences respectively. Both sets survived. Of the
59 compact precision refusals, 17 then reached an overfull face. Among
the other 42, two still failed during subdivision, 15 passed all checks
and 25 retained skinny triangles. Ten of 14 placements with a single
offending child passed after selection. For Bunny and roller on Z, A
minus B and intersection discarded the child. Union and reverse
difference retained it.

For wide storage 19 jobs hit the corner limit and three still failed
precision. Of 112 indexed differences, 38 failed final capture. In both
layouts the final refusals with a candidate have Boolean report
`Resource` and solid code 4 (`NO_CAPTURE`). Each had at least one thin
selected triangle. The reports alone cannot diagnose which triangle
caused capture to fail.

## What we can conclude

The [CPU audit](../tests/support/audit.rs) read the actual stored triangles
even after final rejection. All 91 compact and 112 wide differences passed
its closed simplicial fan and edge checks, exact integer contact tests
including adjacent overlap, and shell orientation and nesting checks.
The other three operations also passed these checks on every indexed
result. The audit rejects unsupported grids explicitly. Its exact
predicates apply to this corpus on a common 2⁻²¹ grid within magnitude
64. It never rounds inputs onto that grid.

For each selection, record the original piece IDs of thin output faces
with the winding bit removed. On these transverse cuts their multiset
in union plus intersection matched that in both differences combined.
Also check the corresponding face counts and the volume identity
`V(union) = V(intersection) + V(A minus B) + V(B minus A)`. This
consistency check can miss an error shared by all four operations.

Probe the two sides of sampled input and output triangles independently
against all three meshes. Include a face on each shell, plus up to 32
faces at a fixed stride on each surface. Test the Boolean truth table
at the same point in space. Skip ambiguous rays, retry on other axes
and count unresolved points separately. A displacement of 16 grid units
along the dominant axis yielded zero mismatches or ties for differences.

| A minus B | Faces sampled / available | Far mismatches / probes | Near mismatches / probes |
|---|---:|---:|---:|
| Compact | 8,727 / 252,896 | 0 / 17,454 | 271 / 17,454 |
| Wide | 10,754 / 313,542 | 0 / 21,508 | 336 / 21,508 |

The near probes sit one third of a grid unit from the sample along that
axis. Rounding alone can change occupancy that close to a cut. A mismatch
merits inspection. Agreement at all samples cannot establish an error
bound or rule out a missing feature. The data support keeping the
selected output checks and distinguishing numerical conditioning from
self-intersection. They do not establish safety for repeated cuts on
unverified previews.

## Reproduce

Follow [corpus preparation](boolean_corpus.md) including the optional
Stanford model. Use an AC-powered Metal adapter. The first run recorded
the three coordinates directly in predicate records. The timing harness
subsequently retained the strict frame whenever one was available.

```sh
export MOPMESH_CORPUS="$PWD/prior_art/boolean-corpus"
export MOPMESH_STANFORD_RESEARCH=1
MOPMESH_EFFORT=thin,wide_thin MOPMESH_ALL_OPS=1 cargo test --locked --release --features workgroup-bench --test flat_cuts corpus::effort::audit_corpus -- --ignored --nocapture --test-threads=1 >four.log 2>&1
python3 -B tools/boolean_corpus/effort.py four.log docs/boolean_slivers
```

The `relaxed` column counts intermediate children admitted by the shader.
The `thin` column uses the mathematical ratio for the stored, selected
triangles. The floating-point shader comparison can differ near the
threshold. `agrees` requires embedded geometry, conclusive far probes
and no far mismatch. `digest` covers vertex bits, indices and provenance.
`solid_check` records the GPU solid outcome. `certified` additionally
requires the full fragment checks.
