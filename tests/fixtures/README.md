# Independent WESL test fixtures

These are raw u32 words for Niffer. Float values and negative integers retain their bit patterns. The expected values came from the independent [reference tests at 530c591](https://github.com/phayes/pecania/tree/530c591e800ca2d48ffa13793ec75b6e2917f971/tests) before the CPU code was removed. To extend a fixture, compute the new answer independently and keep the field order used by its WESL reader. GPU output alone cannot establish the expected answer.

| File | Reference at that revision | Coverage and packing |
| --- | --- | --- |
| grid.json | flat_grid.rs | All 4,144 determinant decisions, including four windings per input. Each nibble packs the status above the flip bit, least significant first. |
| height.json | flat_height.rs | All 1,098 pairs. Each ten-word answer holds site, slot, four numerator words, two denominator words, comparison and threshold decision. |
| qem.json | flat_qem.rs | 23 explicit and 4,096 seeded inputs. Store the unexpanded i128 residual sum as low and high words. All-ones denotes refusal. The shader checks both addition orders and the exact and one-below budgets when representable. |
| cells.json | flat_field.rs | 1,280 contour graphs and 2,066 additional product comparisons. In each word the product order plus one starts at bit 0, status at 2, edge count at 5 and loop count at 9. |
| contact.json | flat_contact.rs | 257 sampled separating-axis cases. Each record has six corners of three coordinates and an ID, then two verdicts for separate and shared IDs. |
| cuts.json | flat_cuts.rs and support/cut_reference.rs | 135 sampled intersections covering zero through six vertices, including the narrow-grid regressions. Seven vec4 words per job encode both triangles, units and twice the vertex count plus the coplanar flag. Two vec4 words per hit encode a reduced rational point, rounded coordinates and feature masks. |
| projection.json | flat_projection.rs and support/closest.rs | 353 sampled single-triangle hits. Each row has nine corner values, the query point, the expected point, squared distance, barycentric weights, scale and tolerance. The reference used f64 before rounding. |

[Exact arithmetic](../niffer/geom/integer_oracles.test.wesl) and [cell decisions](../niffer/field/contours.test.wesl) regenerate the seeded inputs in WESL. The [quadric implementation](../../shaders/simplification/qem.wesl) includes the signed 64-bit bound and compile-time limits. [Contact and cut](../niffer/geom/intersection.test.wesl) and [projection](../niffer/geom/projection.test.wesl) tests read complete records. An integer result other than zero in a corpus test identifies the first failing row for that lane, counting from one.
