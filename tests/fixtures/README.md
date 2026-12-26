# Independent WESL test fixtures

These are raw u32 words for Niffer. Float values and negative integers retain their bit patterns. Unless noted below, the expected values came from the independent [reference tests at 530c591](https://github.com/phayes/pecania/tree/530c591e800ca2d48ffa13793ec75b6e2917f971/tests) before the CPU code was removed. To extend a fixture, compute the new answer independently and keep the field order used by its WESL reader. GPU output alone cannot establish the expected answer.

| File | Reference at that revision | Coverage and packing |
| --- | --- | --- |
| grid.json | flat_grid.rs | All 4,144 determinant decisions, including four windings per input. Each nibble packs the status above the flip bit, least significant first. |
| height.json | flat_height.rs | All 1,098 pairs. Each ten-word answer holds site, slot, four numerator words, two denominator words, comparison and threshold decision. |
| qem.json | flat_qem.rs | 23 explicit and 4,096 seeded inputs. Store the unexpanded i128 residual sum as low and high words. All-ones denotes refusal. The shader checks both addition orders and the exact and one-below budgets when representable. |
| cells.json | flat_field.rs | 1,280 contour graphs and 2,066 additional product comparisons. In each word the product order plus one starts at bit 0, status at 2, edge count at 5 and loop count at 9. |
| contact.json | flat_contact.rs | 257 sampled separating-axis cases. Each record has six corners of three coordinates and an ID, then two verdicts for separate and shared IDs. |
| cuts.json | flat_cuts.rs and support/cut_reference.rs | 135 sampled intersections covering zero through six vertices, including the narrow-grid regressions. Seven vec4 words per job encode both triangles, units and twice the vertex count plus the coplanar flag. Two vec4 words per hit encode a reduced rational point, rounded coordinates and feature masks. |
| projection.json | flat_projection.rs and support/closest.rs | 353 sampled single-triangle hits. Each row has nine corner values, the query point, the expected point, squared distance, barycentric weights, scale and tolerance. The reference used f64 before rounding. |

Rebuild `turns.json` from the repository root with [`python3 tools/turn_fixture.py`](../../tools/turn_fixture.py). The script uses Python's exact integer arithmetic to compute the expected turns for 529 triples of rational points. Each coordinate numerator has magnitude below 2^126 and each positive denominator is below 2^95. Cases include random points, points on a line, triples with one numerator or denominator changed by 1, the largest allowed values and inputs that exercise each carry in the shader's arithmetic. Each case uses 49 words. The first 48 words hold three points. Each point stores the x, y and z numerators followed by their shared denominator. Each integer takes four words, lowest word first. The last word stores each expected turn plus 1 in two bits, starting at bit 0 for axis 0, bit 2 for axis 1 and bit 4 for axis 2.

Rebuild `checks.json` from the repository root with [`python3 tools/check_fixture.py`](../../tools/check_fixture.py), which takes about a minute. It holds 19 small meshes and the self-intersections and wrongly facing triangles in each. The script uses exact fractions: it clips pairs of triangles against each other, and counts how many surfaces a ray in a random direction crosses. The meshes include cavities, solids that touch, solids that collide, a shuffled copy of a sphere, random triangles, and triangles that are flat, out of range or not a number.

| Array | Contents |
| --- | --- |
| `sizes` | Vertex and triangle count per mesh. |
| `points` | Four f32 words per vertex. Each mesh has room for 384 vertices. |
| `corners` | Three vertex IDs per triangle. Each mesh has room for 448 triangles, and unused corners are all ones. |
| `expected` | Nine words per mesh: requested, failed and unresolved check flags, issue flags, the first pair of colliding triangles, the number of colliding pairs, the first triangle facing the wrong way, and how many do. A missing triangle is all ones. |

Three fixtures come from meshoptimizer instead. Rebuild them with the [reference tool](../../tools/meshopt_reference/README.md), which also defines the meshes.

| File | Coverage and packing |
| --- | --- |
| simplify.json | 36 simplifications. Cases 0 to 21 have no attributes: 0 to 10 halve a small test mesh, 11 to 15 halve one with part of it locked, and 16 to 19 aim for no triangles. Cases 20 and 21 keep a half and a tenth of a sheet with a seam that ends in its middle. Cases 22 to 28 also keep normals, and in the last two UV coordinates. Cases 29 to 35 are permissive and keep a tenth, and the last three have attributes. |
| meshlets.json | 25 meshlets that meshoptimizer builds from five of the test meshes. The first 23 have at most 128 triangles and 128 vertices. The last two have 256 triangles. They are listed before and after it puts their triangles in order. |
| codec.json | 26 meshlets and the bytes that meshoptimizer compresses them to. The first 18 come from four of the test meshes. The next four cover the smallest meshlet, repeated corners and vertex steps of every size. Three have 256 vertices and 256 triangles with random corners. The last one has a triangle that shares one vertex but no edge. |

The arrays of codec.json are:

| Array | Contents |
| --- | --- |
| `rows` | Six words per meshlet: first list entry, vertex count, first triangle, triangle count, first word of its bytes and their exact number. |
| `vertices`, `triangles` | As in meshlets.json. |
| `stream` | The bytes, four per word with the first one lowest. Zeros fill the last word of each meshlet. |

The arrays of meshlets.json are:

| Array | Contents |
| --- | --- |
| `rows` | Four words per meshlet: first list entry, vertex count, first triangle and triangle count. |
| `points` | Three f32 words per vertex. |
| `vertices`, `triangles` | The vertex lists, and one word per triangle with three 8-bit positions in the list, lowest first. |
| `ordered_vertices`, `ordered_triangles` | The same after `meshopt_optimizeMeshletLevel` at level 1. |
| `bounds` | Eight f32 words per meshlet: center, radius, cone direction and cone cutoff. |

The arrays of simplify.json are:

| Array | Contents |
| --- | --- |
| `cases` | 16 words per case: first vertex, vertex count, first corner, corner count, target corner count, largest corner count reached, four pairs of f32 bits, how many attributes count, and 1 for a permissive case. |
| `points` | Three f32 words per vertex. |
| `corners` | One vertex ID per corner, counted from the first vertex of the case. |
| `locks` | 1 for a vertex that must stay. Where several vertices share a position, only the last one has the lock, and the others must stay with it. |
| `kinds` | meshoptimizer's vertex kind: 0 manifold, 1 border, 2 seam, 3 complex, 4 fringe or 5 locked. |
| `lines` | 1 for a corner whose outgoing edge follows a border or seam. |
| `attributes` | Five f32 words per vertex: the normal, with a weight of 0.5, and the UV coordinates, with a weight of 0.25. |

meshoptimizer's result depends on the order of the triangles, so the tool simplifies each case with its triangles in 100 different orders. The four pairs in `cases` give the smallest and largest value over those runs:

1. The error that meshoptimizer reports. It is an estimate from its cost function, not a measured distance. Flat surfaces report a small error even though nothing moved.
2. The largest measured distance from an original vertex to the simplified surface. For cases 20 and 21 this range also covers 21 copies of the sheet with its waves shifted, because the triangle order alone hardly changes the result there. For the same reason, some cases also cover 21 copies whose vertices moved by up to 0.01% of the largest coordinate. These are the spheres and the strip without locked vertices (cases 2, 6, 17 and 23) and the hills with attributes (cases 22 and 28).
3. The total area.
4. The total length of the open edges, counted by position. Repeated triangles and triangles without area do not count.

From case 22 on, the ranges of the area and the open edges also include the values of the original surface.

[Exact arithmetic](../niffer/geom/integer_oracles.test.wesl) and [cell decisions](../niffer/field/contours.test.wesl) regenerate the seeded inputs in WESL. The [quadric implementation](../../shaders/simplification/qem.wesl) includes the signed 64-bit bound and compile-time limits. [Contact and cut](../niffer/geom/intersection.test.wesl) and [projection](../niffer/geom/projection.test.wesl) tests read complete records. An integer result other than zero in a corpus test identifies the first failing row for that lane, counting from one.
