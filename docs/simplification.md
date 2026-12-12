# Endpoint simplification on a quantized heightfield

[Parallel contractions](collapse.md) handle topology and row movement.
[Projected placement](collapse.md#a-placement-rule-for-heightfields)
keeps the domain and protected segments intact. A cost function can
choose between the remaining candidates. It cannot establish either
of those guarantees.

## Exact bounded quadric error metric

The accumulated matrix follows [Garland and Heckbert's quadric error
metric](https://graphics.stanford.edu/courses/cs348a-04-winter/Papers/garland-heckbert.pdf#page=4).
Their unit normals make each term a squared perpendicular distance.
Here integer normals preserve exact arithmetic and change the weighting
as derived below. Keep the cost separate from hard limits. For example,
[meshoptimizer](https://meshoptimizer.org/#simplification) exposes attribute
weights alongside explicit vertex and border locks. In this example
the placement rule enforces locks before the cost ranks the survivors.

[`flat::qem`](../shaders/flat/qem.wesl) is a binding-free set of value
functions for small meshes. It evaluates the sum of squared plane
residuals and an optional penalty for a scalar vertex attribute such
as luminance. The application keeps one `GridQuadric` per live cluster.
Each takes 96 bytes. All original positions and all candidate endpoints
must use the same integer coordinate frame.

| Input | Inclusive range |
| --- | ---: |
| Each of X, Y and Z | 0–127 |
| Scalar s | 0–255 |
| Scalar weight W | 0–65,535 |
| Original vertices per cluster | 0–8,192 |
| Original plane contributions per cluster | 0–12,288 |

1. Start each original vertex with `vertex_quadric(vec4u(x,y,z,s))`.
   Add `plane_quadric(a,b,c)` once for each incident original triangle.
   Each triangle therefore contributes three times across the mesh.
   Starting with at most 4,096 faces keeps even a single merged cluster
   within the plane limit.
2. For candidate b→a, use `add_quadrics` to combine their current
   clusters. Evaluate `quadric_cost` at a's position and scalar. Swapping
   the retained endpoint changes only the evaluation point. Keep the
   lower admissible cost.
3. `quadric_fits` compares both words of the result against a u32
   budget, inclusive. Only after it succeeds may a descending priority
   use the bitwise complement of the low word. A result of 2³² fails
   even at the highest budget.
4. On a successful contraction, retain the sum at a. All other
   quadrics keep their values. Recomputing planes from the new surface
   would forget original samples. Reusing an old score after a merge
   would miss the new contributions.

`GridQuadric()` is the zero sum. Invalid coordinates, scalar values,
zero normals and excess counts produce an invalid contribution. It
propagates through addition. Test `quadric_ok` before using a field.
An invalid evaluation, including an out-of-range weight, returns
all ones and fails every budget. Only construct quadrics with these
functions. The counts alone cannot validate arbitrary coefficient data.

### Derivation and limits

For triangle (a,b,c), let n = (b−a) × (c−a), p = (n,−n·a).
Store the ten independent entries of ppᵀ. For homogeneous position
x = (X,Y,Z,1), the expanded quadratic xᵀppᵀx equals (p·x)².
Only off-diagonal entries are doubled at evaluation. Store the count,
sum and sum of squares of the original scalar samples separately.
For a candidate value t add W Σ(s−t)². Set W to zero to ignore the
attribute. Integer addition gives identical answers across merge orders.

With r = 127, each component of n has magnitude at most 2r² and
|n·a| ≤ 6r³. The sum of absolute values of the expanded terms for one
plane is at most (12r³)². Over a full cluster, even allowing all terms
of the scalar expansion to have the same sign, the bound is

    12,288 × (12 × 127³)² + 8,192 × 4 × 255² × 65,535
    = 7,424,619,276,094,046,208 < 2⁶³.

The cross product and plane offset fit signed 32 bits. Outer products
and the evaluation use Nibe's wide signed integers. The scalar sum
of squares and the unweighted expansion fit signed 32 bits before
widening the product with W.

The plane residual is the distance to the original plane multiplied
by the length of its normal. Squaring weights distance by **four times
squared triangle area**. Small triangles can therefore be inexpensive
to lose, and the relative influence of the scalar depends on sampling
density and coordinate units. On a unit XY grid split along diagonals,
each original triangle has |n.z| = 1, so each residual is exactly a
vertical difference from the corresponding extended plane. Even there,
a low score does not bound error at all original sample locations.

[The GPU comparison](../tests/flat_qem.rs) checks each cost against direct
i128 evaluation of the unexpanded residuals, including zero, cancellation,
large costs, invalid values, distinct merge orders and budget ties.

```sh
cargo test --release --locked --no-default-features --test flat_qem -- --include-ignored --nocapture
```

## One GPU submission

```sh
cargo run --release --locked --no-default-features --features flat-gpu --example simplify
cargo test --release --locked --no-default-features --features flat-gpu --example simplify -- --include-ignored
```

The [example](../examples/simplify.rs) builds small, embedded integer
heightfields. A material edge divides each surface in two. The caller
supplies separate topology, handle and attribute buffers. A vertex
stores XYZ and a final word containing the scalar shifted left eight
bits, plus pin and incidence locks in the low two bits. A nonzero
edge label preserves that segment. Each triangle keeps its material.

1. Strictly validate the mesh. [Initialize](../examples/shaders/simplify.wesl)
   the original quadrics by walking each vertex fan once. Index them
   by stable ID. Check the conservative input limits in each mesh.
2. Generate fresh proposals. Check both directions independently.
   Keep the cheapest admissible endpoint, preferring the smaller stable
   vertex ID at equal cost. Prioritize low cost and break ties using a
   reversible permutation of the original edge ID. Row movement therefore
   has no effect on equal-cost order.
3. [Commit disjoint edits](../examples/shaders/coarsen.wesl). The result
   buffer starts with one status record per mesh, followed by one record
   per vertex slot. At the original row of each deleted vertex, record
   its old ID and generation followed by its replacement's ID and
   generation. Other slots hold four invalid words. Read these records
   only after a successful job on the same revision.
4. Validate the new surface, then add each retired cluster to the kept
   cluster. Separate dispatches order these passes. One workgroup per
   mesh suffices. Winners have disjoint endpoints, and stable IDs are
   never reissued in this shrinking loop.
5. An empty successful round settles the mesh under the current policy.
   Each nonempty round removes at least one vertex. The host chooses a
   dispatch limit. Reaching it without observing an empty round leaves
   the mesh in the running state, even if the last edit happened to be
   the final one. Invalid inputs and failed edits have distinct states.
   Terminal meshes disable further proposals. Only the final result
   needs readback.

The [reference test](../examples/support/simplify_tests.rs) snapshots
winner records for offline replay. It derives the candidates from
triangle incidence, evaluates cost directly against the original
samples in each cluster, computes the winners and updates an independent
map of surviving edge and face IDs. It also exercises arbitrary ID
permutations and generations, invalid inputs, early stopping and
identical outputs at 1, 3, 64, 128 and 256 lanes.

The budget applies to **each merged cluster**. It limits neither the sum
of all costs nor the number of contractions. A preserved edge keeps its
own ID when a spoke merges into it. No new IDs are allocated. The merge
pass accepts a changed record only if its revision follows the requested
revision, its status is successful, and the fresh validator approves the
same surface. Failed jobs stay failed. Discard the output of a failed
postcondition, since the topology can already have changed. There is no
rollback. Fault injection tests invalidate checks on each side of a
commit and confirm that old records cannot update clusters twice.

## Measuring the actual error

The final `measure` pass compares the simplified surface with a snapshot
of the original. It reports two maxima for each channel. The first only
checks the original vertices. The second is the maximum absolute error
**over the whole projected domain**, including the space between samples.

The two surfaces must be valid, continuous and piecewise affine on the
same closed domain, with one consistent winding. The GPU checks nonzero
signed areas, winding and equal total projected area. Every final vertex must be an original vertex. The
proof applies to the vertical height difference and to each linearly
interpolated scalar separately. It does not cover discontinuous corner
data, material labels, normalized normals or nearest-surface distance.

Agarwal et al. use the vertices of the triangulation overlay to measure
maximum vertical difference in [Computing Similarity between Piecewise-Linear
Functions](https://users.cs.duke.edu/~pankaj/publications/papers/terr-similarity.pdf#page=3).
In our case the vertical scale and offset stay fixed. Consider the
intersection of a triangle from each surface. It is convex.
The difference is affine there. Its absolute value has a maximum at a
corner of that intersection. Each such corner is either an original
sample or a strict crossing between an original and final edge. Endpoint
contacts and the ends of collinear overlaps are already samples.
Continuity lets either adjacent triangle provide the value on an edge.

The GPU locates original samples using exact barycentric weights. At
crossings, it interpolates each edge at the exact intersection parameter.
Results are rational pairs, compared by wide cross products. A zero
denominator signals an invalid result, including a sample outside the
final surface. The report does not check all embedding preconditions.
The [independent reference](../examples/support/simplify_tests.rs)
instead clips each original edge to every remaining triangle and checks
the differences at the two ends of each clipped segment.

For example, a square with alternating high and low corners has zero
error at all vertices after flipping its diagonal. At the crossing,
the difference equals the full height range. The GPU test demonstrates
a height difference of 127 and a scalar difference of 255.

On an M1 Max, the example produced the following results after at most
32 rounds. Each of the four meshes settled. Values are in grid units,
rounded to three decimals.

| Grid | Cost limit | Weight | Changed rounds | Faces before → after | Height max | Scalar at samples | Scalar overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9×9 | 0 | 0 | 0 | 128 → 128 | 0 | 0 | 0 |
| 9×9 | 600 | 0 | 14 | 128 → 50 | 3 | 137.200 | 147 |
| 9×9 | 600 | 1 | 15 | 128 → 50 | 3 | 130.667 | 130.667 |
| 13×13 | 1,200 | 1 | 29 | 288 → 78 | 3 | 130.667 | 130.667 |

This is an optional check after simplification. It uses an extra copy
of the original rows, 10 KiB of workgroup storage, and at most 256 lanes.
It compares each original sample to final triangles and each original
edge to final edges. That quadratic cost is appropriate for the small
reference case. The measurement does not enforce a tolerance while
selecting contractions.
