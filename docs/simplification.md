# Endpoint simplification on a quantized heightfield

[Parallel contractions](collapse.md) handle topology and row movement.
[Projected placement](collapse.md#a-placement-rule-for-heightfields)
keeps the domain and protected segments intact. A cost function can
choose between the remaining candidates. It cannot establish either
of those guarantees.

## Exact bounded quadric error metric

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
