# Uniform remeshing reference

Phase 3.5c uses this small [serial reference](../tests/support/remesh.rs)
to settle the edit policy and measure what [projection](projection.md)
alone can guarantee. It runs on the CPU in double precision. The full
GPU remesher and its public Rust and WESL interfaces are still in progress.

```sh
cargo test --locked --release --no-default-features --test flat_remesh -- --nocapture --test-threads=1
```

## One trial per mesh

Start with nonempty, oriented, simplicial triangles and the scale and
shape limits in [the projection guide](projection.md#what-the-result-means).
Save the original triangles once. Use stable vertex IDs, rebuild adjacency
after edits and order equal scores by the sorted endpoint IDs. An input
vertex can be pinned independently of the edges it touches. Pin isolates
and both endpoints of every protected segment. Keep boundary segments,
explicit features and edges between different face charts intact, including
the label on each directed side. Splitting an unprotected diagonal between
two pins is legal.

For target length `h`, the inclusive band is `[2h/3, 4h/3]`. Take at most
one edit of each kind per trial, using the result of the preceding edit.

1. Bisect the longest eligible overlong edge. Check both children on
   each side against the old normal. Rounding the midpoint must leave
   both halves shorter than the parent and at least `2h/3` long. Reject
   new spokes longer than the parent. Reserve one
   vertex, three edges and two faces before accepting the split. A short
   buffer stops this mesh at the previous accepted iteration and reports
   the required live counts, even if a later collapse could free space.
2. Try undersized edges shortest first, removing the lower ID first
   when both directions work. Skip newly split vertices this round. Keep
   the survivor in place. Reject removal of pins, invalid connectivity,
   changed features, face reversals and newly created overlong edges.
3. Flip the eligible diagonal with the largest gain above `1e-6` in the
   worse of its two triangle qualities. Require an absent, in-band new
   diagonal. Each new normal must agree with both old normals.
4. Compute every free vertex's mean neighbor displacement from one
   snapshot. Remove its component along the area-weighted normal. Try
   half, quarter and zero displacement, [projecting](projection.md#what-the-result-means)
   all free vertices to the original surface each time, including new
   points. Reject collapsed or reversed faces. An undefined tangent
   plane stops the trial. Treat the area vector sum as cancelled if
   its length is at most 1/4096 of the sum of the individual lengths.
   Optionally check the sampled errors below.
5. Publish the whole trial or keep the previous mesh, counts and
   progress. Stop on the iteration budget or when a round changes no
   topology and moves every point by at most `1e-6 h` at the full half
   step. If only a reduced step is that small, keep the previous mesh
   and report the blocking check. Stationary can include violations,
   for example an oversized protected diagonal.

The [geometry processing notes by Botsch and colleagues](https://www.cs.princeton.edu/courses/archive/fall22/cos426/readings/Botsch07.pdf#page=119)
describe the common 4/3 split and 4/5 collapse thresholds. Here a split
just over 4/3 produces halves just above 2/3, so neither half immediately
qualifies for collapse. Relaxation can still move a length across a
threshold. The budget bounds the work even if edits oscillate.

## What to measure

The [fixtures](../tests/flat_remesh.rs) report minimum, mean and maximum
length, short and long edge counts, protected violations, area and the
worst triangle quality. Quality is `4 sqrt(3) area / sum(squared lengths)`,
with 1 for an equilateral triangle. Recheck connectivity, Euler
characteristic, components, boundary loops and locks after each round.
Check for duplicate faces and walk each vertex link as a single directed
cycle or path independently of the packed topology validator.

| Fixture | Target | Budget | Splits / collapses / flips | Edges outside band | Worst quality |
|---|---:|---:|---:|---:|---:|
| Uneven grid with pinned center | 1.1 | 24 | 2 / 2 / 3 | 10 → 2 | 0.203 → 0.783 |
| Fold with a protected ridge | 1 | 10 | 9 / 0 / 5 | 12 → 1 | 0.856 → 0.761 |
| Stretched octahedron, projection alone | 1 | 12 | 4 / 2 / 2 | 12 → 1 | 0.948 → 0.791 |
| Same octahedron, sampled limit 0.25 | 1 | 12 | 3 / 0 / 1 | 12 → 5 | 0.948 → 0.807 |

The octahedron shows why edge length and vertex distance are insufficient.
All output vertices lie on the original, yet surface area falls from 8.283
to 4.532. Sample each triangle at its three vertices, three edge midpoints
and centroid. The largest distance from these samples to the opposite
surface is 0.339 from output to original and **0.991 from original to
output**. The reverse direction catches detail lost to a shortcut.

Following [Hu and colleagues' treatment of approximation error as a separate
constraint](https://www.cs.purdue.edu/homes/bbenes/papers/Hu17TVCG.pdf),
the checked run rejects a trial if either sampled distance exceeds a
caller-specified absolute tolerance. A limit of 0.25 keeps three rounds,
with errors 0.234 and 0.245 and area 7.248. All three step sizes fail on
the next trial. The test replays the accepted prefix to verify rollback.
This conservative policy can stop before other acceptable edits are
exhausted. Seven samples per face can miss a worse point between samples.
This test gives neither a certified Hausdorff bound nor a self-intersection
test. Brute-force comparisons in both directions are for small references.

A full-surface nearest query can cross between nearby sheets, even if
all protected segments retain their endpoints and incident chart labels.
Use separate source ranges when proximity alone cannot identify the
intended surface. Compare GPU results by invariants and quality metrics.
Near-ties in f32, compaction and concurrent edits can change the sequence
of accepted operations.

## Select one edit in WESL

The [workgroup selector](../shaders/workgroup/remesh.wesl) reads the
current mesh and returns the same choice in every lane. Each lane scores
a share of the edges. Four Nibe minima select the price, both stable IDs
and the edge with its collapse direction. A fifth reduction checks inputs.
Allow one scratch word per lane. See the [test shader](../tests/shaders/flat_remesh.wesl)
for a complete set of bindings.

```wesl
import mopmesh::workgroup::remesh::{choose_edit, split_long, SELECTED};

// All lanes, one group per mesh, with a shared target h.
let split = choose_edit(&mesh, m, &points, &ids, &pins, &segments, split_long(h), ctx);
if split.status == SELECTED {
    // Reuse split.edge in split_offer. Reserve space and use split_midpoint.
}
```

Supply a nonempty, validated simplicial mesh, a positive target in [2⁻³⁰, 2³⁰],
and current attribute arrays covering capacity. Use a `vec4f` per
vertex for positions, with geometry in xyz. Use separate `u32` rows for
unique stable vertex IDs, vertex pins and edge marks. Reserve `INVALID`
for a missing ID. Assign a fresh ID to a split vertex. Move stable IDs
with the points during compaction. Finish every retirement before the
next selection. Counts cover dense live prefixes, including any isolates.
Nonzero pins prevent removal. Mark explicit features and chart separators
in the edge array. The selector protects both endpoints of every mark
even if a pin was omitted. Boundary protection is automatic. Also pin
feature endpoints in the position passes.

All three edits use [orientation_agrees](../shaders/workgroup/triangle.wesl).
For each triangle allow a vector error of eight f32 epsilons times its
longest squared side. The dot product must exceed the sum of each error
times the opposite vector length plus their product. This conservative
margin grows relative to the normal on thin triangles. It can reject a
safe near-perpendicular turn. A raw positive f32 dot accepted a reversed
face on Metal in the [regression fixture](../tests/support/remesh_gpu.rs).

After committing a split, refresh the bindings and choose again with
`collapse_short(h, inserted)`, where `inserted` is the new local vertex
row, or `INVALID` if no split happened. Use `improve_shape(h)` after
the collapse. Only `SELECTED` returns an edge. The score is a squared
length or a quality gain. For a collapse, `kept` gives the surviving
local row. Use `edge_vertices(mesh, d, choice.edge).y == choice.kept`
for the `keep_second` argument of `collapse_offer`. `NO_EDIT` means this phase has no eligible edge. `BAD_INPUT`
covers an empty surface, invalid targets, an out-of-range inserted row,
missing stable IDs, unsupported faces and bad geometry. `RESOURCE` covers layout, short bindings or scratch failure.
Apply a choice only to its unchanged input. The selector finishes all
storage reads with a barrier. WGSL may still treat the result as
nonuniform. Keep subsequent barriers outside branches on the returned
status, or use a uniform broadcast before branching. Publication, growth,
movement and projection are separate operations.

[CGAL's protected constraints](https://doc.cgal.org/latest/PMP_Remeshing/group__PMP__local__remeshing__grp.html)
have an initial length condition. Here a protected segment can exceed
the target band. A test keeps the long boundary fixed and refuses a
nearby split that would introduce an even longer interior spoke.
[Dynamic Mesh Processing on the GPU](https://escholarship.org/uc/item/1sm051d2)
resolves overlapping edit regions before writing. This first selector
provides a one-winner baseline for later comparisons with concurrent
edits. Multiple decisions from one snapshot can conflict.

```sh
cargo test --locked --release --test flat_remesh -- --include-ignored
```

On Metal the [selection test](../tests/support/remesh_gpu.rs) ran
101 meshes with 1, 3 and 64 lanes and compared every lane's answer.
Each phase was probed independently on the input mesh. There were 47
split choices, 38 collapses and 64 flips. The test reverses vertex row
order and uses stable IDs whose low 16 bits run in the opposite order.
It checks equal scores, bounds on both sides of each threshold, a
near-neutral diagonal, a midpoint representable only in f64 and a
retired ID inside the live prefix. A short mark array refuses just
the affected mesh, even if only spare capacity is missing.
