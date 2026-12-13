# 3.6k. Early snapping and seam matching

Try this when two solid meshes already have lines of edges near the
intended crossing. A successful match skips construction of exact
intersections, general subdivision and the full fragment verifier. It
still finds actual contacts and checks the proposed changes. A failed
match pays for the attempt and the ordinary [direct Boolean](mesh_booleans.md).

## Record one reusable pair

```rust
use mopmesh::workgroup::{BooleanOp, gpu::BooleanCleanup};

// After recording both solid captures, with the same jobs and capacities
// as an ordinary direct Boolean. Distances are in the input coordinates.
let plan = solid.intersections(&jobs, 1, 4096)?.match_seams(
    6000,
    BooleanCleanup {
        snap_distance: 0.1,
        short_edge: 1. / 64.,
        max_normal_change_degrees: 0.,
        ..Default::default()
    },
    None,
)?;
let pair = plan.encode(&mut encoder);
let hole = pair.select(BooleanOp::Difference, 7000)?.encode(&mut encoder);
let union = pair.select(BooleanOp::Union, 7000)?.encode(&mut encoder);
```

The capacities and tolerances are examples. Pass the **unencoded**
intersection plan to [`match_seams`](../src/workgroup/gpu/prepared/pair/seam.rs).
It consumes the plan so it can mask the exact stages for individual
jobs. Reuse the classified pair across operations, including both
differences and XOR. Keep the inputs and jobs fixed. To require the
ordinary exact path, use `intersections`, `corefine`, `classify` as before.
The separate [late cleanup](boolean_cleanup.md) works after selection
and can change the output again if explicitly requested.

## Where work is saved

1. Search the prepared BVHs for overlapping triangle boxes. The
   [matcher](../shaders/kernels/prepared_match.wesl) tests these pairs
   for actual contact without computing cut coordinates. Only vertices
   on contacting triangles compete within `snap_distance`. Require
   reciprocal proposals. Prefer reliable anchors over likely redundant
   samples, then rank by quantized distance, crease and source ID.
2. Choose one position for both vertices by projecting each onto
   opposite incident planes. Minimize the largest normal displacement
   over both fans, then movement from the projected endpoint and
   source corner ID. Check actual travel from both originals.
3. Reconcile differing sample counts. A surplus vertex must lie between
   two matches whose partners share an edge. Try contracting a short
   edge first, then simplifying a near-planar interval. Require the link
   condition, angle and travel limits. Otherwise keep the sample and
   split the opposite edge and both of its triangles at the corresponding
   fraction. One extra sample per interval and one split per face are
   supported. Longer or ambiguous chains can force a retry.
4. [Verify the proposal](../shaders/kernels/prepared_zip.wesl). Require
   one closed fan at each live vertex, unique reversed edges and exactly
   two seam neighbors per match. At every matched edge, each incident
   triangle must strictly separate the two opposite apexes of the other
   solid. Test this in both directions with grid orientation predicates.
   This rules out tangencies and ambiguous folds.
5. Include the full incident faces of moved, matched and removed
   vertices, plus both children of each split. Every original contact
   must be covered. Compare each live changed triangle against **both**
   solids using the new bounds, testing changed pairs once. Require
   disjointness or only the shared feature identified by the keys.
   Original BVH boxes could miss a newly created collision. Untouched
   self-pairs inherit input certification. Untouched cross-pairs were
   disjoint in the initial search.
6. On success the exact dispatches see an inactive job. They still
   launch but do no cutting, subdivision or fragment checks. Otherwise
   they use the original candidate list and overwrite any provisional
   pieces. [Resolution](../shaders/kernels/prepared_resolve.wesl) feeds
   one verified table to classification. Selection orients the requested
   pieces and welds matching construction keys. Final topology and solid
   checks still run. **Only a valid Boolean report publishes geometry.**

All of this stays on the GPU with one workgroup per pair per pass.
Independent jobs can batch. Final build and validation use one group per
output mesh. The automatic retry covers a rejected proposal. An exact
fallback can itself fail. A later classification or output failure is
reported normally. To retry without edits, record a fresh
`solid.intersections` for the same captures and jobs, then use the
[ordinary passes](mesh_booleans.md#record-the-passes) through selection.

## Tuning and limits

* Zero `snap_distance` skips matching. A positive radius limits the
  travel of every original vertex, including a removed vertex measured
  to its survivor, and new corners measured from their interpolated
  donors. `short_edge` and `simplify_distance` independently
  limit original edge length. `simplify_angle_degrees` limits departure
  from flatness during simplification. A larger radius can also create
  competing matches. It cannot guarantee that every edge will snap.
* `max_normal_change_degrees` defaults to 30. Zero requires each
  surviving changed face to stay in its original plane with the same
  orientation. Every surviving face must preserve projected orientation
  on its original dominant axis. These are local f32 travel and turn
  controls. They give no global volume or membership error bound.
* With `None`, only geometry is protected. Supply
  [per-corner attributes](boolean_cleanup.md#attributes-and-diagnostics)
  in source row order including padding to guard groups, UVs and normals
  within each operand. Opposite operands may retain distinct attributes.
  Surviving rows keep their corner donors. New samples use weights on
  the original edge. Deleted faces retain their row with zero pieces.
  On the wire, bit 31 of classification rounds marks fewer live pieces
  than source rows. The Rust decoder removes this bit.
* The matcher reserves 672 extra bytes per source face slot, plus
  reports, settings and optional attributes. It retains exact fallback
  capacity. Limits include 16,384 combined source triangles, 262,144
  candidates, local vertex IDs below three times the respective face
  count, and 48 incident faces per vertex. A per-lane budget of 262,144
  bounds the nested fan comparisons for projections, link checks and
  protected attributes. The direct scan allows up to
  262,144 box visits and 32,768 narrow checks per lane. Partial matches,
  coplanar contacts, unsupported predicates and limits take the fallback.
  Insufficient buffer capacity at setup is an error.

Decode `plan.reports()` with `SeamReport::from_bytes` in 64-byte rows.
Counters describe the attempt, including refused edits. Only
`SeamStatus::Matched` indicates a shortcut. On a match the raw
`fallback_reports()` contain `RefinementStatus::NoPair` with zero pieces
and checks. See [the Metal tests](../tests/support/seam/early.rs) for
mixed batches, position and donor audits, rotated and reordered meshes,
two contractions to one vertex, a fan above the limit, a second crossing
missed by the proposal and a void that the proposed motion would hit.

## Design references

[Epic's FMeshBoolean](https://dev.epicgames.com/documentation/unreal-engine/API/Runtime/GeometryCore/FMeshBoolean?application_version=5.8)
exposes snapping, shared-edge welding, short-edge removal, planar
simplification and attribute guards. Its public API describes operations
on cuts. Moving the matching attempt ahead of cutting is our experiment.
[Unity ProBuilder](https://docs.unity3d.com/ja/Packages/com.unity.probuilder%405.0/api/UnityEngine.ProBuilder.MeshOperations.VertexEditing.html)
offers radius welding and a choice between averaging and keeping an
endpoint when merging. These are mesh editing operations. They do not
establish how Unity implements Booleans.
[Adaptive Mesh Booleans](https://damassets.autodesk.net/content/dam/autodesk/research/publications-assets/pdf/adaptive-mesh-booleans.pdf#page=3)
motivates splitting or collapsing to align samples.
[CGAL's border stitching](https://doc.cgal.org/6.1.2/Polygon_mesh_processing/index.html)
pairs identical border edges. Here the crossing and contact checks
establish when welding those edges is appropriate for two closed solids.
CGAL also describes [checking whole triangles against an envelope](https://doc.cgal.org/6.2/Surface_mesh_simplification/index.html).
Our travel check measures individual sample displacements. Applications
requiring an envelope guarantee should keep the exact path.
