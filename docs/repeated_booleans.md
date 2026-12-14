# Repeated mesh Booleans

Reuse the [classified pair](classification.md) while choosing operations
on **fixed** inputs. For consecutive cuts, each published result is a
new mesh. Read the [Boolean report](mesh_booleans.md) first. A refused
slot has no live elements and must never become the next operand.
Recapturing the raw mesh alone can certify that empty topology as a
valid empty input. The new certificate has no knowledge of the failed
operation. Retain the original Boolean status and exclude refused slots
from all subsequent pair jobs.

## Chain indexed results

Start with the indexed result from `construct` while its producer
reports are available. The same API works on imported arrays.

```rust
let mesh = pair.construct(BooleanOp::Difference, 1024)?.encode(&mut encoder);
let geometry = mesh.prepare_geometry()?.encode(&mut encoder);
let next = geometry.pack_with(&cutters, &mut encoder)?;
```

This checks build and producer success, including the other half
of an XOR. Both captures and any requested validation must pass
together before using either slot. It skips independent topology, contact and orientation
passes. Use this path only under the [input preconditions](mesh_booleans.md#record-the-passes).
To require one inspection and reuse it with multiple cutters, record
`let checked = geometry.validate_solid()?` and
`checked.encode_validation(&mut encoder)` once. Pack with
`checked.pack_with` for each subsequent operation.

## Reuse the tools

Prepare the cutter batch once. After a successful selection, capture
the actual output batch and its published position field. The next
pair sees exactly the indexed f32 triangles that another consumer sees.
No retained rational construction or distance volume enters the next cut.
[CGAL’s discussion of consecutive operations](https://doc.cgal.org/latest/PMP_Boolean_operations/)
explains why a rounded embedding needs separate protection. MopMesh
rechecks the published geometry and retains explicit precision refusals.

```rust
let geometry = output.batch().prepare_geometry(
    output.positions(), Preparation::new(report.faces.max(1))
)?;
let left = geometry.validate_solid()?;
geometry.encode_capture(&mut encoder);
left.encode_validation(&mut encoder);
let operands = left.pack_with(&cutters, &mut encoder)?;
// For a single output mesh and zero-based local cutter number i.
// Its fresh capture and the fixed cutters are each at epoch 1.
let jobs = storage(&device, "next", &[PairJob::new(0, 1 + i, 1, 1).words()]);
let next = operands.intersections(&jobs, 1, candidate_capacity)?;
next.encode(&mut encoder);
```

Follow with [refinement, classification and selection](mesh_booleans.md).
A short selection can retry the same pair with the reported face count.
Keep the previous mesh until the replacement is valid. Continue to use
the previous mesh's face attributes as sources for the next transfer.

[PackedSolids](../src/workgroup/gpu/prepared/pair.rs) owns a read-only
snapshot of two nonempty batches on the same device. All slots of the
first batch precede the second. A slot may itself be a certified empty
mesh. Copy five buffers in queue order, then [adjust the second batch's
face base and tree offset](../shaders/kernels/prepared_rebase.wesl).
Node links, leaves and feature IDs are local. Every slot preserves its
original epoch, including a failed capture. Recaptures of the original
batches leave the copy unchanged. Epochs are local to their allocation.
Never apply an old job to another snapshot based solely on equal epochs.

This approach keeps the eight-binding limit and avoids another cutter
BVH build or solid check. It copies **all reserved rows** of both batches.
Use `storage_bytes()` to measure the five new bindings. Copying a large
mostly idle cutter library can be wasteful. Split it into smaller batches
or use the original single-batch path whenever both inputs already share
a capture. No copies are required when changing only the selection.

## Independent checks

Run `cargo test --locked --release --test flat_cuts chain:: -- --ignored --nocapture --test-threads=1`
on a strict-math Metal adapter. The [tests](../tests/support/chain.rs)
read each publication, adopt its topology, compare its face indices with
the emitted triples, require no boundary loops, and check components,
genus, signed volume and point membership. A separate [integer test](../tests/support/sat.rs)
examines all overlapping triangle boxes for unexpected contact. It uses
separating axes for disjoint faces and tests incident edge cones at
shared vertices. Its fixed-point grid is specific to these fixtures.
GPU validation remains mandatory.

Propagate original material IDs, orientation reversals and affine
per-corner UVs across the chain using the reported source pieces and
their GPU weights. Check them against independent f64 interpolation
and analytic values, within 0.0001 per channel. Measure absolute vertex
displacement normal to each original parent plane. This last measurement
does not bound tangential drift or prove Hausdorff distance.

Self-union and self-intersection preserve the slab. Self-subtraction
gives an empty mesh that stays empty under another cut. Subtracting
the same tool twice preserves membership and volume. A deliberate
one-face allocation refuses, then the reported capacity succeeds.
A stale epoch in the neighboring job stays refused even after recapture
of the original tool.

## Two nine-cut sequences

The first fixture drills a 3 × 3 array of square holes through a
24 × 24 × 4 slab. Each step increases the genus by one and removes
exactly 16 volume units. Test winding in every open region of the
arrangement of all original box planes, including exterior intervals.

The second is a small workgroup analogue of the
[Solidean iterated CSG case](https://solidean.com/blog/2026/first-benchmark-results-iterated-csg/).
It uses an octagonal approximation of a sphere, three ring cutters
with rectangular sections and six small octagonal bipyramids.
The topology remains one closed component of genus zero. This is a
different tessellation and scale from the published benchmark.
Integrate the piecewise quadratic cross-sectional area of the original
solid minus the annular bands. Each small tool is bisected by one flat
face, removing exactly 0.375³ cubic units. Test winding at 512
deterministic probes and six targeted witnesses after each cut.

| Step | Slab candidates | Slab triangles | Carved candidates | Carved triangles | Carved volume |
|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 48 | 404 | 208 | 1834.388890 |
| 2 | 72 | 96 | 852 | 272 | 1744.388890 |
| 3 | 132 | 132 | 460 | 400 | 1644.777785 |
| 4 | 216 | 180 | 48 | 434 | 1644.725050 |
| 5 | 204 | 248 | 48 | 468 | 1644.672316 |
| 6 | 182 | 284 | 48 | 502 | 1644.619582 |
| 7 | 340 | 400 | 24 | 532 | 1644.566847 |
| 8 | 332 | 436 | 40 | 566 | 1644.514113 |
| 9 | 250 | 484 | 24 | 596 | 1644.461379 |

The table and errors below are observations. The carved regression
requires absolute volume error below 0.001 and normal displacement below
0.00001. On an M1 Max with strict Metal math the final slab volume was 2160
and the normal displacement was zero throughout. The carved mesh
differed from the analytic final volume by 0.0000072. The maximum
normal displacement was below 0.00000058 across all nine cuts.

## Precision refusals

The small tools above lie at local heights ±5.5. Moving the first
center to (6.5625, 2.8125, −2.5) and rotating the following tools
accordingly now reaches step seven before a precision refusal. Before
[diagonal repair](boolean_diagonals.md) it refused step five. Starting
at (6.5, 3, −2.5) or (6.640625, 2.765625, −2.3125) now completes all
nine steps. Both previously refused step four.

A separate pair of cuts with coincident faces leaves a 1/16-unit
wall in an eight-unit box. It passed at the original placement and
under quarter-turn rotation, translation and scales 0.5 and 2.
A 1/32 wall now passes at the original placement and the rotated
half scale. A 1/256 wall passes at the original placement. A 1/8192
wall reports `RefinementFault::Precision` and publishes no
triangles. They are fixture observations. There is no universal
minimum wall thickness. The [triangle frame check](numerical_contract.md)
and the rounded construction tests apply to *all* fragments.
