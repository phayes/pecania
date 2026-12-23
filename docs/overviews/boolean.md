# Mesh Booleans

A mesh Boolean combines two solids and returns the triangles on the
boundary of the result. Union keeps the volume covered by either solid,
intersection keeps the volume they share, and difference cuts one out
of the other. Symmetric difference keeps the parts that belong to
exactly one solid. These are the basic operations of
[constructive solid geometry](https://en.wikipedia.org/wiki/Constructive_solid_geometry).

For example, subtract a small box from a larger block to cut a rectangular
notch. The inputs need closed, oriented surfaces. A pair of thin sheets
has no volume to subtract.

Pecania processes independent pairs in parallel. The amount of work
depends on how many faces meet along the cut. The [face splitter](boolean/arrangement.md)
has room for 24 vertices per source triangle in the compact layout
and 32 in the wide layout, including the original corners.

For a custom shader, start with `fusion`. Use `sparse_pair` to reuse the
same cuts for several operations. Most of the other modules handle
individual stages of construction and checking.

## Modules

- fusion
- sparse_pair
- checks
- pair_job
- pair
- construction
- candidates
- cuts
- corefine
- verify
- classification
- selection
- index_faces
- certify
- boundary
- split_face
- arrangement
- fragment
- cleanup
- edit_guards
- seam

## Cut a notch from Rust

With `workgroup-gpu` enabled, start with the two boxes in a
[prepared batch](https://github.com/phayes/pecania/blob/master/docs/mesh_booleans.md#record-the-passes)
named `geometry`. Place the cutter across one edge of the block so that
it extends outside both adjacent faces.
The single job in `jobs` names the block first and the cutter second.
For two boxes with 12 triangles each, there are at most 144 candidate
face pairs and 24 source faces. Here we allow 256 output triangles.

```rust
use pecania::workgroup::{BooleanOp, gpu::BooleanOptions};

let cuts = geometry.intersections(&jobs, 1, 144)?;
let result = cuts.encode_one(
    &mut encoder, 24, BooleanOptions::default(), BooleanOp::Difference, 256,
)?;
```

The result contains indexed triangles. To use it as a solid, follow the
[guide to checking the result](https://github.com/phayes/pecania/blob/master/docs/mesh_booleans.md#use-the-checked-result).
