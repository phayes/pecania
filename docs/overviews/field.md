# Surfaces from sampled fields

A scalar field assigns a number to each point in space. On a sampled
grid, the surface where the value reaches a chosen threshold is an
[isosurface](https://en.wikipedia.org/wiki/Isosurface). Pecania turns that surface into
indexed triangles. Values below the threshold are inside.

For example, a chunk of voxel terrain might contain a boulder surrounded
by air. A grid that encloses the whole boulder can produce a closed mesh.
A grid that cuts through the boulder at its border cannot.

For a batch of grids, each workgroup handles up to 262,144 samples.
A single larger grid can use multiple workgroups for up to 16,777,216
samples. Both paths allow at most 65,536 output triangles per grid.

## Modules

- extract
- grid
- contours
- dual
- binary_nets
- compose
- closing
- check

## Extract a small surface from Rust

With `workgroup-gpu` enabled, this example uses
[Marching Cubes](https://en.wikipedia.org/wiki/Marching_cubes) on a 16 × 16 × 16 grid.
The samples in `values` are [signed distances](https://en.wikipedia.org/wiki/Signed_distance_function)
to a sphere of radius four centred at the origin. The first sample is
at (−7.5, −7.5, −7.5). The surface lies where the distance is zero.

```rust
use pecania::workgroup::{Extractor, FieldJob, SampleGrid};

let grid = SampleGrid::dense([16; 3], [-7.5; 3], 1.0);
let job = FieldJob::new(grid, Extractor::MarchingCubes);
let surface = runtime.extract(&values, &[job], 2048)?.encode(&mut encoder);
```

The [field extraction guide](https://github.com/phayes/pecania/blob/master/docs/field_extraction.md) compares
Marching Cubes, Surface Nets and dual contouring.
