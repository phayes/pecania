# Edge legalization kernel

This kernel applies [edge flips](../edit.md) to a planar triangulation.
Use `GpuBatch::legalize` for a batch of meshes with integer grid
coordinates. Each workgroup handles one mesh and leaves protected edges
in place.

## Modules

- legalize
