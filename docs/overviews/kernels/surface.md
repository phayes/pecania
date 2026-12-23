# Surface kernels

These kernels [measure and smooth surfaces](../surface.md), one
workgroup per mesh. `GpuBatch::vertex_normals` and `GpuBatch::curvature`
measure the current positions.

Use `GpuBatch::smooth` for one step or `GpuBatch::relax` for several.
An earlier `GpuBatch::analyze` pass can mark features to hold fixed.
To project edited vertices back onto a saved shape, capture it with
`GpuBatch::capture_surface` before editing and call `GpuBatch::project`
afterwards.

## Modules

- normals
- curvature
- analysis
- smooth
- frozen
- relax_start
- relax_step
- relax_finish
- capture
- project
- publish
