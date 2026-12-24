# Surface kernels

These kernels [measure and smooth surfaces](../surface.md), one
workgroup per mesh. `GpuBatch::vertex_normals` and `GpuBatch::curvature`
measure the current positions.

Use `GpuBatch::smooth` for one step or `GpuBatch::relax` for several.
An earlier `GpuBatch::analyze` pass can mark features to hold fixed.
To project edited vertices back onto a saved shape, capture it with
`GpuBatch::capture_surface` before editing and call `GpuBatch::project`
afterwards.

`fan_normals`, `fan_smooth` and `fan_curvature` instead process one mesh of any size with many
workgroups. The passes of the same names on `VertexFansPass` run them.

`surface_areas` and `draw_samples` pick random points on one mesh of any size. Use
`Runtime::surface_sampler` to run them.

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
- fan_normals
- fan_smooth
- fan_curvature
- surface_areas
- draw_samples
