# Field extraction kernels

These kernels turn [sampled fields](../field.md) into triangle meshes.
`Runtime::compose` combines fields and `Runtime::close_grid` closes
small gaps in a binary field. Both are optional.

Use `Runtime::extract` for a batch of grids or `Runtime::extract_device`
for one larger grid. Both build connectivity and check the resulting
solid before the final `check` pass.

## Modules

- compose
- close
- extract
- extract_device
- check
