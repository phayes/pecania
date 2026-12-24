# Spatial query kernels

These kernels prepare a snapshot and answer [spatial queries](../spatial.md).
`GpuBatch::prepare_surface` uses one workgroup per mesh and includes the
[surface capture](surface/capture.md) between `begin` and `gather`.
The optional index uses `sort`, `plan` and `fit`. A mesh with a large share
of the batch's triangles uses `sort_device`, `plan_device` and `fit_device`
instead, which spread the work over many workgroups.

Use `PreparedSurface::nearest`, `raycast`, `winding` or `overlaps` for independent
queries. For large batches on large meshes, `nearest` first runs
`nearest_keys` to group nearby points. For signed distances, `PreparedGeometry::validate_solid` prepares
the contact and solid checks before `PreparedSolid::signed_distance`.
`PreparedSurface::distance_from` measures how far one mesh is from another. It runs `sample_jobs`,
`nearest` and `surface_distance`.
`PreparedGeometry::pack_with` combines two snapshots for pair queries.

## Modules

- begin
- gather
- sort
- plan
- fit
- sort_device
- plan_device
- fit_device
- nearest_keys
- nearest
- raycast
- winding
- overlaps
- contacts
- solid
- distance
- sample_jobs
- surface_distance
- rebase
