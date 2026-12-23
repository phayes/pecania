# Spatial query kernels

These kernels prepare a snapshot and answer [spatial queries](../spatial.md).
`GpuBatch::prepare_surface` uses one workgroup per mesh and includes the
[surface capture](surface/capture.md) between `begin` and `gather`.
The optional index uses `sort`, `plan` and `fit`.

Use `PreparedSurface::nearest`, `raycast` or `overlaps` for independent
queries. For signed distances, `PreparedGeometry::validate_solid` prepares
the contact and solid checks before `PreparedSolid::signed_distance`.
`PreparedGeometry::pack_with` combines two snapshots for pair queries.

## Modules

- begin
- gather
- sort
- plan
- fit
- nearest
- raycast
- overlaps
- contacts
- solid
- distance
- rebase
