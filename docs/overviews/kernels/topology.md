# Topology kernels

These kernels examine [mesh connectivity](../topology.md) with one
workgroup per mesh. `GpuBatch::inspect_topology` combines validation
and counts. Use `GpuBatch::validate` for validation alone.

For labels on a validated mesh, choose `connected_components` for
vertices, `boundary_loops` for boundary links or `face_regions` for faces
separated by marked edges.

## Modules

- inspection
- validate
- components
- boundaries
- regions
