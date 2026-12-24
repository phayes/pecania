# Topology kernels

These kernels examine [mesh connectivity](../topology.md) with one
workgroup per mesh. `GpuBatch::inspect_topology` combines validation
and counts. Use `GpuBatch::validate` for validation alone.

For labels on a validated mesh, choose `connected_components` for
vertices, `boundary_loops` for boundary links or `face_regions` for faces
separated by marked edges.

`edge_ring`, `face_components` and `vertex_corners` instead process one index list of any
size with many workgroups. `Runtime::edge_ring` and `Runtime::vertex_corners` run them.

## Modules

- inspection
- validate
- components
- boundaries
- regions
- edge_ring
- face_components
- vertex_corners
