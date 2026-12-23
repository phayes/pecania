# Mesh kernels

These kernels build and query [triangle meshes](../mesh.md).
For a stream with repeated vertices, `Runtime::weld` returns a remap. It
uses `weld` for short streams and `weld_device` for long ones. For indexed triangles, `TriangleBuilder::for_batch`
prepares one workgroup per mesh to build connectivity.

`Positions::mark_written` records position changes. The indexed import
path, `IndexedMesh::prepare_geometry`, publishes positions after building
connectivity. Use `GpuBatch::summarize` for counts or `FaceQuery::for_batch`
for measurements of individual triangles.

## Modules

- weld
- weld_device
- build
- positions
- publish_indexed
- summary
- faces
